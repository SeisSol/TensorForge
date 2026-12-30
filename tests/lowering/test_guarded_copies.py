# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A copy of an operand that only some elements made.

NVIDIA and the explicit vector read an operand without the destination's lead
index from shared memory.  The operation that needs it first makes the copy,
and from there on the copy stands for the tensor in the section
(`MultilinearBuilder._make_loader_and_symbol`).  Under a guard
(`OperationDescription.condition`) that operation runs in the elements that
take the guard, and so does the copy: `if (c) C = A B; D = A B` read shared
memory nobody had filled for `D` wherever `c` did not hold, and `X += B T`
behind a guarded read of `X` started from it and stored it into the caller's
tensor.

A guarded run gives its copies up where it ends (`_GuardGrouping`), and what
reads the tensor next copies it again, out of global memory.  Where the lanes
have stored it in between they meet first, as ahead of any cell of global
memory that one lane stored and another reads (`pir.barriers`).
"""

from __future__ import annotations

import re

import pytest

from tensorforge.generators.rolling import ForDescr

from small_lists import N, Operations, transfers


# -- a copy made under a guard, and what may not read it --------------------- #

def _under_the_other_guard(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.product('D', 'A', 'B', when='!c')


def _under_no_guard(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.product('D', 'A', 'B')


def _under_one_of_two_guards(ops):
    ops.product('C', 'A', 'B', when='c d')
    ops.product('D', 'A', 'B', when='c')


def _under_what_the_condition_became(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.decide('c', 'd', 'c')
    ops.product('D', 'A', 'B', when='c')


def _by_a_pointwise_operation(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.maximum('D', 'B', 'Y')


def _by_a_reduction(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.largest('x', 'B')


def _over_the_lanes(ops):
    ops.product('C', 'A', 'B', when='c')
    ops.product('D', 'B', 'A')


def _by_a_sum_onto_it(ops):
    ops.product('C', 'A', 'X', when='c')
    ops.product('X', 'A', 'B', add=True)


def _behind_a_sum_onto_it(ops):
    ops.product('C', 'A', 'X', when='c')
    ops.product('X', 'A', 'B', add=True)
    ops.product('D', 'A', 'X')


def _behind_a_sum_under_the_same_guard(ops):
    ops.product('C', 'A', 'X', when='c')
    ops.product('X', 'A', 'B', add=True, when='c')
    ops.product('D', 'A', 'X')


STALE = [_under_the_other_guard, _under_no_guard, _under_one_of_two_guards,
         _under_what_the_condition_became, _by_a_pointwise_operation,
         _by_a_reduction, _over_the_lanes, _by_a_sum_onto_it,
         _behind_a_sum_onto_it, _behind_a_sum_under_the_same_guard]


# -- and what goes on as it did ---------------------------------------------- #

def _written_under_a_guard(ops):
    """The copy is every element's, and the write goes where the guard says,
    into the copy as into memory."""
    ops.product('D', 'A', 'X')
    ops.product('X', 'A', 'B', add=True, when='c')
    ops.product('E', 'A', 'X')


def _assigned_under_a_guard(ops):
    ops.product('D', 'A', 'X')
    ops.product('X', 'A', 'B', when='c')
    ops.product('E', 'A', 'X')


def _a_temporary_of_the_guard(ops):
    """`W` is computed in one run under the guard and read in another."""
    ops.product('W', 'A', 'B', when='c')
    ops.product('E', 'A', 'Y')
    ops.product('D', 'A', 'W', when='c')


def _a_temporary_of_both_halves(ops):
    ops.product('W', 'A', 'B', when='c')
    ops.product('W', 'E', 'Y', when='!c')
    ops.product('D', 'F', 'W')


KEPT = [_written_under_a_guard, _assigned_under_a_guard,
        _a_temporary_of_the_guard, _a_temporary_of_both_halves]


def _operations(stated):
    ops = Operations(flags='c d', temporaries='W')
    stated(ops)
    return ops


@pytest.mark.parametrize('stated', STALE + KEPT, ids=lambda f: f.__name__[1:])
def test_every_element_reads_what_its_tensor_holds(stated):
    assert _operations(stated).wrong('sm_90') == {}


@pytest.mark.parametrize('arch', ['sm_80', 'sm_100', 'sm_120'])
def test_on_the_other_parts(arch):
    assert _operations(_behind_a_sum_onto_it).wrong(arch) == {}


# -- how often the tensor is copied ------------------------------------------ #

def _copies_of_b(*guards, backend='cuda', arch='sm_90'):
    """How often `B` is copied where one product after the other reads it,
    each under its guard."""
    ops = Operations(flags='c d')
    for n, when in enumerate(guards):
        ops.product(f'D{n}', 'A', 'B', when=when)
    return len(transfers(ops.build(arch, backend, multi_element='off'),
                         ops.tensors['B']))


@pytest.mark.parametrize('guards,copies', [
    (('c', 'c'), 1),            # one run: the copy serves all of it
    (('', 'c', '!c', ''), 1),   # made by every element, for every reader
    (('c', ''), 2), (('c', '!c'), 2), (('c', 'd'), 2),
    (('c', '', '!c'), 2),       # the second is every element's again
], ids=lambda v: ' then '.join(v) if isinstance(v, tuple) else str(v))
def test_an_operand_is_copied_again_only_behind_a_guard(guards, copies):
    assert _copies_of_b(*guards) == copies


def test_under_the_explicit_vector_as_well():
    assert _copies_of_b('c', '!c', backend='esimd', arch='pvc') == 2


# -- the second copy, behind a store of other lanes -------------------------- #

def test_the_lanes_meet_before_they_copy_the_tensor_again():
    """`X` is copied under a guard, stored by the lanes of two warps, and
    copied again, each row by whichever lane the copy gives it to."""
    ops = Operations(flags='c', shapes={
        **{name: (5 * N, N + 1) for name in 'CXED'},
        'A': (5 * N, 5 * N), 'B': (N + 1, N + 1)})
    ops.product('C', 'A', 'X', when='c')
    ops.product('X', 'E', 'B', add=True)
    ops.product('D', 'A', 'X')
    text = ops.build('sm_90', lanes_per_mult=64).get_kernel()
    name = ops.tensors['X'].name
    assert 'barrier' in _between(text, f'glb_{name}', f'glb_{name}')


def test_the_lanes_meet_behind_the_last_trip_of_a_merged_run():
    """Which stores the tensor through the run's stand-in.  The table the
    stand-in is looked up in names the tensor, but at the head of the trip,
    and a barrier of the trip's own stands behind that."""
    rows = {f'{name}{k}': (5 * N, N + 1) for name in 'XE' for k in range(4)}
    ops = Operations(flags='c', shapes={
        **rows, **{f'B{k}': (N + 1, N + 1) for k in range(4)},
        'A': (5 * N, 5 * N), 'C': (5 * N, N + 1), 'D': (5 * N, N + 1)})
    ops.product('C', 'A', 'X3', when='c')
    for k in range(4):
        ops.product(f'X{k}', f'E{k}', f'B{k}', add=True)
    ops.product('D', 'A', 'X3')
    generator = ops.build('sm_90', lanes_per_mult=64, merge_variants=True)
    [run] = [d for d in generator.descr_list if isinstance(d, ForDescr)]
    [stand_in] = [v.stand_in.tensor for v in run.variants()
                  if ops.tensors['X3'] in v.stand_in.tensor.variant_members]
    assert 'barrier' in _between(
        generator.get_kernel(), f'glb_{stand_in.name}',
        f'glb_{ops.tensors["X3"].name}')


def _between(text, stored, copied):
    """The text from the last store through `stored` to the copy into shared
    memory behind it that reads through `copied`."""
    end = max(m.end() for m in re.finditer(
        rf'\b{stored}\[[^;]*\] = ', text))
    return text[end:text.index(f'&{copied}[', end)]

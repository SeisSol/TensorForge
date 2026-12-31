# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A temporary that only some elements write.

A cell of a temporary is zero until an operation writes it, and what an
operation reads there is what the ones before it have left in the element
(`SectionPlan._track_definitions`).  Under a condition a write leaves it in the
elements that take the condition.  The plan counted it for all of them:
`T[1:3,:] = A X`, `if (c) T = B Y`, `Z += A T` had every cell of `T` written, so
nothing cleared its buffer, and where `c` does not hold `Z` summed what shared
memory happened to hold around the slice.

The store that first writes the temporary clears it for them.  One that stands
under the condition itself cannot, in the elements that leave it out: there the
zeros go in ahead of it (`SectionPlan.zero_ahead`).
"""

from __future__ import annotations

import re

import pytest

from small_lists import N, Operations
from tensorforge.backend import section_plan


# -- written in part, then whole under a condition --------------------------- #

def _a_part_then_all_of_it(ops):
    ops.product('T', 'A', 'X', at=(1, 0, 2, N))
    ops.product('T', 'B', 'Y', when='c')
    ops.product('Z', 'A', 'T', add=True)


def _a_part_then_all_of_it_pointwise(ops):
    ops.product('T', 'A', 'X', at=(1, 2, 2, 5))
    ops.maximum('T', 'X', 'Y', when='c !d')
    ops.product('Z', 'A', 'T', add=True)


def _a_part_then_the_other(ops):
    ops.product('T', 'A', 'X', at=(0, 0, 3, N))
    ops.product('T', 'B', 'Y', at=(3, 0, 5, N), when='c')
    ops.product('Z', 'A', 'T')


def _a_part_then_all_of_it_by_halves(ops):
    """Where `c` holds only one of the two, and neither where it does not."""
    ops.product('T', 'A', 'X', at=(1, 0, 2, N))
    ops.product('T', 'B', 'Y', when='c d')
    ops.product('T', 'B', 'X', when='c !d')
    ops.product('Z', 'A', 'T')


def _a_part_of_nothing_then_all_of_it(ops):
    """`E` has nothing in the row the slice takes: what stands there without
    the condition are the zeros of a product that sums nothing
    (`ZeroBuilder`)."""
    ops.product('T', 'E', 'X', at=(1, 0, 1, N))
    ops.maximum('T', 'X', 'Y', when='c d')
    ops.product('Z', 'A', 'T', add=True)


def _a_part_read_over_the_lanes(ops):
    ops.product('T', 'A', 'X', at=(1, 0, 2, N))
    ops.product('T', 'B', 'Y', when='c')
    ops.product('Z', 'T', 'B')


# -- the first write under the condition ------------------------------------- #

def _written_under_a_condition(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('Z', 'B', 'T')


def _a_part_under_a_condition(ops):
    ops.product('T', 'A', 'X', at=(1, 0, 2, N), when='c')
    ops.product('Z', 'B', 'T')


def _written_pointwise_under_a_condition(ops):
    ops.maximum('T', 'X', 'Y', when='c')
    ops.product('Z', 'B', 'T')


def _reduced_under_a_condition(ops):
    ops.largest('t', 'X', when='!c')
    ops.product('z', 'B', 't')


def _a_number_under_a_condition(ops):
    ops.maximum('u', 'a', 'b', when='c')
    ops.maximum('r', 'u', 'b')


def _under_two_conditions(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('T', 'B', 'Y', when='d')
    ops.product('Z', 'A', 'T')


def _added_onto_what_some_wrote(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('T', 'B', 'Y', add=True)
    ops.product('Z', 'A', 'T')


def _added_onto_what_nobody_wrote(ops):
    ops.product('T', 'A', 'X', add=True, when='c')
    ops.product('T', 'B', 'Y', add=True, when='d')
    ops.product('Z', 'A', 'T')


def _read_and_then_written_whole(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('Z', 'A', 'T')
    ops.product('T', 'B', 'Y')
    ops.product('V', 'A', 'T')


def _behind_another_under_the_condition(ops):
    ops.product('Z', 'A', 'X', when='c')
    ops.product('T', 'B', 'Y', when='c')
    ops.product('V', 'A', 'T')


# -- a condition the kernel decides under another ---------------------------- #

def _a_condition_decided_under_one(ops):
    ops.decide('g', 'a', 'b', when='c')
    ops.product('Z', 'A', 'X', when='g')
    ops.product('V', 'B', 'X', when='!g')


CLEARED = [_a_part_then_all_of_it, _a_part_then_all_of_it_pointwise,
           _a_part_then_the_other, _a_part_then_all_of_it_by_halves,
           _a_part_of_nothing_then_all_of_it, _a_part_read_over_the_lanes]
CLEARED_AHEAD = [_written_under_a_condition, _a_part_under_a_condition,
                 _written_pointwise_under_a_condition,
                 _reduced_under_a_condition, _a_number_under_a_condition,
                 _under_two_conditions, _added_onto_what_some_wrote,
                 _added_onto_what_nobody_wrote, _read_and_then_written_whole,
                 _behind_another_under_the_condition,
                 _a_condition_decided_under_one]


# -- and what needs no zeros ------------------------------------------------- #

def _read_under_the_condition(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('Z', 'B', 'T', when='c')


def _read_under_more(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('Z', 'B', 'T', when='c !d')


def _written_in_both_halves(ops):
    ops.product('T', 'A', 'X', when='c')
    ops.product('T', 'B', 'Y', when='!c')
    ops.product('Z', 'B', 'T')


def _written_whole_and_then_under_the_condition(ops):
    ops.product('T', 'A', 'X')
    ops.product('T', 'B', 'Y', add=True, when='c')
    ops.product('Z', 'B', 'T')


def _a_condition_read_under_the_one_it_was_decided_under(ops):
    ops.decide('g', 'a', 'b', when='c')
    ops.product('Z', 'A', 'X', when='c g')


KEPT = [_read_under_the_condition, _read_under_more, _written_in_both_halves,
        _written_whole_and_then_under_the_condition,
        _a_condition_read_under_the_one_it_was_decided_under]


def _operations(stated):
    ops = Operations(flags='c d g', temporaries='T t u g',
                     shapes={name: () for name in 'abru'},
                     stored={'E': ([2, 0], [N, N])})
    stated(ops)
    return ops


def _plan(ops, monkeypatch):
    """The plan of the kernel's one section, on its own lanes alone."""
    from tensorforge.generators import generator
    made = []

    class Plan(generator.SectionPlan):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)
    monkeypatch.setattr(generator, 'SectionPlan', Plan)
    ops.build(lanes_dispatch='off')
    return made[-1]


def _in_doubt(races):
    """`races` without those of a number that every lane stores twice, its
    zero and then its value: whichever lane comes last, the last store each
    of them makes is the value's."""
    lanes = {}
    for race in races:
        first, then = lanes.setdefault(race.statement, (set(), set()))
        first.add(race.other)
        then.add(race.lane)
    return [race for race in races if race.kind != 'WAW'
            or not re.match(r'\w+\[\d+\] = ', race.statement)
            or len(set(map(frozenset, lanes[race.statement]))) > 1]


@pytest.mark.parametrize('backend,arch', [('cuda', 'sm_90'),
                                          ('cuda', 'sm_120'),
                                          ('hip', 'gfx942')])
@pytest.mark.parametrize('stated', CLEARED + CLEARED_AHEAD + KEPT,
                         ids=lambda f: f.__name__[1:])
def test_an_element_reads_zeros_where_it_wrote_nothing(
        stated, backend, arch):
    races = []
    assert _operations(stated).wrong(arch, backend=backend,
                                     races=races) == {}
    assert _in_doubt(races) == []


@pytest.mark.parametrize('stated', CLEARED + CLEARED_AHEAD + KEPT,
                         ids=lambda f: f.__name__[1:])
def test_who_writes_the_zeros(stated, monkeypatch):
    """The first store where every element runs it, one ahead of it where
    not, and nobody where no element reads any."""
    ops = _operations(stated)
    plan = _plan(ops, monkeypatch)
    written = [ops.tensors[name] for name in ops.temporaries
               if name in ops.tensors]
    first = [plan.zero_first(t) for t in written]
    ahead = [plan.zero_ahead(t) for t in written]
    assert any(first) == (stated in CLEARED)
    assert any(ahead) == (stated in CLEARED_AHEAD)


def test_the_zeros_go_ahead_of_the_whole_run():
    """They are no end of it: the condition is asked for once."""
    from tensorforge.backend.instructions.control.conditional import \
        GuardedRegion
    built = _operations(_behind_another_under_the_condition).build(
        lanes_dispatch='off')
    assert 1 == sum(isinstance(instr, GuardedRegion)
                    for instr in built._sections[0].ir)


@pytest.mark.parametrize('stated', CLEARED + CLEARED_AHEAD + KEPT,
                         ids=lambda f: f.__name__[1:])
def test_of_too_many_conditions_the_writes_count_that_run_in_any_case(
        stated, monkeypatch):
    """More conditions than the plan goes through the ways of: it may write
    zeros nobody reads then -- of two halves, as neither runs in any case --
    and leaves none out that somebody does."""
    monkeypatch.setattr(section_plan, 'MOST_CONDITIONS', 0)
    ops = _operations(stated)
    plan = _plan(ops, monkeypatch)
    cleared = [name for name in ops.temporaries if name in ops.tensors
               and (plan.zero_first(ops.tensors[name])
                    or plan.zero_ahead(ops.tensors[name]))]
    assert bool(cleared) == (stated not in KEPT
                             or stated is _written_in_both_halves)
    assert _operations(stated).wrong() == {}


@pytest.mark.parametrize('backend,arch', [('cuda', 'sm_90'),
                                          ('cuda', 'sm_120'),
                                          ('hip', 'gfx942')])
def test_a_merged_run_turns_through_the_buffer_the_zeros_went_into(backend,
                                                                   arch):
    """`P` is written ahead of the run and where `c` holds alone.  The zeros
    ahead of it lay its buffer out, for all that is written and read of `P`;
    the plan says so to the run, whose second trip writes into it."""
    from tensorforge.backend.instructions.ptr_manip import VariantLoop
    ops = Operations(flags='c', temporaries='P Q R S',
                     stored={'A': ([0, 0], [5, N]), 'B': ([0, 0], [5, 5])})
    ops.product('P', 'A', 'X', when='c')
    for read, written in ('PQ', 'QR', 'RS'):
        ops.product(written, 'B', read)
    ops.product('Z', 'A', 'S')
    built = ops.build(arch, backend=backend, merge_variants=True)
    assert backend == 'hip' or 1 == sum(
        isinstance(i, VariantLoop) for i in built._sections[0].ir)
    assert ops.wrong(arch, backend=backend, merge_variants=True) == {}

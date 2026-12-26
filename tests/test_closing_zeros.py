# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The zeros an assignment owes past its box, by the last of the terms added
onto it (`Options.closing_zeros`).

    I  = A B        rows 0 to 5 of 8, zeros in the two behind them
    I += C D        rows 0 to 5
    I += E F

The terms hand their sum on in registers, so of their stores the last one is
left.  Without the option the first one's stays as well, for the zeros: it
writes the last round of every column, and the last term's store writes most
of it once more.  Here a kernel is asked how often it writes each cell, and
judged by NumPy over all eight rows.
"""

import collections
import re

import pytest

import seissol_suite
import test_d_chain as chains
from harness.accesses import access
from harness.compare import normwise
from harness.subject import Subject
from small_lists import Operations
from tensorforge.backend.instructions.compute.multilinear import (
    MultilinearInstruction)
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.reference import kernel_eval

F32, F64 = Datatype.F32, Datatype.F64

#: The per-element kernel alone, with one function: the other forms store
#: whole columns.
ALONE = {'multi_element': 'off', 'form_dispatch': 'off',
         'ceiling_dispatch': 'off', 'lanes_dispatch': 'off'}
TAYLOR = 'gpu_derivativeTaylorExpansion'

#: Six rows of `I` as a part of it, not as all there is.
SLICE = {'at': (0, 0, 6, 8), 'rows': None}


def _terms(first={}, second={}, third={}, flags=''):
    """`I = A B` and two terms onto it over six rows each, and what is
    different of each of the three."""
    ops = Operations(flags=flags)
    for (a, b), how in zip(('AB', 'CD', 'EF'), (first, second, third)):
        ops.product('I', a, b, **{'rows': 6, 'add': a != 'A', **how})
    return ops


def _stores(kernel, name):
    """What each store to the operand `name` in the text stores."""
    return re.findall(access(rf'glb_{name}') + r'[^]]*\] = ([^;]*);', kernel)


def _body(ops, arch='sm_90', **options):
    """A kernel but for its name, which its options go into, and its
    comments, which state them."""
    kernel = ops.build(arch, **ALONE, **options).get_kernel()
    return [re.sub(r'\bkernel_\w+', 'kernel', line)
            for line in kernel.splitlines() if not line.lstrip()
            .startswith('//')]


@pytest.fixture
def writes(monkeypatch):
    """How often each cell of an operand is written where the evaluator runs
    a kernel, (operand, slot) -> times."""
    counted = collections.Counter()
    write = kernel_eval.Slot.write

    def counting(memory, base, idx, value):
        if re.fullmatch(r'm\d+(@\d+)?', base):
            counted[base, int(idx)] += 1
        write(memory, base, idx, value)
    monkeypatch.setattr(kernel_eval.Slot, 'write', counting)
    return counted


# -- small lists -------------------------------------------------------------- #

@pytest.mark.parametrize('arch', ['sm_86', 'sm_90', 'sm_120'])
def test_every_cell_is_written_once(arch, writes):
    ops = _terms()
    assert ops.wrong(arch, **ALONE) == {}
    assert len(writes) == 2 * 8 * 8 and set(writes.values()) == {1}
    # Without, the six rows by the first term and by the last.
    writes.clear()
    assert ops.wrong(arch, closing_zeros=False, **ALONE) == {}
    assert len(writes) == 2 * 8 * 8 and sum(writes.values()) == 2 * 8 * 14


def test_a_term_in_the_middle_stores_none():
    """Where every term's store stays, the first one's and the last one's
    have the zeros."""
    ops = _terms()
    kernel = ops.build(forward_memory=False, **ALONE).get_kernel()
    stores = _stores(kernel, ops.tensors['I'].name)
    assert ['?' in stored for stored in stores] == [True, False, True]
    assert ops.wrong(forward_memory=False, **ALONE) == {}


@pytest.mark.parametrize('options', [
    {'atomic_accumulation': True}, {'full_lane_tails': False},
    {'hint_outputs': True}, {'enable_wrap_loads': False}],
    ids=lambda options: next(iter(options)))
def test_the_numbers_beside_another_option(options):
    assert _terms().wrong(**ALONE, **options) == {}


@pytest.mark.parametrize('how', [
    # The last term reaches fewer rows, and does not have the sum's others.
    ({}, {}, {'rows': 4}),
    # It reaches more: the rows are its own.
    ({}, {}, {'rows': 7}), ({}, {'rows': 7}, {}),
    # The first one defines them all.
    ({'rows': None}, {}, {}),
    # Nothing is assigned: what is behind the rows is the caller's.
    ({'add': True}, {}, {}),
    # A slice says nothing of the rows behind it.
    ({}, {}, SLICE), (SLICE, SLICE, SLICE)],
    ids=['narrower', 'wider', 'wider-between', 'whole', 'onto-the-old',
         'slice', 'slices'])
def test_it_stays_with_the_assignment(how):
    ops = _terms(*how)
    assert _body(ops) == _body(ops, closing_zeros=False)
    assert ops.wrong(**ALONE) == {}


@pytest.mark.parametrize('where', [(0,), (1,), (2,), (1, 2), (0, 1, 2)])
def test_a_term_under_a_condition_leaves_them_where_they_were(where):
    """An element that does not take the last term has the zeros from the
    first, and one that does not take the first is owed none."""
    ops = _terms(*({'when': 'c'} if n in where else {} for n in range(3)),
                 flags='c')
    assert _body(ops) == _body(ops, closing_zeros=False)
    assert ops.wrong(**ALONE) == {}


def test_a_term_that_holds_no_more_than_its_own_rows(monkeypatch):
    """Every term writes the whole sum back, from the image the term ahead
    of it hands on.  Where it had its own rows alone, zeros behind those
    would go over the others'."""
    make = MultilinearInstruction.__init__
    monkeypatch.setattr(
        MultilinearInstruction, '__init__', lambda self, *args, **how: make(
            self, *args, **{**how, 'whole_prev': False}))
    subject = _subject(4, 's')
    assert subject.judged(subject.build('sm_90', 'cuda', **ALONE)) == 'right'


def test_what_reads_the_sum_between_the_terms():
    """The terms' stores are what another operation reads: the zeros of the
    first are read, and stay."""
    ops = Operations()
    ops.product('I', 'A', 'B', rows=6)
    ops.product('J', 'G', 'I')
    ops.product('I', 'C', 'D', rows=6, add=True)
    assert ops.wrong(**ALONE) == {}
    assert ops.wrong(closing_zeros=False, **ALONE) == {}


def test_the_last_of_two_assignments():
    """`I` is assigned twice: the terms onto the second are its own."""
    ops = Operations()
    ops.product('I', 'A', 'B', rows=6)
    ops.product('J', 'G', 'I')
    ops.product('I', 'C', 'D', rows=6)
    ops.product('I', 'E', 'F', rows=6, add=True)
    assert ops.wrong(**ALONE) == {}


# -- recorded kernels --------------------------------------------------------- #

def _subject(order, precision):
    tag = f'elastic-{order}-{precision}-s1'
    return Subject(seissol_suite.description('seissol63/cuda', tag, TAYLOR),
                   F64 if precision == 'd' else F32)


@pytest.mark.parametrize('order,precision,arch,stored,without', [
    (6, 's', 'sm_90', 64, {2, 3}), (6, 's', 'sm_86', 64, {2, 3}),
    (4, 's', 'sm_120', 32, {2, 3}),
    # Of the last round eight lanes have a row: its zeros are in a store of
    # their own, the only one of the first term's that stays.
    (5, 'd', 'sm_90', 40, {2})])
def test_the_taylor_expansion_stores_its_integral_once(
        order, precision, arch, stored, without, writes):
    """Six terms onto 56 rows of 64, or four onto 20 of 32, or five onto 35
    of 40.  The harness fills every cell with a number of its own first, and
    asks for zeros behind the rows as well."""
    subject = _subject(order, precision)
    for closing, times in (True, {2}), (False, without):
        writes.clear()
        assert subject.judged(subject.build(
            arch, 'cuda', closing_zeros=closing, **ALONE)) == 'right'
        written = {cell: n for cell, n in writes.items() if cell[0] == 'm0@0'}
        assert len(written) == 9 * stored and set(written.values()) == times


def test_a_chain_on_the_matrix_unit_takes_a_term_that_closes():
    """Its epilogue adds onto what is in memory, where the assignment's zeros
    are: they need not be written again."""
    description = chains._volume('s')
    onto_q = [op for op in description['operations']
              if op['result']['name'] == 'Q'][:3]
    assert len(onto_q) == 3
    for op in onto_q:
        for operand in (op['result'], op['args'][0]):
            operand['bbox'][0][0], operand['bbox'][1][0] = 0, 40
        op['args'][1]['name'] = 'I'
    onto_q[0]['linear']['add'] = False
    description['operations'] = onto_q
    kernel = chains._kernel(description, 's')
    found = []
    for closing in (True, False):
        made = []
        chains._source(description, 's', chains=made, closing_zeros=closing,
                       **chains.CHAIN)
        found.append(made)
    assert found[0] == found[1] == [2]
    got, want = (chains._run(kernel, {**options, 'lanes_dispatch': 'off'})
                 for options in (chains.CHAIN, {}))
    assert max(normwise(got, want).values()) < chains.TOLERANCE['s']


# -- the option --------------------------------------------------------------- #

@pytest.mark.parametrize('arch,backend,closing', [
    ('sm_86', 'cuda', True), ('sm_100', 'cuda', True),
    ('gfx90a', 'hip', False), ('gfx942', 'hip', False),
    ('pvc', 'oneapi', False), ('pvc', 'esimd', False)])
def test_where_it_was_measured(arch, backend, closing):
    context = Context(arch=arch, backend=backend, fp_type=F32,
                      options=Options())
    assert bool(context.get_user_options().closing_zeros) is closing

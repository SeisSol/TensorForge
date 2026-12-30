# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a chained section's slot form holds in registers from one phase for a
later one (`Options.slot_carry`), and what the slot form asks L2 for ahead of
its stores (`element_group.slot_asks`).

SeisSol's predictors: each order's derivative is computed from the order
before, and the time integral takes them all.  Without the carry a lane reads
its columns of them back from the memory it has just written them to.

Checked: who carries, and that the plan holds no more than it may and nothing
that no later pass reads; that the text writes every row once and reads none
that the lane holds; the sectors asked for, by the columns' bytes; and the
numbers against NumPy on the host oracle under budgets from none to all, the
padding of every column left as it was.  CPU only."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

import test_bernstein_predictor as bernstein
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor as nodal
import test_nodal_predictor_oracle as npo
import test_slot_mapping as sm
from harness.element_group import every
from tensorforge.backend.instructions.compute.multi_element.slots import \
    _Carried
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.common.options import parse_slot_carry
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

#: The slot form by itself.
SLOTS = dict(sm.SLOTS, form_dispatch='off', ceiling_dispatch='off')

#: The predictors: the master's (`derivative`), the nodal branch's in the
#: Taylor and in the Bernstein basis; and a section whose copies read what a
#: product wrote.
SHAPES = {
    'derivative': lambda order, precision: sm._descrs('derivative', order,
                                                      precision),
    'copied': lambda order, precision: sm._descrs('copied', order, precision),
    'nodal': lambda order, precision: nodal._descrs('elastic', order,
                                                    precision),
    'bernstein': lambda order, precision: corrector._read(
        bernstein._description('elastic', order, precision))}

CASES = [('derivative', 4, 's'), ('derivative', 4, 'd'),
         ('derivative', 6, 's'), ('copied', 4, 's'), ('nodal', 4, 's'),
         ('nodal', 6, 's'), ('bernstein', 4, 's'), ('bernstein', 6, 'd')]
IDS = [f'{s}-o{o}{p}' for s, o, p in CASES]


def _context(precision='s', arch='sm_100a', backend='cuda', **options):
    """Each lane stores its own columns (`Options.slot_lines`), unless the
    options say otherwise."""
    return me._context(arch, precision, backend=backend,
                       **{**SLOTS, 'slot_lines': 'off', **options})


def _plan(shape, order, precision, **options):
    """`(plan, section, context)` of the slot form."""
    context = _context(precision, **options)
    section, why = eg.classify(SHAPES[shape](order, precision))
    assert section is not None, why
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    return plan, section, context


# -- who carries, and how much ---------------------------------------------- #

def test_the_option_takes_nothing_else():
    assert [parse_slot_carry(text) for text in ('AUTO', ' off ', '210', 130)
            ] == ['auto', 'off', 210, 130]
    for text in ('0', '-1', 'all'):
        with pytest.raises(ValueError, match='slot_carry'):
            parse_slot_carry(text)


@pytest.mark.parametrize('what,carries', [
    ({}, True), ({'slot_carry': 'off'}, False), ({'arch': 'sm_90a'}, True),
    ({'arch': 'sm_86'}, False), ({'arch': 'sm_86', 'slot_carry': 130}, True),
    ({'arch': 'gfx942', 'backend': 'hip'}, False)],
    ids=['sm_100a', 'off', 'sm_90a', 'sm_86', 'sm_86-asked', 'gfx942'])
def test_who_carries(what, carries):
    plan, _, _ = _plan('derivative', 4, 's', **what)
    assert (plan.carry is not None) == carries


def test_how_much_by_default():
    """By the architecture and the element type; what is asked for goes for
    all of them."""
    def budget(*where, **asked):
        return eg.slot_budget(_context(*where, **asked))
    assert [budget('s'), budget('d')] == [170, 250]
    assert [budget('s', 'sm_90a'), budget('d', 'sm_90a')] == [170, 250]
    assert [budget('s', 'sm_103a'), budget('d', 'sm_86')] == [0, 0]
    assert [budget('s', slot_carry='off'), budget('d', slot_carry=130),
            budget('s', 'sm_86', slot_carry=130)] == [0, 130, 130]


def test_a_section_without_phases_has_nothing_to_carry():
    (group, _), _, _ = sm._plan('volume', 4, 's', arch='sm_100a')
    assert group.lanes.carry is None


@pytest.mark.parametrize('budget', [60, 90, 130, 210, 10 ** 6])
@pytest.mark.parametrize('shape,order,precision', CASES, ids=IDS)
def test_no_pass_holds_more_than_it_may(shape, order, precision, budget):
    """Counted again from the cells held: a pass's own registers and one for
    each cell held into it, two in F64 -- within the budget wherever it holds
    one."""
    plan, section, _ = _plan(shape, order, precision, slot_carry=budget)
    carry = plan.carry
    size = 2 if precision == 'd' else 1
    passes = eg.slot_passes(section, plan.phases)
    assert len(carry.keep) == len(passes) and not carry.keep[-1]
    loads = [passes[0].registers]
    for own, into in zip(passes[1:], carry.keep):
        loads.append(own.registers + size * len(into))
        assert not into or loads[-1] <= budget
    assert plan.registers == carry.registers == max(loads)


@pytest.mark.parametrize('shape,order,precision', CASES, ids=IDS)
def test_with_room_for_all_a_cell_is_read_once(shape, order, precision):
    """Held from the pass that reads or writes it to the last that reads it:
    no pass finds a cell in memory that another touched before, and none holds
    one that no later pass reads."""
    plan, section, _ = _plan(shape, order, precision, slot_carry=10 ** 6)
    carry = plan.carry
    number = {id(t): n for n, t in enumerate(carry.tensors)}
    touched, wanted = set(), []
    for z, each in enumerate(eg.slot_passes(section, plan.phases)):
        read = {(number[t], i) for rows in (each.reads, each.adds)
                for t, mine in rows.items() if t in number for i in mine}
        held = carry.keep[z - 1] if z else frozenset()
        assert read & touched <= held
        touched |= read | {(number[t], i) for t, mine in each.assigns.items()
                           if t in number for i in mine}
        wanted.append(read)
        assert carry.late[z] <= carry.keep[z] <= touched
    for z, held in enumerate(carry.keep):
        later = set().union(*wanted[z + 1:])
        # An addition takes the other rows of its tiles along.
        assert {n for n, _ in held} <= {n for n, _ in later}


def test_a_row_owed_to_memory_is_never_dropped():
    plan = SimpleNamespace(keep=(frozenset({(0, 1)}), frozenset()),
                           late=(frozenset({(0, 1)}), frozenset()),
                           tensors=('t',))
    held = _Carried(plan)
    held.owed = {(0, 1)}
    held.values = {(0, 1): 'x'}
    held.advance()
    assert held.values == {(0, 1): 'x'}
    with pytest.raises(InternalError, match='has not written'):
        held.advance()


def test_a_row_waits_for_the_pass_that_adds_to_it():
    """Memory is not given it before: the pass that adds hands it on with the
    rows it has of its own."""
    tensor = object()
    held = _Carried(SimpleNamespace(
        keep=(frozenset({(0, 1)}), frozenset()),
        late=(frozenset({(0, 1)}), frozenset()), tensors=(tensor,)))
    assert held.settle(None, tensor, [0, 1], {(0, 0): 'a', (1, 0): 'b'}
                       ) == ([0], {(0, 0): 'a'})
    held.advance()
    assert held.settle(None, tensor, [0], {(0, 0): 'c'}
                       ) == ([0, 1], {(0, 0): 'c', (1, 0): 'b'})


def test_a_column_is_held_for_lanes_that_have_the_same(monkeypatch):
    """Two passes that read a tensor from another first column on: a lane's
    column of it is another in each, and it is read from memory."""
    same, moved = (SimpleNamespace(optional=False, bbox=SimpleNamespace(
        lower=lambda: [0, 0])) for _ in range(2))

    def one(first, *tensors):
        return eg.SlotPass({id(t): {0, 1, 2, 3} for t in tensors}, {}, {},
                           first, 0)
    passes = [one(0, same, moved), one(0, same), one(9, moved)]
    monkeypatch.setattr(every, 'slot_passes', lambda *_: passes)
    monkeypatch.setattr(every, 'slot_widths', lambda *_: (4,))
    section = SimpleNamespace(dtype=Datatype.F32, steps=[
        SimpleNamespace(products=(), dest=t) for t in (same, moved)])
    carry = eg.slot_carry(section, (), _context(slot_carry=100))
    assert carry.tensors == (same,)
    assert carry.keep == (frozenset((0, i) for i in range(4)), frozenset(),
                          frozenset())


def test_only_the_same_shuffles_share_what_they_read():
    """The small operands' columns and the lanes a shuffle reads from: of the
    phases with the same exchange from the same first column on."""
    held = _Carried(SimpleNamespace(tensors=()))
    first, again, other, moved = (
        held.columns(SimpleNamespace(exchange=exchange, origin=origin))
        for exchange, origin in (('x', 0), ('x', 0), ('y', 0), ('x', 9)))
    assert first is again
    assert len({id(each) for each in (first, other, moved)}) == 3


# -- the text --------------------------------------------------------------- #

def _built(shape, order=4, precision='s', **options):
    return me._generate(SHAPES[shape](order, precision),
                        _context(precision, **options))


def _accesses(gen, alias):
    """The numbers in each store and in each load of tensor `alias` in the
    text."""
    tensor = next(m.tensor for outer in gen.descr_list
                  for d in outer.operations() for m in d.matrix_list()
                  if m.tensor.alias == alias)
    stores, loads = [], []
    text = gen.get_kernel()
    name = re.escape(f'glb_{tensor.name}')
    for found in re.finditer(
            rf'^(.*?)(?:\*\(tensorforge::VectorT<\w+, (\d+)>\*\)&)?{name}'
            rf'\[[^\]]+\](.*)$', text, re.M):
        ahead, wide, behind = found.groups()
        if 'prefetch' in ahead:
            continue
        written = not ahead.strip() and behind.startswith(' = ')
        (stores if written else loads).append(int(wide or 1))
    return stores, loads


def _stored(gen, alias):
    """How many numbers of tensor `alias` the text stores and loads."""
    return tuple(map(sum, _accesses(gen, alias)))


def test_the_time_integral_is_written_once_and_never_read():
    """The master's predictor at order 4, whose time integral every order adds
    into: 20 rows stored, where without the carry each order loads and stores
    the rows it adds to."""
    assert _stored(_built('derivative', slot_carry=250), 'I') == (20, 0)
    stores, loads = _stored(_built('derivative', slot_carry='off'), 'I')
    assert stores > 20 and loads > 0


def test_an_order_is_not_read_back():
    """The first derivative, which the second is made from: stored whole, and
    read by nobody."""
    held, back = (_stored(_built('derivative', slot_carry=n), 'dQ(1)')
                  for n in (250, 'off'))
    assert held[1] == 0 < back[1]
    assert held[0] == back[0]


def test_what_is_left_of_a_tile_is_stored_by_halves():
    """The first derivative at order 4, ten rows: eight in one store, the two
    of the tile behind them in another."""
    assert _accesses(_built('derivative', slot_carry=250), 'dQ(1)'
                     )[0] == [8, 2]


# -- what is asked of L2 ---------------------------------------------------- #

def _asks(height, rows, size=4, align=64, columns=9, read=False, first=0):
    """The rows `slot_asks` names for a section that assigns `rows` of columns
    of `height` rows."""
    tensor = SimpleNamespace(
        is_tmp=False, is_dense=lambda: True, row_blocks=None,
        bbox=SimpleNamespace(lower=lambda: [0, 0],
                             sizes=lambda: [height, columns]))
    section = SimpleNamespace(
        dtype=Datatype.F32 if size == 4 else Datatype.F64,
        steps=[SimpleNamespace(dest=tensor)])
    each = eg.SlotPass({id(tensor): {0}} if read else {}, {},
                       {id(tensor): set(rows)}, first, 0)
    plans = [None, SimpleNamespace(mapping=SimpleNamespace(lanes=columns))]
    kept, every.slot_passes = every.slot_passes, lambda *_: [each]
    try:
        asks = eg.slot_asks(section, plans, _context(), lambda t: align)
    finally:
        every.slot_passes = kept
    assert all(ask.tensor is tensor and ask.first == first for ask in asks)
    return [ask.row for ask in asks]


@pytest.mark.parametrize('height,rows,asked', [
    # 224 bytes a column, and 160 of 256: whole sectors.
    (56, range(56), []), (64, range(40), []),
    # The last sector is another lane's by half, or padding by a part.
    (36, range(36), [35]), (36, range(35), [34]), (20, range(20), [19]),
    (12, range(10), [9]), (64, range(35), [34]),
    # A tile a column: two lanes' stores of it are one; not where a part of
    # it is written.
    (4, range(4), []), (4, range(1), [0]),
    # Rows from inside a sector on, whose first rows no other lane writes.
    (64, range(4, 8), [4]), (64, range(4, 10), [9, 4]),
    (64, range(8, 16), [])])
def test_the_sectors_written_in_part_are_asked_for(height, rows, asked):
    assert _asks(height, rows) == asked


def test_the_sectors_go_by_bytes():
    assert _asks(10, range(10), size=8) == [9]
    assert _asks(20, range(20), size=8) == []
    # Where nothing says what the element starts on, a sector may end anywhere.
    assert _asks(56, range(56), align=16) == [55]


def test_what_the_section_has_read_is_not_asked_for():
    assert _asks(36, range(35), read=True) == []


def _prefetches(gen):
    text = gen.get_kernel()
    return [m.start() for m in re.finditer(r'prefetchL2\(', text)], text


def test_the_sectors_are_asked_for_ahead_of_every_store():
    """At the head of a trip, each under its lane's mask, and by nothing but
    the kernels that assign: the volume adds to what it read."""
    places, text = _prefetches(_built('nodal'))
    first = re.search(r'^\s*(?:\*\(tensorforge::VectorT<\w+, \d+>\*\)&)?'
                      r'glb_\w+\[[^\]]+\] = ', text, re.M).start()
    assert places and places[-1] < first
    assert len(re.findall(r'if \(\w+\) \{\s*tensorforge::prefetchL2\(', text)
               ) == len(places)
    assert not _prefetches(me._generate(sm._descrs('volume', 4, 's'),
                                        _context()))[0]


@pytest.mark.parametrize('what', [
    {'arch': 'sm_86'}, {'arch': 'gfx942', 'backend': 'hip'}],
    ids=['sm_86', 'gfx942'])
def test_nobody_else_asks(what):
    gen = _built('nodal', **what)
    assert not re.search('prefetch', gen.get_kernel())


# -- the numbers ------------------------------------------------------------ #

BUDGETS = ['off', 60, 90, 130, 210, 10 ** 6]
ORACLE = ([('derivative', 4, 's', n) for n in BUDGETS]
          + [('bernstein', 4, 's', n) for n in BUDGETS]
          + [('nodal', 4, 's', n) for n in ('off', 90, 210)]
          + [('copied', 4, 's', n) for n in ('off', 210)]
          + [('derivative', 4, 'd', 130), ('derivative', 6, 's', 210),
             ('bernstein', 6, 'd', 210), ('nodal', 6, 's', 170)])

#: What the padding holds before the kernel runs.
PADDING = -7.25


@pytest.mark.oracle
@pytest.mark.parametrize('shape,order,precision,budget', ORACLE,
                         ids=[f'{s}-o{o}{p}-{n}' for s, o, p, n in ORACLE])
def test_every_output_and_the_padding(shape, order, precision, budget):
    """Over a group and seven elements more, against NumPy; the cells that no
    operation names hold what they held."""
    import numpy as np
    gen = _built(shape, order, precision, slot_carry=budget)
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots'
    assert (group.lanes.carry is None) == (budget == 'off')
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(
        gen, count, padding=lambda alias: PADDING)
    descrs = SHAPES[shape](order, precision)
    want, masks = me._reference_all(descrs)(inputs, scalars), npo._written(
        descrs)
    unused = me._padding_cells(gen)
    assert want and any(mask.any() for mask in unused.values())
    for alias in want:
        got, mask = after(tensors[alias]), masks[alias]
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            error = np.abs(got[e][mask] - ref).max() / scale
            assert error <= npo.TOLERANCE[precision], (alias, e, error)
        assert (got[:, unused[alias]] == PADDING).all(), alias

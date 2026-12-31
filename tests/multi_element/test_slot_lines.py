# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a warp of the slot form writes out of shared memory, whole lines at a
time (`Options.slot_lines`, `element_group.slot_areas`).

A lane of the slot form holds a column of an element: what it stores in one
access lies in a line of its own, which L2 fills from memory before it writes
it back.  Out of shared memory the warp writes its elements' columns one
behind the other, the next access a lane.

Checked: who does; which outputs, where they lie in the warp's shared memory
and when; that the text writes them nowhere else, whole, between two barriers
of the warp; and on the host oracle the numbers against NumPy, zeros in the
padding, no access that no barrier orders and none outside the launch's
shared memory.  CPU only, but for one that compiles."""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import pytest

import test_multi_element as me
import test_nodal_predictor as nodal
import test_nodal_predictor_oracle as npo
import test_slot_carry as carry
import test_slot_order as order
from harness import machine
from harness.accesses import access
from harness.element_group import every
from tensorforge.common.basic_types import Datatype
from tensorforge.common.options import parse_slot_lines
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

SHAPES = {
    **carry.SHAPES,
    'acoustic': lambda order_, precision: nodal._descrs('acoustic', order_,
                                                        precision),
    'plConvertToNodal': lambda order_, precision: DescriptionReader(
        None, {}).read(copy.deepcopy(order._given(
            'elastic', order_, precision, 'gpu_plConvertToNodal')))[0]}


def _context(precision='s', arch='sm_90a', backend='cuda', **options):
    return carry._context(precision, arch, backend,
                          **{'slot_lines': 'auto', **options})


def _built(shape, order_=4, precision='s', **options):
    return me._generate(SHAPES[shape](order_, precision),
                        _context(precision, **options))


def _tensors(gen):
    return {m.tensor.alias: m.tensor for outer in gen.descr_list
            for d in outer.operations() for m in d.matrix_list()}


# -- who does, and which outputs ------------------------------------------- #

def test_the_option_takes_nothing_else():
    assert [parse_slot_lines(text) for text in ('AUTO', ' off ', 'on')
            ] == ['auto', 'off', 'on']
    with pytest.raises(ValueError, match='slot_lines'):
        parse_slot_lines('all')


@pytest.mark.parametrize('what,lines', [
    ({}, True), ({'slot_lines': 'off'}, False), ({'arch': 'sm_100a'}, True),
    ({'arch': 'sm_100a', 'slot_lines': 'off'}, False),
    ({'arch': 'sm_100a', 'slot_lines': 'on'}, True),
    ({'arch': 'sm_86', 'slot_lines': 'on'}, True), ({'arch': 'sm_86'}, False),
    ({'arch': 'gfx942', 'backend': 'hip', 'slot_lines': 'on'}, False)],
    ids=['sm_90a', 'off', 'sm_100a', 'sm_100a-off', 'sm_100a-on', 'sm_86-on',
         'sm_86', 'gfx942'])
def test_who_writes_lines(what, lines):
    assert eg.slot_lines(_context(**what)) == lines


@pytest.mark.parametrize('what,heavy', [
    ({'arch': 'sm_86'}, 4), ({'arch': 'sm_86', 'slot_lines': 'on'}, 1),
    ({'slot_lines': 'off'}, 1), ({}, 1),
    ({'arch': 'gfx942', 'backend': 'hip', 'slot_lines': 'on'}, 4)],
    ids=['sm_86', 'sm_86-on', 'sm_90a-off', 'sm_90a', 'gfx942-on'])
def test_blocks_of_one_warp_where_lines_are_asked_for(what, heavy):
    """Whatever the architecture's are: whole lines are a warp's.  Not of a
    body so light that an SM has room for more warps than blocks."""
    context = _context(**what)
    assert [eg.slot_warps(context, 3, registers)
            for registers in (eg.SLOT_LIGHT, eg.SLOT_LIGHT + 1)] == [4, heavy]


def _tensor(height, columns=9, lower=(0, 0), tail=0, **what):
    """`tail`: the numbers behind the last that are the element's own."""
    return SimpleNamespace(**{
        'is_tmp': False, 'optional': False, 'is_dense': lambda: True,
        'get_actual_volume': lambda: height * columns,
        'free_tail': lambda starts: tail,
        'bbox': SimpleNamespace(lower=lambda: list(lower),
                                sizes=lambda: [height, columns]), **what})


def _pass(first=0, when=(), few=False, **rows):
    """A pass that reads, adds to and assigns `rows` of tensors by `id`,
    under the condition `when` or for a few of the lanes."""
    return eg.SlotPass(*({id(t): set(r) for t, r in rows.get(kind, ())}
                         for kind in ('reads', 'adds', 'assigns')), first, 0,
                       when=frozenset(when), few=few)


def _areas(passes, tensors, monkeypatch, size=4, align=128, warps=1,
           sliced=(), held=None, widths=None, lanes=9, **options):
    """`slot_areas` of a section of those passes, three elements of nine
    columns a warp, or as many of `lanes`.  `align`: what every tensor's
    address is a multiple of, or each one's by `id`."""
    read = [t for t in tensors
            if any(id(t) in {*each.reads, *each.adds} for each in passes)]
    section = SimpleNamespace(
        dtype=Datatype.F32 if size == 4 else Datatype.F64, by_rows=(),
        chained=True, steps=[SimpleNamespace(
            dest=t, reads=lambda: read, products=[SimpleNamespace(
                dest=SimpleNamespace(tensor=t, sliced=t in sliced))])
            for t in tensors])
    plan = SimpleNamespace(
        warps=warps, phases=(), carry=held, mapping=SimpleNamespace(
            lanes=lanes, elements=32 // lanes, width=32))
    monkeypatch.setattr(every, 'slot_passes', lambda *_: list(passes))
    monkeypatch.setattr(every, 'slot_widths',
                        lambda *_: widths or (16 // size,))
    return eg.slot_areas(section, plan, _context(**options),
                         lambda t: align if isinstance(align, int)
                         else align[id(t)])


def test_an_output_that_is_assigned_goes_out_at_the_end_of_its_pass(
        monkeypatch):
    t = _tensor(24)
    area, = _areas([_pass(), _pass(assigns=[(t, range(20))])], [t],
                   monkeypatch)
    assert area.tensor is t
    assert (area.first, area.rows, area.last) == (0, set(range(20)), 1)
    assert (area.height, area.width, area.place) == (24, 4, 0)


def test_and_behind_the_last_pass_that_adds_to_it(monkeypatch):
    t = _tensor(24)
    area, = _areas([_pass(assigns=[(t, range(20))]),
                    _pass(adds=[(t, range(4))]), _pass()], [t], monkeypatch)
    assert area.last == 1 and area.rows == set(range(20))


@pytest.mark.parametrize('what', [
    # Read, or added to, before it is assigned: the lanes hold what it was.
    dict(passes=lambda t: [_pass(reads=[(t, {0})]),
                           _pass(assigns=[(t, range(24))])]),
    dict(passes=lambda t: [_pass(adds=[(t, range(24))])]),
    # A lane's column of it is another in each pass.
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))]),
                           _pass(9, adds=[(t, range(24))])]),
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))]),
                           _pass(9, reads=[(t, range(24))])]),
    dict(is_tmp=True), dict(unstored=True), dict(is_dense=lambda: False),
    dict(row_blocks=(4,)), dict(warps=2), dict(slot_lines='off'),
    # A slice names no more than it covers: what lies beside it stays.
    dict(sliced=True, rows=20),
    # A column in one store, whose lanes' lie side by side as it is.
    dict(height=4, rows=4),
    # Some elements keep what they had: of all of it or of none, and no lane
    # finds it in its place.
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))], when='p'),
                           _pass(adds=[(t, range(24))], when='q')]),
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))]),
                           _pass(adds=[(t, range(24))], when='q')]),
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))], when='p'),
                           _pass(reads=[(t, range(24))])]),
    # Some of the columns, that is.
    dict(passes=lambda t: [_pass(assigns=[(t, range(24))], few=True)])],
    ids=['read', 'added', 'moved', 'moved-read', 'intermediate', 'unstored',
         'sparse', 'row-blocks', 'two-warps', 'off', 'slice', 'one-store',
         'two-conditions', 'one-of-two', 'condition-read', 'few-columns'])
def test_what_stays_with_the_lanes(what, monkeypatch):
    what = dict(what)
    passes = what.pop('passes', None)
    rows = range(what.pop('rows', 24))
    own = {k: what.pop(k) for k in ('is_tmp', 'unstored', 'is_dense',
                                    'row_blocks') if k in what}
    t = _tensor(what.pop('height', 24), **own)
    sliced = [t] if what.pop('sliced', False) else []
    assert not _areas(passes(t) if passes else [_pass(assigns=[(t, rows)])],
                      [t], monkeypatch, sliced=sliced, **what)


def test_a_slice_that_is_the_whole_column_and_a_store_in_part(monkeypatch):
    t, u = _tensor(24), _tensor(4)
    assert _areas([_pass(assigns=[(t, range(24))])], [t], monkeypatch,
                  sliced=[t])
    assert _areas([_pass(assigns=[(u, range(1))])], [u], monkeypatch)


@pytest.mark.parametrize('rows,height,lines,what', [
    # Every sector filled by one store, or all but one in five.
    (24, 24, False, {}), (36, 40, False, {}),
    # One in four taken in part, and one in three.
    (28, 32, True, {}), (20, 24, True, {}),
    (12, 12, False, dict(size=8, widths=(4, 2))),
    (10, 12, True, dict(size=8, widths=(4, 2))),
    # No store fills a sector: too short, or the elements start inside one.
    (24, 24, True, dict(widths=(4,))), (24, 24, True, dict(align=16)),
    (28, 28, True, {}),
    # Asked for, and on GH200, whatever they fill.
    (24, 24, True, dict(slot_lines='on')), (24, 24, True, dict(arch='sm_90a')),
    (28, 32, False, dict(slot_lines='off'))],
    ids=['full', 'fifth', 'quarter', 'third', 'full-F64', 'third-F64',
         'short', 'unaligned', 'odd', 'on', 'GH200', 'off'])
def test_gb200_writes_lines_where_the_lanes_fill_sectors_in_part(
        rows, height, lines, what, monkeypatch):
    """A lane's own store of 32 bytes takes a whole sector to L2, which asks
    memory for nothing: there the way through shared memory costs more than
    it saves, unless a quarter of the sectors is not filled by one store."""
    t = _tensor(height)
    assert bool(_areas([_pass(assigns=[(t, range(rows))])], [t], monkeypatch,
                       **{'arch': 'sm_100a', 'widths': (8, 4), **what})
                ) == lines


def test_an_output_of_one_condition_goes_out_for_those_it_holds_for(
        monkeypatch):
    t, u = _tensor(24), _tensor(24)
    first, second = _areas([
        _pass(assigns=[(t, range(24))], when='p'), _pass(when='q'),
        _pass(adds=[(t, range(4))], assigns=[(u, range(24))], when='p')],
        [t, u], monkeypatch)
    assert (first.tensor, first.last, second.tensor) == (t, 2, u)
    assert first.asked and second.asked
    area, = _areas([_pass(assigns=[(t, range(24))])], [t], monkeypatch)
    assert not area.asked


@pytest.mark.parametrize('height,lanes,first,align,widths,width', [
    (24, 9, 0, 128, (8, 4), 8), (12, 9, 0, 128, (8, 4), 4),
    (24, 9, 0, 16, (8, 4), 4), (20, 9, 2, 128, (8, 4), 4),
    (6, 4, 2, 128, (8, 4), 4),
    # Shorter than any of a lane's.
    (10, 9, 0, 128, (8, 4), 2), (24, 9, 0, 8, (8, 4), 2),
    (6, 9, 2, 128, (4,), 2), (6, 4, 1, 128, (8, 4), 2),
    (21, 9, 0, 128, (8, 4), 1), (24, 9, 0, 4, (8, 4), 1)])
def test_a_store_starts_and_ends_with_the_elements(
        height, lanes, first, align, widths, width, monkeypatch):
    """The widest whose bytes divide what the element starts on, its first
    column's distance from there, and the lanes' columns.  In shared memory
    a lane reaches its column by accesses as wide as ever: it starts at a
    multiple of theirs there."""
    t = _tensor(height, 12)
    area, = _areas([_pass(first, assigns=[(t, range(height))])], [t],
                   monkeypatch, align=align, widths=widths, lanes=lanes)
    assert area.width == width
    assert width == next(wide for wide in (8, 4, 2, 1) if all(
        n % (wide * 4) == 0 for n in (align, first * height * 4,
                                      lanes * height * 4)))
    if height % width == 0:
        assert area.unit == max(width, 4) and area.pitch % area.unit == 0


def test_the_columns_of_eight_lanes_are_in_eight_banks():
    """An odd number of stores from one lane's column to the next: 24 rows
    are six of four numbers, and seven apart; the elements' memory has them
    without the gap."""
    none = frozenset()
    area = eg.SlotArea(None, 0, none, 0, 24, 4)
    assert (area.pitch, area.unit, area.stores(9)) == (28, 4, 54)
    assert len({lane * area.pitch // 4 % 8 for lane in range(8)}) == 8
    # Seven stores: six in the first column, and one behind the gap.
    assert [area.numbers(n) for n in (1, 6, 7, 54)] == [
        4, 24, 32, 8 * 28 + 24]
    # Columns that end inside a store lie close, and are written narrower.
    area = eg.SlotArea(None, 0, none, 0, 10, 4)
    assert (area.pitch, area.unit, area.numbers(5)) == (10, 2, 20)
    assert eg.SlotArea(None, 0, none, 0, 20, 4).pitch == 20
    # Stores of eight bytes, and accesses of sixteen to shared memory: three
    # of these from one lane's ten rows to the next lane's.
    area = eg.SlotArea(None, 0, none, 0, 10, 2, reach=4)
    assert (area.pitch, area.unit) == (12, 4)
    assert (area.stores(9), area.numbers(5), area.numbers(6)) == (45, 10, 14)


def test_two_outputs_lie_on_the_same_bytes_only_one_after_the_other(
        monkeypatch):
    a, b, c = _tensor(24), _tensor(16), _tensor(16)
    areas = {id(area.tensor): area for area in _areas([
        _pass(assigns=[(a, range(24))]), _pass(assigns=[(b, range(16))]),
        _pass(adds=[(a, range(4))]), _pass(assigns=[(c, range(16))])],
        [a, b, c], monkeypatch)}
    first, second, third = (areas[id(t)] for t in (a, b, c))
    assert first.place == third.place == 0
    assert second.place == first.room


def test_a_place_is_one_that_its_stores_may_start_at(monkeypatch):
    """On sm_100 a store takes 32 bytes, or 16 where an output's address is a
    multiple of no more.  Seven of these are from one lane's 24 rows to the
    next lane's: what is behind them all is no place for the wider ones,
    which would trap."""
    a, b = _tensor(24), _tensor(24)
    first, second = _areas([_pass(assigns=[(t, range(24))]) for t in (a, b)]
                           + [_pass(adds=[(t, range(4)) for t in (a, b)])],
                           [a, b], monkeypatch, widths=(8, 4),
                           align={id(a): 16, id(b): 128})
    assert (first.tensor, first.width, first.place) == (a, 4, 0)
    assert first.room == 31 * 28 + 24 and first.room % 8 == 4
    assert (second.tensor, second.width, second.place) == (
        b, 8, first.room + 4)


def test_what_a_pass_writes_out_is_held_until_it_has(monkeypatch):
    """An output goes to memory behind the last pass that adds to it: what
    that pass begins lies beside it, what the next begins on its bytes."""
    a, b = _tensor(24), _tensor(16)
    whole = _pass(assigns=[(a, range(24))])
    last = {'adds': [(a, range(4))]}
    _, second = _areas([whole, _pass(assigns=[(b, range(16))], **last)],
                       [a, b], monkeypatch)
    assert second.tensor is b and second.place > 0
    _, second = _areas([whole, _pass(**last), _pass(
        assigns=[(b, range(16))])], [a, b], monkeypatch)
    assert (second.tensor, second.place) == (b, 0)


def test_a_place_is_held_until_no_lane_reads_it(monkeypatch):
    """The last pass that reads rows of an output in memory, which has read
    them all before it writes: the next output it begins may lie there.  What
    registers hold (`Carry`) keeps no place."""
    a, b = _tensor(24), _tensor(24)
    whole, reads = [_pass(assigns=[(t, range(24))]) for t in (a, b)], [
        (a, range(8))]
    passes = [*whole, _pass(reads=reads)]
    first, second = _areas(passes, [a, b], monkeypatch)
    assert (first.last, second.place) == (0, first.room)

    def held(rows):
        cells = frozenset((1, i) for i in range(rows))
        return eg.Carry((cells, cells, frozenset()), (), 0, (b, a))
    assert _areas(passes, [a, b], monkeypatch, held=held(7)
                  )[1].place == first.room
    assert _areas(passes, [a, b], monkeypatch, held=held(8))[1].place == 0
    assert _areas([whole[0], _pass(reads=reads, assigns=[(b, range(24))])],
                  [a, b], monkeypatch)[1].place == 0


@pytest.mark.parametrize('arch,blocks,height,less', [
    ('sm_90a', 8, 96, 56), ('sm_100a', 12, 72, 40), ('sm_86', 8, 40, 32)])
def test_the_largest_have_the_room(arch, blocks, height, less, monkeypatch):
    """No more than an SM has for eight blocks, or for twelve on GB200: three
    outputs held at the same time, two of them larger."""
    small, *large = _tensor(less), _tensor(height), _tensor(height)
    tensors = [small, *large]
    options = dict(arch=arch, slot_lines='on')
    areas = _areas([_pass(assigns=[(t, range(8)) for t in tensors])], tensors,
                   monkeypatch, size=8, **options)
    assert [area.tensor for area in areas] == [large[0]]
    most = _context('d', **options).target.hw.local_mem_size_per_sm // blocks
    assert areas[0].room * 8 <= most < 2 * areas[0].room * 8
    areas = _areas([_pass(assigns=[(t, range(8)) for t in tensors])], tensors,
                   monkeypatch, **options)
    assert {id(area.tensor) for area in areas} == {id(t) for t in large}
    assert sum(area.room for area in areas) * 4 <= most


CASES = [('derivative', 4, 's'), ('derivative', 6, 's'),
         ('derivative', 6, 'd'), ('nodal', 4, 's'), ('nodal', 6, 'd'),
         ('bernstein', 6, 'd'), ('acoustic', 6, 's'), ('copied', 4, 's'),
         ('plConvertToNodal', 6, 's')]


@pytest.mark.parametrize('budget', ['auto', 'off', 90])
@pytest.mark.parametrize('shape,order_,precision', CASES,
                         ids=[f'{s}-o{o}{p}' for s, o, p in CASES])
def test_the_places_of_seissols_kernels(shape, order_, precision, budget):
    """Counted again from the passes, each of which reads and then writes: no
    two outputs held at either on one number, all in the room for eight
    blocks, a column behind the elements' for the lanes past them."""
    context = _context(precision, slot_carry=budget)
    section, why = eg.classify(SHAPES[shape](order_, precision))
    assert section is not None, why
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    passes = eg.slot_passes(section, plan.phases or (plan,))
    areas = eg.slot_areas(section, plan, context, lambda t: 128)
    assert areas
    size = section.dtype.size()
    used = plan.mapping.lanes * plan.mapping.elements
    assert max(a.place + a.room for a in areas) * size <= (
        context.target.hw.local_mem_size_per_sm
        // eg.SLOT_AREA_BLOCKS['sm_90'])
    number = {id(t): n for n, t in enumerate(plan.carry.tensors)
              } if plan.carry else {}
    holds = [[] for _ in range(2 * len(passes))]
    for area in areas:
        t = id(area.tensor)
        assert area.room >= area.pitch * min(used + 1, plan.mapping.width)
        assert area.last == max(n for n, each in enumerate(passes)
                                if t in each.assigns or t in each.adds)
        begun = min(n for n, each in enumerate(passes) if t in each.assigns)
        read = [n for n, each in enumerate(passes) if t in each.reads and any(
            t not in number or (number[t], i) not in plan.carry.keep[n - 1]
            for i in each.reads[t])]
        for n in range(2 * begun + 1, max(
                [2 * area.last + 1, *(2 * n for n in read)]) + 1):
            holds[n].append(range(area.place, area.place + area.room))
    for mine in holds:
        assert sum(map(len, mine)) == len(set().union(*mine)) if mine else True


# -- the text --------------------------------------------------------------- #

def _stores(text, name):
    """The widths of the stores through a pointer `name`."""
    return [int(n or 1) for n in re.findall(
        rf'^\s*(?:\*\(tensorforge::VectorT<\w+, (\d+)>\*\)&)?'
        rf'{access(name)}[^\n]*\] = ', text, re.M)]


@pytest.mark.parametrize('shape,order_,precision,arch', [
    ('derivative', 4, 's', 'sm_90a'), ('derivative', 4, 'd', 'sm_90a'),
    ('derivative', 4, 's', 'sm_100a'), ('acoustic', 4, 's', 'sm_90a'),
    ('plConvertToNodal', 6, 's', 'sm_90a')])
def test_the_warp_writes_an_output_and_no_lane_its_own(shape, order_,
                                                       precision, arch):
    """As many stores as the group's columns have, spread over 32 lanes, all
    of the plan's width, and the output neither written nor read through its
    own pointer, its padding neither -- where without them each lane writes
    its column."""
    gen = _built(shape, order_, precision, arch=arch, slot_lines='on')
    apart = _built(shape, order_, precision, arch=arch, slot_lines='off')
    lanes = gen.built._element_group.lanes.mapping
    text, tensors, areas = gen.get_kernel(), _tensors(gen), me._by_the_line(
        gen)
    assert areas
    for alias, area in areas.items():
        name = f'glb_{tensors[alias].name}'
        assert not re.search(access(name), text)
        assert _stores(apart.get_kernel(),
                       f'glb_{_tensors(apart)[alias].name}')
        short = re.sub('[^A-Za-z0-9]', '', alias)
        assert _stores(text, rf'e{short}_\d+') == [area.width] * -(
            -lanes.elements * area.stores(lanes.lanes) // 32), alias


def _marks(text):
    """The warp's barriers and the accesses to shared memory and to the
    outputs behind them, line by line."""
    kinds = {r'^\s*__syncwarp\(\);': 'meet',
             r'\*\)&\w+_a\[[^\n]*\] = |^\s*\w+_a\[[^\n]*\] = ': 'put',
             r' = \*\(tensorforge::VectorT<\w+, \d+>\*\)&\w+_a\[': 'get',
             r'^\s*(?:\*\(\S+ \d+>\*\)&)?e\w+_\d+\[[^\n]*\] = ': 'out'}
    for line in text.splitlines():
        for pattern, kind in kinds.items():
            if re.search(pattern, line):
                yield kind
                break


def test_the_warp_meets_ahead_of_what_it_writes_and_behind_it():
    """Between a lane's store of its column and the read of another's, and
    between those reads and the next pass' stores on the same bytes."""
    marks = [k for k in _marks(_built('derivative').get_kernel())]
    assert marks.count('out') > 10
    first, last = marks.index('put'), len(marks) - 1 - marks[::-1].index('out')
    runs = []
    for kind in marks[first:last + 1]:
        if not runs or runs[-1] != kind:
            runs.append(kind)
    # put ... meet, get, out, get, out ... meet, put ...
    assert runs[0] == 'put' and runs[-1] == 'out'
    for before, kind in zip(runs, runs[1:]):
        if kind == 'put':
            assert before == 'meet'
        if before == 'put':
            assert kind == 'meet'


def test_nothing_is_asked_of_l2_for_them():
    """L2 is asked ahead for the sectors a lane writes in part: none is."""
    assert 'prefetchL2' in _built('nodal', slot_lines='off').get_kernel()
    assert 'prefetchL2' not in _built('nodal').get_kernel()


@pytest.mark.parametrize('what', [
    {'arch': 'sm_86'}, {'arch': 'gfx942', 'backend': 'hip'}],
    ids=['sm_86', 'gfx942'])
def test_elsewhere_the_lanes_write_their_own(what):
    """The same text but for the comment that names the options, and the
    kernel's name, which counts them in."""
    def plain(**options):
        return re.sub(r'(?m)^\s*//.*$|\bkernel_\w+', '', _built(
            'derivative', **options, **what).get_kernel())
    assert plain() == plain(slot_lines='off')


# -- the numbers ------------------------------------------------------------ #

ORACLE = ([(*case, 'sm_90a', {}, 7) for case in CASES]
          + [(shape, 4, precision, 'sm_90a', {'slot_carry': n}, 7)
             for shape in ('derivative', 'nodal', 'bernstein')
             for precision in 's' for n in ('off', 60)]
          + [('derivative', 6, 'd', 'sm_90a', {'slot_carry': 'off'}, 7),
             ('acoustic', 4, 'd', 'sm_90a', {'slot_carry': 'off'}, 7),
             ('acoustic', 6, 'd', 'sm_90a', {}, 7),
             ('derivative', 3, 's', 'sm_90a', {}, 7),
             *(('acoustic', n, 's', 'sm_90a', {}, 7) for n in (3, 4, 5)),
             ('derivative', 4, 's', 'sm_90a', {}, 1),
             ('derivative', 4, 's', 'sm_90a', {}, 2),
             ('derivative', 4, 's', 'sm_100a', {}, 7),
             ('derivative', 4, 's', 'sm_100a', {'slot_lines': 'on'}, 7),
             ('derivative', 6, 'd', 'sm_100a', {'slot_lines': 'on'}, 7),
             # 35 rows of 16 bytes for two, where halves are not stored.
             ('derivative', 6, 'd', 'sm_86', {'slot_lines': 'on'}, 7)])


@pytest.mark.oracle
@pytest.mark.parametrize(
    'shape,order_,precision,arch,options,more', ORACLE,
    ids=['-'.join([s, f'o{o}{p}', a, *map(str, w.values()), str(n)])
         for s, o, p, a, w, n in ORACLE])
def test_every_output_and_zeros_in_the_padding(
        shape, order_, precision, arch, options, more):
    """Over a group and some elements more, against NumPy: the padding of what
    is written out of shared memory zero, as the assignment owes it, that of
    the other outputs as it was; no lane in another's column without a
    barrier, and none past the launch's shared memory."""
    import numpy as np
    gen = _built(shape, order_, precision, arch=arch, **options)
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots'
    areas = me._by_the_line(gen)
    assert areas
    count = group.elements + more
    tensors, inputs, scalars, after = me._on_the_oracle(
        gen, count, padding=lambda alias: carry.PADDING)
    descrs = SHAPES[shape](order_, precision)
    want, masks = me._reference_all(descrs)(inputs, scalars), npo._written(
        descrs)
    unused = me._padding_cells(gen)
    assert set(areas) <= set(want)
    for alias in want:
        got, mask = after(tensors[alias]), masks[alias]
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            error = np.abs(got[e][mask] - ref).max() / scale
            assert error <= npo.TOLERANCE[precision], (alias, e, error)
        assert (got[:, unused[alias]] == (
            0.0 if alias in areas else carry.PADDING)).all(), alias


# -- compiled --------------------------------------------------------------- #

@pytest.mark.toolchain
def test_the_compiler_keeps_the_stores(tmp_path):
    """nvcc takes the pointers handed from lane to lane, and ptxas leaves one
    access of sixteen bytes each: no store of a lane's own beside them."""
    import subprocess
    import test_multi_element_async as tma
    from tensorforge import toolchain
    nvcc = machine.nvcc('sm_90a')
    gen = _built('derivative')
    headers = [*gen._context.target.headers(), *gen.get_helper_headers()]
    src, obj = tmp_path / 'kernel.cu', tmp_path / 'kernel.o'
    src.write_text(''.join(f'#include "{h}"\n' for h in headers)
                   + '#include "tensorforge_aux.h"\n' + gen.get_kernel()
                   + '\n' + gen.get_launcher())
    entry = toolchain.COMPILERS['cuda']
    run = subprocess.run([nvcc, *entry.language_flags(),
                          *entry.target_flags('sm_90a'), '-I',
                          str(tma.INCLUDE), '-c', str(src), '-o', str(obj)],
                         capture_output=True, text=True, timeout=1200)
    assert run.returncode == 0, run.stderr[-4000:]
    sass = machine.cuobjdump(obj)
    lanes = gen.built._element_group.lanes.mapping
    assert re.findall(r'\bSTG?\.E\.(\d+)', sass) == ['128'] * sum(
        -(-lanes.elements * area.stores(lanes.lanes) // 32)
        for area in me._by_the_line(gen).values())

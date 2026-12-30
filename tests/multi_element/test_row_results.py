# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the lanes of the slot form make by rows behind their columns
(`Options.row_lanes`, `element_group.split_results`).

The operators of a kernel work on the modes of one quantity, which is what a
lane of the slot form holds.  What it does with the quantities of a mode, or
of a point of a face, behind the last of them -- the waves that go out through
a face, of the trace that an operator made -- a lane does a row at a time: it
finds the row in the warp's shared memory, where the columns' lanes left it,
and stores what it makes of it.

Checked: which operations that are, and why others stay; what the columns
leave where; the text; and on the host oracle the numbers against NumPy, with
no access that no barrier orders.  CPU only."""

from __future__ import annotations

import functools
import re

import numpy as np
import pytest

import test_multi_element as me
import test_row_lanes as ahead
import test_shared_clobber as clobber
from small_lists import Operations
from tensorforge.backend.instructions.compute.multi_element import \
    MultiElementSection
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan import element_group as eg

SLOTS = ahead.SLOTS

#: The modes of the element.
MODES = 20


def _waves(rows=10, columns=9, precision='s', faces=1, add=False, **more):
    """`Tf = Df A`, a face's points of the element's modes, and `Wf = Tf Mf`,
    three combinations of its quantities."""
    ops = Operations(
        temporaries=' '.join(f'T{f}' for f in range(faces)),
        datatype=ahead.TYPES[precision],
        constants=' '.join(f'D{f}' for f in range(faces)),
        numbers={f'D{f}': np.arange(1.0, rows * MODES + 1).reshape(
            rows, MODES) * (f + 1) % 7 - 3 for f in range(faces)},
        shapes={'A': (MODES, columns),
                **{f'D{f}': (rows, MODES) for f in range(faces)},
                **{f'T{f}': (rows, columns) for f in range(faces)},
                **{f'M{f}': (columns, 3) for f in range(faces)},
                **{f'W{f}': (rows, 3) for f in range(faces)}}, **more)
    for f in range(faces):
        ops.product(f'T{f}', f'D{f}', 'A')
        ops.product(f'W{f}', f'T{f}', f'M{f}', add=add)
    return ops


#: The modes that make up each of two faces.
FACES = [tuple(range(10)), (0, 1, 4, 6, 9, 11, 13, 16, 18, 19)]


def _chosen(precision='s', factor=1.0):
    """`I = D A`, all modes of the element, `Tf = Pf I`, those of a face --
    in the Bernstein basis its trace, with every second one times `factor` --
    and `Wf = Tf Mf`."""
    count = range(len(FACES))
    choice = {f'P{f}': np.zeros((len(FACES[f]), MODES)) for f in count}
    for f in count:
        for r, mode in enumerate(FACES[f]):
            choice[f'P{f}'][r, mode] = factor if r % 2 else 1.0
    ops = Operations(
        temporaries='I T0 T1', constants='D P0 P1',
        datatype=ahead.TYPES[precision],
        numbers={'D': np.arange(1.0, MODES ** 2 + 1).reshape(
            MODES, MODES) % 7 - 3, **choice},
        shapes={'A': (MODES, 9), 'D': (MODES, MODES), 'I': (MODES, 9),
                **{f'P{f}': choice[f'P{f}'].shape for f in count},
                **{f'T{f}': (len(FACES[f]), 9) for f in count},
                **{f'M{f}': (9, 3) for f in count},
                **{f'W{f}': (len(FACES[f]), 3) for f in count}})
    ops.product('I', 'D', 'A')
    for f in count:
        ops.product(f'T{f}', f'P{f}', 'I')
        ops.product(f'W{f}', f'T{f}', f'M{f}')
    return ops


def _split(ops):
    return eg.split_results(ops.descriptions)


# -- which operations ------------------------------------------------------- #

def test_what_leaves_the_kernel_by_rows():
    """The product that mixes the quantities; the columns compute what stands
    for the trace, and the operations are as they were."""
    ops = _waves()
    part, rest, why = _split(ops)
    assert why == '' and part.rows == 10
    assert list(part.steps) == ops.descriptions[1:]
    assert part.handed == () and part.results == [ops.tensors['W0']]
    (made, standing), = part.given
    assert made is ops.tensors['T0'] and standing is not made
    assert ahead._names(part.inputs()) == ['M0']
    trace, = rest
    assert trace.dest.tensor is standing
    assert ops.descriptions[0].dest.tensor is made


def test_a_result_by_rows_is_a_kind_of_its_own():
    """In `LANES_ONLY_CHOICES`, a part by rows ahead of the columns or not."""
    section, why = eg.classify(_waves().descriptions, rows=True)
    assert why == '' and eg.lanes_only_kind(section) == 'results'


def test_a_face_that_has_some_of_the_modes():
    """What takes them is no operator of the columns: a row finds the mode it
    stands for among all of those the columns leave."""
    ops = _chosen(factor=-1.0)
    part, rest, why = _split(ops)
    assert why == '' and part.rows == 10 and len(rest) == 1
    (made, _), = part.given
    assert made is ops.tensors['I']
    assert part.taken == {
        id(ops.tensors[f'P{f}']): eg.Taken(FACES[f], MODES, (1.0, -1.0) * 5)
        for f in range(2)}


def test_a_number_that_a_result_is_left_is_the_same_each_time():
    """What the lowering knows it by; what the element holds comes last."""
    ops = _waves(add=True)
    part, _, _ = _split(ops)
    numbers, result = eg.RowNumbers(part), ops.tensors['W0']
    left = [numbers.result(result, column) for column in range(3)]
    assert all(numbers.result(result, c) is x for c, x in enumerate(left))
    (made,), (held,) = left[1].terms
    assert held == eg.RowEntry(result, ((), 1))
    assert made.terms == tuple(
        (eg.RowEntry(ops.tensors['T0'], ((), k)),
         eg.RowEntry(ops.tensors['M0'], (k, 1))) for k in range(9))


def _shaped(change, **shapes):
    ops = _waves()
    ops.shapes.update(shapes)
    change(ops)
    return ops


def _by_columns_too(ops):
    ops.product('C', 'E', 'T0')


def _window(ops, operation, *box):
    """The result of an operation over a part of its tensor alone."""
    view = ops.descriptions[operation]
    view.dest = SubTensor(view.dest.tensor, BoundingBox([0, 0], list(box)))


def _read_from_memory(ops):
    """The rows take `B` as the element has it, and the columns write it."""
    ops.scaled('B', 'T0')
    ops.product('W0', 'B', 'M0', add=True)


def _written_further_on(ops):
    """The rows take `B` as the element had it, and the columns write it
    ahead of them."""
    ops.product('W0', 'B', 'M0', add=True)
    ops.product('B', 'E', 'C')


@pytest.mark.parametrize('change,why', [
    (_by_columns_too, 'T0 is read by rows and by columns'),
    (_read_from_memory, 'no result is made of rows'),
    (_written_further_on, 'no result is made of rows'),
    (lambda ops: ops.product('C', 'F', 'W0'), 'no result is made of rows'),
    (lambda ops: ops.product('W0', 'F', 'W0', add=True),
     'no result is made of rows'),
    (lambda ops: ops.product('T0', 'D0', 'A', add=True),
     'no result is made of rows'),
    (lambda ops: ops.descriptions.pop(), 'no result is made of rows'),
    (lambda ops: _window(ops, 0, 8, 9), 'no result is made of rows'),
    (lambda ops: _window(ops, 1, 10, 2), 'no result is made of rows'),
    (lambda ops: ops.descriptions[1].permute.__setitem__(0, [1, 0]),
     'no result is made of rows'),
    (lambda ops: setattr(ops.descriptions[1].dest, 'sliced', True),
     'no result is made of rows'),
    (lambda ops: setattr(ops.descriptions[1], 'condition', ['a flag']),
     'no result is made of rows')],
    ids=['read-by-columns-too', 'read-from-memory', 'written-further-on',
         'read-again', 'of-itself', 'the-trace-added-to-behind', 'no-result',
         'a-trace-of-fewer-rows', 'a-result-assigned-in-part', 'transposed',
         'a-slice', 'under-a-condition'])
def test_what_stays_with_the_columns(change, why):
    ops = _shaped(change, B=(10, 9), C=(10, 9), E=(10, 10), F=(10, 10))
    ops.constants += ['E', 'F']
    part, rest, said = _split(ops)
    assert part is None and said == why and rest == ops.descriptions


def test_what_mixes_nothing_stays():
    """A scaled copy of the trace is a lane's own column times a number."""
    ops = _waves()
    ops.shapes['C'] = (10, 9)
    ops.descriptions.pop(), ops.computed.pop()
    ops.scaled('C', 'T0')
    part, _, why = _split(ops)
    assert part is None and why == 'no result is made of rows'


def test_what_the_columns_have_no_part_in_stays():
    """A product of the element's two matrices is the lanes' of a quantity:
    nothing is left in shared memory for it."""
    ops = _waves()
    ops.shapes.update(B=(10, 9), C=(10, 3))
    ops.product('C', 'B', 'M0')
    part, rest, _ = _split(ops)
    assert part.results == [ops.tensors['W0']] and len(rest) == 2


def test_results_of_another_height_stay():
    ops = _waves()
    ops.shapes.update(E=(12, MODES), V=(12, 9), C=(12, 3))
    ops.constants.append('E')
    ops.temporaries.append('V')
    ops.product('V', 'E', 'A')
    ops.product('C', 'V', 'M0')
    part, rest, _ = _split(ops)
    assert part.rows == 10 and part.results == [ops.tensors['W0']]
    assert len(rest) == 3


# -- the places ------------------------------------------------------------- #

def _section(ops, **options):
    context = me._context('sm_90', 's', **{**SLOTS, **options})
    section, why = eg.classify(ops.descriptions, rows=True)
    assert section is not None, why
    return section, context, eg.slots_plan(section, context)


def test_the_trace_lies_there_from_the_pass_that_makes_it_to_the_rows():
    section, context, (plan, why) = _section(_waves(faces=2))
    assert why == '' and plan.warps == 1 and section.chained
    handed = eg.slot_handed(section, plan.phases, context)
    assert [a.tensor for a, _, _ in handed] == [
        standing for _, standing in section.tail.given]
    passes = eg.slot_passes(section, plan.phases)
    for area, begun, last in handed:
        assert last == len(passes) and id(area.tensor) in passes[begun].assigns
        assert area.rows == set(range(10)) and area.height >= 10


# -- the text --------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def _text(**changed):
    gen = _waves(**changed).build('sm_90', **SLOTS)
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots' and group.section.tail is not None
    return gen.get_kernel()


def test_the_kernel_says_what_it_makes_by_rows():
    assert ('// rows: 1 operations by rows behind the lanes\' columns, 10 '
            'rows of each of a warp\'s 3 elements, and what they find in its '
            'shared memory: T0\n') in _text()


def test_the_loop_s_body_writes_what_its_rows_store():
    """What goes over the instructions finds such a result where it finds
    those of the columns."""
    gen = _waves(faces=2).build('sm_90', **SLOTS).built
    body, = (i for section in gen._sections
             for i in clobber._flat(list(section.stream), [])
             if isinstance(i, MultiElementSection))
    assert [symbol.obj.alias for symbol in body.defs()] == ['W0', 'W1']
    assert {'M0', 'M1'} <= {symbol.obj.alias for symbol in body.uses()}


def test_no_shuffle_brings_a_quantity():
    assert 'tensorforge::gather<' not in _text()


def test_the_warp_meets_between_the_columns_and_the_rows():
    trip = _text().split('for (size_t batchId')[1]
    stores = [m.end() for m in re.finditer(r'^\s*v\d+_a\[[^\n]*\] = |^\s*\*\('
                                           r'[^\n]*\)&v\d+_a\[[^\n]*\] = ',
                                           trip, re.M)]
    rows = trip.index(' eW0_')
    assert stores and stores[-1] < rows
    assert '__syncwarp()' in trip[stores[-1]:rows]


def test_a_row_is_stored_for_an_element_that_is_the_kernel_s():
    """Not for one that its flag leaves out or that is past the batch's last,
    and by none of the two lanes that have no row."""
    text = _text()
    mask = re.search(r'const bool (\w+) = \w+ < numElements0 && \(flags0 == '
                     r'nullptr \|\| static_cast<bool>\(flags0\[\w+\]\)\);',
                     text.split(' eW0_')[0].rsplit('size_t', 2)[1])
    assert mask is not None
    guard = re.search(rf'bool (\w+) = \(threadIdx\.x < 30\) && {mask[1]};',
                      text)[1]
    stores = re.findall(r'if \((\w+)\) \{\s+eW0_\d+\[', text)
    assert stores == [guard] * 3


# -- the numbers ------------------------------------------------------------ #

SHAPES = [(4, 9), (10, 9), (11, 9), (21, 9), (32, 9), (6, 4), (8, 4),
          (15, 4), (10, 3), (5, 13)]


@pytest.mark.oracle
@pytest.mark.parametrize('precision', ['s', 'd'])
@pytest.mark.parametrize('add', [False, True], ids=['assigned', 'added'])
@pytest.mark.parametrize('rows,columns', SHAPES,
                         ids=[f'{r}x{c}' for r, c in SHAPES])
def test_the_waves_are_numpys(rows, columns, add, precision):
    """Rows that fill a warp's lanes, fall short of them, and take several
    goes; over two trips, the second one's group with fewer elements than it
    holds."""
    ops, races = _waves(rows, columns, precision, add=add), []
    count = 32 // columns
    assert ops.wrong('sm_90', races=races, batch=count + max(1, count - 1),
                     **SLOTS) == {} and races == []


@pytest.mark.oracle
@pytest.mark.parametrize('masked', [(0,), (1, 3), (0, 1, 2), (4,)])
def test_a_masked_element_keeps_its_numbers(masked):
    assert _waves(add=True, faces=2).wrong('sm_90', batch=5, masked=masked,
                                           **SLOTS) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_86', 'sm_90', 'sm_100a'])
def test_the_waves_of_four_faces(arch):
    ops, races = _waves(faces=4), []
    assert ops.wrong(arch, races=races, batch=5, **SLOTS) == {}
    assert races == []


@pytest.mark.oracle
@pytest.mark.parametrize('precision', ['s', 'd'])
@pytest.mark.parametrize('factor', [1.0, -1.0, 0.5])
def test_the_waves_of_faces_that_have_some_of_the_modes(factor, precision):
    races = []
    ops = _chosen(precision, factor)
    assert ops.wrong('sm_90', races=races, batch=5, **SLOTS) == {}
    assert races == []


@pytest.mark.oracle
def test_the_waves_and_what_the_columns_store():
    """A step's shape: the lanes of the quantities add a volume's part to the
    element and make its traces, and rows make the waves of those."""
    ops = _waves(faces=2)
    ops.shapes.update(G=(MODES, MODES), S=(9, 9), V=(MODES, 9), Q=(MODES, 9))
    ops.constants.append('G')
    ops.numbers['G'] = np.arange(MODES * MODES * 1.0).reshape(
        MODES, MODES) % 5 - 2
    ops.temporaries.append('V')
    ops.product('V', 'G', 'A')
    ops.product('Q', 'V', 'S', add=True)
    races = []
    gen = ops.build('sm_90', **SLOTS)
    assert gen.built._element_group.section.tail is not None
    assert ops.wrong_in(gen, races=races, batch=5) == {} and races == []


@pytest.mark.oracle
def test_rows_ahead_of_the_columns_and_behind_them():
    """The neighbors' waves turned to the element's flux by rows, lifted by
    columns, and the waves of the new trace by rows."""
    ops = ahead._flux()
    ops.shapes.update(E=(10, 20), X=(10, 9), N=(9, 3), W=(10, 3))
    ops.numbers['E'] = np.arange(200.0).reshape(10, 20) % 6 - 2
    ops.constants.append('E')
    ops.temporaries.append('X')
    ops.descriptions[-1].add = False
    ops.computed[-1] = (lambda now: now.__setitem__(
        'C', now['D'] @ now['U'])), []
    ops.product('X', 'E', 'C')
    ops.product('W', 'X', 'N')
    gen, races = ops.build('sm_90', **SLOTS), []
    section = gen.built._element_group.section
    assert section.rows is not None and section.tail is not None
    assert ops.wrong_in(gen, races=races, batch=5) == {} and races == []


@pytest.mark.oracle
def test_a_row_made_in_two_steps_and_of_the_element_s_too():
    """`U = T0 L; U += B L 2; W0 += U M0`."""
    ops = _waves()
    ops.shapes.update(U=(10, 9), B=(10, 9), L=(9, 9), P=(2, 2))
    ops.numbers['P'] = np.array([[0.5, 2.0], [1.0, -1.0]])
    ops.constants.append('P')
    ops.temporaries.append('U')
    ops.product('U', 'T0', 'L')
    ops.product('U', 'B', 'L', add=True, factor=('P', (0, 1)))
    ops.product('W0', 'U', 'M0', add=True)
    gen = ops.build('sm_90', **SLOTS)
    assert len(gen.built._element_group.section.tail.steps) == 4
    assert ops.wrong_in(gen, batch=5) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('add', [False, True], ids=['assigned', 'added'])
@pytest.mark.parametrize('stored', [
    {'M0': ((0, 0), (9, 2))}, {'M0': ((2, 1), (8, 3))},
    {'W0': ((0, 1), (10, 3))}],
    ids=['a-column-less', 'a-window', 'the-result-s-last-columns'])
def test_the_places_are_those_of_the_boxes(stored, add):
    """Of tensors that memory holds a part of only: a column that no entry
    reaches is zero where the kernel assigns, and stays where it adds."""
    assert _waves(add=add, stored=stored).wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_a_column_that_the_trace_does_not_have():
    """`T0 = D0 A` over eight of nine: the last is zero, and nothing in shared
    memory says so."""
    def listed():
        ops = _waves()
        ops.descriptions.clear(), ops.computed.clear()
        ops.windowed('T0', 'D0', 'A', columns=(0, 8))
        ops.product('W0', 'T0', 'M0')
        return ops
    part, _, _ = _split(listed())
    assert part.columns == {id(part.given[0][0]): frozenset(range(8))}
    assert listed().wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_an_add_onto_a_part_of_the_columns():
    ops = _waves(add=True)
    _window(ops, 1, 10, 2)

    def compute(now):
        now['W0'] = now['W0'].copy()
        now['W0'][:, :2] += (now['T0'] @ now['M0'])[:, :2]
    ops.computed[1] = compute, []
    assert ops.wrong('sm_90', **SLOTS) == {}

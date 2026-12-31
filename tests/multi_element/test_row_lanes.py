# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the lanes of the slot form take by rows ahead of their columns
(`Options.row_lanes`, `element_group.split_rows`).

A lane of the slot form holds a quantity of its element with all its modes,
and brings the others by shuffles where a product mixes them.  With the option
a lane first takes a row: all the quantities of one mode, from both sides of a
face where there are two.  What it makes of them it leaves in the warp's
shared memory, where the lanes find their columns.

Checked: which operations that are, and why others stay; what stands for them
in the section, and where in the shared memory; the text; and on the host
oracle the numbers against NumPy, whatever the rows, the quantities and the
elements of the last trip, with no access that no barrier orders.  CPU
only."""

from __future__ import annotations

import copy
import functools
import itertools
import re
import warnings

import numpy as np
import pytest

import seissol_suite as suite
import test_form_dispatch as dispatch
import test_multi_element as me
import test_nodal_corrector as corrector
import test_scaled_products as scaled
import test_slot_carry as carry
import test_unstored_orders as unstored
from harness.element_group import every
from harness.subject import Subject
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.common.options import parse_row_lanes
from tensorforge.plan import element_group as eg
from tensorforge.plan.descriptions import BlockBarrierDescr

SLOTS = {**carry.SLOTS, 'row_lanes': 'on'}

TYPES = {'s': Datatype.F32, 'd': Datatype.F64}


def _turned(rows, factor=-1.0):
    """A face's modes as the cell behind it numbers them: in the other order,
    every second one times `factor`."""
    out = np.zeros((rows, rows))
    for r in range(rows):
        out[r, rows - 1 - r] = factor if r % 2 else 1.0
    return out


def _flux(rows=10, columns=9, precision='s', factor=-1.0,
          constants='P D', numbers=None, **more):
    """A face's flux and its lift: `T = A M + (P B) K`, from the element's
    modes `A` and the neighbor's `B`, `U = T L`, and `C += D U`."""
    height = 2 * rows
    operator = np.arange(1.0, height * rows + 1).reshape(height, rows) % 7 - 3
    ops = Operations(
        temporaries='S T U', datatype=TYPES[precision],
        numbers={'P': _turned(rows, factor), 'D': operator,
                 **(numbers or {})},
        shapes={**{x: (rows, columns) for x in 'ABSTU'}, 'P': (rows, rows),
                **{x: (columns, columns) for x in 'KLM'},
                'C': (height, columns), 'D': (height, rows)},
        constants=constants, **more)
    ops.product('S', 'P', 'B')
    ops.product('T', 'A', 'M')
    ops.product('T', 'S', 'K', add=True)
    ops.product('U', 'T', 'L')
    ops.product('C', 'D', 'U', add=True)
    return ops


def _names(tensors):
    return [t.alias for t in tensors]


# -- which operations ------------------------------------------------------- #

def test_the_option_takes_nothing_else():
    assert [parse_row_lanes(text) for text in ('ON', ' off ', 'Auto')] == [
        'on', 'off', 'auto']
    with pytest.raises(ValueError, match='row_lanes'):
        parse_row_lanes('all')


@pytest.mark.parametrize('arch,backend,options,taken', [
    ('sm_90', 'cuda', {'row_lanes': 'on'}, 'on'),
    ('sm_90', 'cuda', {}, 'auto'),
    ('gfx942', 'hip', {'row_lanes': 'on'}, 'off'),
    ('gfx942', 'hip', {}, 'off')],
    ids=['on', 'default', 'hip', 'hip-default'])
def test_who_takes_rows(arch, backend, options, taken):
    assert eg.row_lanes(me._context(arch, 's', backend=backend,
                                    **options)) == taken


def test_all_that_a_row_makes_of_a_row():
    """Both sides' part of the flux, in any number of steps, up to the
    operator that multiplies it."""
    ops = _flux()
    part, rest, why = eg.split_rows(ops.descriptions)
    assert why == ''
    assert list(part.steps) == ops.descriptions[:4] and part.rows == 10
    (made, standing), = part.handed
    assert made is ops.tensors['U'] and standing is not made
    assert _names(part.inputs()) == ['B', 'A', 'M', 'K', 'L']
    assert part.taken == {id(ops.tensors['P']): eg.Taken(
        tuple(range(9, -1, -1)), 10, (1.0, -1.0) * 5)}
    lift, = rest
    assert lift is not ops.descriptions[-1]
    assert [s.tensor for s in lift.ops] == [ops.tensors['D'], standing]
    assert ops.descriptions[-1].ops[1].tensor is made


def test_what_a_number_of_a_row_is_made_of():
    """An entry of `T = A M + P B K` from the lane's nine of either side,
    the neighbor's times the factor of its row, and the matrices' of the
    element; the same one each time it is asked for."""
    ops = _flux()
    part, _, _ = eg.split_rows(ops.descriptions)
    numbers = eg.RowNumbers(part)
    entry = numbers.of(ops.tensors['T'], ((), 4))
    assert entry is numbers.of(ops.tensors['T'], ((), 4))
    ours, theirs = entry.terms[:9], entry.terms[9:]
    way = (id(ops.tensors['P']),)
    assert ours == tuple(
        (eg.RowEntry(ops.tensors['A'], ((), k)),
         eg.RowEntry(ops.tensors['M'], (k, 4))) for k in range(9))
    assert [k.index for _, k in theirs] == [(k, 4) for k in range(9)]
    assert [x.terms for x, _ in theirs] == [
        ((eg.RowFactor(way), eg.RowEntry(ops.tensors['B'], (way, k))),)
        for k in range(9)]
    assert all(m.rowwise and not k.rowwise for m, k in ours)


def _by_a_number(told):
    """`T = A M`, `U = T W[1, 2]` and `C += D U`: a face whose flux takes one
    entry of a matrix as its factor, of the element's or of a constant whose
    numbers the generator is `told`."""
    ops = Operations(
        temporaries='T U', constants='D W' if told else 'D',
        numbers={'D': np.arange(1.0, 101).reshape(10, 10) % 7 - 3,
                 **({'W': np.arange(1.0, 13).reshape(3, 4)} if told else {})},
        shapes={**{x: (10, 9) for x in 'ATUC'}, 'M': (9, 9), 'W': (3, 4),
                'D': (10, 10)})
    ops.product('T', 'A', 'M')
    ops.scaled('U', 'T', 'W', (1, 2))
    ops.product('C', 'D', 'U', add=True)
    return ops


@pytest.mark.parametrize('told', [False, True])
def test_a_single_entry_of_a_matrix_is_a_number_of_every_row(told):
    """The one the view names, of the element's matrix or of a constant."""
    ops = _by_a_number(told)
    part, _, why = eg.split_rows(ops.descriptions)
    assert why == '' and list(part.steps) == ops.descriptions[:2]
    numbers = eg.RowNumbers(part)
    (_, factor), = numbers.of(ops.tensors['U'], ((), 4)).terms
    assert factor == numbers.of(ops.tensors['W'], (1, 2)) is not None
    assert factor == 7.0 if told else isinstance(factor, eg.RowEntry)


def test_what_stands_for_a_result_is_the_same_each_time():
    """The plan and the lowering classify the description each for itself."""
    ops = _flux()
    first, second = (eg.classify(ops.descriptions, rows=True)[0]
                     for _ in range(2))
    assert first.rows.handed[0][1] is second.rows.handed[0][1]
    assert first.shape() == second.shape()
    assert eg.unstored(first.rows.handed[0][1])
    whole, _ = eg.classify(ops.descriptions)
    assert whole.rows is None and first.shape() != whole.shape()
    del ops.descriptions[2], ops.descriptions[0]  # the neighbor's side
    ours, _ = eg.classify(ops.descriptions, rows=True)
    assert len(ours.steps) == len(first.steps)
    assert ours.shape() != first.shape()


def _changed(change):
    ops = _flux()
    change(ops)
    return eg.split_rows(ops.descriptions)


def _ahead(ops, count=1):
    """The last `count` operations put ahead of the others."""
    ops.descriptions[:0] = [ops.descriptions.pop() for _ in range(count)]


def _sum_of_rows(ops):
    ops.shapes['E'], ops.shapes['V'] = (10, 10), (10, 9)
    ops.temporaries.append('V')
    ops.product('V', 'E', 'T')
    ops.product('C', 'D', 'V', add=True)


def test_what_rows_and_columns_read_keeps_all_with_the_columns():
    """`F = T M`, of the face's modes, which the lanes that hold a quantity
    compute."""
    ops = _flux()
    ops.shapes['F'] = (10, 9)
    ops.product('F', 'T', 'M')
    part, rest, why = eg.split_rows(ops.descriptions)
    assert why == 'T is read by rows and by columns'
    assert part is None and rest == ops.descriptions


@pytest.mark.parametrize('arch', ['sm_90', 'sm_100a'])
@pytest.mark.parametrize('first', ['D', 'E'])
def test_rows_that_nothing_makes_keep_all_with_the_columns(first, arch):
    """`C = D T` over eight rows of `T`, of which the lanes make the two that
    `F = E T` reads: they leave no others, and `C` would have read those of
    the next column for them."""
    numbers = np.arange(1.0, 65).reshape(8, 8) % 7 - 3
    ops = Operations(
        temporaries='T', constants='D E', datatype=Datatype.F64,
        numbers={'D': numbers, 'E': numbers.T},
        stored={'F': ([0, 0], [2, 9])},
        shapes={**{x: (8, 9) for x in 'ACFT'}, 'M': (9, 9), 'D': (8, 8),
                'E': (8, 8)})
    reads = {'D': lambda: ops.product('C', 'D', 'T'),
             'E': lambda: ops.windowed('F', 'E', 'T', rows=(0, 2),
                                       inner=(0, 2))}
    ops.product('T', 'A', 'M', rows=2)
    for name in (first, *({'D', 'E'} - {first})):
        reads[name]()
    part, rest, why = eg.split_rows(ops.descriptions)
    assert part is None and why == 'T is read where no row makes it'
    assert rest == ops.descriptions
    assert ops.wrong(arch, **SLOTS) == {}


def _of_a_window(window, views='both', held=False):
    """`S = P B`, where `P` takes the last ten of the twenty rows of `B`, over
    those of `window` alone, `U = S L` and `C += D U`: the window is that of
    both operands' `views`, or of the one that this names.  `held`: `B` is an
    intermediate, `A M`."""
    picks, lift = np.zeros((10, 20)), np.arange(1.0, 201).reshape(20, 10)
    picks[np.arange(10), 19 - np.arange(10)] = 1.0
    ops = Operations(
        temporaries='S U B' if held else 'S U', constants='P D',
        numbers={'P': picks, 'D': lift % 7 - 3}, datatype=Datatype.F64,
        shapes={'P': (10, 20), 'D': (20, 10), 'L': (9, 9), 'M': (9, 9),
                **{x: (20, 9) for x in 'ABC'}, **{x: (10, 9) for x in 'SU'}})
    if held:
        ops.product('B', 'A', 'M')
    if views == 'rows':
        ops.windowed('S', 'P', 'B', rows=window)
    else:
        ops.windowed('S', 'P', 'B', inner=window)
    taking = ops.descriptions[-1]
    if views == 'rows':
        taking.dest = SubTensor(taking.dest.tensor)
    elif views != 'both':
        whole = ('constant', 'operand').index(views) - 1
        taking.ops[whole] = SubTensor(taking.ops[whole].tensor)
    ops.product('U', 'S', 'L')
    ops.product('C', 'D', 'U', add=True)
    return ops


#: Windows of the twenty rows, whose they are, and whether they have the rows
#: that the constant takes.
WINDOWS = [((10, 20), 'both', True), ((8, 20), 'both', True),
           ((10, 20), 'constant', True), ((10, 20), 'operand', True),
           ((11, 20), 'both', False), ((10, 19), 'both', False),
           ((11, 20), 'constant', False), ((11, 20), 'operand', False),
           ((0, 5), 'rows', False)]


@pytest.mark.oracle
@pytest.mark.parametrize('held', [False, True], ids=['memory', 'held'])
@pytest.mark.parametrize('window,views,taken', WINDOWS)
def test_rows_of_a_window_of_the_element_s(window, views, taken, held):
    """A face's modes are some of the cell's, and the product that takes them
    names no others.  Where it leaves out one that the constant takes, that
    row is zero, and the lanes would read what memory has there."""
    ops = _of_a_window(window, views, held)
    part, _, why = eg.split_rows(ops.descriptions)
    assert (part is not None) is taken
    if not taken:
        assert why == 'no operator multiplies what rows make'
    assert ops.wrong('sm_90', **SLOTS) == {}


def _of_lower_degrees(*degrees, made=10, again=True):
    """`T = A M`, `U = T L` where `again`, and of it a lift `C += D U` for
    each of `degrees`: an operator with numbers for so many of the ten modes
    alone, as one that evaluates a derivative has.  The intermediates have
    `made` rows."""
    lifts, last = 'DEF'[:len(degrees)], 'U' if again else 'T'
    numbers = np.arange(1.0, 201).reshape(20, 10) % 7 - 3
    ops = Operations(
        temporaries='T U', constants=' '.join(lifts), datatype=Datatype.F64,
        numbers={n: numbers * (np.arange(10) < d)
                 for n, d in zip(lifts, degrees)},
        stored={'T': ([0, 0], [made, 9]), 'U': ([0, 0], [made, 9]),
                **{n: ([0, 0], [20, d]) for n, d in zip(lifts, degrees)}},
        shapes={**{x: (10, 9) for x in 'ATU'}, 'M': (9, 9), 'L': (9, 9),
                'C': (20, 9), **{n: (20, 10) for n in lifts}})
    ops.product('T', 'A', 'M')
    if again:
        ops.product('U', 'T', 'L')
    for n in lifts:
        ops.product('C', n, last, add=True)
    return ops


@pytest.mark.oracle
@pytest.mark.parametrize('degrees,made', [
    ((6,), 10), ((1,), 10), ((6, 10), 10), ((10, 3, 1), 10), ((10, 3), 6)])
def test_operators_of_fewer_modes_than_the_rows_have(degrees, made):
    """The lanes take the rows that the flux makes, and each lift those that
    it has numbers for."""
    ops = _of_lower_degrees(*degrees, made=made)
    gen = ops.build('sm_90', **SLOTS)
    part = gen.built._element_group.section.rows
    assert part.rows == made and _names(t for t, _ in part.handed) == ['U']
    assert ops.wrong_in(gen) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['slots', 'lanes', 'warp'])
def test_operators_of_fewer_modes_than_the_columns_have(form):
    ops = _of_lower_degrees(10, 6, 1, again=False)
    gen = ops.build('sm_90', **{**SLOTS, 'multi_element_fma': form,
                                'row_lanes': 'off'})
    assert eg.plan_form(gen.built._element_group) == {
        'warp': 'group'}.get(form, form)
    assert ops.wrong_in(gen) == {}


def _with_an_order(**more):
    """The flux and its lift, an order `X = E C` that the kernel stores, and
    of it the next one, `Y = F (X N)`: over as many rows as the face has."""
    ops = _flux(constants='P D E F', **more)
    ops.shapes.update(E=(10, 20), X=(10, 9), N=(9, 9), V=(10, 9), F=(6, 10),
                      Y=(6, 9))
    ops.temporaries.append('V')
    ops.product('X', 'E', 'C')
    ops.product('V', 'X', 'N')
    ops.product('Y', 'F', 'V')
    return ops


def test_what_the_kernel_stored_is_read_by_columns():
    """The lanes take their rows ahead of the operator that computes `X`."""
    ops = _with_an_order()
    part, rest, why = eg.split_rows(ops.descriptions)
    assert why == '' and list(part.steps) == ops.descriptions[:4]
    assert _names(t for t, _ in part.handed) == ['U'] and len(rest) == 4


@pytest.mark.parametrize('change', [
    lambda ops: setattr(ops.descriptions[1], 'add', True),
    lambda ops: ops.descriptions[1].permute.__setitem__(0, [1, 0]),
    lambda ops: setattr(ops.descriptions[1], 'target', [[-1, 0], [-1, 1]]),
    lambda ops: setattr(ops.descriptions[1].ops[0], 'sliced', True),
    lambda ops: setattr(ops.descriptions[1], 'condition', ['a flag']),
    lambda ops: ops.product('U', 'A', 'M', add=True),
    lambda ops: (ops.shapes.update(F=(10, 9)), ops.product('A', 'F', 'M'),
                 _ahead(ops)),
    lambda ops: (ops.shapes.update(F=(9, 9)), ops.product('M', 'F', 'K'),
                 _ahead(ops))],
    ids=['added-to-nothing', 'transposed', 'by-columns-of-it', 'a-slice',
         'under-a-condition', 'added-to-behind-the-lift',
         'of-what-the-kernel-wrote', 'with-a-matrix-the-kernel-wrote'])
def test_what_no_row_alone_makes(change):
    ops = _flux()
    change(ops)
    part, rest, why = eg.split_rows(ops.descriptions)
    assert part is None and why == 'no operator multiplies what rows make'
    assert len(rest) == len(ops.descriptions)


@pytest.mark.parametrize('rows', [False, True], ids=['columns', 'rows'])
@pytest.mark.parametrize('place', [0, 2, 5])
def test_what_is_no_product_is_refused_by_name(place, rows):
    """A barrier that a caller put between two products has no tensor to look
    at: the list is refused as it is without rows."""
    descrs = list(_flux().descriptions)
    descrs.insert(place, BlockBarrierDescr())
    assert eg.classify(descrs, rows=rows) == (None, (
        f'operation {place} is a BlockBarrierDescr, which the layout does '
        f'not lower yet'))


def test_a_sum_over_the_rows_stays_with_the_columns():
    """`V = E T` with `E` the element's own: a row of `V` needs all of `T`,
    of which a lane has its row."""
    part, _, why = _changed(_sum_of_rows)
    assert part is None and why == 'S is taken by rows and whole'


def _faces(count=2, **more):
    """One face after the other, each value in the tensor of the one before:
    what the generator makes of a kernel with the same operations a face."""
    ops = _flux(**more)
    for face in range(1, count):
        for tensor in 'BPD':
            ops.shapes[f'{tensor}{face}'] = ops.shapes[tensor]
        ops.numbers[f'P{face}'] = _turned(10, 0.5 * face)
        ops.numbers[f'D{face}'] = ops.numbers['D'] * (face + 1)
        ops.constants += [f'P{face}', f'D{face}']
        ops.product('S', f'P{face}', f'B{face}')
        ops.product('T', 'A', 'M')
        ops.product('T', 'S', 'K', add=True)
        ops.product('U', 'T', 'L')
        ops.product('C', f'D{face}', 'U', add=True)
    return ops


def test_each_value_of_an_intermediate_is_one_of_its_own():
    """The faces' results next to each other, though the operations hold them
    in the same tensor, and what stands for each the same every time."""
    ops = _faces(3)
    assert len(eg.split_rows(ops.descriptions[:5])[0].handed) == 1
    part, rest, _ = eg.split_rows(ops.descriptions)
    assert len(part.steps) == 12 and len(rest) == 3
    assert _names(t for t, _ in part.handed) == ['U'] * 3
    ins = [stand for _, stand in part.handed]
    assert len({id(t) for t in ins}) == 3
    assert [op.ops[1].tensor for op in rest] == ins
    again = eg.split_rows(ops.descriptions)[0]
    assert all(a is b for (_, a), b in zip(again.handed, ins))


def test_a_value_that_nothing_reads_stays():
    part, rest, _ = _changed(
        lambda ops: setattr(ops.descriptions[2], 'add', False))
    assert _names(op.dest.tensor for op in part.steps) == ['S', 'T', 'U']
    assert _names(op.dest.tensor for op in rest) == ['T', 'C']


def _twice_taken():
    """`C += D W` from `T = A M`, the rows of it in another order, `V = P T`,
    and that again, `W = Q V`: the next one of each, times the row."""
    order = np.zeros((10, 10))
    for r in range(10):
        order[r, (r + 1) % 10] = r + 1.0
    ops = Operations(
        temporaries='T V W', constants='P Q D', datatype=Datatype.F64,
        numbers={'P': _turned(10), 'Q': order,
                 'D': np.arange(200.0).reshape(20, 10) % 7 - 3},
        shapes={**{x: (10, 9) for x in 'ATVW'}, 'M': (9, 9), 'P': (10, 10),
                'Q': (10, 10), 'C': (20, 9), 'D': (20, 10)})
    ops.product('T', 'A', 'M')
    ops.product('V', 'P', 'T')
    ops.product('W', 'Q', 'V')
    ops.product('C', 'D', 'W', add=True)
    return ops


def test_a_constant_that_takes_rows_is_no_operator():
    """What it makes of a lane's row is another row a lane has, and none that
    the shared memory has to hold."""
    part, rest, _ = eg.split_rows(_twice_taken().descriptions)
    assert _names(op.dest.tensor for op in part.steps) == ['T', 'V', 'W']
    assert _names(t for t, _ in part.handed) == ['W'] and len(rest) == 1


def test_an_operator_is_the_same_for_every_element():
    """One of the element's own is no part of the lift."""
    ops = _flux()
    ops.shapes['E'], ops.shapes['V'] = (20, 10), (20, 9)
    ops.product('V', 'E', 'U')
    part, _, why = eg.split_rows(ops.descriptions[:4] + ops.descriptions[5:])
    assert part is None and why == 'no operator multiplies what rows make'


def test_quantities_that_do_not_mix_stay():
    """The neighbor's modes in the cell's order, lifted: a lane holds the
    quantity it needs."""
    ops = Operations(
        temporaries='S', constants='P D',
        numbers={'P': _turned(10), 'D': np.ones((20, 10))},
        shapes={'S': (10, 9), 'B': (10, 9), 'P': (10, 10), 'D': (20, 10),
                'C': (20, 9)})
    ops.product('S', 'P', 'B')
    ops.product('C', 'D', 'S', add=True)
    part, rest, why = eg.split_rows(ops.descriptions)
    assert part is None and why == 'no operator multiplies what rows make'
    assert rest == ops.descriptions


def test_no_product_with_a_number_that_is_zero():
    """Of a matrix with every other entry of a column five products."""
    ops = _flux(cells={'M': [(r, c) for c in range(9) for r in range(9)
                             if (r + c) % 2 == 0]})
    part, _, _ = eg.split_rows(ops.descriptions)
    entry = eg.RowNumbers(part).of(ops.tensors['T'], ((), 4))
    assert [(x.tensor.alias, k.index) for x, k in entry.terms[:5]] == [
        ('A', (k, 4)) for k in range(0, 9, 2)]
    assert len(entry.terms) == 5 + 9


def test_results_of_another_height_stay():
    """The lanes go over one number of rows."""
    ops = _flux()
    ops.shapes.update(G=(6, 9), H=(6, 9), I=(20, 6))
    ops.temporaries.append('G')
    ops.constants.append('I')
    ops.product('G', 'H', 'M')
    ops.product('C', 'I', 'G', add=True)
    part, rest, _ = eg.split_rows(ops.descriptions)
    assert len(part.steps) == 4 and part.rows == 10
    assert _names([op.dest.tensor for op in rest]) == ['C', 'G', 'C']


@pytest.mark.parametrize('entries,taken', [
    ({(0, 1): 1.0, (1, 0): 1.0}, ((1, 0), 3, None)),
    ({(0, 1): 1.0, (1, 0): -1.0}, ((1, 0), 3, (1.0, -1.0))),
    ({(0, 0): 0.5, (1, 0): 0.5}, None),
    ({(0, 0): 1.0, (0, 1): 1.0, (1, 2): 1.0}, None), ({(0, 0): 1.0}, None)],
    ids=['order', 'signs', 'one-row-twice', 'two-entries', 'an-empty-row'])
def test_which_constant_takes_one_row_for_each(entries, taken):
    numbers = np.zeros((2, 3))
    for at, x in entries.items():
        numbers[at] = x
    ops = Operations(constants='P', shapes={'P': (2, 3)},
                     numbers={'P': numbers})
    assert eg.taken_rows(ops._view('P').tensor) == (
        None if taken is None else eg.Taken(*taken))


@pytest.mark.parametrize('precision,factors', [
    ('s', None), ('d', (1.0 + 1e-14, 1.0))])
def test_a_factor_is_one_where_the_kernel_s_type_has_it_so(precision,
                                                           factors):
    """A Bernstein basis' reflection of a face, computed: 1 up to
    rounding."""
    ops = Operations(constants='P', shapes={'P': (2, 2)},
                     datatype=TYPES[precision],
                     numbers={'P': np.diag([1.0 + 1e-14, 1.0])})
    assert eg.taken_rows(ops._view('P').tensor).factors == factors


def test_an_element_s_matrix_and_an_intermediate_take_none():
    ops = _flux()
    assert eg.taken_rows(ops.tensors['M']) is None
    assert eg.taken_rows(ops.tensors['T']) is None


# -- the plan --------------------------------------------------------------- #

def _plan(ops, arch='sm_90', **options):
    context = me._context(arch, 's', **{**SLOTS, **options})
    section, why = eg.classify(ops.descriptions, rows=True)
    assert section is not None, why
    return section, context, eg.slots_plan(section, context)


def test_a_warp_a_block_and_a_column_behind_the_elements():
    """The lanes past the elements' columns read inside the area too."""
    section, context, (plan, why) = _plan(_flux())
    assert why == '' and plan.warps == 1
    (area, begun, last), = eg.slot_handed(section, [plan], context)
    assert area.tensor is section.rows.handed[0][1]
    assert (area.place, area.height, area.rows) == (0, 12, set(range(10)))
    assert (begun, last) == (-1, 0)
    assert area.room == 28 * area.pitch and area.pitch >= 12


@pytest.mark.parametrize('chained', [False, True], ids=['one', 'chained'])
@pytest.mark.parametrize('arch', ['sm_90', 'sm_86'])
def test_a_block_is_one_warp_on_every_target(arch, chained):
    """Whose shared memory holds the rows, where other sections have four."""
    ops = _flux(constants='P D G', numbers={
        'G': np.arange(240.0).reshape(12, 20) % 5 - 2})
    if chained:
        ops.shapes.update(G=(12, 20), H=(12, 9))
        ops.product('H', 'G', 'C')
    section, _, (plan, why) = _plan(ops, arch)
    assert section.chained == chained and plan is not None, why
    assert plan.warps == 1


def _step(system='acoustic', order=6, precision='s'):
    """SeisSol's corrector and the next step's predictor in one kernel, both
    cells' modes of a face the same functions but for their sign."""
    d = copy.deepcopy(unstored._step(system, order, precision))
    turned, modes = corrector._tensor(d, 'traceReflection'), range(
        order * (order + 1) // 2)
    turned['storage']['entries'] = [[r, r] for r in modes]
    turned['values']['data'] = [[[r, r], -1.0 if r % 2 else 1.0]
                                for r in modes]
    return d


def test_the_orders_of_a_chain_lie_beside_the_rows():
    """Where the lanes find few of its orders in registers: until the last
    pass that reads the rows has, nothing else lies on their bytes."""
    context = carry._context('s', row_lanes='on', slot_carry=90)
    section, _ = eg.classify(corrector._read(_step()), rows=True)
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    areas = eg.slot_areas(section, plan, context, lambda t: 128)
    passes = eg.slot_passes(section, plan.phases)
    handed = {id(t) for _, t in section.rows.handed}
    assert handed < {id(a.tensor) for a in areas}
    spans = []
    for area in areas:
        t = id(area.tensor)
        reads = [n for n, each in enumerate(passes) if not {
            *each.reads.get(t, ()), *each.adds.get(t, ())}
            <= unstored._found(plan, n, t)]
        begins = -1 if t in handed else min(
            n for n, each in enumerate(passes) if t in each.assigns)
        spans.append((begins, max([area.last + 1, *reads]), area.place,
                      area.place + area.room))
    assert all(a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
               for a, b in itertools.combinations(spans, 2))


def _taken_again():
    """A flux by rows that the second order of a chain takes once more:
    `X = D U`, `C += X`, `Y = G X + H U`, `C += Y`, `E = G Y`."""
    ops = _flux(constants='P D G H', numbers={
        'G': np.arange(400.0).reshape(20, 20) % 5 - 2,
        'H': np.arange(200.0).reshape(20, 10) % 3 - 1})
    ops.shapes.update({'G': (20, 20), 'H': (20, 10),
                       **{x: (20, 9) for x in 'EXY'}})
    ops.temporaries += 'XY'
    ops.product('X', 'D', 'U')
    ops.scaled('C', 'X', add=True)
    ops.product('Y', 'G', 'X')
    ops.product('Y', 'H', 'U', add=True)
    ops.scaled('C', 'Y', add=True)
    ops.product('E', 'G', 'Y')
    return ops


def test_an_order_lies_beside_the_rows_and_the_next_one_on_them():
    """No order in registers.  The pass that computes `Y` is the last that
    reads the rows and `X`, which lies beside them: `Y` goes where they were,
    and the output there again, behind the pass that reads `Y`."""
    ops = _taken_again()
    section, context, (plan, why) = _plan(ops, slot_carry=0)
    assert plan is not None, why
    areas = {area.tensor.alias: area for area in eg.slot_areas(
        section, plan, context, lambda t: 128)}
    assert {name: area.place for name, area in areas.items()} == {
        'U': 0, 'X': areas['U'].room, 'Y': 0, 'E': 0}
    assert ops.wrong(**{**SLOTS, 'slot_carry': 0}) == {}


def test_without_room_the_lanes_keep_their_columns():
    """Thirteen fluxes are more than a warp's share of the memory."""
    ops = _flux(rows=40)
    for n in range(12):
        name = f'V{n}'
        ops.shapes[name] = (40, 9)
        ops.temporaries.append(name)
        ops.product(name, 'A', 'M')
        ops.product('C', 'D', name, add=True)
    _, _, (plan, why) = _plan(ops)
    assert plan is None and 'no room' in why
    gen = ops.build('sm_90', **SLOTS)
    assert gen.built._element_group.section.rows is None
    assert f'// rows: none taken: {why}' in gen.get_kernel()


def _of_matrices():
    """`T = A M` and `C += D T`: a flux the lanes take by columns as well."""
    ops = Operations(
        temporaries='T', constants='D', datatype=TYPES['s'],
        numbers={'D': np.arange(1.0, 201).reshape(20, 10) % 7 - 3},
        shapes={'A': (10, 9), 'M': (9, 9), 'T': (10, 9), 'C': (20, 9),
                'D': (20, 10)})
    ops.product('T', 'A', 'M')
    ops.product('C', 'D', 'T', add=True)
    return ops


@pytest.mark.parametrize('ops,options,form,rows', [
    (_of_matrices, SLOTS, 'slots', True),
    (_of_matrices, {**SLOTS, 'row_lanes': 'auto'}, 'slots', False),
    (_flux, {**SLOTS, 'row_lanes': 'auto'}, 'slots', True),
    (_flux, {**SLOTS, 'row_lanes': 'off'}, 'group', False),
    (_flux, {**SLOTS, 'row_lanes': 'auto', 'multi_element_fma': 'auto'},
     'group', False)],
    ids=['on', 'auto', 'auto-no-columns', 'off-no-columns', 'any-form'])
def test_rows_where_the_columns_take_no_such_section(ops, options, form,
                                                     rows):
    """Left to itself the plan takes the rows where the slot form has none by
    columns: what is mixed again behind a mixing product.  Then ahead of
    the warp form, if the options ask for the slot form."""
    group, why = eg.planned(ops().descriptions,
                            me._context('sm_90', 's', **options))
    assert why == '' and eg.plan_form(group) == form
    assert bool(group.section.by_rows) == rows


@pytest.mark.parametrize('arch,columns,rows,precision,rounds', [
    ('sm_90a', 9, 5, 's', 0), ('sm_100a', 9, 5, 's', 0),
    ('sm_90a', 15, 5, 's', 0), ('sm_90a', 15, 5, 'd', 0),
    ('sm_90a', 15, 4, 's', None),
    ('sm_90a', 4, 5, 's', 0), ('sm_90a', 4, 5, 'd', 0),
    ('sm_90a', 4, 28, 's', 0), ('sm_90a', 4, 28, 'd', 1),
    ('sm_90a', 4, 42, 's', 1), ('sm_90a', 4, 4, 's', None),
    ('sm_100a', 15, 5, 's', 0), ('sm_100a', 15, 42, 'd', 0),
    ('sm_100a', 15, 4, 's', None),
    ('sm_100a', 4, 28, 's', 0), ('sm_100a', 4, 10, 'd', 0),
    ('sm_100a', 4, 28, 'd', 1), ('sm_100a', 4, 42, 's', 1),
    ('sm_100a', 4, 4, 'd', None)])
def test_auto_takes_a_flux_by_rows_where_that_was_measured(
        arch, columns, rows, precision, rounds):
    """The kind has rows of its own in `LANES_ONLY_CHOICES`, by the columns of
    an element and by the rows of its result, twice those of a flux here."""
    group, why = eg.planned(
        _flux(rows, columns, precision).descriptions,
        me._context(arch, precision, multi_element='auto'))
    assert (group is None) == (rounds is None) and bool(why) == (group is None)
    if group is not None:
        assert eg.plan_form(group) == 'slots'
        assert eg.lanes_only_kind(group.section) == 'rows'
        assert eg.lanes_only_choice(
            group.section, me._context(arch, precision)).rounds == rounds


def _of_two_results(rows, precision='s', again=False):
    """`V = D (A M L)`, `C += V` and `E += V`; or `E += C` where `again`."""
    height = 2 * rows
    ops = Operations(
        temporaries='T U V', constants='D', datatype=TYPES[precision],
        numbers={'D': np.arange(1.0, height * rows + 1).reshape(
            height, rows) % 7 - 3},
        shapes={**{x: (rows, 9) for x in 'ATU'}, 'M': (9, 9), 'L': (9, 9),
                **{x: (height, 9) for x in 'VCE'}, 'D': (height, rows)})
    ops.product('T', 'A', 'M')
    ops.product('U', 'T', 'L')
    ops.product('V', 'D', 'U')
    ops.scaled('C', 'V', add=True)
    ops.scaled('E', 'C' if again else 'V', add=True)
    return ops


@pytest.mark.parametrize('arch,rows,precision,rounds', [
    ('sm_90a', 5, 's', 0), ('sm_90a', 10, 's', 0), ('sm_90a', 12, 's', 1),
    ('sm_90a', 18, 's', None), ('sm_90a', 5, 'd', 0),
    ('sm_90a', 10, 'd', None), ('sm_100a', 5, 's', 0),
    ('sm_100a', 10, 's', 0), ('sm_100a', 12, 's', None),
    ('sm_100a', 5, 'd', 0), ('sm_100a', 10, 'd', None)])
def test_auto_takes_several_results_where_that_was_measured(
        arch, rows, precision, rounds):
    """Another kind than a flux into one: it pays for few points only."""
    ops = _of_two_results(rows, precision)
    group, why = eg.planned(ops.descriptions, me._context(
        arch, precision, multi_element='auto'))
    section, _ = eg.classify(ops.descriptions, rows=True)
    assert eg.lanes_only_kind(section) == 'evaluated'
    assert (group is None) == (rounds is None) and bool(why) == (group is None)
    assert group is None or eg.lanes_only_choice(
        group.section, me._context(arch, precision)).rounds == rounds


def test_results_that_hang_together_are_no_such_kind():
    section, _ = eg.classify(_of_two_results(10, again=True).descriptions,
                             rows=True)
    assert eg.lanes_only_kind(section) == 'rows'


def test_auto_takes_rows_behind_every_other_form(monkeypatch):
    """A form that `auto` has for the section as it is stays, but where the
    options ask for the slot form by name."""
    descrs = _flux().descriptions
    warp, _ = eg.planned(descrs, me._context('sm_90a', 's',
                                             multi_element='force'))
    plan = eg.auto_plan
    monkeypatch.setattr(every, 'auto_plan', lambda section, *more: (
        plan(section, *more) if section.by_rows else (warp, '')))
    for asked, form in (('auto', 'group'), ('slots', 'slots')):
        group, why = eg.planned(descrs, me._context(
            'sm_90a', 's', multi_element='auto', multi_element_fma=asked))
        assert why == '' and eg.plan_form(group) == form


def test_the_lanes_form_takes_no_rows():
    section, _ = eg.classify(_flux().descriptions, rows=True)
    assert 'the slot form\'s alone' in eg.lanes_only(section)


# -- the text --------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def _text(rows=10, columns=9, precision='s', factor=-1.0, **options):
    gen = _flux(rows, columns, precision, factor).build(
        'sm_90', **{**SLOTS, **options})
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots' and group.section.rows is not None
    return gen.get_kernel()


def test_a_lane_reads_each_number_of_its_row_once():
    """The two sides' nine, from the element its row is of."""
    text = _text()
    for name in 'AB':
        pointer = re.search(rf'float \*const (e{name}_\d+) = ', text)[1]
        assert len(re.findall(rf'= {pointer}\[', text)) == 9


def test_the_element_of_a_row_is_one_the_kernel_computes():
    """The group's first, whose pointers every lane has, in place of one past
    the batch's last or one that its flag leaves out."""
    text = _text()
    taken = re.search(r'size_t (\w+) = (\w+) \? (\w+) : batchIdGroup0;', text)
    element, mask, asked = taken.groups()
    assert (f'const bool {mask} = {asked} < numElements0 && (flags0 == '
            f'nullptr || static_cast<bool>(flags0[{asked}]));') in text
    for name in 'AB':
        assert re.search(rf'\b(e{name}_\d+) = [^;]*\b{element}\b', text)


def test_no_shuffle_is_left():
    """Of SeisSol's volume integral, whose operators mix nothing."""
    subject = Subject(_given('elastic', 4, 's', 'gpu_volume'), Datatype.F32)
    counts = [subject.build('sm_90', 'cuda', **{**SLOTS, 'row_lanes': rows}
                            ).get_kernel().count('tensorforge::gather<')
              for rows in ('off', 'on')]
    assert counts[0] > counts[1] == 0


def test_the_kernel_says_what_it_takes_by_rows():
    assert ('// rows: 4 operations by rows ahead of the lanes\' columns, 10 '
            'rows of each of a warp\'s 3 elements, and what they leave in its '
            'shared memory: U\n') in _text()


def test_the_warp_meets_ahead_of_the_rows_and_behind_them():
    """The last trip's lanes read their columns where this one's write
    theirs."""
    trip = _text().split('for (size_t batchId')[1]
    first = trip.index(' eA_')
    stores = [m.start() for m in re.finditer(r'^\s*v\d+_a\[[^\n]*\] = ', trip,
                                             re.M)]
    lift = trip.index('VectorT<float, 4>', stores[-1])
    assert len(stores) == 9
    assert re.search(r'__syncwarp\(\);\s+bool \w+_in = threadIdx.x < 30;',
                     trip[:first])
    assert '__syncwarp()' not in trip[stores[0]:stores[-1]]
    assert '__syncwarp()' in trip[stores[-1]:lift]


def test_signs_are_bits_of_a_number_and_other_factors_a_table():
    assert re.search(r'\(\(0x2aau >> \w+\) & 1u\) != 0u', _text())
    assert '__device__ const float tf_mes_' not in _text()
    assert '__device__ const float tf_mes_' in _text(factor=0.5)
    assert '__device__ const int32_t tf_mes_' in _text()


# -- the numbers ------------------------------------------------------------ #

SHAPES = [(4, 9), (10, 9), (11, 9), (21, 9), (32, 9), (6, 4), (8, 4),
          (15, 4), (10, 2), (5, 13)]


@pytest.mark.oracle
@pytest.mark.parametrize('precision', ['s', 'd'])
@pytest.mark.parametrize('rows,columns', SHAPES,
                         ids=[f'{r}x{c}' for r, c in SHAPES])
def test_the_flux_is_numpys(rows, columns, precision):
    """Rows of the group's elements that fill a warp's lanes, fall short of
    them, and take several goes; over two trips, the second one's group with
    fewer elements than it holds."""
    ops = _flux(rows, columns, precision)
    races = []
    count = 32 // columns
    wrong = ops.wrong('sm_90', races=races, batch=count + max(1, count - 1),
                      **SLOTS)
    assert wrong == {} and races == []


@pytest.mark.oracle
@pytest.mark.parametrize('masked', [(0,), (1, 3), (0, 1, 2), (4,)])
def test_a_masked_element_keeps_its_numbers(masked):
    """The group's first, whose rows stand for the others', too."""
    assert _flux().wrong('sm_90', batch=5, masked=masked, **SLOTS) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('factor', [0.5, 1.0])
def test_the_factors_of_the_neighbor_s_modes(factor):
    assert _flux(factor=factor).wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_the_signs_of_a_constant_that_mixes():
    """Minus one, one and minus one in each column: the first term of a sum
    is negated, another added or taken away."""
    signs = sum(sign * np.roll(np.eye(9), by, axis=0)
                for by, sign in enumerate((-1.0, 1.0, -1.0)))
    ops = _flux(constants='P D K L', numbers={'K': signs, 'L': signs})
    assert ops.wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_the_corrector_by_rows_and_the_predictor_behind_it():
    subject = Subject(_step(), Datatype.F32, 5)
    gen = subject.build('sm_90', 'cuda', **SLOTS, slot_carry=90)
    assert gen.built._element_group.section.rows is not None
    verdict = subject.on_host(gen, padding_kept=True)
    assert verdict.right, str(verdict)


@pytest.mark.oracle
def test_the_flux_and_the_orders_that_the_kernel_stores():
    assert _with_an_order().wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_a_row_of_a_row_is_the_one_the_constants_name():
    assert _twice_taken().wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('told', [False, True])
def test_the_factor_is_the_entry_that_its_view_names(told):
    ops = _by_a_number(told)
    gen = ops.build('sm_90', **SLOTS)
    assert gen.built._element_group.section.rows is not None
    assert ops.wrong_in(gen) == {}


@pytest.mark.oracle
def test_one_face_after_the_other_in_the_same_tensors():
    assert _faces(3).wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('stored', [
    {'M': ((0, 0), (9, 5)), 'K': ((2, 1), (9, 8))},
    {'C': ((0, 2), (20, 9)), 'U': ((0, 2), (10, 9))}],
    ids=['operands', 'the-result-s-last-columns'])
def test_the_places_are_those_of_the_boxes(stored):
    """Of tensors that memory holds a part of only."""
    assert _flux(stored=stored).wrong('sm_90', **SLOTS) == {}


@pytest.mark.oracle
def test_a_product_is_added_where_its_result_s_view_is():
    ops = _flux()
    ops.descriptions[2].dest = SubTensor(ops.tensors['T'],
                                         BoundingBox([0, 0], [10, 4]))

    def compute(now):
        now['T'] = now['T'].copy()
        now['T'][:, :4] += (now['S'] @ now['K'])[:, :4]
    ops.computed[2] = compute, []
    assert ops.wrong('sm_90', **SLOTS) == {}


def _given(system, order, precision, kernel):
    """A modal kernel of SeisSol's, one of its Bernstein basis, or the volume
    with a factor to each product that the kernel is handed."""
    if system == 'scaled':
        return scaled._scaled_description(kernel, order, precision, True)
    if system.startswith('bernstein '):
        return copy.deepcopy(dispatch._fixture()[
            f'{kernel}/{system[10:]}-o{order}-{precision}'])
    system += '-linearck'
    return suite.description(system, f'{system}-o{order}-{precision}', kernel)


#: SeisSol's kernels in which the lanes find rows to take: `(system, order,
#: precision, kernel)`.
KERNELS = [
    ('elastic', 4, 's', 'gpu_volume'), ('elastic', 5, 'd', 'gpu_volume'),
    ('elastic', 4, 'd', 'gpu_localFluxAll'),
    ('acoustic', 4, 's', 'gpu_neighboringFlux[5]'),
    ('elastic', 4, 's', 'gpu_nodalFlux[0]'), ('scaled', 4, 's', 'volume'),
    ('bernstein elastic', 6, 's', 'gpu_faceCorrectors'),
    ('bernstein acoustic', 6, 's', 'gpu_faceCorrectors'),
    ('bernstein acoustic', 6, 's', 'gpu_derivative')]


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision,kernel', KERNELS,
                         ids=['-'.join(map(str, k)) for k in KERNELS])
def test_seissol_s_kernels_are_numpys(system, order, precision, kernel):
    subject = Subject(_given(system, order, precision, kernel),
                      TYPES[precision], batch=5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen = subject.build('sm_100a', 'cuda', **SLOTS)
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots' and group.section.rows is not None
    verdict = subject.on_host(gen, padding_kept=True)
    assert verdict.right, str(verdict)

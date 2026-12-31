# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Zeros behind the last number of an output in a kernel that computes an
element a block (`generators.tails`), where a description says that the room
is the element's own (`Tensor.padded`).  The slot form's are in
`test_slot_tails`.

Checked: which outputs are closed, by which operation; the cells, of a column
that has them all and of short ones that do not; and on each backend the
numbers against NumPy, zeros up to the end of the room for the elements that
have the output written, and nothing behind it."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import test_slot_tails as slots
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor
from tensorforge.common.operation import MaxOperator, Operation as Fn
from tensorforge.generators import tails
from tensorforge.generators.rolling import ForDescr, roll

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

TARGETS = [('sm_90a', 'cuda'), ('sm_86', 'acpp'), ('gfx942', 'hip'),
           ('gfx1100', 'hip'), ('pvc', 'oneapi')]

each_target = pytest.mark.parametrize('arch,backend', TARGETS, ids=[
    '-'.join(each) for each in TARGETS])


# -- which, and where ------------------------------------------------------- #

def _closed(ops, starts=128):
    """By operation what goes behind it: the output and the boxes."""
    behind = tails.closing(ops.descriptions, lambda tensor: starts)
    return [[(zeros.dest.tensor.alias, tuple(zeros.dest.bbox.lower()),
              tuple(zeros.dest.bbox.upper())) for zeros in behind.get(
                  id(d), ())] for d in ops.descriptions]


def test_what_is_assigned_is_closed_under_its_condition():
    """Not behind the sum that some of the elements add to it, and not what
    the kernel only adds to."""
    ops = slots._list(32)
    assert _closed(ops) == [[('C', (0, 9), (5, 10))], [],
                            [('D', (0, 9), (5, 10))], []]
    behind = tails.closing(ops.descriptions, lambda tensor: 128)
    assert behind[id(ops.descriptions[2])][0].condition == (
        ops.descriptions[2].condition)
    assert _closed(ops, starts=4) == _closed(slots._list(0)) == [[]] * 4


def test_it_is_closed_behind_the_last_that_writes_it():
    ops = slots._operations(32)
    ops.product('C', 'K', 'A', when='q p')
    ops.product('D', 'L', 'B')
    ops.product('C', 'L', 'B', add=True, when='p q')
    ops.product('D', 'K', 'B', add=True, when='q')
    assert [[name for name, *_ in each] for each in _closed(ops)] == [
        [], ['D'], ['C'], []]


def test_what_was_read_first_has_its_zeros():
    """From whoever assigned it."""
    ops = slots._operations(32, rows=20)
    ops.product('D', 'K', 'A')
    ops.scaled('E', 'C')
    ops.product('C', 'L', 'B')
    assert [[name for name, *_ in each] for each in _closed(ops)] == [
        ['D'], ['E'], []]


def test_a_loop_has_another_output_in_each_round():
    names = [f'C{n}' for n in range(4)]
    ops = Operations(
        constants='K', padded={name: 32 for name in names}, shapes={
            'K': (3, 8), **{name: (3, 11) for name in names},
            **{f'A{n}': (8, 11) for n in range(4)}})
    for n, name in enumerate(names):
        ops.product(name, 'K', f'A{n}')
    assert [len(each) for each in _closed(ops)] == [1] * 4
    loop, = roll(ops.descriptions, min_count=3)
    assert isinstance(loop, ForDescr)
    assert tails.closing([loop], lambda tensor: 128) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('arch,backend', [('sm_90', 'cuda'),
                                          ('gfx942', 'hip')])
def test_what_a_loop_computes_is_closed_behind_it(arch, backend):
    """A loop that each cell leaves for itself writes what is the kernel's
    own, and an output is assigned behind it (`repeated`)."""
    ops = Operations(by_cells='done', shapes={x: (3, 11) for x in (
        'A', 'C', 'D', 'done')}, padded={'C': 32, 'D': 32})
    ops.cellwise('C', Fn.ABS, 'A')
    with ops.repeated('done', 3):
        ops.cellwise('C', Fn.ADD, 'C', 0.5)
        ops.cellwise('D', Fn.MUL, 'C', 2.0)
        ops.cellwise('done', Fn.GT, 'C', 1.0)
    assert ops.wrong_in(ops.build(arch, backend=backend)) == {}
    assert ops.room_behind('C', 0) == ops.room_behind('D', 0) == [0.0] * 3


@pytest.mark.parametrize('stored', ['some of its cells', 'by blocks of rows'])
def test_what_is_not_stored_column_behind_column_is_left(stored):
    """The next number is then not that of the next row."""
    cells = {'C': [(row, column) for column in range(11) for row in range(3)
                   if row <= column]} if 'some' in stored else None
    ops = Operations(shapes={'C': (3, 11), 'B': (8, 11), 'A': (3, 8)},
                     padded={'C': 32}, cells=cells)
    ops.product('C', 'A', 'B')
    tensor = ops.tensors['C']
    if cells is None:
        tensor.row_blocks = 1, 11
    assert tensor.free_tail(128) == (2 if cells else 3)
    assert _closed(ops) == [[]]


def _tensor(*shape, lower=None):
    lower = list(lower or [0] * len(shape))
    return Tensor([low + n for low, n in zip(lower, shape)],
                  Addressing.PTR_BASED, BoundingBox(lower, [
                      low + n for low, n in zip(lower, shape)]),
                  alias='C', datatype=Datatype.F32)


@pytest.mark.parametrize('shape,lower,count,boxes', [
    ((10, 9), (0, 0), 6, [((0, 9), (6, 10))]),
    ((10, 9), (2, 1), 6, [((2, 10), (8, 11))]),
    # Short columns: two and a part of one.
    ((3, 9), (0, 0), 7, [((0, 9), (3, 10)), ((0, 10), (3, 11)),
                         ((0, 11), (1, 12))]),
    ((9,), (0,), 7, [((9,), (16,))]), ((9,), (3,), 4, [((12,), (16,))]),
    ((10, 9), (0, 0), 0, []), ((9,), (0,), 0, []),
    # The last axis runs on where the one between has ended.
    ((3, 2, 5), (0, 1, 0), 8, [((0, 1, 5), (3, 2, 6)), ((0, 2, 5), (3, 3, 6)),
                               ((0, 1, 6), (2, 2, 7))])])
def test_the_cells_behind_the_last(shape, lower, count, boxes):
    found = tails._behind(_tensor(*shape, lower=lower), count)
    assert [(tuple(box.lower()), tuple(box.upper())) for box in found
            ] == boxes
    # One behind the other in memory.
    apart = [1, *np.cumprod(shape)[:-1]]
    cells = [np.dot(apart, np.subtract(cell, lower)) for box in found
             for cell in itertools.product(*map(range, box.lower(),
                                                box.upper()))]
    volume = int(np.prod(shape))
    assert sorted(cells) == list(range(volume, volume + count))


# -- the numbers ------------------------------------------------------------ #

@pytest.mark.oracle
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=['s', 'd'])
@pytest.mark.parametrize('padded,rows', [(32, 19), (128, 19), (128, 3)])
@each_target
def test_zeros_fill_the_room(arch, backend, padded, rows, datatype):
    ops = slots._list(padded, datatype=datatype, rows=rows)
    gen = ops.build(arch, backend=backend, multi_element='off')
    assert ops.wrong_in(gen, batch=5, masked={4}) == {}
    zeros = [0.0] * (-rows * slots.COLUMNS % (padded // datatype.size()))
    none = [None] * len(zeros)
    assert zeros
    for element in range(5):
        assert ops.room_behind('C', element) == (
            zeros if element < 4 else none)
        assert ops.room_behind('D', element) == (
            zeros if element < 2 else none)
        assert ops.room_behind('E', element) == none


@pytest.mark.oracle
@each_target
def test_zeros_fill_the_room_of_a_vector(arch, backend):
    ops = Operations(shapes={'A': (9, 4), 'y': (9,), 'x': (9,)},
                     padded={'x': 32, 'y': 32})
    ops.folded('y', 'A', 1, MaxOperator())
    ops.folded('x', 'A', 1, MaxOperator(), add=True)
    assert ops.wrong_in(ops.build(arch, backend=backend)) == {}
    assert ops.room_behind('y', 0) == ops.room_behind('y', 1) == [0.0] * 3
    assert ops.room_behind('x', 0) == [None] * 3


@pytest.mark.oracle
@each_target
def test_a_copy_has_no_room_behind_its_numbers(arch, backend):
    """`C` is read and added to in a copy in shared memory, with a row more
    than the operations write: the zeros go past it, and it keeps its rows
    where they are."""
    held = {name: ((0, 0), (4, 5)) for name in 'AC'}
    ops = Operations(
        temporaries='T', constants='K O', stored=held, padded={'C': 64},
        shapes={**{x: (10, 5) for x in 'ABCET'}, 'K': (10, 10),
                'O': (10, 10)})
    ops.windowed('T', 'A')
    ops.windowed('C', 'O', 'T', rows=(0, 3), inner=(0, 4))
    ops.windowed('E', 'O', 'C', rows=(0, 3), inner=(0, 3), add=True)
    ops.windowed('T', 'B')
    ops.windowed('C', 'K', 'T', rows=(0, 3), inner=(0, 7), add=True)
    gen = ops.build(arch, backend=backend, multi_element='off')
    assert ops.wrong_in(gen) == {}
    assert ops.room_behind('C', 0) == ops.room_behind('C', 1) == [0.0] * 4

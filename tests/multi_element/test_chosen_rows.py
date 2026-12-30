# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Rows that each element chooses: a constant with one entry in each row, one
of a family by a number of the element's own (`selection.Selection`), in the
part of the slot form that the lanes compute by rows (`Taken.chosen`).

SeisSol's corrector in the Bernstein basis: the modes of a face are some of
those of the cell behind it, which ones says the side of that cell that the
face is.  With them the lanes read the trace where the neighbor has its time
integral, and no kernel has to write it down for them first."""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_row_lanes as ahead
from harness.subject import Subject
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.plan import element_group as eg

#: The modes of a cell and of its face at the orders 3, 4 and 6.
CELLS = [(10, 6), (20, 10), (56, 21)]


def _sides(modes, rows, members=4, odd=(), factor=-1.0):
    """The rows of a face among the modes of a cell, a member for each side:
    those with a number in `odd` have `factor` on every second row."""
    draw, numbers = np.random.default_rng(7), np.zeros((rows, modes, members))
    for side in range(members):
        numbers[np.arange(rows), draw.permutation(modes)[:rows], side] = (
            np.where(np.arange(rows) % 2, factor, 1.0) if side in odd
            else 1.0)
    return numbers


def _taken(numbers):
    """The rows that the members of `numbers` take, member by member."""
    return tuple(int(k) for k in (numbers != 0).argmax(axis=1).T.reshape(-1))


def _flux(cell=(20, 10), faces=1, precision='s', numbers=None,
          constants='P D'):
    """The flux of each face and its lift: `T = A M + (P[side] B) K`, from
    the trace `A` of the element's own and the modes `B` of the neighbor's,
    `U = T L`, and `C += D U`."""
    modes, rows = cell
    numbers = _sides(modes, rows) if numbers is None else numbers
    lift = np.arange(1.0, modes * rows + 1).reshape(modes, rows) % 7 - 3
    each = {f'{x}{f}': (rows, 9) for f in range(faces) for x in 'ASTU'}
    ops = Operations(
        temporaries=' '.join(x for x in each if x[0] != 'A'),
        datatype=ahead.TYPES[precision], constants=constants,
        numbers={'P': numbers, 'D': lift},
        shapes={**each, **{f'B{f}': (modes, 9) for f in range(faces)},
                **{f'{x}{f}': (9, 9) for f in range(faces) for x in 'KLM'},
                'P': numbers.shape, 'D': lift.shape, 'C': (modes, 9),
                'sides': (4,)}, choices={'sides': numbers.shape[2]})
    for f in range(faces):
        ops.chosen(f'S{f}', ('P', ('sides', (f,))), f'B{f}')
        ops.product(f'T{f}', f'A{f}', f'M{f}')
        ops.product(f'T{f}', f'S{f}', f'K{f}', add=True)
        ops.product(f'U{f}', f'T{f}', f'L{f}')
        ops.product('C', 'D', f'U{f}', add=True)
    return ops


def _built(ops):
    built = ops.build('sm_90', **ahead.SLOTS)
    group = built.built._element_group
    assert group is not None, built._group_refusal
    assert eg.plan_form(group) == 'slots'
    assert group.section.rows is not None, group.row_note
    return built


def _taken_by(built):
    """The one constant that takes rows in the kernel."""
    taken, = built.built._element_group.section.rows.taken.values()
    return taken


def _right(ops, built, **run):
    races = []
    assert ops.wrong_in(built, races=races, **{'batch': 5, **run}) == {}
    assert races == []


def test_the_lists_of_every_member_lie_one_behind_the_other():
    numbers = _sides(20, 10, odd=(1, 3))
    built = _built(_flux(numbers=numbers))
    taken = _taken_by(built)
    assert taken.rows == _taken(numbers) and taken.height == 20
    assert taken.members == 4 and taken.each == 10
    assert taken.factors == ((1.0,) * 10 + (1.0, -1.0) * 5) * 2
    assert taken.chosen.family.alias == 'P'
    # Neither the numbers nor what says whose they are is an operand of the
    # section: the code has the one and computes from the other.
    part = built.built._element_group.section.rows
    assert ahead._names(part.inputs()) == ['B0', 'A0', 'M0', 'K0', 'L0']


@pytest.mark.oracle
@pytest.mark.parametrize('entries', [0, 2])
def test_a_member_whose_rows_are_none_of_the_cell_s(entries):
    """A row of one side alone has none or two, and the constant is no list
    of rows for any side: the lanes read it as they do a matrix of the
    element's own."""
    numbers = _sides(20, 10)
    numbers[3, :, 2] = 0.0
    numbers[3, 4:4 + entries, 2] = 1.0
    ops = _flux(numbers=numbers)
    built = _built(ops)
    assert not built.built._element_group.section.rows.taken
    _right(ops, built)


def _text(**more):
    return _built(_flux(**more)).get_kernel()


def test_the_rows_are_those_of_the_element_s_member():
    """The number that says which is read once for a face and a lane, from
    the entry of the face, for the element whose row the lane has."""
    text = _text(faces=2)
    element = re.search(r'size_t (\w+) = \w+ \? \w+ : batchIdGroup0;',
                        text)[1]
    reads = re.findall(r'= (\w+)\[\(+static_cast<size_t>\((m\d+)\[(.*?)\]\)\) '
                       r'\* 10\) \+ (\w+)\)\];', text)
    assert len(reads) == 2
    (table, number, _, row), = {(*read[:2], '', read[3]) for read in reads}
    assert text.count(f'{number}[') == 2 and text.count(f'{table}[') == 3
    assert [at.replace(' + 0', '') for _, _, at, _ in reads] == [
        f'{element} * 4 + {number}_extraOffset{face}' for face in ('', ' + 1')]
    assert re.search(rf'\b{row} = ', text)


def test_no_list_where_every_member_takes_the_rows_as_they_are():
    numbers = np.repeat(np.eye(10)[..., None], 3, axis=2)
    assert '__device__ const int32_t' not in _text(cell=(10, 10),
                                                    numbers=numbers)


@pytest.mark.oracle
def test_a_member_that_takes_the_rows_as_they_are_beside_another():
    ops = _flux((10, 10), numbers=np.stack([np.eye(10), np.eye(10)[::-1]],
                                           axis=2))
    _right(ops, _built(ops))


def test_signs_of_three_members_are_bits_and_of_four_a_table():
    """A number has 32 of them, and four faces of ten modes 40."""
    kept = _sides(20, 10, members=3, odd=(0, 2))
    assert re.search(r'\(\(0x2aa002aau >> \w+\) & 1u\) != 0u',
                     _text(numbers=kept))
    more = _text(numbers=_sides(20, 10, odd=(0, 2)))
    assert '& 1u) != 0u' not in more
    assert '__device__ const float tf_mes_' in more


def test_the_family_s_numbers_are_in_the_code_alone():
    """The kernel takes the parameter as it does in its other forms, and
    reads nothing through it."""
    built = _built(_flux())
    family = _taken_by(built).chosen.family.name
    head, body = built.get_kernel().split('for (size_t batchId')
    assert re.search(rf'const float \* {family}\b', head)
    assert not re.search(rf'\b{family}\b', body)


@pytest.mark.oracle
@pytest.mark.parametrize('precision', ['s', 'd'])
@pytest.mark.parametrize('cell', CELLS, ids=[f'{m}' for m, _ in CELLS])
def test_the_flux_is_numpys(cell, precision):
    ops = _flux(cell, precision=precision)
    _right(ops, _built(ops))


@pytest.mark.oracle
@pytest.mark.parametrize('odd,factor', [((0, 2), -1.0), ((1,), 0.5)],
                         ids=['signs', 'halves'])
def test_the_factors_are_the_member_s(odd, factor):
    ops = _flux(numbers=_sides(20, 10, odd=odd, factor=factor))
    _right(ops, _built(ops))


@pytest.mark.oracle
def test_four_faces_choose_each_by_a_number_of_its_own():
    ops = _flux(cell=(10, 6), faces=4)
    _right(ops, _built(ops))


@pytest.mark.oracle
@pytest.mark.parametrize('masked', [(0,), (1, 3), (0, 1, 2), (4,)])
def test_a_masked_element_keeps_its_numbers(masked):
    ops = _flux()
    _right(ops, _built(ops), masked=masked)


@pytest.mark.oracle
def test_one_number_for_the_whole_batch():
    ops = _flux(constants='P D sides')
    _right(ops, _built(ops))


@pytest.mark.oracle
def test_by_two_numbers():
    """The rows of a face by the neighbor's side and by how it is turned."""
    numbers = _sides(20, 10, members=12).reshape(10, 20, 4, 3)
    ops = Operations(
        temporaries='S T', datatype=ahead.TYPES['s'], constants='P D',
        numbers={'P': numbers, 'D': _flux().numbers['D']},
        shapes={'P': numbers.shape, 'D': (20, 10), 'B': (20, 9),
                'S': (10, 9), 'T': (10, 9), 'K': (9, 9), 'C': (20, 9)},
        choices={'side': 4, 'turn': 3})
    ops.chosen('S', ('P', 'side', 'turn'), 'B')
    ops.product('T', 'S', 'K')
    ops.product('C', 'D', 'T', add=True)
    built = _built(ops)
    assert _taken_by(built).rows == _taken(
        numbers.reshape(10, 20, 12, order='F'))
    _right(ops, built, batch=13)


@pytest.mark.oracle
def test_a_row_of_a_row_that_was_chosen():
    """The neighbor's modes of a face in the order that the element's own
    has them: a constant takes the row, and the family that one's."""
    flux = _flux()
    ops = Operations(
        temporaries='R S T', datatype=flux.datatype, constants='P D Z',
        numbers={**flux.numbers, 'Z': np.eye(10)[::-1]}, choices={'side': 4},
        shapes={'P': (10, 20, 4), 'D': (20, 10), 'Z': (10, 10), 'B': (20, 9),
                'R': (10, 9), 'S': (10, 9), 'T': (10, 9), 'K': (9, 9),
                'C': (20, 9)})
    ops.chosen('R', ('P', 'side'), 'B')
    ops.product('S', 'Z', 'R')
    ops.product('T', 'S', 'K')
    ops.product('C', 'D', 'T', add=True)
    _right(ops, _built(ops))


@pytest.mark.oracle
def test_a_result_by_rows_in_the_order_of_whoever_reads_it():
    """What goes out through a face, its modes as the neighbor has them:
    `W = Z[turn] (X M)` behind the columns that compute `X`."""
    orders = np.stack([np.eye(10)[np.random.default_rng(n).permutation(10)]
                       for n in range(3)], axis=2)
    ops = Operations(
        temporaries='X Y', datatype=ahead.TYPES['s'], constants='D Z',
        numbers={'Z': orders, 'D': np.arange(200.0).reshape(10, 20) % 7 - 3},
        shapes={'Z': orders.shape, 'D': (10, 20), 'I': (20, 9),
                'X': (10, 9), 'Y': (10, 9), 'M': (9, 9), 'W': (10, 9)},
        choices={'turn': 3})
    ops.product('X', 'D', 'I')
    ops.product('Y', 'X', 'M')
    ops.chosen('W', ('Z', 'turn'), 'Y')
    built = ops.build('sm_90', **ahead.SLOTS)
    group = built.built._element_group
    assert group is not None and group.section.tail is not None, (
        built._group_refusal)
    taken, = group.section.tail.taken.values()
    assert taken.members == 3 and taken.rows == _taken(orders)
    _right(ops, built)


@pytest.mark.gpu
@pytest.mark.parametrize('faces', [1, 4])
def test_the_device_takes_the_rows_its_element_names(
        faces, target, cache_root, tensorforge_include):
    """In several blocks at once, the last of them not full."""
    if target.backend != 'cuda':
        pytest.skip('the lanes take rows under CUDA alone')
    subject = Subject(_flux(faces=faces).descriptions, Datatype.F32, batch=67)
    built = subject.build(target.arch, target.backend, **ahead.SLOTS)
    assert built.built._element_group.section.rows is not None
    verdict = subject.on_device(built, target, cache_root,
                                tensorforge_include)
    assert verdict.right, verdict

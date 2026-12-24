# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operator with fewer rows than what its product goes into.

The lanes hold a row each, and past the last row of a product there are
lanes that compute as well (`Options.full_lane_tails`).  The loop nest holds
its reads of memory off them, so what it adds up there is zero.  Three ways
of computing a product do not:

* A matrix path reads the operator by row and step on every lane: AMD's
  exchange chain always, NVIDIA's matrix core where the operator lies as the
  caller stores it.  Past its last row is the next column, or whatever is
  stored behind it.
* A gathered operator (`Options.ell_gather`) is not read at all.  A weight
  its rows share is a number in the code, for the lanes past them too.
* Nor is a diagonal one (`Options.identity_reduction`).  Each lane takes its
  own row of the second operand, and where that is a register image, the
  lanes past the rows have one as well.

They were taken for zeros.  The sum was added to the rows the destination has
there, `X += A Z` with ten of twelve rows, and a temporary said that it is
zero past its rows (`PromisedZeros`), so that whatever read it took those
lanes for zeros without a guard.

And where the product goes into fewer rows than the operator has, a slice
`T[0:3] = A Z`, the lanes past those have the operator's next ones, in the
loop nest as well where the operator is a register image.

Nor may the nest's read take what another product read before it: a matrix
path reads a column on every lane, and the value stood in for the one the
nest holds to the rows (`load_cse`).
"""

from __future__ import annotations

import numpy as np
import pytest

from small_lists import N, Operations
from tensorforge.common.basic_types import Datatype

ROWS, HELD = 12, 10
AMD = ('gfx90a', 'gfx942', 'gfx950', 'gfx1150', 'gfx1201', 'gfx1250',
       'gfx1251')


def _added(ops):
    """`X += A Z`: nothing is added to rows 10 and 11."""
    ops.product('X', 'A', 'Z', add=True)


def _into_its_own_operand(ops):
    ops.product('Z', 'A', 'Z', add=True)


def _under_a_condition(ops):
    ops.product('X', 'A', 'Z', add=True, when='c')


def _through_a_temporary(ops):
    """`T` is zero past the ten rows, and its reader takes it whole."""
    ops.product('T', 'A', 'Z')
    ops.product('X', 'T', 'S', add=True)


def _broadcast_from_a_temporary(ops):
    """`T`'s rows are the steps of the next product, 10 and 11 too."""
    ops.product('T', 'A', 'Z')
    ops.product('X', 'B', 'T', add=True)


def _three_rows_of_a_larger_operator(ops):
    """Past the three rows of `T` the operator has rows of its own."""
    ops.product('T', 'A', 'Z', rows=3)
    ops.product('Z', 'A', 'T', add=True)


def _into_three_rows(ops):
    """The same into a slice, which says nothing about the operator: that is
    read over all of its rows."""
    ops.product('T', 'A', 'Z', at=(0, 0, 3, N))
    ops.product('Z', 'A', 'T', add=True)


def _assigned(ops):
    """Right before as well: an assignment writes the zeros it owes."""
    ops.product('X', 'A', 'Z')


LISTS = [_added, _into_its_own_operand, _under_a_condition,
         _through_a_temporary, _broadcast_from_a_temporary,
         _three_rows_of_a_larger_operator, _into_three_rows, _assigned]


def _operations(stated, datatype=Datatype.F64, rows=(0, HELD), of=ROWS,
                **more):
    """The list over an `A` that the batch shares: its ten first rows of
    twelve, or `rows` of `of`."""
    shapes = {**{name: (of, of) for name in 'AB'}, 'S': (N, N),
              **{name: (of, N) for name in 'TXYZ'}}
    ops = Operations(flags='c', temporaries='T', shapes=shapes,
                     stored={'A': ([rows[0], 0], [rows[1], of])},
                     constants='A S', datatype=datatype, **more)
    stated(ops)
    return ops


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', AMD)
@pytest.mark.parametrize('stated', LISTS, ids=lambda f: f.__name__.strip('_'))
def test_amd_s_exchange_chain_adds_nothing_past_the_rows(stated, arch,
                                                         datatype):
    """The operator's numbers are not known: it is read where it lies."""
    assert _operations(stated, datatype).wrong(arch) == {}


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('stated', LISTS, ids=lambda f: f.__name__.strip('_'))
def test_nvidia_s_matrix_core_adds_nothing_past_the_rows(stated, arch):
    """An operator that lies as the caller stores it, in doubles: the core
    takes eight rows of it at a time, and 18 are not a multiple."""
    ops = _operations(stated, rows=(0, 18), of=20)
    assert ops.wrong(arch, tensor_cores=True, prepare_operands=False) == {}


def _one_step_added(ops):
    ops.product('X', 'A', 'Z', add=True, of=(1, 0, 1, N))


def _one_step_through_a_temporary(ops):
    ops.product('T', 'A', 'X', of=(0, 0, 1, N))
    ops.product('X', 'T', 'S', add=True)


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', [*AMD, 'sm_90', 'sm_120'])
@pytest.mark.parametrize('stated', [_one_step_added,
                                    _one_step_through_a_temporary],
                         ids=lambda f: f.__name__.strip('_'))
def test_a_read_held_to_the_rows_takes_no_value_read_on_every_lane(
        stated, arch, datatype):
    """`Y = A Z` reads the columns of `A` on every lane, in the exchange
    chain.  A sum of one step is the loop nest's, and that holds its read of
    the same column to the ten rows: rows 10 and 11 took what is stored
    behind the column."""
    def behind(ops):
        ops.product('Y', 'A', 'Z')
        stated(ops)
    assert _operations(behind, datatype).wrong(arch) == {}


def _one_a_row(columns, weight):
    """`A` with one number in each of its ten rows, all alike."""
    numbers = np.zeros((ROWS, ROWS))
    numbers[np.arange(HELD), columns[:HELD]] = weight
    return numbers


OPERATORS = {
    'gathered': _one_a_row(np.random.default_rng(3).permutation(ROWS), 1.0),
    'gathered, a number': _one_a_row(
        np.random.default_rng(3).permutation(ROWS), 2.5),
    'diagonal': _one_a_row(np.arange(ROWS), 1.0),
    'diagonal, a number': _one_a_row(np.arange(ROWS), 2.5)}


@pytest.mark.parametrize('operator', list(OPERATORS))
@pytest.mark.parametrize('arch', ['sm_80', 'sm_100', 'gfx942', 'gfx1250'])
@pytest.mark.parametrize('stated', LISTS, ids=lambda f: f.__name__.strip('_'))
def test_a_weight_the_rows_share_is_not_the_other_lanes(stated, arch,
                                                        operator):
    """`A` picks a row of `Z` for each of its ten, and none for the two that
    follow."""
    ops = _operations(stated, numbers={'A': OPERATORS[operator]})
    assert ops.wrong(arch) == {}


@pytest.mark.parametrize('rows', [(0, 10), (1, 12), (2, 9)],
                         ids=lambda r: f'{r[0]} to {r[1]}')
@pytest.mark.parametrize('arch,datatype', [
    ('sm_90', Datatype.F64), ('sm_100', Datatype.F32),
    ('gfx942', Datatype.F32), ('gfx1250', Datatype.F32)])
def test_a_lane_with_rows_of_the_product_and_others_adds_to_its_own(
        arch, datatype, rows):
    """Two or four rows a lane (`Options.lead_vectorize`): the product's may
    start or end inside a lane's vector, which is computed whole.

    One that starts ahead of the operator's first row is read from there, and
    AMD's copy of the operator comes first in the block's shared memory: one
    or two elements of the read are ahead of it.  Known, and not repaired.
    The numbers are right here, where that memory has no end.  The hardware
    gives a zero for an address out of it (CDNA 3, ISA guide 3.6.1), for all
    of a vector that is partly outside (RDNA 3, 3.3.4.1), or raises an
    exception (CDNA 5, 3.3.4.1)."""
    ops = _operations(_added, datatype, rows, alignment=16)
    wrong = ops.wrong(arch, lead_vectorize=True)
    outside = wrong.pop('shared memory', [])
    assert wrong == {}
    ahead = rows[0] % 4 if arch.startswith('gfx') else 0
    assert len(outside) == bool(ahead)
    assert all(f', {ahead} ahead of the start of the ' in said
               for said in outside)


def _read_again(ops):
    ops.product('Y', 'T', 'S')


def _added_to_and_read(ops):
    ops.product('T', 'A', 'Z', add=True, at=(0, 0, N, 2))
    ops.product('Y', 'A', 'T')


def _the_larger(ops):
    ops.maximum('Y', 'T', 'Z')


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', ['sm_90', 'sm_120', 'gfx942', 'gfx1250'])
@pytest.mark.parametrize('operator', ['loaded', 'computed'])
@pytest.mark.parametrize('read,shared', [
    (_read_again, ''), (_read_again, 'B'), (_read_again, 'S'),
    (_read_again, 'B S'), (_added_to_and_read, ''), (_the_larger, '')],
    ids=lambda v: v if isinstance(v, str) else v.__name__.strip('_'))
def test_a_slice_is_zero_past_its_rows_where_its_operand_has_more(
        read, shared, operator, arch, datatype):
    """`T[0:5] = B X`: the lanes past the slice's five rows have rows 5 to 7
    of `B`, whether it was loaded into registers, is read where it lies, one
    for the batch (`shared`), or came out of a product itself (`computed`).
    `T` has nothing in those rows."""
    ops = Operations(temporaries='T U', datatype=datatype, constants=shared)
    first = 'B'
    if operator == 'computed':
        ops.product('U', 'B', 'X')
        first = 'U'
    ops.product('T', first, 'X', at=(0, 0, 5, N))
    read(ops)
    assert ops.wrong(arch) == {}


def _seven_columns():
    """An operator of 64 rows, with numbers in 58 of each column."""
    numbers = np.random.default_rng(3).uniform(0.5, 1.5, (64, 7))
    rows, columns = np.indices(numbers.shape)
    return np.where((rows >= columns) & (rows < columns + 58), numbers, 0.0)


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('reads', ['held', 'block', 'vector'])
@pytest.mark.parametrize('prepared', [True, False],
                         ids=['interleaved', 'packed'])
def test_a_slice_is_zero_past_its_rows_where_an_operator_has_numbers(
        prepared, reads, datatype):
    """`T[0:40] = A X` with 64 rows of `A`, whose numbers are known, on 32
    lanes.  A lane has its rows of a column in one vector, and past row 40
    one of the operator's next: in the interleave of its rows
    (`Options.prepare_operands`), and in a packed column whose blocks lie
    side by side (`Options.pack_reads`)."""
    ops = Operations(temporaries='T', constants='A S', datatype=datatype,
                     numbers={'A': _seven_columns()},
                     shapes={'A': (64, 7), 'X': (7, N), 'T': (64, N),
                             'Y': (64, N)})
    ops.product('T', 'A', 'X', at=(0, 0, 40, N))
    ops.product('Y', 'T', 'S')
    assert ops.wrong(pack_reads=reads, prepare_operands=prepared) == {}


#: The cells within two of the diagonal, column by column.
BAND = [(row, column) for column in range(N)
        for row in range(max(0, column - 2), min(N, column + 3))]


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', ['sm_90', 'sm_120', 'gfx942', 'gfx1250'])
@pytest.mark.parametrize('known', [False, True], ids=['read', 'known'])
@pytest.mark.parametrize('rows', [dict(at=(0, 0, 5, N)), dict(rows=5)],
                         ids=['slice', 'window'])
def test_the_cells_an_operator_has_past_the_rows_are_not_the_product_s(
        rows, known, arch, datatype):
    """`T[0:5] = B X` with a `B` stored by its cells.  A read of it looks for
    the rows in which the pattern has one, and columns 3 to 7 have some in
    rows 5 to 7, behind the last row of the product."""
    numbers = np.zeros((N, N))
    for number, cell in enumerate(BAND):
        numbers[cell] = 0.5 + number / 64
    ops = Operations(temporaries='T', constants='B', datatype=datatype,
                     cells={'B': BAND}, numbers={'B': numbers} if known else {})
    ops.product('T', 'B', 'X', **rows)
    ops.product('Y', 'T', 'S')
    assert ops.wrong(arch) == {}

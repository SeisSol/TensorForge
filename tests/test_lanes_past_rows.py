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


def _assigned(ops):
    """Right before as well: an assignment writes the zeros it owes."""
    ops.product('X', 'A', 'Z')


LISTS = [_added, _into_its_own_operand, _under_a_condition,
         _through_a_temporary, _broadcast_from_a_temporary,
         _three_rows_of_a_larger_operator, _assigned]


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

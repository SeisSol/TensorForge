# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The square of a tensor, and a product of nothing.

`C = A A` reads one tensor in two ways.  Its rows are the lanes' as the first
operand; as the second, a packed tensor is read by its entries, and on AMD the
copy in registers that the exchange chain walks is filled so, an entry a lane.
One copy served both: the chain took the entries of a copy filled by rows, and
with the factors stated the other way round the generator gave up.

A tensor that the batch shares is stored in the order in which a matrix path
reads its first factor, unless another operation reads it as well.  The
second factor of the same product was not asked: on CDNA the square of an
operator in single precision was wrong in every value, and so was `A (A Y)`,
which is computed as `(A A) Y` where that costs less.

And a product may have nothing to compute, where its operands and what it
writes have no column, no row or no step of the sum in common.  AMD's chain
was asked to lay out a block for it all the same, and the generator gave up.
"""

from __future__ import annotations

import numpy as np
import pytest

from small_lists import N, Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.plan.descriptions import MultilinearDescr

TARGETS = ('sm_90', 'gfx90a', 'gfx942', 'gfx950', 'gfx1150', 'gfx1201',
           'gfx1250', 'gfx1251')
CELLS = [(i, j) for j in range(N) for i in range(N)
         if (3 * i + 5 * j) % 4 == 1]


def _squared(ops):
    ops.product('X', 'A', 'A')


def _added(ops):
    ops.product('X', 'A', 'A', add=True)


def _turned(ops):
    """The same square with its factors stated the other way round: the
    entries are read first."""
    ops.product('X', 'A', 'A')
    d = ops.descriptions[-1]
    ops.descriptions[-1] = MultilinearDescr(
        d.dest, d.ops[::-1], d.target[::-1], d.permute[::-1], add=d.add)


def _cubed(ops):
    """`A` by its rows alone, and by its entries alone, behind the square."""
    ops.product('T', 'A', 'A')
    ops.product('X', 'A', 'T', add=True)
    ops.product('Y', 'T', 'A')


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('arch', TARGETS)
@pytest.mark.parametrize('stated', [_squared, _added, _turned, _cubed],
                         ids=lambda f: f.__name__.strip('_'))
def test_a_packed_tensor_is_both_operands(stated, arch, datatype):
    ops = Operations(temporaries='T', cells={'A': CELLS}, datatype=datatype)
    stated(ops)
    assert ops.wrong(arch) == {}


def _regrouped(ops):
    """Computed as `(A A) Y`."""
    ops.product('T', 'A', 'Y')
    ops.product('X', 'A', 'T')


#: Where an operator is laid out for the product that reads it, by the number
#: of its rows: for a matrix path, with the rows of a lane side by side, and
#: without its zeros.
LAID_OUT = [
    *[pytest.param(N, arch, {}, id=arch) for arch in TARGETS],
    pytest.param(20, 'pvc', {'backend': 'oneapi', 'prepare_operands': True},
                 id='pvc'),
    pytest.param(N, 'sm_90', {'multi_element': 'off', 'pack_operands': 'bits'},
                 id='packed')]


@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name.lower())
@pytest.mark.parametrize('rows, arch, options', LAID_OUT)
@pytest.mark.parametrize('stated', [_squared, _regrouped],
                         ids=lambda f: f.__name__.strip('_'))
def test_an_operator_is_both_factors(stated, rows, arch, options, datatype):
    ops = Operations(temporaries='T', constants='A', datatype=datatype,
                     shapes=dict.fromkeys('ATXY', (rows, rows)),
                     numbers={'A': np.triu(np.ones((rows, rows)))}
                     if 'pack_operands' in options else None)
    stated(ops)
    assert ops.wrong(arch, **options) == {}


@pytest.mark.parametrize('squared, laid_out', [(None, True), ('Z', False),
                                               ('X', False)],
                         ids=['no square', 'beside one', 'the square'])
def test_the_explicit_vector_lays_out_what_every_operation_reads_so(
        squared, laid_out):
    """An order by slots serves whoever reads the operator as a first factor
    alone.  The host oracle does not run the explicit vector."""
    ops = Operations(constants='A', datatype=Datatype.F32,
                     shapes=dict.fromkeys('AXYZ', (16, 16)))
    if squared != 'X':
        ops.product('X', 'A', 'Y')
    if squared:
        ops.product(squared, 'A', 'A')
    ops.build('pvc', 'esimd')
    assert (ops.tensors['A'].slot_major is not None) == laid_out


#: What the operands hold, and what the product writes of `X`.
NOTHING = {
    'column': ({'B': ([0, 4], [N, N])}, (0, 0, N, 4)),
    'row': ({'A': ([4, 0], [N, N])}, (0, 0, 4, N)),
    'step': ({'A': ([0, 0], [N, 4]), 'B': ([4, 0], [N, N])}, (0, 0, N, N))}


@pytest.mark.parametrize('add', [False, True], ids=['set', 'add'])
@pytest.mark.parametrize('arch', TARGETS)
@pytest.mark.parametrize('without', list(NOTHING))
def test_a_product_of_nothing_is_zero(without, arch, add):
    """`X = A B` writes zeros and `X += A B` leaves `X` as it was."""
    stored, at = NOTHING[without]
    for constants in ('', 'A'):
        for datatype in (Datatype.F64, Datatype.F32):
            ops = Operations(stored=stored, constants=constants,
                             datatype=datatype)
            ops.product('X', 'A', 'B', at=at, add=add)
            assert ops.wrong(arch) == {}

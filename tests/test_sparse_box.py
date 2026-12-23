# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A sparse factor that has nothing in its first rows, or in its first columns.

Its box begins at its first entry, and two ways to count meet where an entry
is read by an index of a loop: the tensor's own rows, which is what the index
is and what the tensor answers for (`Tensor.value`, `Tensor.linear_index`),
and the rows of the box, which the search for its entries runs over
(`Symbol.encode_values`).  The two agree for a box from row 0 on.  For any
other, the entries were looked for in rows that hold none, or others:
SeisSol's anelastic update picks quantities 9 to 14 of 15 by such a factor,
and most of what it picked was zero.

The same holds for the rows a lane block can be at (`Symbol._lead_rows`): a
window that begins at row 9 and fits into one block is read from its first
row on, so the block ends at row 40 and not at row 31.
"""

from __future__ import annotations

import contextlib
import io
import itertools

import numpy as np
import pytest

from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.generators.descriptions import (ElementwiseDescr,
                                                 MultilinearDescr)
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

#: Rows, more than the 32 lanes by 9.
M, K, N = 41, 9, 5


def _dense(shape, alias):
    return Tensor(list(shape), Addressing.STRIDED, alias=alias,
                  datatype=Datatype.F64)


def _factor(row, column, rows, residence):
    """41 x 9 with its first entry at `row`, `column`: two diagonals, a
    column of `rows` entries, and two in the second lane block."""
    mask = np.zeros((M, K), dtype=bool, order='F')
    for i in range(K - column):
        mask[row + i, column + i] = mask[row + i + 1, column + i] = True
    mask[row:row + rows, column + 2] = True
    mask[37:39, column + 1] = True
    entries = np.argwhere(mask)
    data = None
    if residence is Residence.CODE:
        data = np.where(mask, 1 + np.arange(M * K).reshape((M, K), order='F')
                        / 7, 0.0)
    return Tensor([M, K], Addressing.NONE,
                  BoundingBox([int(i) for i in entries.min(axis=0)],
                              [int(i) + 1 for i in entries.max(axis=0)]),
                  alias='S', datatype=Datatype.F64, spp=MaskSPP(mask),
                  data=data, residence=residence)


def _product(factor):
    """`C[i,j] = S[i,k] B[k,j]`: the factor's rows are the lanes'."""
    b, c = _dense([K, N], 'B'), _dense([M, N], 'C')
    descr = MultilinearDescr(SubTensor(c), [SubTensor(factor), SubTensor(b)],
                             [[0, -1], [-1, 1]], [[0, 1], [0, 1]])
    return descr, [factor, b], c, 'ik,kj->ij'


def _pointwise(factor):
    """`C[i,k] = S[i,k] B[i,k]`: its columns are a loop's."""
    b, c = _dense([M, K], 'B'), _dense([M, K], 'C')
    box = factor.bbox
    descr = ElementwiseDescr(Operation.MUL, SubTensor(c, box),
                             [SubTensor(factor), SubTensor(b, box)])
    return descr, [factor, b], c, 'ik,ik->ik'


def _values(tensor, seed):
    """The numbers the oracle finds in the tensor's memory, or in the code."""
    out = np.zeros(tensor.shape)
    for cell in itertools.product(*map(range, tensor.shape)):
        if tensor.residence is Residence.CODE:
            out[cell] = tensor.value(cell) or 0.0
            continue
        at = (np.ravel_multi_index(cell, tensor.shape, order='F')
              if tensor.is_dense() else tensor.linear_index(cell))
        if at is not None:
            out[cell] = seed.read(tensor.name, int(at))
    return out


@pytest.mark.parametrize('residence', [Residence.MEMORY, Residence.CODE],
                         ids=['memory', 'code'])
@pytest.mark.parametrize('operation', [_product, _pointwise],
                         ids=['product', 'pointwise'])
@pytest.mark.parametrize('rows', [30, 32])
@pytest.mark.parametrize('row,column', [(0, 0), (9, 0), (0, 3), (9, 3)])
def test_the_entries_are_found_in_the_rows_and_columns_they_are_in(
        row, column, rows, operation, residence):
    descr, factors, dest, spec = operation(
        _factor(row, column, rows, residence))
    gen = Generator([descr], Context(arch='sm_86', backend='cuda',
                                     fp_type=Datatype.F64))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(gen.get_kernel(), lanes, seed=5,
                                    globals_only=True, mults=mults)
    seed = kernel_eval.Slot(5)
    want = np.einsum(spec, *(_values(t, seed) for t in factors))
    got = np.array([mem.get((dest.name, i), np.nan)
                    for i in range(want.size)]).reshape(want.shape, order='F')
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)

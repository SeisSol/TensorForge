# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A product over a window of rows, written into a destination of more rows.

The lanes take the rows in blocks, and a window may begin or end inside of
one.  The multiplication computes such a block on every lane
(`Options.full_lane_tails`), and `MultilinearEpilogue` writes the whole box of
the destination from what it accumulated.  Two things have to hold there.  A
block the window only reaches into is read all the same: rows 8 to 31 of a
window `8:56` are in the block from row 0, which the window does not hold.
And what the lanes beside the window came to stays out of the destination:
they hold rows of an operand that has more of them than the window, or of an
operator read whole.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

#: Rows of the destination, the last row of every window, its columns, the
#: columns of the operators, and the products of a list.
ROWS, END, N, K, FACES = 64, 56, 9, 12, 4
SEED = 7


def _tensor(shape, alias, addressing=Addressing.STRIDED, is_tmp=False):
    return Tensor(list(shape), addressing, alias=alias, is_tmp=is_tmp,
                  datatype=Datatype.F64)


def _product(dest, left, right, add=False, first=0):
    """`dest (+)= left[first:56] right`, or of all rows where `first` is
    None."""
    window = (None if first is None
              else BoundingBox([first, 0], [END, left.shape[1]]))
    return MultilinearDescr(SubTensor(dest),
                            [SubTensor(left, window), SubTensor(right)],
                            [[0, -1], [-1, 1]], [[0, 1], [0, 1]], add=add)


def _shape(name):
    """Four products summed into `R`, `64 x 9`.

    `past`: `T[0:56] C`, `T` of 64 rows, whose image holds rows 56..63 in the
    lanes past the window.  `before`: `T[8:56] C`, whose image holds rows
    0..7 in the lanes before it.  `operator`: `A[8:56] B`, `A` read from
    global memory, whole where it can be.  `chained`: `(T[0:56] C) D` behind a
    `T C` of all 64 rows, whose first product leaves in the lanes past its 56
    rows what `past` has there."""
    b = _tensor([K, N], 'B')
    r = _tensor([ROWS, N], 'R')
    out = []
    if name == 'operator':
        for f in range(FACES):
            a = _tensor([END, K], f'A{f}', Addressing.NONE)
            out.append(_product(r, a, b, add=f > 0, first=8))
        return out
    t = _tensor([END if name == 'before' else ROWS, N], 'T', is_tmp=True)
    u = _tensor([END, N], 'U', is_tmp=True)
    for f in range(FACES):
        a = _tensor([t.shape[0], K], f'A{f}', Addressing.NONE)
        c = _tensor([N, N], f'C{f}')
        out.append(_product(t, a, b, first=None))
        if name == 'chained':
            d = _tensor([N, N], f'D{f}')
            if f == 0:
                out.append(_product(r, t, c, first=None))
            out += [_product(u, t, c), _product(r, u, d, add=True)]
        else:
            out.append(_product(r, t, c, add=f > 0,
                                first=8 if name == 'before' else 0))
    return out


def _expected(descrs):
    seed, arrays = kernel_eval.Slot(SEED), {}
    for tensor in (v.tensor for d in descrs for v in (d.dest, *d.ops)):
        if tensor.alias not in arrays:
            size = int(np.prod(tensor.shape))
            arrays[tensor.alias] = np.array(
                [0.0 if tensor.is_tmp else seed.read(tensor.name, i)
                 for i in range(size)]).reshape(tensor.shape, order='F')
    for d in descrs:
        left, right = d.ops
        first, end = left.bbox.lower()[0], left.bbox.upper()[0]
        out = np.zeros(d.dest.tensor.shape)
        out[first:end] = (arrays[left.tensor.alias][first:end]
                          @ arrays[right.tensor.alias])
        alias = d.dest.tensor.alias
        arrays[alias] = arrays[alias] + out if d.add else out
    return arrays['R']


@pytest.mark.parametrize('merged', [False, True], ids=['written out', 'merged'])
@pytest.mark.parametrize('shape', ['past', 'before', 'operator', 'chained'])
def test_the_rows_of_the_window_arrive_and_no_others(shape, merged):
    descrs = _shape(shape)
    gen = Generator(descrs, Context(
        arch='sm_86', backend='cuda', fp_type=Datatype.F64,
        options=Options(merge_variants=merged)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(gen.get_kernel(), lanes, seed=SEED,
                                    globals_only=True, mults=mults)
    want = _expected(descrs)
    name = descrs[-1].dest.tensor.name
    got = np.array([mem.get((name, i), np.nan)
                    for i in range(want.size)]).reshape(want.shape, order='F')
    wrong = np.argwhere(~np.isclose(got, want, rtol=1e-12, atol=1e-12))
    assert not len(wrong), f'rows {sorted(set(wrong[:, 0].tolist()))}'

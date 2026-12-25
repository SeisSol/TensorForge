# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""As `dense_copies_windows`, in double precision and on eight lanes an element:
each reads the copy in six rounds, and the last one holds a single row.

``D[:, :] = S[:, 0:13] B[0:13]``, ``D[2:39, :] += S[2:39, 5:20] F[5:20]``.
The lanes run along the rows of ``S``, whose entries lie in up to four runs a
column.  On CUDA both read one dense copy, a table of the file over the box of
the two windows, and not the caller's storage (`Options.dense_copies`):
a lane multiplies by zero where there is no entry instead of looking for one.
"""

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr

NAME = "dense_copies_narrow_f64"
DTYPE = Datatype.F64
BATCH = 37
TOL = (1e-12, 1e-12)
OPTIONS = {"lanes_per_mult": 8}
OUTPUT = "D"
M, K, N = 41, 20, 4


def _mask():
    """Up to four runs of rows a column, more entries in a row than a lane
    gathers, and the storage's first and last one."""
    mask = np.zeros((M, K), dtype=bool, order="F")
    for c in range(K):
        for start, length in ((c, 3), (c + 5, 9), (2 * c + 16, 6)):
            mask[start:start + length, c] = True
    mask[M - 2:, K - 1] = True
    return mask


MASK = _mask()
VALUES = np.where(MASK, np.random.default_rng(17).uniform(0.5, 1.5, (M, K)), 0.0)
INPUT_TRANSFORM = {"S": lambda x: np.broadcast_to(VALUES, x.shape)}


def _own(alias, rows):
    return Tensor([rows, N], Addressing.STRIDED, BoundingBox([0, 0], [rows, N]),
                  alias=alias, datatype=DTYPE)


def descr_list():
    s = Tensor([M, K], Addressing.NONE, BoundingBox([0, 0], [M, K]), alias="S",
               datatype=DTYPE, spp=MaskSPP(MASK), data=VALUES.copy())
    b, f, d = _own("B", K), _own("F", K), _own("D", M)
    return [
        GemmDescr(False, False, SubTensor(s, BoundingBox([0, 0], [M, 13])),
                  SubTensor(b, BoundingBox([0, 0], [13, N])),
                  SubTensor(d, BoundingBox([0, 0], [M, N])), alpha=1.0, beta=0.0),
        GemmDescr(False, False, SubTensor(s, BoundingBox([2, 5], [39, K])),
                  SubTensor(f, BoundingBox([5, 0], [K, N])),
                  SubTensor(d, BoundingBox([2, 0], [39, N])), alpha=1.0, beta=1.0),
    ]


def reference(inputs, dest_in):
    out = np.einsum("ik,bkj->bij", VALUES[:, :13], inputs["B"][:, :13, :])
    out[:, 2:39, :] += np.einsum("ik,bkj->bij", VALUES[2:39, 5:],
                                 inputs["F"][:, 5:, :])
    return out

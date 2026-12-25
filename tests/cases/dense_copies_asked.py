# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operator stored sparse with a few entries a row, as SeisSol's changes of
basis have them, read from a dense copy on every target that reads one.

``D[3:38, :] = S[3:38, :] B``.  Only CUDA makes such a copy unasked
(`Options.dense_copies`), and there a lane gathers the entries of its row from
tables of its own instead.  Where no lane reads another's register by an index
of its own, as under SYCL, all lanes go through all columns of the copy.  It
begins at row 3, with lanes ahead of it that have no number there.
"""

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr

NAME = "dense_copies_asked"
DTYPE = Datatype.F32
BATCH = 37
TOL = (1e-5, 1e-5)
OPTIONS = {"dense_copies": "on"}
OUTPUT = "D"
M, K, N = 41, 20, 4
FIRST, END = 3, 38


def _mask():
    """Up to three entries a row, and rows without one."""
    mask = np.zeros((M, K), dtype=bool, order="F")
    for r in range(M):
        for c in (r // 2, r // 2 + 7, 3 * r):
            mask[r, c % K] = r % 11 != 6
    return mask


MASK = _mask()
VALUES = np.where(MASK, np.random.default_rng(17).uniform(0.5, 1.5, (M, K)), 0.0)
INPUT_TRANSFORM = {"S": lambda x: np.broadcast_to(VALUES, x.shape)}


def descr_list():
    s = Tensor([M, K], Addressing.NONE, BoundingBox([0, 0], [M, K]), alias="S",
               datatype=DTYPE, spp=MaskSPP(MASK), data=VALUES.copy())
    b = Tensor([K, N], Addressing.STRIDED, BoundingBox([0, 0], [K, N]),
               alias="B", datatype=DTYPE)
    d = Tensor([M, N], Addressing.STRIDED, BoundingBox([0, 0], [M, N]),
               alias="D", datatype=DTYPE)
    return [
        GemmDescr(False, False, SubTensor(s, BoundingBox([FIRST, 0], [END, K])),
                  SubTensor(b, BoundingBox([0, 0], [K, N])),
                  SubTensor(d, BoundingBox([FIRST, 0], [END, N])),
                  alpha=1.0, beta=0.0),
    ]


def reference(inputs, dest_in):
    out = np.zeros_like(dest_in)
    out[:, FIRST:END, :] = np.einsum("ik,bkj->bij", VALUES[FIRST:END],
                                     inputs["B"])
    return out

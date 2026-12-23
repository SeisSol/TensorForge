# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""``M = A B``, then ``C = M[8:40, :] E``, with ``M`` in global memory.

With 32 lanes the first product stores the rows ``l`` and ``l + 32`` of ``M``
in lane ``l``, and the second one reads row ``l + 8`` in it, which another lane
has stored.  Every lane has made its stores before any makes its read, as long
as the two stand in that order -- and nothing but a barrier keeps them in it.
To one lane the rows it stores and the row it reads are never the same, so the
compiler may take the read first; it then finds what the caller left in ``M``.
ptxas did (CUDA 12.4, sm_86): without a barrier ``C`` is another product's.

SeisSol's poroelastic space-time predictor is a chain of these: the rows of
one degree are stored and read, 8 or 16 lanes on, for the degree below.
`test_memory_ordering` has the barrier in the generated source.
"""

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr

NAME = "slicing_rows_read_further_on"
#: `M` and `C` are both sinks; the reference describes `C`.
OUTPUT = "C"
DTYPE = Datatype.F32
BATCH = 8
TOL = (1e-4, 1e-4)

M, N, K = 64, 9, 9
#: The rows of `M` that are read: how many, and the first.
ROWS, READ = 32, 8


def _t(shape, alias):
    return Tensor(shape, Addressing.PTR_BASED,
                  BoundingBox([0] * len(shape), list(shape)),
                  alias=alias, datatype=DTYPE)


def descr_list():
    m = _t([M, N], "M")
    return [
        GemmDescr(False, False, a=SubTensor(_t([M, K], "A")),
                  b=SubTensor(_t([K, N], "B")), c=SubTensor(m)),
        GemmDescr(False, False,
                  a=SubTensor(m, BoundingBox([0, 0], [ROWS, N]), [READ, 0],
                              sliced=True),
                  b=SubTensor(_t([N, N], "E")), c=SubTensor(_t([ROWS, N], "C"))),
    ]


def reference(inputs, dest_in):
    stored = np.einsum("bik,bkj->bij", inputs["A"], inputs["B"])
    return np.einsum("bik,bkj->bij", stored[:, READ:READ + ROWS], inputs["E"])

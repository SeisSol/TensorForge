# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel does not depend on whose integers describe it.

yateto counts with numpy, and numpy's integers are not `int`: they print
their type from numpy 2 on, and whoever asks for an `int` is told no.
`count_nonzero` returns an `int` up to numpy 2.2 and one of numpy's own from
2.3 on.  So the same description gave a kernel another name, and an operand
in packed storage another text, with another numpy.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import ListSPP, MaskSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

ROWS, K, COLS = 16, 16, 6
BAND = np.asfortranarray(
    np.abs(np.arange(K)[:, None] - np.arange(COLS)[None]) <= 1)
PATTERNS = {
    'mask': lambda: MaskSPP(BAND),
    'list': lambda: ListSPP([tuple(at) for at in np.argwhere(BAND)],
                            BAND.shape),
    'dense': lambda: None}


def _product(whole, pattern):
    """`C[2:14, :] = A[2:14, :] B`, `B` stored by `pattern`, every number of
    the description a `whole` one."""
    def tensor(alias, *shape, spp=None):
        shape = [whole(extent) for extent in shape]
        return Tensor(shape, Addressing.STRIDED,
                      BoundingBox([whole(0)] * len(shape), shape),
                      alias=alias, datatype=Datatype.F32, spp=spp)

    def window(tensor, columns):
        return SubTensor(tensor, BoundingBox([whole(0), whole(0)],
                                             [whole(12), whole(columns)]),
                         [whole(2), whole(0)])

    return MultilinearDescr(
        window(tensor('C', ROWS, COLS), COLS),
        [window(tensor('A', ROWS, K), K),
         SubTensor(tensor('B', K, COLS, spp=PATTERNS[pattern]()))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])


@pytest.mark.parametrize('pattern', sorted(PATTERNS))
@pytest.mark.parametrize('arch,backend', [
    ('sm_86', 'cuda'), ('gfx90a', 'hip'), ('pvc', 'oneapi')])
def test_numpy_s_integers_give_the_same_kernel(arch, backend, pattern,
                                               monkeypatch):
    counted = np.count_nonzero

    def text(whole):
        monkeypatch.setattr(np, 'count_nonzero',
                            lambda *args: whole(counted(*args)))
        gen = Generator([_product(whole, pattern)],
                        Context(arch=arch, backend=backend,
                                fp_type=Datatype.F32, options=Options()))
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate()
        return gen.get_kernel()

    plain = text(int)
    assert text(np.int64) == plain
    assert 'np.int' not in plain


@pytest.mark.parametrize('pattern', ['mask', 'list'])
def test_a_pattern_answers_in_python_s(pattern):
    spp = PATTERNS[pattern]()
    assert type(spp.count_nz()) is int and spp.count_nz() == BAND.sum()
    at = np.argwhere(BAND)[-1]
    assert type(spp.linear_index(tuple(at))) is int
    assert spp.is_nz(tuple(at)) is True and spp.is_nz((K - 1, 0)) is False
    assert spp.linear_index((K - 1, 0)) is None


def test_a_shape_is_whole_numbers():
    """Python's as well, and not rounded to one: an extent that is no integer
    is a fault of the caller's."""
    shape, = Tensor([np.int64(2)], Addressing.STRIDED).shape
    assert type(shape) is int and shape == 2
    with pytest.raises(TypeError):
        BoundingBox([0], [2.5])
    with pytest.raises(TypeError):
        Tensor([2.5], Addressing.STRIDED)

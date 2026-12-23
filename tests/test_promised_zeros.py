# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a multiplication's register image holds past its rows, said to the
passes (`compute.promise.PromisedZeros`, `IRBuilder.promise_zero`).

A result of ten rows on sixteen lanes holds lanes 10..15 of its slot all the
same.  A multiplication without an epilogue computes them, from the zeros its
operands read there, and says so: a statement per slot that emits nothing,
under the lanes past the rows.  The forward pass reads it as a store of the
zero (`test_forward.py`); here: that it is said, only where it holds, that it
is gone by the time the body reaches the emitter, and that a kernel in which
the operands' zeros are the only ground for it computes what NumPy does.
"""

from __future__ import annotations

import contextlib
import io

import pytest

from small_lists import Operations
from tensorforge.backend import pir
from tensorforge.backend.instructions import abstract_instruction
from tensorforge.backend.pir.core import Op, walk_stmts
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

F32, F64 = Datatype.F32, Datatype.F64
GEMM = dict(target=[[0, -1], [-1, 1]], permute=[[0, 1], [0, 1]])
TARGETS = [('cuda', 'sm_86'), ('hip', 'gfx942'), ('hip', 'gfx1250'),
           ('hip', 'gfx1251')]


def _t(shape, alias, is_tmp=False, addressing=Addressing.STRIDED,
       datatype=F32):
    return Tensor(list(shape), addressing,
                  BoundingBox([0] * len(shape), list(shape)), alias=alias,
                  is_tmp=is_tmp, datatype=datatype)


def _chain(operator=Addressing.STRIDED, datatype=F32):
    """`T = A B` with ten rows, read as the operand of `D = T C`: `T` is
    left in registers."""
    t = _t([10, 6], 'T', is_tmp=True, datatype=datatype)
    a = _t([10, 5], 'A', addressing=operator, datatype=datatype)
    return [
        MultilinearDescr(dest=SubTensor(t),
                         ops=[SubTensor(a),
                              SubTensor(_t([5, 6], 'B', datatype=datatype))],
                         **GEMM),
        MultilinearDescr(dest=SubTensor(_t([10, 4], 'D', datatype=datatype)),
                         ops=[SubTensor(t),
                              SubTensor(_t([6, 4], 'C', datatype=datatype))],
                         **GEMM),
    ]


def _slices():
    """`T = A B` with twenty rows, `U = T[0:10] C`, which reads ten of them,
    then `V = U E` and `W = V F`."""
    t = _t([20, 6], 'T', is_tmp=True)
    u = _t([10, 4], 'U', is_tmp=True)
    v = _t([10, 3], 'V', is_tmp=True)
    return [
        MultilinearDescr(dest=SubTensor(t),
                         ops=[SubTensor(_t([20, 5], 'A')),
                              SubTensor(_t([5, 6], 'B'))], **GEMM),
        MultilinearDescr(dest=SubTensor(u),
                         ops=[SubTensor(t, BoundingBox([0, 0], [10, 6])),
                              SubTensor(_t([6, 4], 'C'))], **GEMM),
        MultilinearDescr(dest=SubTensor(v),
                         ops=[SubTensor(u), SubTensor(_t([4, 3], 'E'))],
                         **GEMM),
        MultilinearDescr(dest=SubTensor(_t([10, 2], 'W')),
                         ops=[SubTensor(v), SubTensor(_t([3, 2], 'F'))],
                         **GEMM),
    ]


def _bodies(monkeypatch, backend, arch, descrs=None, datatype=F32):
    """The bodies the pipeline was handed and what it made of them."""
    seen = []
    real = pir.optimize

    def spy(body, *args, **kwargs):
        out = real(body, *args, **kwargs)
        seen.append((body, out))
        return out
    monkeypatch.setattr(abstract_instruction.pir, 'optimize', spy)
    # Without shards: a section that may hold them is placed and built a
    # second time with them (`Generator._place_section`), and every body
    # would be seen twice.
    gen = Generator(descrs or _chain(),
                    Context(arch=arch, backend=backend, fp_type=datatype,
                            options=Options(preload_shards=False)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return seen, gen.get_kernel()


def _promises(body):
    return [s for s in walk_stmts(body)
            if s.op == Op.MARK and s.attr('mark') == 'zeros']


def _said(seen):
    """The statements said of each image, by image."""
    images = {}
    for body, _ in seen:
        for s in _promises(body):
            images.setdefault(id(s.args[0]), []).append(s)
    return images


@pytest.mark.parametrize('backend,arch', TARGETS)
def test_a_result_of_fewer_rows_than_lanes_says_the_rest_are_zero(
        monkeypatch, backend, arch):
    """The slot of `T`'s image says that its lanes past row 10 hold a zero
    -- one statement a column, under the lanes' condition.  `D`'s is
    written by an epilogue, which keeps to the rows: past them the image
    holds the zeros it is declared with, and nothing needs saying."""
    seen, _ = _bodies(monkeypatch, backend, arch)
    images = _said(seen)
    assert all(s.predicate is not None for v in images.values() for s in v)
    assert sorted(len(v) for v in images.values()) == [6]


@pytest.mark.parametrize('backend,arch', TARGETS)
def test_an_operand_read_through_a_window_reads_zero_past_it(
        monkeypatch, backend, arch):
    """`U` reads rows 0..9 of `T` where `T`'s multiplication stored it, a
    read held to the window (`LeadIndex.valid`) though rows 10..19 follow in
    the buffer: what `U` computes past the rows is a zero, and `U` says so.
    So does `V`, which reads `U` where it was stored, and `T`, which reads
    `A` from memory."""
    seen, _ = _bodies(monkeypatch, backend, arch, _slices())
    assert sorted(len(v) for v in _said(seen).values()) == [3, 4, 6]


@pytest.mark.parametrize('arch,datatype,said', [
    ('gfx942', F64, []), ('gfx942', F32, [6]), ('gfx1250', F32, []),
    ('gfx1251', F64, [])])
def test_what_a_matrix_path_computes_past_its_rows_is_not_promised(
        monkeypatch, arch, datatype, said):
    """AMD's exchange chain reads the batch's `A` by row and step on every
    lane, and what lies past its ten rows is its next column: `T` holds a sum
    of those there, and nothing is said of it.  In single precision on gfx942
    the host stores `A` in the chain's own order, which has zeros in those
    cells."""
    descrs = _chain(Addressing.NONE, datatype)
    seen, _ = _bodies(monkeypatch, 'hip', arch, descrs, datatype)
    assert sorted(len(v) for v in _said(seen).values()) == said


@pytest.mark.parametrize('datatype', [F32, F64])
def test_the_nest_s_reads_of_the_batch_s_operator_are_held_to_its_rows(
        monkeypatch, datatype):
    descrs = _chain(Addressing.NONE, datatype)
    seen, _ = _bodies(monkeypatch, 'cuda', 'sm_86', descrs, datatype)
    assert sorted(len(v) for v in _said(seen).values()) == [6]


@pytest.mark.parametrize('backend,arch', TARGETS)
def test_the_promise_is_gone_before_the_emitter(monkeypatch, backend, arch):
    seen, kernel = _bodies(monkeypatch, backend, arch)
    assert not [s for _, out in seen for s in _promises(out)]
    assert '0 past' not in kernel.split('// operations:')[0]


# -- what a kernel makes of the zeros ----------------------------------------- #

def _a_product(ops):
    ops.product('T', 'Z', 'R', rows=2)
    ops.product('Y', 'T', 'S')


def _a_sum(ops):
    ops.product('T', 'Z', 'R', rows=2)
    ops.product('Y', 'T', 'S', add=True)


def _a_product_of_a_product(ops):
    ops.product('T', 'Z', 'R', rows=2)
    ops.product('U', 'T', 'R')
    ops.product('Y', 'U', 'S')


def _a_maximum(ops):
    ops.product('T', 'Z', 'R', rows=2)
    ops.maximum('Y', 'T', 'X')


def _under_a_condition(ops):
    ops.product('T', 'Z', 'R', rows=2, when='c')
    ops.product('Y', 'T', 'S', when='c')


@pytest.mark.parametrize('arch,backend', [
    ('sm_90', 'cuda'), ('sm_120', 'cuda'), ('gfx942', 'hip'),
    ('gfx1250', 'hip')])
@pytest.mark.parametrize('datatype', [Datatype.F64, Datatype.F32],
                         ids=lambda t: t.name)
@pytest.mark.parametrize('read', [
    _a_product, _a_sum, _a_product_of_a_product, _a_maximum,
    _under_a_condition], ids=lambda f: f.__name__.lstrip('_'))
def test_the_rows_past_two_of_an_operand_are_zero(read, datatype, arch,
                                                  backend):
    """`Z = B X`, then `T` from the first two rows of `Z`, and an operation
    that reads `T` on every lane.  `T`'s multiplication computes rows 2..7
    from the zeros it reads there and promises zeros; `Z`'s image holds
    numbers in those lanes, and the operand read from it has to give the
    zeros as long as the promise stands."""
    ops = Operations(flags='c', temporaries='T U Z', datatype=datatype)
    ops.product('Z', 'B', 'X')
    read(ops)
    assert not ops.wrong(arch, backend=backend)

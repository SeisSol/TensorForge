# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a vendor path can read, and what it leaves to the nest.

Every vendor path is written for ``C[m,n] += A[m,k] B[k,n]``: one contraction
axis, read across the lanes from `B`, and the lead the only output axis on
`A`.  SeisSol's viscoelastic coupling ``Iane[i,k,p] E[k,p,q]`` contracts over
two axes, flattened into one, of which `B` spread only the first over the
lanes; the AMD paths computed it wrong on gfx942 and gfx1150 alike while the
nest -- which CUDA took for it -- was right.  The nest takes it now.  The
memory update ``dQane(1)[i,j,m] += dQane(0)[i,j,n] W[n,m]``, whose first
operand carries an output axis `A(i, k)` has no place for, was the nest's
already; it stays a guard.  The products around them keep their paths.

The rows are walked a slot at a time, one row a lane, and the slots counted by
the number of rows.  A window that starts inside a slot may touch one more:
SeisSol's derivative at order 6 reads the rows 1 to 32 over 32 lanes, and lost
the last of them on gfx90a and gfx942.  The nest takes such a window too.

The steps of the contraction are read a block of lanes at a time as well, and
counted from the block the first of them lies in, not from the first block.
"""

from __future__ import annotations

import contextlib
import copy
import io
import re

import pytest

import seissol_suite as suite
from tensorforge.backend.instructions.compute.multilinear import (
    MultilinearInstruction)
from tensorforge.backend.instructions.compute.primitives import amd
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig

SYSTEM = 'viscoelastic-linearckanelastic'
CONFIG = 'viscoelastic-linearckanelastic-o6-s'


def _name(ref):
    return ref.get('name') if isinstance(ref, dict) else str(ref)


def _cut(kernel, keep):
    """The kernel's description with the operations `keep(result, args)`
    selects, in their order."""
    d = copy.deepcopy(suite.description(SYSTEM, CONFIG, kernel))
    d['operations'] = [op for op in d['operations']
                       if keep(_name(op['result']),
                               [_name(a) for a in op.get('args', [])])]
    return d


def _built(description, arch='gfx942'):
    descrs = DescriptionReader(None, {}).read(description)[0]
    ctx = Context(arch=arch, backend='hip', fp_type=Datatype.F32,
                  options=Options())
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen.get_kernel()


def _vendor_calls(src):
    """What the vendor paths write; on gfx9 the fused DPP FMAs stand in blocks
    of assembly (`amd.dpp_block`)."""
    return len(re.findall(r'fmacdpp|v_fmac_f(?:32|64)_dpp|mfma|movdpp', src))


def test_two_contraction_axes_take_the_nest():
    coupling = _cut('gpu_fluxLocalAll',
                    lambda res, args: res == '_tmp16'
                    or (res == 'Q' and '_tmp16' in args))
    assert _vendor_calls(_built(coupling)) == 0


def test_an_output_axis_on_the_first_operand_stays_with_the_nest():
    update = _cut('gpu_derivative',
                  lambda res, args: res == 'dQane(1)' and 'W' in args)
    assert _vendor_calls(_built(update)) == 0


def test_a_plain_product_keeps_its_path():
    """The first face's products of the same kernel, ``fMrT(0) I`` and
    ``rDivM(0) _tmp0``: one contraction axis each, the lead the first
    operand's only output axis."""
    face = _cut('gpu_fluxLocalAll',
                lambda res, args: res in ('_tmp0', '_tmp1'))
    assert _vendor_calls(_built(face)) > 0


@pytest.fixture
def taken(monkeypatch):
    """The rows of each product of a kernel over 32 lanes, and whether a
    vendor path writes it: asked of the instruction, since the nest
    broadcasts by the same instructions."""
    test = MultilinearInstruction._nonleading_dim_test
    answers = []

    def told(self, writer):
        answers.append((self._ns[0], bool(test(self, writer))))
        return answers[-1][1]

    monkeypatch.setattr(MultilinearInstruction, '_nonleading_dim_test', told)

    def of(descrs, arch, fp_type):
        answers.clear()
        gen = Generator(descrs, Context(arch=arch, backend='hip',
                                        fp_type=fp_type, options=Options()),
                        lanes=LaneConfig(32, 56, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate()
        return list(answers)

    return of


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150'])
@pytest.mark.parametrize('first,end,vendor', [
    (0, 32, True), (1, 32, True), (1, 54, True), (33, 56, True),
    (1, 33, False), (9, 41, False), (31, 33, False)])
def test_a_window_that_touches_a_slot_more_than_its_rows_fill_takes_the_nest(
        arch, first, end, vendor, taken):
    """32 rows fill one slot of 32 lanes and touch two unless they start on
    the first lane.  One that fits, wherever it starts, keeps its path.  The
    product before it writes all rows and holds each to its lane: by itself,
    a window would start on the first."""
    def tensor(alias, *shape):
        return Tensor(list(shape), Addressing.STRIDED, alias=alias,
                      datatype=Datatype.F32)

    def product(dest, left, right):
        return MultilinearDescr(dest, [left, SubTensor(right)],
                                [[0, -1], [-1, 1]], [[0, 1], [0, 1]])

    rows, held = BoundingBox([first, 0], [end, 9]), tensor('D', 56, 9)
    answers = taken(
        [product(SubTensor(held), SubTensor(tensor('A', 56, 9)),
                 tensor('B', 9, 9)),
         product(SubTensor(tensor('T', 56, 9), rows), SubTensor(held, rows),
                 tensor('S', 9, 9))], arch, Datatype.F32)
    assert answers == [((0, 56), True), ((first, end), vendor)]


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942'])
def test_the_rows_1_to_32_of_seissol_s_derivative_take_the_nest(arch, taken):
    """The elastic derivative at order 6 multiplies the first derivative's
    rows 1 to 32, 1 to 33 and 1 to 34 for the second."""
    derivative = suite.description(
        'elastic-linearck', 'elastic-linearck-o6-d', 'gpu_derivative')
    answers = taken(DescriptionReader(None, {}).read(derivative)[0], arch,
                    Datatype.F64)
    assert ((1, 33), False) in answers and ((1, 33), True) not in answers
    assert ((1, 34), True) in answers and ((1, 35), True) in answers


@pytest.fixture
def places(monkeypatch):
    """The steps of each contraction a vendor path writes, and where the
    path counts them from, in the lanes it has."""
    write, matmul = MultilinearInstruction._nonleading_dim_test, amd.matmul
    steps, counted = [], []

    def told(self, writer):
        steps.append(self._ks[0])
        return write(self, writer)

    def spied(writer, ops, ctx, span):
        counted.append((steps[-1], ops.kx, ops.threads * ops.lead_width))
        return matmul(writer, ops, ctx, span)

    monkeypatch.setattr(MultilinearInstruction, '_nonleading_dim_test', told)
    monkeypatch.setattr(amd, 'matmul', spied)

    def of(descrs, arch, fp_type, lanes=None):
        counted.clear()
        gen = Generator(descrs, Context(arch=arch, backend='hip',
                                        fp_type=fp_type, options=Options()),
                        lanes=lanes)
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate()
        return list(counted)

    return of


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150'])
@pytest.mark.parametrize('lanes,first,end', [
    (8, 0, 4), (8, 5, 9), (8, 9, 13), (4, 10, 13), (1, 1, 3)])
def test_the_steps_are_counted_from_the_block_the_first_one_lies_in(
        arch, lanes, first, end, places):
    """`B` is read a block of lanes at a time from the block that holds the
    first step.  The step itself is its place there only in the first."""
    def window(alias, rows, columns, box):
        return SubTensor(Tensor([rows, columns], Addressing.STRIDED,
                                BoundingBox(*box), alias=alias,
                                datatype=Datatype.F32))

    product = MultilinearDescr(
        window('C', lanes, 9, ([0, 0], [lanes, 9])),
        [window('A', lanes, 16, ([0, first], [lanes, end])),
         window('B', 16, 9, ([first, 0], [end, 9]))],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])
    seen = places([product], arch, Datatype.F32, LaneConfig(lanes, lanes, 1))
    assert set(seen) == {((first, end), first % lanes, lanes)}


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150'])
def test_seissol_s_poroelastic_volume_counts_from_its_block(arch, places):
    """At order 2 it has four lanes, and one of its products contracts the
    quantities 10 to 12."""
    volume = suite.description('poroelastic-stp', 'poroelastic-stp-o2-d',
                               'gpu_volume')
    seen = places(DescriptionReader(None, {}).read(volume)[0], arch,
                  Datatype.F64)
    assert ((10, 13), 2, 4) in seen
    assert all(kx == steps[0] % span for steps, kx, span in seen)

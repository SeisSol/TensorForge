# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A matrix instruction and the lanes a condition holds off.

AMD's matrix instructions are the wave's whatever its mask says: one that
stands under a condition writes the registers of the lanes outside as well,
which the compiler takes for untouched (`amd.convergence`).  So wherever a
multiplication is narrower than its wave, the multiplications of the wave take
the same trips through the batch loop, and an element's flag masks what is
written instead of deciding whether the body runs.

Asked here of the rule, and of kernels whose operands are all the element's
own: nothing but the instruction itself asks their wave to run in step.  The
host oracle runs them with flags that differ within a wave and refuses a
matrix instruction part of whose wave a condition holds off
(`kernel_eval.Lockstep.outside`); the elements flagged have to come out as
NumPy has them, the others as they went in.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from tensorforge.backend.instructions.compute.primitives import amd
from tensorforge.backend.instructions.compute.strategy import (ComputeShape,
                                                               Strategy)
from tensorforge.backend.pir.core import Uniformity
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr, MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

SEED = 5

#: Rows of the operands by the lanes they are multiplied on: more than the
#: next narrower multiplication holds, and no whole number of the lanes.
ROWS = {16: 10, 32: 20, 64: 56}


@pytest.mark.parametrize('arch,lanes,in_step', [
    ('gfx90a', 16, True), ('gfx942', 32, True), ('gfx950', 32, True),
    ('gfx942', 64, False),
    ('gfx1100', 16, True), ('gfx1201', 16, True), ('gfx1201', 32, False),
    ('gfx1250', 16, True), ('gfx1251', 32, False)])
def test_a_matrix_instruction_narrower_than_its_wave_runs_in_step(
        arch, lanes, in_step):
    """Whatever it reads: an operand the batch shares or the element's own.
    A multiplication that fills the wave has no neighbor in it, and the DPP
    chain honors the mask."""
    ctx = Context(arch=arch, backend='hip', fp_type=Datatype.F32)
    for shared in (False, True):
        shape = ComputeShape(threads=lanes, accumulator=Datatype.F32,
                             sparse=False, explicit_simd=False,
                             a_uniform=shared)
        assert (amd.convergence(Strategy.MATRIX, shape, 9, ctx)
                is (Uniformity.MULTGROUP if in_step else None))
        assert amd.convergence(Strategy.DPP, shape, 9, ctx) is None
    shape = ComputeShape(threads=lanes, accumulator=Datatype.F32,
                         sparse=False, explicit_simd=False, b_readable=False)
    assert amd.convergence(Strategy.MATRIX, shape, 9, ctx) is None


class Kernel:
    """A generated kernel and what a block of it leaves on the host oracle."""

    def __init__(self, descrs, arch, datatype, lanes, backend='hip',
                 **options):
        gen = Generator(descrs, Context(
            arch=arch, backend=backend, fp_type=datatype,
            options=Options(lanes_per_mult=lanes, **options)))
        with warnings.catch_warnings(), \
                contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            gen.generate()
        self.generator = gen
        self.text = gen.get_kernel()
        self.wave = gen._context.target.hw.vec_unit_length
        self.lanes, self.mults = ke.launch_geometry(gen.get_launcher())
        self.tensors = {
            t.alias: t for outer in gen.descr_list
            for op in outer.operations() for t in (
                getattr(m, 'tensor', m)
                for m in [*op.matrix_list(), *op.condition_reads()])
            if not t.is_tmp}
        self.memory = None

    def run(self, elements, flags, **conditions):
        """One block over `elements` elements: `flags` is their mask, and
        `conditions` has what each decides, by the alias of the operand."""
        self.memory = ke.evaluate_wave(
            self.text, self.lanes, seed=SEED, mults=self.mults, block=True,
            elements=elements, globals_only=True, wave=self.wave,
            preset={'flags0': flags, **{self.tensors[alias].name: list(values)
                                        for alias, values
                                        in conditions.items()}})

    def array(self, alias, element, after=True):
        """An element's operand, behind the run or ahead of it -- one the
        batch shares whatever the element."""
        tensor, untouched = self.tensors[alias], ke.Slot(SEED)
        shape = tuple(int(x) for x in tensor.shape)
        cells = tensor.storage_map() or range(int(np.prod(shape)))
        first = (0 if tensor.addressing == Addressing.NONE
                 else element * len(cells))
        out = np.empty(int(np.prod(shape)))
        for slot, cell in enumerate(cells):
            key = (tensor.name, first + slot)
            if cell >= 0:
                out[cell] = (self.memory[key] if after and key in self.memory
                             else untouched.read(*key))
        return out.reshape(shape, order='F')


def operand(shape, alias, datatype, addressing=Addressing.STRIDED):
    """A dense operand, the element's own unless `addressing` says the
    batch shares it."""
    return SubTensor(Tensor(list(shape), addressing,
                            BoundingBox([0] * len(shape), list(shape)),
                            alias=alias, datatype=datatype))


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=lambda t: t.name)
@pytest.mark.parametrize('lanes', sorted(ROWS))
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950'])
def test_a_flag_holds_back_its_own_element_only(arch, lanes, datatype):
    """`C = A B` and `D += A B` with every operand the element's: an MFMA in
    single precision, the DPP chain in double.  Three elements more than the
    block has multiplications, so that some rows of a wave are past the end
    as well."""
    a, b = (operand(shape, alias, datatype) for shape, alias in
            (((ROWS[lanes], 3), 'A'), ((3, 3), 'B')))
    kernel = Kernel(
        [GemmDescr(False, False, a, b,
                   operand((ROWS[lanes], 3), 'C', datatype)),
         GemmDescr(False, False, a, b,
                   operand((ROWS[lanes], 3), 'D', datatype), beta=1.0)],
        arch, datatype, lanes)
    matrix = datatype is Datatype.F32
    assert kernel.lanes == lanes
    assert ('__builtin_amdgcn_mfma_' in kernel.text) == matrix
    assert ('batchIdGroup0' in kernel.text) == (matrix and lanes < kernel.wave)
    elements = kernel.mults + 3
    flags = [int(e % 3 != 1) for e in range(elements)]
    kernel.run(elements, flags)
    for e, flag in enumerate(flags):
        product = (kernel.array('A', e, after=False)
                   @ kernel.array('B', e, after=False))
        old = {x: kernel.array(x, e, after=False) for x in 'CD'}
        want = ({'C': product, 'D': old['D'] + product} if flag else old)
        for x in 'CD':
            assert np.abs(kernel.array(x, e) - want[x]).max() <= (
                1e-13 * np.abs(old[x]).max() if flag else 0), (x, e)


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950'])
def test_a_product_the_nest_computes_keeps_each_element_its_own_loop(arch):
    """`C = a b^T` from two vectors of the element's own.  `b` lies in
    registers along the output's columns, where no fragment finds it: the
    matrix path is planned, the nest emitted, and nothing is the wave's."""
    c, a, b = (operand(shape, alias, Datatype.F32) for shape, alias in
               (((20, 9), 'C'), ((20,), 'a'), ((9,), 'b')))
    kernel = Kernel(
        [MultilinearDescr(c, [a, b], [[0], [1]], [[0], [0]], False)],
        arch, Datatype.F32, 32)
    assert kernel.lanes == 32 < kernel.wave
    assert '__builtin_amdgcn_mfma_' not in kernel.text
    assert 'batchIdGroup0' not in kernel.text
    elements = kernel.mults + 3
    flags = [int(e % 3 != 1) for e in range(elements)]
    kernel.run(elements, flags)
    for e, flag in enumerate(flags):
        want = (np.outer(kernel.array('a', e, after=False),
                         kernel.array('b', e, after=False)) if flag
                else kernel.array('C', e, after=False))
        assert np.abs(kernel.array('C', e) - want).max() <= (
            1e-13 * np.abs(want).max() if flag else 0), e

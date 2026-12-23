# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A product under a guard is one that a multiplication can run by itself.

Each element decides whether it enters a guard (`GuardedRegion`), and a wave
may hold several of them.  A matrix instruction is issued by the whole wave,
those included that stay outside: AMD's writes their registers, and the lanes
of NVIDIA's have to arrive together.  So under a guard a multiplication
narrower than its wave takes the next arrangement of its target -- on AMD the
chain of broadcasts folded into the multiply, on NVIDIA the nest -- and one
that fills its wave keeps the matrix instruction, as every product outside
the guard does.  The product is told by the region, before it is planned
(`AbstractInstruction.confine`), and the plan and `verify` make the same
comparison (`reached_apart`).

A single-precision kernel with a guard was refused on gfx90a, gfx942 and
gfx950 before: `verify` found the matrix instruction the plan had put there.
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction, reached_apart)
from tensorforge.backend.instructions.compute.multilinear import \
    MultilinearInstruction
from tensorforge.backend.instructions.compute.strategy import Strategy
from tensorforge.backend.instructions.control.conditional import GuardedRegion
from tensorforge.backend.opt.inspect import verify
from tensorforge.backend.pir.core import Uniformity
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.generators.descriptions import GemmDescr, GuardLiteral

from test_amd_wave_in_step import ROWS, Kernel, operand

F32, F64, SHARED = Datatype.F32, Datatype.F64, Addressing.NONE
MULT, MULTGROUP = Uniformity.MULT, Uniformity.MULTGROUP


def _descriptors(lanes, datatype, steps):
    """`E = O Q` of every element; `C = P Q` and `D += A B` of one that has
    `c`; `F = G H` of one that has not.  `O` and `P` are the batch's, the rest
    is the element's own.  No operand is read under one guard for the first
    time and again outside it: that is a question of where it is staged."""
    rows, columns = ROWS[lanes], 3
    o, p = (operand((rows, steps), alias, datatype, SHARED) for alias in 'OP')
    q = operand((steps, columns), 'Q', datatype)
    a, g = (operand((rows, 3), alias, datatype) for alias in 'AG')
    b, h = (operand((3, columns), alias, datatype) for alias in 'BH')
    c, d, e, f = (operand((rows, columns), alias, datatype)
                  for alias in 'CDEF')
    condition = operand((1,), 'c', Datatype.BOOL)
    out = [GemmDescr(False, False, o, q, e),
           GemmDescr(False, False, p, q, c),
           GemmDescr(False, False, a, b, d, beta=1.0),
           GemmDescr(False, False, g, h, f)]
    for descr, negated in zip(out[1:], (False, False, True)):
        descr.condition = [GuardLiteral(condition, negated=negated)]
    return out


def _products(kernel):
    """The kernel's products, by the alias of what each writes, and whether
    it stands under a guard."""
    out = {}

    def walk(instrs, guarded):
        for instr in instrs:
            if isinstance(instr, MultilinearInstruction):
                out[instr._dest_obj.tensor.alias] = (instr, guarded)
            for region in instr.regions():
                walk(region, guarded or isinstance(instr, GuardedRegion))
    generator = kernel.generator
    for section in getattr(generator, 'built', generator)._sections:
        walk(section.stream, False)
    return out


def _check(kernel, exact):
    """The block run with elements masked, past its end, and deciding
    differently within every wave; each output against NumPy."""
    elements = kernel.mults + 3
    flags = [int(e % 7 != 5) for e in range(elements)]
    decided = [int(e % 3 == 0) for e in range(elements)]
    kernel.run(elements, flags, c=decided)
    for e in range(elements):
        o, p, q, a, b, g, h, old = (kernel.array(alias, e, after=False)
                                    for alias in 'OPQABGHD')
        want = {alias: kernel.array(alias, e, after=False) for alias in 'CDEF'}
        if flags[e]:
            want['E'] = o @ q
            if decided[e]:
                want.update(C=p @ q, D=old + a @ b)
            else:
                want['F'] = g @ h
        for alias, value in want.items():
            written = flags[e] and (alias == 'E'
                                    or (alias == 'F') != bool(decided[e]))
            off = np.abs(kernel.array(alias, e) - value).max()
            assert off <= (exact * np.abs(value).max() if written else 0), (
                alias, e)


@pytest.mark.parametrize('datatype', [F32, F64], ids=lambda t: t.name)
@pytest.mark.parametrize('lanes', sorted(ROWS))
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950'])
def test_the_elements_of_a_wave_decide_on_their_own(arch, lanes, datatype):
    """In single precision the product outside the guard keeps its MFMA and
    has the wave run in step, and so do those inside where a multiplication
    fills the wave; narrower, they are chains of DPP multiply-adds.  Double
    precision has no MFMA here and never asked its wave for anything."""
    kernel = Kernel(_descriptors(lanes, datatype, 4), arch, datatype, lanes)
    assert kernel.lanes == lanes
    whole = lanes == kernel.wave
    products = _products(kernel)
    assert {alias: guarded for alias, (_, guarded) in products.items()} == {
        'C': True, 'D': True, 'E': False, 'F': True}
    for product, guarded in products.values():
        matrix = datatype is F32 and (whole or not guarded)
        assert [span.strategy for span in product._plan()][0] is (
            Strategy.MATRIX if matrix else Strategy.DPP)
        assert product.convergence_scope() is (
            MULTGROUP if matrix and not whole else None)
    _check(kernel, 1e-13)


@pytest.mark.parametrize('arch', ['gfx1150', 'gfx1201', 'gfx1250'])
def test_a_target_without_a_matrix_instruction_builds_as_before(arch):
    kernel = Kernel(_descriptors(16, F32, 4), arch, F32, 16)
    assert all(product._plan()[0].strategy is Strategy.DPP
               for product, _ in _products(kernel).values())
    _check(kernel, 1e-13)


@pytest.mark.parametrize('arch', ['sm_80', 'sm_90'])
def test_a_warp_s_matrix_product_stays_outside_the_guard(arch):
    """`mma.sync` over two multiplications of sixteen lanes: the product
    outside the guard issues it with its warp in step, those inside are the
    nest's.  In double precision, whose product is exact."""
    kernel = Kernel(_descriptors(16, F64, 16), arch, F64, 16, backend='cuda',
                    tensor_cores=True)
    assert (kernel.lanes, kernel.wave) == (16, 32)
    assert 'mma.sync' in kernel.text
    for alias, (product, guarded) in _products(kernel).items():
        assert guarded == (alias != 'E')
        assert product._plan()[0].strategy is (
            Strategy.GENERIC if guarded else Strategy.MATRIX), alias
    _check(kernel, 1e-13)


def _product(lanes=16, arch='gfx942'):
    """A product as a builder leaves it: nobody has asked for its plan."""
    kernel = Kernel(_descriptors(lanes, F32, 4), arch, F32, lanes)
    product, _ = _products(kernel)['E']
    product._planned, product._confined = False, Uniformity.GRID
    return product


def test_a_region_a_wave_enters_together_leaves_the_matrix_product():
    """What a wave of multiplications shares is enough for the wave's
    instruction; what one multiplication decides is not.  And a region
    further out, entered by more, takes nothing back."""
    product = _product()
    product.confine(MULTGROUP)
    assert product._plan()[0].strategy is Strategy.MATRIX
    product = _product()
    product.confine(MULT)
    product.confine(Uniformity.BLOCK)
    assert product._plan()[0].strategy is Strategy.DPP
    assert product.convergence_scope() is None


def test_a_guard_tells_its_body_whenever_it_gets_one():
    """The body it is built with, and one a pass hands back."""
    context = Context(arch='gfx942', backend='hip', fp_type=F32)
    built, handed = _product(), _product()
    region = GuardedRegion(context, [], [built])
    assert built._plan()[0].strategy is Strategy.DPP
    region.replace_region(0, [handed])
    assert handed._plan()[0].strategy is Strategy.DPP


def test_a_product_planned_before_its_guard_is_an_error():
    """Its operands may be stored for the arrangement it was given then."""
    context = Context(arch='gfx942', backend='hip', fp_type=F32)
    product = _product()
    assert product._plan()[0].strategy is Strategy.MATRIX
    with pytest.raises(InternalError, match='planned before the region'):
        GuardedRegion(context, [], [product])
    # Told once and planned, it may be handed around in its guard.
    product = _product()
    region = GuardedRegion(context, [], [product])
    product._plan()
    region.replace_region(0, [product])


class _Asking(AbstractInstruction):
    """An instruction that has to be executed in step by `asked`."""

    def __init__(self, context, asked):
        super().__init__(context)
        self._asked, self._is_ready = asked, True

    def convergence_scope(self):
        return self._asked

    def __str__(self):
        return f'in step by {self._asked}'


class _Entered(_Asking):
    """A region that `scope` enters together."""

    def __init__(self, context, scope, body):
        super().__init__(context, None)
        self._scope, self._body = scope, body

    def uniform_scope(self):
        return self._scope

    def regions(self):
        return (tuple(self._body),)


@pytest.mark.parametrize('region', list(Uniformity), ids=lambda u: u.name)
def test_the_plan_and_verify_make_the_same_comparison(region):
    context = Context(arch='gfx942', backend='hip', fp_type=F32)
    for asked in (None, *Uniformity):
        refused = [str(d) for d in verify(
            [_Entered(context, region, [_Asking(context, asked)])])
            if d.severity == 'error']
        assert bool(refused) == reached_apart(asked, region), asked
        assert reached_apart(asked, region) == (
            asked is not None and int(asked) > int(region))
        assert all('reach it apart' in text for text in refused)

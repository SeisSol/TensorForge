# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A product added to an output adds to what the output holds, on a target
without an atomic add too.

AMD's kernels hand the sum to an atomic add where they can: the kernel then
never reads the output, since the add finds the old value in memory.  Whether
there is such an instruction is the architecture's and the type's -- gfx906
has none, gfx1150 has one for FP32 and none for FP64 -- and where there is
none the old value has to be read and the sum stored.  A kernel that does
neither, no read and a plain store, leaves the last product in the output and
nothing of what was there.

SeisSol adds its volume and surface integrals to the degrees of freedom this
way, so a target that loses the old value computes nothing right.

An atomic add leaves the sum in memory and nowhere else.  A kernel that goes
on to compute with it reads the old value first, adds in its registers and
stores, whatever the target has: the terms alone are not the sum.
"""

from __future__ import annotations

import contextlib
import io
import re
from dataclasses import replace

import numpy as np
import pytest

from tensorforge.backend import atomics
from tensorforge.common import target
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

#: Rows, columns and inner extent of the products, and the terms of a list.
ROWS, COLS, K, TERMS = 20, 8, 6, 4
SEED = 5

#: Those whose kernel reads a sum it made.
READ = ['read', 'pairs']
SHAPES = ['single', 'sum', 'slices', 'behind', 'begun', *READ]


def _tensor(shape, alias, dtype, addressing=Addressing.STRIDED):
    return Tensor(list(shape), addressing, alias=alias, datatype=dtype)


def _product(dest, left, right, add=True):
    return MultilinearDescr(dest, [SubTensor(left), SubTensor(right)],
                            [[0, -1], [-1, 1]], [[0, 1], [0, 1]], add=add)


def _shape(name, dtype):
    """`single` is one product added to `Q`; `sum` adds four of them, which a
    kernel may build as one loop; `slices` adds to one half of the columns
    after the other; `behind` adds to `P` and then twice to `Q`, so that the
    second sum finds the first in a register; `begun` sets each half of the
    columns to a product and adds two more, so that what is added to is what
    the kernel itself has just stored; `read` adds four products to `Q` and
    computes `O` from the sum; `pairs` does so with a `Q` and an `O` to each
    product."""
    q = _tensor([ROWS, COLS], 'Q', dtype)

    def factors(i, columns=COLS):
        return (_tensor([ROWS, K], f'A{i}', dtype, Addressing.NONE),
                _tensor([K, columns], f'B{i}', dtype))

    if name in ('slices', 'begun'):
        half = COLS // 2
        box = BoundingBox([0, 0], [ROWS, half])
        terms = 1 if name == 'slices' else 3
        return [_product(SubTensor(q, box, [0, part * half]),
                         *factors(part * terms + i, half),
                         add=name == 'slices' or i > 0)
                for part in range(2) for i in range(terms)]
    if name == 'behind':
        p = _tensor([ROWS, COLS], 'P', dtype)
        return [_product(SubTensor(p), *factors(0)),
                _product(SubTensor(q), *factors(1)),
                _product(SubTensor(q), *factors(2))]
    if name in READ:
        c = _tensor([COLS, COLS], 'C', dtype)
        out = []
        for i in range(TERMS):
            if name == 'pairs':
                q = _tensor([ROWS, COLS], f'Q{i}', dtype)
            out.append(_product(SubTensor(q), *factors(i)))
            if name == 'pairs' or i == TERMS - 1:
                o = _tensor([ROWS, COLS], f'O{i}', dtype)
                out.append(_product(SubTensor(o), q, c, add=False))
        return out
    return [_product(SubTensor(q), *factors(i))
            for i in range(1 if name == 'single' else TERMS)]


def _built(descrs, merged, **where):
    gen = Generator(descrs, Context(options=Options(merge_variants=merged),
                                    **where))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen


def _outputs(descrs):
    return list(dict.fromkeys(d.dest.tensor for d in descrs))


#: One target per answer -- no atomic add, one for FP32 alone, one for both
#: types -- of either family.
AMD = ['gfx900', 'gfx906', 'gfx908', 'gfx90a', 'gfx942',
       'gfx1010', 'gfx1030', 'gfx1100', 'gfx1150', 'gfx1201']


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('dtype', [Datatype.F32, Datatype.F64],
                         ids=['f32', 'f64'])
@pytest.mark.parametrize('arch', AMD)
def test_what_an_output_held_is_read_or_added_to(arch, dtype, shape):
    """By the text, since the host oracle does not run AMD's kernels, and
    written out: in a merged run the output has the name of the table it is
    selected from.  `begun` adds to what the kernel stored, which has to be
    read all the same, and a sum the kernel reads has to have been read ahead
    of it."""
    descrs = _shape(shape, dtype)
    text = _built(descrs, False, arch=arch, backend='hip',
                  fp_type=dtype).get_kernel()
    for tensor in _outputs(d for d in descrs if d.add):
        name = re.escape(f'glb_{tensor.name}')
        added = re.search(rf'atomic\w*\([^;]*{name}\b', text)
        read = re.search(rf'=[^=;]*{name}\[', text)
        assert added or read, f'{tensor.alias} is only written'
        assert read or shape not in READ, f'{tensor.alias} is never read'


def _expected(descrs):
    seed, arrays = kernel_eval.Slot(SEED), {}
    for tensor in (v.tensor for d in descrs for v in (d.dest, *d.ops)):
        if tensor.alias not in arrays:
            size = int(np.prod(tensor.shape))
            arrays[tensor.alias] = np.array(
                [seed.read(tensor.name, i) for i in range(size)]).reshape(
                    tensor.shape, order='F')
    for d in descrs:
        left, right = (arrays[op.tensor.alias] for op in d.ops)
        first = d.dest.offset[1] if d.dest.offset else 0
        part = arrays[d.dest.tensor.alias][:, first:first + right.shape[1]]
        part[:] = left @ right + (part if d.add else 0)
    return arrays


@pytest.mark.parametrize('copied', [True, False],
                         ids=['into registers', 'where it is'])
@pytest.mark.parametrize('instruction', [False, True],
                         ids=['none', 'atomic add'])
@pytest.mark.parametrize('merged', [False, True], ids=['written out', 'merged'])
@pytest.mark.parametrize('shape', SHAPES)
def test_the_sum_is_the_same_with_the_instruction_and_without(
        shape, merged, instruction, copied, monkeypatch):
    """The preference of AMD's row given to NVIDIA's, whose kernels the host
    oracle runs, on a target that has the instruction and on one that does
    not; with the old value copied into registers ahead of the product, and
    read by the product itself."""
    row = target.PREFERENCES['nvidia']
    monkeypatch.setitem(target.PREFERENCES, 'nvidia', replace(
        row, placement=replace(
            row.placement, atomic_accumulation=True,
            preload_operands_into_registers=copied,
            preload_operands_into_shared=False)))
    monkeypatch.setattr(atomics, 'native_add', lambda *_, **__: instruction)
    descrs = _shape(shape, Datatype.F64)
    gen = _built(descrs, merged, arch='sm_86', backend='cuda',
                 fp_type=Datatype.F64)
    text = gen.get_kernel()
    assert ('atomicAdd' in text) == (instruction and shape not in READ)
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    mem = kernel_eval.evaluate_wave(text, lanes, seed=SEED,
                                    globals_only=True, mults=mults)
    arrays = _expected(descrs)
    for tensor in _outputs(descrs):
        want = arrays[tensor.alias]
        got = np.array([mem.get((tensor.name, i), np.nan)
                        for i in range(want.size)]).reshape(want.shape,
                                                            order='F')
        assert np.allclose(got, want, rtol=1e-12, atol=1e-12), tensor.alias

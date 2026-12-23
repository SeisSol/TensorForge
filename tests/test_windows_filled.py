# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""No kernel reads a window of shared memory that nothing in it writes.

A staged operand is a copy into a window of the block's shared memory and the
reads of the window.  A pass that takes the copy for one nobody reads leaves a
kernel that compiles, keeps its shape, and computes with what the memory held
before it ran.  `pir.forward` refuses to (`forward._check_filled`); this asks
the generated text, whichever pass had a hand in it, and in the words of every
backend: for a few operands on each target the suite renders, and for more of
the corpus on ``generic``, whose transfers are all loads and stores a pass may
drop -- products of every kind that is built in a second.

Only that something writes the window: not that it does so in time, nor every
element read.  Where a temporary is written twice, the second time under a
condition, either write alone would do for that, and the numbers are asked.
"""
from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest

from conftest import _discover_cases
from sycl_oracle import deviations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import (GuardLiteral,
                                                 MultilinearDescr)
from tensorforge.generators.generator import Generator

CASES = {case.NAME: case for case in _discover_cases()}

#: A window by its declaration: `float *s0 = &localShrMem0[64]`, and the
#: explicit vector's `SlmPtr<float> s0 = localShrMem0 + (64)`.
_DECLARED = re.compile(r'\b(\w+)\s*=\s*&?\s*(?:totalShrMem|localShrMem\d+)\b')

#: The part of the block's shared memory a section takes its windows from.
_SHARE = re.compile(r'localShrMem\d+$')

_COMPARISON = re.compile(r'[=!<>]=')

#: A call that is a statement of its own, up to the end of its first argument.
_CALL = re.compile(r'\s*(?!(?:if|for|while|switch)\b)[\w:]+(?:<[^()]*>)?\(([^,]*)')


def unfilled(kernel: str) -> list:
    """The windows `kernel` reads and no statement of it writes.

    A statement writes what stands left of its assignment, whatever type it is
    cast to there, and a call that assigns nothing what its first argument
    names: every copy, backend or vendor intrinsic, takes its destination
    first."""
    statements = [
        s for line in kernel.splitlines()
        if not line.lstrip().startswith('//')
        for s in re.split(r'[;{}]', _COMPARISON.sub(' ', line))]
    declared = {m.group(1) for s in statements for m in _DECLARED.finditer(s)}
    found = []
    for name in sorted(n for n in declared if not _SHARE.match(n)):
        window = re.compile(rf'\b{name}\b')
        used = [s for s in statements
                if window.search(s) and name not in _DECLARED.findall(s)]

        def written(statement):
            target, assigned, _ = statement.partition('=')
            if not assigned:
                call = _CALL.match(statement)
                target = call.group(1) if call else ''
            return window.search(target) is not None
        if used and not any(map(written, used)):
            found.append(name)
    return found


def _unfilled(name, backend, arch):
    case = CASES[name]
    gen = Generator(case.descr_list(),
                    Context(arch=arch, backend=backend, fp_type=case.DTYPE,
                            options=Options(**getattr(case, 'OPTIONS', {}))),
                    attrs=getattr(case, 'ATTRS', None))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return unfilled(gen.get_kernel())


@pytest.mark.parametrize('name', [
    'gemm_square_16', 'gemm_square_16_f64', 'gemm_addressing_ptr_based',
    'chain_three_matrices'])
@pytest.mark.parametrize('backend, arch', [
    ('cuda', 'sm_86'), ('cuda', 'sm_100'), ('hip', 'gfx90a'),
    ('hip', 'gfx942'), ('oneapi', 'pvc'), ('esimd', 'pvc'), ('acpp', 'pvc'),
    ('acpp', 'sm_86'), ('acpp', 'gfx942')])
def test_a_window_read_is_a_window_written(name, backend, arch):
    assert not _unfilled(name, backend, arch)


@pytest.mark.parametrize('name', [
    'aligned_odd_lead', 'bbox_shared_lower', 'ell_left_permutation',
    'ell_left_two', 'gemm_add_accumulate', 'gemm_add_accumulate_f64',
    'gemm_addressing_indexed_accumulate',
    'gemm_addressing_indexed_inputs_repeat', 'gemm_addressing_indexed_output',
    'gemm_alpha_9x9', 'interleave_ragged_tail', 'lead_index_off_dim0',
    'mixed_ew_then_ml', 'mixed_ml_add_then_ew', 'mixed_ml_glb_then_ew',
    'mixed_ml_slices_then_ew', 'mixed_ml_then_ew', 'mixed_ml_then_red',
    'packed_bits', 'packed_runs', 'register_operand_by_column',
    'slice_chain_three', 'slice_offset_a', 'sliced_write',
    'stacked_ragged_f64', 'tc_window_m10', 'tc_window_past_block'])
def test_a_window_read_is_a_window_written_for_any_device(name):
    assert not _unfilled(name, 'acpp', 'generic')


# -- a temporary two products write, one or both under a condition ---------- #

def _written_twice(first, band):
    """`T = A B` under the literals `first`, `T = E F` where `c` does not hold,
    and `D = C T` behind the two.  `band`: `C` is the same for every element
    and has three numbers a row, whose columns the kernel takes from a
    table."""
    def tensor(alias, shape=(8, 8), datatype=Datatype.F32, is_tmp=False,
               addressing=Addressing.STRIDED, **more):
        return SubTensor(Tensor(list(shape), addressing,
                                BoundingBox([0] * len(shape), list(shape)),
                                alias=alias, is_tmp=is_tmp, datatype=datatype,
                                **more))

    def product(dest, left, right, condition=()):
        descr = MultilinearDescr(dest, [left, right], [[0, -1], [-1, 1]],
                                 [[0, 1], [0, 1]], add=False)
        descr.condition = [GuardLiteral(flag, negated=n) for n in condition]
        return descr
    a, b, d, e, f = [tensor(alias) for alias in 'ABDEF']
    t, flag = tensor('T', is_tmp=True), tensor('c', (), Datatype.BOOL)
    c = tensor('C')
    if band:
        rows, columns = np.indices((8, 8))
        c = tensor('C', addressing=Addressing.NONE, data=np.where(
            abs(rows - columns) <= 1, 1.0 + rows + columns / 8, 0.0))
    return [product(t, a, b, first), product(t, e, f, [True]),
            product(d, c, t)]


@pytest.mark.parametrize('band', [False, True], ids=['whole', 'band'])
@pytest.mark.parametrize('first', [[], [False]], ids=['always', 'where_c'])
@pytest.mark.parametrize('holds', [True, False])
@pytest.mark.parametrize('backend, arch', [
    ('cuda', 'sm_86'), ('cuda', 'sm_90'), ('oneapi', 'pvc'),
    ('acpp', 'pvc'), ('acpp', 'generic')])
def test_a_temporary_holds_what_was_written_last_for_the_element(
        backend, arch, holds, first, band):
    """The second product defines it whole, and only where it runs."""
    descrs = _written_twice(first, band)
    gen = Generator(descrs, Context(arch=arch, backend=backend,
                                    fp_type=Datatype.F32))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    worst = deviations(_written_twice(first, band), gen, holds={'c': holds})
    assert worst and max(worst.values()) < 1e-5, worst


# -- the reading of the text ------------------------------------------------ #

_KERNEL = '''
  float *localShrMem0 = &totalShrMem[256];
  float *s0 = &localShrMem0[0];
  float *s1 = &localShrMem0[64];
  s1[0] = 0.0f;
  {between}
  float v1 = s0[threadIdx.x] + s1[0];
'''


@pytest.mark.parametrize('between', [
    's0[threadIdx.x] = v0;',
    's0[threadIdx.x] += v0;',
    'if (threadIdx.x <= 9) { s0[threadIdx.x] = v0; }',
    '*(tensorforge::VectorT<float, 4>*)&s0[threadIdx.x * 4] = v0;',
    '__pipeline_memcpy_async(&s0[0], &glb_m0[0], 16);',
    'tensorforge::slmStore<float, 16>(s0 + (16), v0);'])
def test_a_write_is_found_in_every_form(between):
    assert unfilled(_KERNEL.replace('{between}', between)) == []


@pytest.mark.parametrize('between', [
    '',
    '// s0 = store{r>s}(localShrMem0, r1);',
    'float v2 = s0[threadIdx.x];',
    'bool v2 = s0[threadIdx.x] == v0;',
    'if (s0[threadIdx.x] >= v0) { s1[threadIdx.x] = v0; }',
    '__pipeline_memcpy_async(&s1[0], &s0[0], 16);'])
def test_a_read_is_not_taken_for_a_write(between):
    assert unfilled(_KERNEL.replace('{between}', between)) == ['s0']

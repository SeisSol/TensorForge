# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The cases as explicit-vector kernels, held to their references.

`test_case_references.py` runs each case's CUDA kernel on the host oracle,
which knows a lane as a thread.  Under ESIMD the case goes through another
lowering, whose lanes are the entries of a vector: which of them an access
stands for, and where, is decided anew there.  So that kernel is carried out
as well, from its text (`esimd_text.run`), for one element, over the same
inputs and against the same reference.

Ten cases cannot be compared and are expected to fail, each for the reason
`NOT_COMPARED` gives.  Three have no such kernel: SYCL has no barrier of the
whole grid, and ESIMD no `expm1` and no `log1p`.  Of the other seven there is
one, and the reader of its text stops at it: it computes in double precision,
in which a quadruple one cannot be judged; it holds the shared memory as
numbers of one type, where one case has two; and it has no list of elements,
which the five with indexed addressing take.  About these seven kernels
nothing is said here, neither that they are right nor that they are wrong.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conftest
import esimd_text
from harness import runner
from tensorforge.common.exceptions import GenerationError

#: The cases that are not compared: what is raised, and why.
NOT_COMPARED = {
    'barrier_two_gemms_16x16': (GenerationError, 'SYCL has no grid barrier'),
    'elementwise_expm1_16x16': (NotImplementedError, 'ESIMD has no `expm1`'),
    'elementwise_log1p_16x16': (NotImplementedError, 'ESIMD has no `log1p`'),
    'gemm_square_16_f128': (
        esimd_text.Unread, 'the reader carries double precision'),
    'widen_then_ml': (
        esimd_text.Unread, 'shared memory in two types at once'),
    **{f'gemm_addressing_indexed{what}': (
        esimd_text.Unread, 'the reader has no list of elements')
       for what in ('', '_accumulate', '_inputs_repeat', '_output',
                    '_stacked')}}

#: Entries behind an operand that the last run of the lanes takes with it,
#: numbers that nothing may use.
BEHIND = {'stacked_volume_f32': 8}

CASES = [pytest.param(case, id=case.NAME, marks=[
             pytest.mark.xfail(raises=NOT_COMPARED[case.NAME][0], strict=True,
                               reason=NOT_COMPARED[case.NAME][1])]
             if case.NAME in NOT_COMPARED else [])
         for case in conftest._discover_cases()]


def _computed(case):
    """What the text of the kernel makes of the inputs of one element."""
    gen = runner._generate(case, 'pvc', 'esimd')
    given, src = runner._prepare(case, gen, 'pvc', 1), gen.get_kernel()
    behind = np.full(BEHIND.get(case.NAME, 0), np.nan)
    sink = esimd_text.run(src, {
        op.kernel_name: np.array([float(op.scalar_value)]) if op.is_scalar
        else np.append(given.flats[op.kernel_name], behind)
        for op in given.ops if esimd_text.parameter(op.kernel_name, src)
    })[given.sink.kernel_name]
    return runner._verdict(given, runner._view_of_sink(
        given, sink[:len(sink) - len(behind)], 1))


@pytest.mark.parametrize('as_vector', CASES)
def test_the_kernel_of_a_case_computes_its_reference(as_vector):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = _computed(as_vector)
    assert result.passed, (
        f'{as_vector.NAME} as an explicit vector: '
        f'max_abs_err={result.max_abs_err:.3g} '
        f'max_rel_err={result.max_rel_err:.3g}')

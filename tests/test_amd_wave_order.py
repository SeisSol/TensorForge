# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The lanes of one of AMD's waves meet without an instruction, and the
compiler is told all the same.

A wave runs its lanes in step: what one lane stores into shared memory its
neighbor may load in the next statement, and a barrier between the two is no
instruction.  The compiler sees the one program every lane runs, though.  The
addresses of the store and of the load differ by a constant, so to it they
never meet, and it may take the load ahead of the store.  A fence at the
wave's scope is no instruction either and keeps the order
(`HipLexic.handoff_fence`), so that is what every such barrier writes
(`engines._meeting`).

Asked of the registry; of generated kernels on the host oracle, to which a
fence is what orders the lanes of a wave (`kernel_eval.Races`); and, where
hipcc is there, of the machine code.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import subprocess
from pathlib import Path

import pytest

from harness import syntax
from tensorforge.backend.pir import engines
from tensorforge.backend.pir.build import barrier_stmt
from tensorforge.backend.pir.core import Participants
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.generators.descriptions import (ElementwiseDescr,
                                                 MultilinearDescr)
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

CASES = Path(__file__).resolve().parent / 'cases'
TARGETS = ('gfx90a', 'gfx942', 'gfx950', 'gfx1100', 'gfx1150', 'gfx1201',
           'gfx1250', 'gfx1251')
FENCE = '__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");'


def _target(backend, arch):
    return Context(arch=arch, backend=backend, fp_type=Datatype.F32).target


def _spelled(target, who, threads=None, **mark):
    wave = target.hw.vec_unit_length
    return engines.lower(barrier_stmt(who, wave, threads, **mark),
                         target).lines


# --------------------------------------------------------------------------- #
# The registry
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('arch', TARGETS)
def test_a_barrier_inside_a_wave_is_a_fence(arch):
    """Whatever it is for, of the wave or of a multiplication no wider, and
    where it is only waited at.  A block's stays the barrier it is, which
    orders the memory itself."""
    target = _target('hip', arch)
    wave = target.hw.vec_unit_length
    for who, threads in ((Participants.WAVE, None), (Participants.MULT, wave),
                         (Participants.MULT, wave // 2)):
        for handoff in (False, True):
            assert _spelled(target, who, threads, handoff=handoff) == (FENCE,)
        meeting = engines.sync_object(who, wave, threads)
        assert engines.lower(engines.wait_phase(meeting), target).lines == (
            FENCE,)
    assert _spelled(target, Participants.BLOCK) == ('__syncthreads();',)


def test_on_nvidia_hardware_hip_meets_as_cuda_does():
    """Its warps do not run in step, and its compiler has none of AMD's
    builtins."""
    hip, cuda = _target('hip', 'sm_86'), _target('cuda', 'sm_86')
    for who, threads in ((Participants.WAVE, None), (Participants.MULT, 32),
                         (Participants.MULT, 16), (Participants.BLOCK, None)):
        for handoff in (False, True):
            got = _spelled(hip, who, threads, handoff=handoff)
            assert got == _spelled(cuda, who, threads, handoff=handoff)
            assert len(got) == 1 and 'amdgcn' not in got[0]
    assert hip.lexic.handoff_fence() is None


# --------------------------------------------------------------------------- #
# Generated kernels, on the oracle
# --------------------------------------------------------------------------- #

N = 8


def _operands(datatype):
    return {name: Tensor([N, N], Addressing.STRIDED,
                         BoundingBox([0, 0], [N, N]), alias=name,
                         is_tmp=name == 'X', datatype=datatype)
            for name in 'ABTXE'}


def _part(tensor):
    """Rows 2 to 5 and columns 1 to 6."""
    return SubTensor(tensor, BoundingBox([0, 0], [4, 6]), [2, 1], sliced=True)


def _product(dest, a, b):
    return MultilinearDescr(dest, [a, b], [[0, -1], [-1, 1]],
                            [[0, 1], [0, 1]], add=False)


def _slice_in_the_lead(datatype):
    """``X[2:6, 1:7] = B T`` and ``E = X[2:6, 1:7] A``: the rows are stored on
    the lanes 2 to 5 and loaded on the lanes 0 to 3."""
    t = _operands(datatype)
    return [_product(_part(t['X']), SubTensor(t['B']), SubTensor(t['T'])),
            _product(SubTensor(t['E']), _part(t['X']), SubTensor(t['A']))]


def _slice_pointwise(datatype):
    """``X[2:6, 1:7] = max(B, T)`` and ``E = A X[2:6, 1:7]``: every lane loads
    a row of each column."""
    t = _operands(datatype)
    return [ElementwiseDescr(Operation.MAX, _part(t['X']),
                             [_part(t['B']), _part(t['T'])]),
            _product(SubTensor(t['E']), SubTensor(t['A']), _part(t['X']))]


def _generated(descrs, arch, datatype, **options):
    gen = Generator(descrs, Context(arch=arch, backend='hip',
                                    fp_type=datatype,
                                    options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen.get_kernel(), ke.launch_geometry(gen.get_launcher())


def _case(name, arch, **options):
    path = next(CASES.rglob(f'{name}.py'))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _generated(mod.descr_list(), arch, getattr(mod, 'DTYPE', None),
                      **options)


def _races(text, geometry, arch, elements=3):
    """What the lanes of a block do to each other's shared memory with
    nothing to order it."""
    lanes, mults = geometry
    found = []
    ke.evaluate_wave(text, lanes, seed=3, mults=mults, block=True,
                     elements=elements, races=found,
                     wave=_target('hip', arch).hw.vec_unit_length)
    return found


def _without(text, k):
    """`text` without its `k`-th fence."""
    lines = text.split('\n')
    at = [i for i, line in enumerate(lines) if line.strip() == FENCE][k]
    return '\n'.join(lines[:at] + lines[at + 1:])


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=lambda t: t.name)
@pytest.mark.parametrize('arch', TARGETS)
@pytest.mark.parametrize('listed', [_slice_in_the_lead, _slice_pointwise],
                         ids=['lead', 'pointwise'])
def test_a_slice_lanes_hand_on_is_ordered(listed, arch, datatype):
    """No condition, no merged run and no option: the smallest kernels in
    which a lane loads what its neighbor stored.  Without the fence between
    the two the oracle finds that load."""
    text, geometry = _generated(listed(datatype), arch, datatype)
    assert geometry[0] < _target('hip', arch).hw.vec_unit_length * 2
    assert '__syncthreads' not in text
    assert _races(text, geometry, arch) == []
    bare = _races(_without(text, 0), geometry, arch)
    assert any(r.kind == 'RAW' for r in bare), bare


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150', 'gfx1201',
                                  'gfx1250'])
@pytest.mark.parametrize('name', ['chain_three', 'accumulate_then_read',
                                  'temp_slice_after_whole',
                                  'temp_dead_slice_reassign'])
def test_a_generated_kernel_is_ordered_inside_the_wave(name, arch):
    """The cases `test_races.py` asks NVIDIA's kernels about."""
    text, geometry = _case(name, arch)
    assert _races(text, geometry, arch) == []


# --------------------------------------------------------------------------- #
# The machine code
# --------------------------------------------------------------------------- #

#: Every lane stores a value and loads another lane's, as a kernel's own
#: stores and loads would stand in one block of code.
HANDED = r'''
#include "tensorforge_device/hip.h"
__global__ void k(const double *__restrict__ x, const double *__restrict__ z,
                  double *__restrict__ y) {
  __shared__ double s[512];
  const int lane = threadIdx.x;
  const double v = x[lane];
  s[lane + 64 * threadIdx.y] = v;
  %s
  const double w = s[(lane ^ 5) + 64 * threadIdx.y];
  y[lane] = w * z[lane] + z[lane + 64];
}
'''


def _shared_accesses(arch, text, tmp_path):
    """`s` for a store and `l` for a load of shared memory, in the order of
    the machine code."""
    hipcc = syntax.device_compiler('hip')
    if hipcc is None:
        pytest.skip('hipcc not found')
    from tensorforge import toolchain
    src = tmp_path / 'handed.hip'
    src.write_text(text)
    run = subprocess.run([hipcc, '-O3', '-std=c++17', f'--offload-arch={arch}',
                          '-I', toolchain.include_dir(), '--cuda-device-only',
                          '-S', '-o', '-', str(src)],
                         capture_output=True, text=True, timeout=600)
    if run.returncode and 'offload-arch' in run.stderr:
        pytest.skip(f'hipcc does not know {arch}')
    assert run.returncode == 0, run.stderr[-2000:]
    return ''.join('s' if m.group(1) in ('write', 'store') else 'l'
                   for m in re.finditer(r'^\s+ds_(write|store|read|load)',
                                        run.stdout, re.M))


@pytest.mark.parametrize('arch', TARGETS)
def test_the_load_stands_behind_the_store_in_the_machine_code(arch, tmp_path):
    """The barrier as the registry spells it, between a store and a load of
    one block of code.  With nothing there, AMD clang 24 puts the load in
    front on every target -- the reason for all of this, and no part of what
    is asked of a compiler."""
    target = _target('hip', arch)
    meeting = _spelled(target, Participants.MULT, 32)
    assert _shared_accesses(arch, HANDED % '\n'.join(meeting), tmp_path) \
        == 'sl'

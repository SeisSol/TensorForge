# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Holding ptxas to the body's order (`Options.pin_loads`).

ptxas schedules a body as it likes, whatever order the text has; a
`__syncwarp()` is the one point it moves no memory access across, and a NOP in
converged code.  So where a body for a group of elements would spill, the
emitter writes it in its own order, nothing inlined, with a fence in front of
every so many loads -- and ptxas' demand follows the count `pir.pressure`
takes of that order.  One for a single element needs no fence for that
(test_text_order.py).
"""

from __future__ import annotations

import contextlib
import io
import re
from types import SimpleNamespace

import pytest

import seissol_suite as suite
from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')


def _build(config, kernel, arch='sm_90', backend='cuda', **options):
    system = config.rsplit('-o', 1)[0]
    dt = (Datatype.F64 if suite.config(system, config)['precision'] == 'd'
          else Datatype.F32)
    d = DescriptionReader(None, {}).read(
        suite.description(system, config, kernel))[0]
    ctx = Context(arch=arch, backend=backend, fp_type=dt,
                  options=Options(**options))
    gen = Generator(d, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen.get_kernel()


def _normalized(src):
    src = re.sub(r'(?m)^\s*// options:.*$', '', src)
    return re.sub(r'kernel_kernel_[0-9a-f]+', 'K', src)


_FENCES = {'cuda': ('__syncwarp();', True),
           'hip': ('__builtin_amdgcn_sched_barrier(0);', False)}


def _context(vendor='nvidia', backend='cuda', budget=1020, pin=32):
    hw = SimpleNamespace(vendor=vendor, vec_unit_length=32,
                         max_reg_per_thread=budget)
    lexic = SimpleNamespace(pin_fence=lambda: _FENCES.get(backend))
    target = SimpleNamespace(hw=hw, backend=backend, explicit_simd=False,
                             lexic=lexic)
    opts = SimpleNamespace(pin_loads=pin)
    return SimpleNamespace(target=target, get_user_options=lambda: opts)


def test_nothing_is_pinned_unless_asked():
    assert ai._pin_every(_context(pin=0), (), 32) == 0
    assert ai._pin_every(_context(pin=32), (), 32) == 32


def test_cuda_on_whole_warps_amd_anywhere():
    """On CUDA the fence is `__syncwarp()`, and a multiplication narrower
    than its warp shares it with others whose batch loop can end a trip
    earlier; on AMD it is a scheduling barrier, no rendezvous, and goes in at
    any width -- by number, since `'auto'` reads the body through a
    calibration of ptxas.  A backend without a fence pins nothing."""
    assert ai._pin_every(_context(), (), 16) == 0
    assert ai._pin_every(_context(), (), 64) == 32
    assert ai._pin_every(_context(vendor='amd', backend='hip'), (), 16) == 32
    assert ai._pin_every(_context(vendor='amd', backend='hip', pin='auto'),
                         (), 64) == 0
    assert ai._pin_every(_context(vendor='intel', backend='sycl'), (), 32) == 0


def test_auto_pins_a_group_s_body_where_ptxas_would_spill(monkeypatch):
    """`'auto'`: the count of the body, read through `PTXAS_NEED`, against
    the register file -- 255 registers -- less `PIN_MARGIN`.  A body for one
    element is not fenced, unless by number."""
    a, b = ai.PTXAS_NEED
    edge = 255 - ai.PIN_MARGIN
    fits = int((edge - a) / b * 4) - 8
    spills = int((edge - a) / b * 4) + 8
    monkeypatch.setattr(ai, 'body_pressure',
                        lambda ctx, body, simd, lanes: (fits, [fits, 0]))
    assert ai._pin_every(_context(pin='auto'), (), 32, grouped=True) == 0
    monkeypatch.setattr(ai, 'body_pressure',
                        lambda ctx, body, simd, lanes: (spills, [spills, 0]))
    assert ai._pin_every(_context(pin='auto'), (), 32,
                         grouped=True) == ai.PIN_EVERY
    assert ai._pin_every(_context(pin='auto'), (), 32) == 0
    assert ai._pin_every(_context(pin=16), (), 32) == 16


def _chained(src):
    """The sums written into another: an inlined text spells a chain as one
    nested expression."""
    return len(re.findall(r'\(v\d+_\w+ \* v\d+_\w+\) \+', src))


def test_a_fenced_body_is_written_in_its_order():
    """Viscoelastic order 5, single precision: a derivative ptxas spills
    1.3 KB of as inlined text; pinned, a fence every 32 loads and no chain
    inlined."""
    config, kernel = 'viscoelastic-linearckanelastic-o5-s', 'gpu_derivative'
    base = _build(config, kernel, inline_pir_values=True)
    pinned = _build(config, kernel, inline_pir_values=True, pin_loads=32)
    added = pinned.count('__syncwarp();') - base.count('__syncwarp();')
    assert added > 10
    assert _chained(base) > 0 and _chained(pinned) == 0


def test_the_body_of_a_group_is_fenced_by_itself(monkeypatch):
    """SeisSol's elastic `localFluxAll` at order 4 in double, were any need
    of registers one too many: fenced for a group of elements, whose steps
    read an element's operands anew, and not for one element at a time."""
    monkeypatch.setattr(ai, 'PIN_MARGIN', 255)
    config, kernel = 'elastic-linearck-o4-d', 'gpu_localFluxAll'

    def fences(**options):
        return _build(config, kernel, **options).count('__syncwarp();')
    group = dict(multi_element='auto', accuracy='ffma')
    assert fences(**group) > fences(pin_loads=0, **group)
    assert fences() == fences(pin_loads=0) < fences(pin_loads=32)


def test_no_fence_under_a_lane_guard():
    """A full-mask `__syncwarp` under `if (vN_g)` would wait for lanes the
    guard keeps out."""
    src = _build('viscoelastic-linearckanelastic-o5-s', 'gpu_derivative',
                 pin_loads=1)
    depth, guarded = [], 0
    for line in src.split('\n'):
        code = line.split('//')[0]
        if '__syncwarp();' in code and any(re.search(r'if \(v\d+_g\)', o)
                                            for o in depth):
            guarded += 1
        for ch in code:
            if ch == '{':
                depth.append(code)
            elif ch == '}' and depth:
                depth.pop()
    assert guarded == 0


def test_off_and_elsewhere_the_source_is_unchanged(one_function):
    for arch, backend in (('sm_90', 'cuda'), ('gfx942', 'hip')):
        plain = _build('elastic-linearck-o4-d', 'gpu_neighboringFlux[0]',
                       arch=arch, backend=backend)
        off = _build('elastic-linearck-o4-d', 'gpu_neighboringFlux[0]',
                     arch=arch, backend=backend, pin_loads=0)
        assert _normalized(plain) == _normalized(off)
    amd = _build('elastic-linearck-o4-d', 'gpu_neighboringFlux[0]',
                 arch='gfx942', backend='hip', pin_loads=32)
    assert '__syncwarp();' not in amd


def test_amd_fences_with_a_scheduling_barrier_under_guards_too():
    """MI300A, SeisSol's order-8 derivative in single precision: its third
    operator comes from global memory, and with its loads hoisted it spilled
    172 VGPRs, with barriers around them 42 -- 22 % faster.  The barrier is
    no rendezvous, so a lane guard does not keep it out."""
    from tensorforge.generators.generator import Generator
    from test_rolling import gemm, make

    def kernel(pin):
        descrs = [gemm(make('A', [24, 24]), make('B', [24, 5]),
                       make('C', [24, 5])),
                  gemm(make('C', [24, 5]), make('D', [5, 5]),
                       make('E', [24, 5]))]
        gen = Generator(descrs, Context(arch='gfx942', backend='hip',
                                        fp_type=Datatype.F32,
                                        options=Options(pin_loads=pin)))
        with contextlib.redirect_stdout(io.StringIO()):
            gen.generate()
        return gen.get_kernel()
    fence = '__builtin_amdgcn_sched_barrier(0);'
    assert kernel(1).count(fence) > kernel(0).count(fence) + 4
    assert '__syncwarp' not in kernel(1)

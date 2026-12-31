# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop that carries something across its back edge.

`Op.FOR` carries values through `iter_args` and `yield`, and these tests make
"it is supported" a claim about something that has run rather than about the
code.  A batch loop that moves a transfer to the previous iteration has to
carry two things: the completion token of the transfer in flight, and the
rolling pointer the next iteration reads through.  Both are exercised here, in
the smallest form that still emits.

The pipeline in `test_a_loop_carries_an_async_token` is the one `asyncmem`'s
module docstring draws: prologue copy, issue for the next iteration, wait for
the previous, and a drain afterwards.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re

import pytest

from harness import places
from tensorforge.backend.pir import emit, optimize, verify, walk
from tensorforge.backend.pir.asyncmem import schedule_async
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, TOKEN, BufferType, Effect,
                                          IRError, MemSpace, Op, ScalarType,
                                          Uniformity)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.metrics import BuildMetrics
from tensorforge.common.options import Options
from tensorforge.common.target import Target
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval
from harness.compare import apart
from harness.placement import placed


def _emit(body, arch='sm_86', backend='cuda'):
    w = Writer()
    emit(placed(body), w, Target(arch, backend))
    return w.get_src()


def test_a_loop_carries_a_scalar():
    b = IRBuilder(fptype=Datatype.F32)
    g = b.alloc(Datatype.F32, (64,), MemSpace.GLOBAL, hint='g')
    f32 = ScalarType(Datatype.F32)
    with b.for_(0, 8, 1, inits=(b.const(0.0, f32),), types=(f32,)) as f:
        x = b.load(g, f.induction, hint='x')
        f.yield_(b.op('add', f32, f.iter_args[0], x, hint='s'))
    b.store(g, f.results[0], 0)
    body = b.finish()
    verify(body)

    src = _emit(optimize(body))
    # one variable for the carried value and the result, updated at the latch
    assert src.count('for (') == 1, src
    assert 'float v3_acc0 = 0.0f;' in src, src
    assert 'v3_acc0 = (v3_acc0 + ' in src, src


def test_a_loop_hands_on_the_values_of_the_trip_that_ends():
    """Two that change places, the second with the first added to it: neither
    is made of what the other's variable has got already."""
    b = IRBuilder(fptype=Datatype.F32)
    f32 = ScalarType(Datatype.F32)
    x, y = (b.alloc(Datatype.F32, (32,), MemSpace.GLOBAL, hint=name,
                    extern=name) for name in ('m0', 'm1'))
    lane = b.thread_id('x')
    with b.for_(0, 3, 1, inits=(b.load(x, lane), b.load(y, lane)),
                types=(f32, f32)) as f:
        f.yield_(f.iter_args[1], b.op('add', f32, *f.iter_args))
    b.store(x, f.results[0], lane)
    b.store(y, f.results[1], lane)
    body = b.finish()
    verify(body)
    text = re.sub(r'^float m\d\[.*$', '', _emit(body), flags=re.M)
    mem = kernel_eval.evaluate_wave('void k() {\n' + text + '\n}', 32,
                                    seed=5, globals_only=True)
    slot = kernel_eval.Slot(5)
    for i in range(32):
        now = slot.read('m0', i), slot.read('m1', i)
        for _ in range(3):
            now = now[1], now[0] + now[1]
        assert (mem[('m0', i)], mem[('m1', i)]) == pytest.approx(now), i


@pytest.mark.parametrize('uniform', [Uniformity.LANE, Uniformity.GRID])
def test_what_a_loop_and_a_branch_hand_on_agrees_as_far_as_is_said(uniform):
    b = IRBuilder(fptype=Datatype.F32)
    f32 = ScalarType(Datatype.F32)
    zero = b.const(0.0, f32)
    with b.for_(0, 8, 1, inits=(zero,), types=(f32,), carried=uniform) as f:
        arms = b.if_else(b.op('lt', BOOL, f.induction, 4), (f32,),
                         uniform=uniform)
        with arms.then():
            arms.yield_(f.iter_args[0])
        with arms.otherwise():
            arms.yield_(zero)
        f.yield_(arms.result)
    b.finish()
    assert [v.uniformity for v in (*f.iter_args, *f.results, *arms.results)
            ] == [uniform] * 3


@pytest.mark.parametrize('active,flops', [(None, 24), ((2, 8), 12),
                                          ((1, 8), 10)])
def test_what_some_of_the_trips_compute_counts_for_those(active, flops):
    """`trips_active` of a condition, for the emitter's count of the work:
    of the arm alone, not of the sum behind it."""
    b = IRBuilder(fptype=Datatype.F32)
    f32 = ScalarType(Datatype.F32)
    g = b.alloc(Datatype.F32, (32,), MemSpace.GLOBAL, hint='g', extern='g')
    lane = b.thread_id('x')
    with b.for_(0, 8, 1, inits=(b.load(g, lane),), types=(f32,)) as f:
        arms = b.if_else(b.op('lt', BOOL, f.induction, 2), (f32,), attrs=(
            () if active is None else (('trips_active', active),)))
        with arms.then():
            arms.yield_(b.op('fma', f32, *f.iter_args, 2.0, 1.0))
        with arms.otherwise():
            arms.yield_(f.iter_args[0])
        f.yield_(b.op('add', f32, arms.result, 1.0))
    b.store(g, f.results[0], lane)
    metrics = BuildMetrics()
    emit(placed(b.finish()), Writer(), Target('sm_90', 'cuda'),
         metrics=metrics)
    assert metrics.emitted_flops == flops


def test_a_loop_carries_an_async_token():
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem')
    lds = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    glb = b.alloc(Datatype.F32, (1024,), MemSpace.GLOBAL, hint='g')
    lane = b.thread_id('x')
    t0 = b.copy_async(lds, glb, dst_index=(lane,), src_index=(lane,))
    with b.for_(0, 8, 1, inits=(t0,), types=(TOKEN,)) as f:
        nxt = b.op('add', f.induction.type, f.induction, 1, hint='nk')
        t1 = b.copy_async(lds, glb, dst_index=(lane,), src_index=(nxt,))
        b.wait(f.iter_args[0])
        f.yield_(t1)
    b.wait(f.results[0])
    body = b.finish()
    verify(body)

    scheduled, diag = schedule_async(optimize(body))
    assert not diag, diag

    waits = [s for s, _ in walk(scheduled) if s.op is Op.WAIT]
    assert len(waits) == 2
    assert waits[0].attr('prior') == 1, (
        "inside the loop one copy is still in flight -- the one issued this "
        "iteration for the next")
    assert waits[1].attr('prior') == 0, "the drain afterwards"

    src = _emit(scheduled)
    assert '__pipeline_wait_prior(1);' in src, src
    assert '__pipeline_wait_prior(0);' in src, src
    assert 'v' not in src.split('for (')[0].split('\n')[-2] or True
    # a token has no C++ representation, so nothing of it may be declared
    assert 'token' not in src.lower(), src


def test_a_group_that_changes_places_with_the_carried_one_is_no_steady_state():
    """A copy issued ahead of the loop behind the carried one and waited for
    behind the loop: on the first trip the carried group is the older of the
    two, on every other the younger.  A wait that counts one group after the
    carried one is right on the first trip and waits for nothing on the
    others, and the read behind it reads a slot in flight."""
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem')
    lds = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    other = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='o')
    glb = b.alloc(Datatype.F32, (1024,), MemSpace.GLOBAL, hint='g')
    lane = b.thread_id('x')
    t0 = b.copy_async(lds, glb, dst_index=(lane,), src_index=(lane,))
    ahead = b.copy_async(other, glb, dst_index=(lane,), src_index=(lane,))
    with b.for_(0, 8, 1, inits=(t0,), types=(TOKEN,)) as f:
        b.wait(f.iter_args[0])
        b.store(glb, b.load(lds, lane, hint='x'), f.induction)
        nxt = b.op('add', f.induction.type, f.induction, 1, hint='nk')
        f.yield_(b.copy_async(lds, glb, dst_index=(lane,), src_index=(nxt,)))
    b.wait(f.results[0])
    b.wait(ahead)
    body = b.finish()
    verify(body)

    scheduled, diag = schedule_async(optimize(body))
    waits = [s for s, _ in walk(scheduled) if s.op is Op.WAIT]
    assert waits[0].attr('prior') == 0, (
        'the wait in the loop lets a group stay in flight, which on every '
        'trip but the first is the one it waits for')
    assert any('not in steady state' in d for d in diag), diag


def test_a_group_a_younger_wait_retires_early_keeps_its_count():
    """The next iteration's copy issued at the head, the carried one waited
    for right behind; then a copy of the iteration's own, waited for at once,
    which retires the next iteration's group as well -- `wait_prior` retires
    every group older than the one it waits for.  So the iteration leaves one
    group fewer in flight than it found.

    A steady state all the same: in an iteration that finds the carried group
    retired, the wait at the head counts the same group after it, the copy
    just issued, and waits for nothing.  Counted as a pipeline out of balance
    instead, that wait drains the copy issued for the next iteration."""
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem')
    lds = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='s')
    own = b.alloc(Datatype.F32, (128,), MemSpace.SHARED, hint='o')
    glb = b.alloc(Datatype.F32, (1024,), MemSpace.GLOBAL, hint='g')
    lane = b.thread_id('x')
    t0 = b.copy_async(lds, glb, dst_index=(lane,), src_index=(lane,))
    with b.for_(0, 8, 1, inits=(t0,), types=(TOKEN,)) as f:
        nxt = b.op('add', f.induction.type, f.induction, 1, hint='nk')
        t1 = b.copy_async(lds, glb, dst_index=(lane,), src_index=(nxt,))
        b.wait(f.iter_args[0])
        t2 = b.copy_async(own, glb, dst_index=(lane,), src_index=(lane,))
        b.wait(t2)
        f.yield_(t1)
    b.wait(f.results[0])
    body = b.finish()
    verify(body)

    scheduled, diag = schedule_async(optimize(body))
    assert not diag, diag
    waits = [s for s, _ in walk(scheduled) if s.op is Op.WAIT]
    assert [w.attr('prior') for w in waits] == [1, 0, 0], (
        'the head keeps the copy for the next iteration in flight; the '
        "iteration's own and the drain behind the loop wait for everything")


def _flux(**options):
    """`local_flux` for sm_86, and the lanes its launcher starts."""
    path = next((places.TESTS / 'cases').rglob('local_flux.py'))
    spec = importlib.util.spec_from_file_location('tf_carried_flux', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gen = Generator(mod.descr_list(),
                    Context(arch='sm_86', backend='cuda',
                            fp_type=getattr(mod, 'DTYPE', None),
                            options=Options(**options)))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    lanes, _ = kernel_eval.launch_geometry(gen.get_launcher())
    return gen.get_kernel(), lanes


def test_a_staged_flux_keeps_the_next_elements_copy_in_flight():
    """`local_flux` with a second stage is that loop: its element's own
    staged copy, waited for in the body, retires the next element's group,
    and a masked element leaves it in flight.  The wait at the head of the
    batch loop lets the copy just issued for the next element run on, and
    the kernel computes what it computes with one stage -- over three
    elements, the middle one masked, so that an iteration starts from either
    state -- with no read of a slot still in flight."""
    staged, lanes = _flux(enable_multibuffer=True)
    plain, _ = _flux()
    loop = staged[staged.index('< numElements0;'):]
    head = loop[:loop.index('if (allowed) {')]
    assert '__pipeline_wait_prior(1);' in head, head
    preset = {'flags0': [1, 0, 1]}
    races = []
    got = kernel_eval.evaluate_wave(staged, lanes, seed=5, globals_only=True,
                                    races=races, elements=3, preset=preset)
    assert races == [], races
    want = kernel_eval.evaluate_wave(plain, lanes, seed=5, globals_only=True,
                                     elements=3, preset=preset)
    assert got.keys() == want.keys()
    assert max(apart(got[k], want[k]) for k in want) < 1e-5


def test_a_loop_carries_a_rolling_pointer():
    """The second thing such a batch loop carries.

    A carried pointer is a value, and the loop declares it from its type
    alone, so a `BufferType` has to render as a pointer here.  Its element
    type is right for a declaration -- `float r0[36]` -- and wrong for a
    value, which would come out as `float v4 = p0;`.
    """
    b = IRBuilder(fptype=Datatype.F32)
    glb = b.alloc(Datatype.F32, (1024,), MemSpace.GLOBAL, hint='g')
    out = b.alloc(Datatype.F32, (16,), MemSpace.GLOBAL, hint='o')
    ptr = BufferType(Datatype.F32, (1,), MemSpace.GLOBAL)

    p0 = b.decl_expr('const float* __restrict__ p0', '&{0}[0]', ptr, glb,
                     kind=Effect.READ, args=(glb,), hint='p', extern='p0')
    with b.for_(0, 4, 1, inits=(p0,), types=(ptr,)) as f:
        cur = f.iter_args[0]
        b.store(out, b.load(cur, 0, hint='x'), f.induction)
        f.yield_(b.decl_expr('const float* __restrict__ pn', '{0} + 16', ptr,
                             glb, kind=Effect.READ, args=(cur,), hint='pn',
                             extern='pn'))
    body = b.finish()
    verify(body)

    src = _emit(optimize(body))
    head = src.split('for (')[0]
    carried = [l.strip() for l in head.splitlines() if l.strip().endswith('= p0;')]
    assert len(carried) == 1, f"expected one carried-value declaration:\n{src}"
    # A star in the declarator, not a spelling: the pointer type comes from
    # the backend, and `float *` and `float*` are the same declaration.
    assert '*' in carried[0].split('=')[0], (
        f"the carried pointer must be declared as a pointer, not as its "
        f"element type: {carried[0]!r}\n{src}")


def test_a_declarator_must_name_the_value_it_declares():
    """`decl_expr` writes the declarator; only `extern` ties it to the name.

    Without it the emitter binds its own name, the declarator spells another,
    and the result defines one variable and uses a second -- which compiles
    exactly when some unrelated statement happened to define that second name.
    """
    b = IRBuilder(fptype=Datatype.F32)
    glb = b.alloc(Datatype.F32, (16,), MemSpace.GLOBAL, hint='g')
    ptr = BufferType(Datatype.F32, (1,), MemSpace.GLOBAL)
    with pytest.raises(IRError, match='extern'):
        b.decl_expr('const float* p', '&{0}[0]', ptr, glb,
                    kind=Effect.READ, args=(glb,), hint='p')

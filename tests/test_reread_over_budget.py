# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand loaded once is handed to a later operation only where it fits.

`pir.load_cse` gives a value read from memory to every later read of the same
location.  Within an operation that saves loads; from one operation to the
next it keeps the value live through everything in between, and where that
does not fit the register file the compiler spills it.  SeisSol's elastic
time derivative held its three star matrices through every step: 2 KB of
wave-uniform values a lane on sm_90, 1.8 to 2.3 KB of stack from order 4 in
double precision.  So a section's body that does not fit is built again with
each operation reading its operands itself, and kept where that needs fewer
registers (`Options.reread_over_budget`).

A body whose operations hand each other nothing would come out as it is, and
is not built again (`_LatestBuild`); how much that saves, and that no name
moves by it, is `test_generation_work`'s.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.backend.pir import BOOL, IRBuilder, MemSpace, load_cse
from tensorforge.backend.pir.core import Op, walk_stmts
from tensorforge.backend.writer import VarAlloc
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

CASE = (Path(__file__).parent / "cases" / "slicing"
        / "register_operand_control.py")


def _build(budget=None, **options):
    spec = importlib.util.spec_from_file_location("reread_case", CASE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch="sm_86", backend="cuda", fp_type=mod.DTYPE,
                  options=Options(**options))
    if budget is not None:
        ctx.target.hw.max_reg_per_thread = budget
    gen = Generator(mod.descr_list(), ctx, measure_pressure=True)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen, ctx


def _normalized(src):
    """The kernel without what names it: value numbers, the digest, and the
    banner line that lists the options asked for."""
    src = re.sub(r"\bv\d+_?", "vN", src)
    src = re.sub(r"(?m)^\s*// options:.*$", "", src)
    return re.sub(r"kernel_kernel_[0-9a-f]+", "kernel_K", src)


def test_an_operand_held_across_operations_is_read_again_where_it_does_not_fit():
    """The chain's operands, held from one product to the next, are 2 KB of
    wave-uniform values against 1020 B of registers; read by each product
    itself they fit with room to spare."""
    held, ctx = _build(reread_over_budget=False)
    budget = ctx.target.hw.max_reg_per_thread
    assert held.metrics.peak_pressure > budget
    reread, _ = _build()
    assert reread.metrics.peak_pressure <= ai.FIT_FRACTION * budget


def test_where_the_body_fits_the_operands_are_still_handed_on():
    """With room to spare nothing is built again: the loads stay shared."""
    roomy, _ = _build(budget=1 << 30)
    held, _ = _build(budget=1 << 30, reread_over_budget=False)
    assert _normalized(roomy.get_kernel()) == _normalized(held.get_kernel())


def _context(budget, scalar=None):
    hw = SimpleNamespace(max_reg_per_thread=budget,
                         max_scalar_reg_per_wave=scalar,
                         vec_unit_length=32)
    target = SimpleNamespace(hw=hw, explicit_simd=False)
    return SimpleNamespace(target=target)


def test_one_file_holds_both_where_the_target_has_one(monkeypatch):
    """NVIDIA's uniform datapath holds no floats: a value every lane agrees
    on takes a vector register like any other, so the sum is what fits."""
    monkeypatch.setattr(ai, "body_pressure",
                        lambda ctx, body, simd, lanes: (900, [300, 700]))
    assert ai._register_excess(_context(1000), ()) == 900 - 850
    assert ai._register_excess(_context(2000), ()) == 0


def test_two_files_are_held_apart_where_the_target_has_two(monkeypatch):
    """AMD keeps a wave-uniform value in an SGPR: the lane-varying peak goes
    against the vector file and the uniform one against the scalar file."""
    monkeypatch.setattr(ai, "body_pressure",
                        lambda ctx, body, simd, lanes: (900, [300, 700]))
    assert ai._register_excess(_context(1000, scalar=1000), ()) == 0
    assert ai._register_excess(_context(1000, scalar=400), ()) == 700 - 340
    assert ai._register_excess(_context(300, scalar=1000), ()) == 300 - 255


def test_no_budget_stated_asks_nothing():
    assert ai._register_excess(_context(None), ()) is None


# -- the bodies it is not asked of ------------------------------------------- #

def _read(reads, apart):
    """A body that reads one location of global memory once for each of
    `reads`, and what `load_cse` makes of it: how many loads it says an
    operation takes over from another, and how many it leaves.  A read is the
    number of its operation, 0 ahead of the first, and whether a guard stands
    over it; `apart` keeps the operations' loads apart."""
    builder = IRBuilder(fptype=Datatype.F32, context=SimpleNamespace(
        reread_per_operation=apart))
    buffer = builder.alloc(Datatype.F32, (16,), MemSpace.GLOBAL, hint='g')
    guard = builder.op('lt', BOOL, builder.thread_id('x'), 4)
    joined = 0
    for operation, guarded in reads:
        while joined < operation:
            builder.begin_operation()
            joined += 1
        builder.load(buffer, 0, predicate=guard if guarded else None)
    handed_on = []
    body = load_cse(builder.finish(), handed_on)
    return len(handed_on), sum(s.op == Op.LOAD for s in walk_stmts(body))


@pytest.mark.parametrize('reads, handed_on, left', [
    ([(1, False), (1, False), (2, True)], 1, 1),
    ([(1, False), (2, False), (3, False)], 2, 1),
    # Read ahead of the operations is read by none of them.
    ([(0, False), (1, False)], 1, 1),
    # What a guard leaves out does not stand in for a read without: that one
    # takes its place.
    ([(1, True), (2, False)], 1, 2),
    # An operation keeps what it loaded for itself either way.
    ([(1, False), (1, False)], 0, 1),
    ([(1, True), (1, False), (1, True)], 0, 2),
    ([(0, False), (0, False)], 0, 1),
])
def test_a_load_one_operation_takes_over_from_another_is_told(reads, handed_on,
                                                              left):
    """And where none is, the operations kept apart load what they load
    together."""
    assert _read(reads, apart=False) == (handed_on, left)
    if not handed_on:
        assert _read(reads, apart=True) == (0, left)


def test_an_operation_shares_an_address_whatever_it_loads():
    """What `asked_by` is said of is a number from memory, as what is kept to
    an operation: an address or an index loaded twice hands nothing on."""
    builder = IRBuilder(fptype=Datatype.F32)
    index = builder.alloc(Datatype.I32, (16,), MemSpace.GLOBAL, hint='i')
    for _ in range(2):
        builder.begin_operation()
        builder.load(index, 0)
    handed_on = []
    body = load_cse(builder.finish(), handed_on)
    assert not handed_on
    assert sum(s.op == Op.LOAD for s in walk_stmts(body)) == 1


def _builds():
    """`_LatestBuild` over builds that take two values' numbers and an
    object's for the body, and a value's behind it: one of them, as a function
    of what else happens behind the body, the windows decided so far, and the
    allocator."""
    context = SimpleNamespace(swizzle_decisions={})
    names = VarAlloc()
    latest = ai._LatestBuild(context, names)

    def attempt():
        names.next_index()
        names.next_index()
        names.next_object_index()
        return 'builder', 'body'

    def build(behind=lambda: None):
        def finish(builder, body):
            behind()
            return body, names.next_index()
        return latest.ended(finish)(*latest.begun(attempt)())
    return latest, build, context.swizzle_decisions, names


def test_a_build_left_out_takes_its_numbers():
    latest, build, _, names = _builds()
    body = build()
    assert names.mark() == (2, -1)
    assert latest.repeats(body)
    latest.leave_out()
    assert names.mark() == (5, -2)
    build()
    assert names.mark() == (8, -3)


def test_a_body_is_built_again_where_its_build_does_not_tell():
    """Where an operand is handed on, where a window is decided behind the
    writing of the body, which the next build then starts from, and where
    another build came after it."""
    latest, build, decided, _ = _builds()
    assert not latest.repeats(
        build(lambda: latest.handed_on.append('a load')))
    body = build()
    assert latest.repeats(body), 'told by the build before it'
    build()
    assert not latest.repeats(body)
    assert not latest.repeats(build(lambda: decided.update(window='xor')))
    assert latest.repeats(build())


def test_a_body_nothing_names_from_outside_is_left_out_as_well():
    latest = ai._LatestBuild(SimpleNamespace(swizzle_decisions={}), None)
    body = latest.ended(lambda builder, body: body)(
        *latest.begun(lambda: ('builder', 'body'))())
    assert latest.repeats(body)
    latest.leave_out()

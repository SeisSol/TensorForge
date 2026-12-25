# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What comes of another lane's registers is computed ahead of a lane guard.

IGC reads a lane of another register where the value is used, and what only a
guarded statement reads it computes in the arm of a branch.  The arms run one
after the other and share registers, so such a read may find what the arm ahead
of it wrote in the lanes the guard leaves out.  An SPMD SYCL kernel for PVC
hands the value through a volatile asm ahead of the guard (`tensorforge::pin`,
`pir.values.pin_crosslane_sources`), and the pipeline refuses a body with one
left out (`check_crosslane_pins`).

The first tests say what enters a guard, on small bodies: each is refused as it
is built, and passes with its pins.  The last ones read the text of whole
kernels, with a reader that knows nothing of the IR (`crosslane_text`).
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from conftest import _discover_cases
from crosslane_text import exposed
from harness import UNSUPPORTED
from harness.placement import placed
from tensorforge import toolchain
from tensorforge.backend.instructions import abstract_instruction
from tensorforge.backend.instructions.abstract_instruction import (
    _pin_crosslane)
from tensorforge.backend.pir import (BOOL, INDEX, BodyContext, IRBuilder,
                                     MemSpace, Op, emit, optimize, pipeline,
                                     standard_pipeline, verify)
from tensorforge.backend.pir.core import (IRError, ScalarType, Uniformity,
                                          walk_stmts)
from tensorforge.backend.pir.passes import converge_crosslane
from tensorforge.backend.pir import values
from tensorforge.backend.pir.pipeline import Rewrite
from tensorforge.backend.pir.values import (PIN, PinFacts,
                                            check_crosslane_pins,
                                            pin_crosslane_sources)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.common.operation import Operation
from tensorforge.generators.descriptions import ElementwiseDescr
from tensorforge.generators.generator import Generator
from test_image_lanes import (_at_once, _by_a_diagonal, _in_two_steps,
                              _product, _tensor)

ROOT = Path(__file__).resolve().parents[1]
HEADER = (ROOT / 'src' / 'tensorforge' / 'include' / 'tensorforge_device'
          / 'sycl_spmd.h')
BENCH = ROOT / 'tools' / 'bench'
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import suite  # noqa: E402

F32 = ScalarType(Datatype.F32)


class _Body:
    """A body to put a guard into.  `own` is this lane's value and `across`
    lane 1's, `inside` holds in lanes 0 to 2, `agreed` in all lanes or in
    none."""

    def __init__(self):
        self.b = b = IRBuilder(fptype=Datatype.F32, arena='shrMem')
        self.glb = b.alloc(Datatype.F32, (64,), MemSpace.GLOBAL, hint='g')
        self.lane = b.thread_id('x')
        self.inside = b.op('lt', BOOL, self.lane, 3, hint='inside')
        self.agreed = b.op('lt', BOOL, b.extern_value('n', INDEX), 3,
                           hint='agreed')
        self.own = b.load(self.glb, self.lane, hint='own')
        self.across = b.rawexpr(
            'sycl::group_broadcast(item.get_sub_group(), {0}, 1)', self.own,
            type_=F32, hint='across', pure=True, crosslane=True)

    def late(self):
        """Lane 1's value again, read where the body is now."""
        return self.b.rawexpr(
            'sycl::group_broadcast(item.get_sub_group(), {0}, 1)', self.own,
            type_=F32, hint='late', pure=True, crosslane=True)

    def twice(self, x, hint='y'):
        return self.b.op('mul', F32, x, 2.0, hint=hint)

    def pick(self, *args, hint='y'):
        return self.b.op('select', F32, *args, hint=hint)

    def registers(self, *shape):
        return self.b.alloc(Datatype.F32, shape or (2,), MemSpace.REGISTER,
                            hint='r', init='{}')

    def keep(self, v, at=0, **kw):
        """Stores `v`: every lane, or the ones of a `predicate`."""
        self.b.store(self.glb, v, self.b.op('add', INDEX, self.lane, at)
                     if at else self.lane, **kw)


def _pins(body, depth=0):
    """Of every pin: the value, the operation it stands right ahead of, and in
    how many regions."""
    out = []
    for i, s in enumerate(body):
        if s.op == Op.RAWSTMT and s.text == PIN:
            behind = next(t for t in body[i + 1:] if t.text != PIN)
            out.append((s.args[0].hint, str(behind.op), depth))
        for r in s.regions:
            out += _pins(r.body, depth + 1)
    return out


def _text(body, **options) -> str:
    """`body` as an SPMD SYCL kernel for PVC has it, in a kernel's lambda."""
    writer = Writer()
    emit(placed(body), writer,
         Context(arch='pvc', backend='oneapi', fp_type=Datatype.F32,
                 options=Options(**options)))
    return ('h.parallel_for(range, [=](sycl::nd_item<3> item) {\n'
            + writer.get_src() + '\n});\n')


# -- what enters a guard ---------------------------------------------------- #

ENTERS = {}


def _enters(*pins):
    def add(build):
        ENTERS[build.__name__[1:]] = build, list(pins)
        return build
    return add


@_enters(('across', 'store', 0))
def _a_predicated_store(t):
    t.keep(t.across, predicate=t.inside)


@_enters(('y', 'store', 0))
def _what_is_computed_from_it(t):
    """The value the guard takes, and not what it is computed from: that is
    computed with it."""
    t.keep(t.twice(t.across), predicate=t.inside)


@_enters(('across', 'if', 0))
def _a_branch(t):
    with t.b.if_(t.inside):
        t.keep(t.twice(t.across))


@_enters(('across', 'if', 0))
def _a_branch_that_hands_on(t):
    pick = t.b.if_else(t.inside, (F32,))
    with pick.then():
        pick.yield_(t.across)
    with pick.otherwise():
        pick.yield_(t.own)
    t.keep(pick.result)


@_enters(('across', 'for', 0))
def _a_loop_with_trips_of_the_lanes_own(t):
    with t.b.for_(0, t.lane, hint='i') as loop:
        t.keep(t.across, at=loop.induction)


@_enters(('across', 'rawblock', 0))
def _a_block_of_raw_text(t):
    with t.b.If('item.get_local_id(2) < 3'):
        t.keep(t.across)


@_enters(('across', 'select', 0))
def _an_arm_of_a_select(t):
    t.keep(t.pick(t.inside, t.across, 0.0))


@_enters(('across', 'select', 0))
def _the_other_arm_of_a_select(t):
    t.keep(t.pick(t.inside, 0.0, t.across))


@_enters(('small', 'and', 0))
def _the_right_of_a_conjunction(t):
    small = t.b.op('lt', BOOL, t.across, 1.0, hint='small')
    t.keep(t.own, predicate=t.b.op('and', BOOL, t.inside, small, hint='both'))


@_enters(('across', 'load', 0))
def _what_a_predicated_load_has_instead(t):
    t.keep(t.b.load(t.glb, t.lane, predicate=t.inside, other=t.across,
                    hint='y'), at=32)


@_enters(('across', 'store', 0))
def _a_store_behind_one_of_all_lanes(t):
    t.keep(t.across)
    t.keep(t.across, at=32, predicate=t.inside)


@_enters(('across', 'load', 0))
def _what_a_load_has_instead_and_all_lanes_stored(t):
    """It is no operand of the load: the last statement that has it as one is
    the store."""
    t.keep(t.across)
    _what_a_predicated_load_has_instead(t)


@_enters(('across', 'rawexpr', 0))
def _an_expression_with_a_condition(t):
    t.keep(t.b.rawexpr('{0} ? {1} : 0.0f', t.inside, t.across, type_=F32,
                       hint='y'))


def _put_away(t, value, elem=Datatype.F32):
    """`value` out of a register it was put into.  Every lane reads the same
    slot, and nothing says of what is read there that it is the lane's own."""
    r = t.b.alloc(elem, (1,), MemSpace.REGISTER, hint='m', init='{}')
    t.b.store(r, value, 0)
    back = t.b.load(r, 0, hint='held')
    assert back.uniformity is Uniformity.GRID and back.layout is None
    return back


def _mask(t):
    return t.b.op('ne', BOOL, _put_away(t, t.own), 0.0, hint='mask')


@_enters(('across', 'select', 0))
def _an_arm_under_a_condition_out_of_registers(t):
    t.keep(t.pick(_mask(t), t.across, 0.0))


@_enters(('across', 'store', 0))
def _a_store_under_a_condition_out_of_registers(t):
    t.keep(t.across, predicate=_mask(t))


@_enters(('across', 'if', 0))
def _a_branch_on_a_condition_out_of_registers(t):
    with t.b.if_(_mask(t)):
        t.keep(t.twice(t.across))


@_enters(('across', 'for', 0))
def _an_arm_under_a_condition_a_loop_carries(t):
    with t.b.for_(0, 4, inits=(_put_away(t, t.own),), types=(F32,),
                  hint='i') as loop:
        mask = t.b.op('ne', BOOL, loop.iter_args[0], 0.0, hint='mask')
        t.keep(t.pick(mask, t.across, 0.0), at=loop.induction)
        loop.yield_(t.twice(loop.iter_args[0]))


@_enters(('across', 'for', 0))
def _a_loop_with_trips_out_of_registers(t):
    with t.b.for_(0, _put_away(t, t.lane, Datatype.I32), hint='i') as loop:
        t.keep(t.across, at=loop.induction)


@_enters(('across', 'store', 0))
def _a_register_a_branch_loads(t):
    r = t.registers()
    t.b.store(r, t.across, 0)
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 0, hint='back'))


@_enters(('acc', 'if', 0), ('acc', 'if', 0))
def _a_sum_written_in_place(t):
    """Once for each branch: what is added in between makes it another
    value."""
    acc = t.b.declare(hint='acc')
    for at in (0, 32):
        t.b.accumulate(acc, t.across)
        with t.b.if_(t.inside):
            t.keep(acc, at=at)


@_enters(('acc', 'if', 1))
def _a_sum_a_loop_adds_to(t):
    """In the loop, although the sum is declared ahead of it: every trip makes
    it another value."""
    acc = t.b.declare(hint='acc')
    with t.b.for_(0, 4, hint='i') as loop:
        t.b.accumulate(acc, t.across)
        with t.b.if_(t.inside):
            t.keep(acc, at=loop.induction)


@_enters(('y', 'store', 0))
def _a_register_one_arm_filled(t):
    r = t.registers()
    with t.b.if_(t.agreed):
        t.b.store(r, t.across, 0)
    t.keep(t.b.load(r, 0, hint='y'), predicate=t.inside)


@_enters(('across', 'for', 0))
def _what_a_loop_of_the_lanes_own_starts_from(t):
    with t.b.for_(0, t.lane, inits=(t.across,), types=(F32,),
                  hint='i') as loop:
        loop.yield_(t.twice(loop.iter_args[0]))
    t.keep(loop.result)


@_enters(('res0', 'store', 0))
def _the_sum_a_loop_carried(t):
    with t.b.for_(0, 4, inits=(t.b.const(0.0),), types=(F32,),
                  hint='i') as loop:
        loop.yield_(t.b.op('add', F32, loop.iter_args[0], t.across,
                           hint='sum'))
    t.keep(loop.result, predicate=t.inside)


@_enters(('acc0', 'store', 1))
def _what_the_trip_before_handed_on(t):
    """The first trip has a zero there, and the walk of the first trip meets
    nothing."""
    with t.b.for_(0, 4, inits=(t.b.const(0.0),), types=(F32,),
                  hint='i') as loop:
        t.keep(loop.iter_args[0], predicate=t.inside)
        loop.yield_(t.across)


@_enters(('sel0', 'store', 0))
def _what_a_branch_of_all_lanes_handed_on(t):
    pick = t.b.if_else(t.agreed, (F32,))
    with pick.then():
        pick.yield_(t.across)
    with pick.otherwise():
        pick.yield_(t.own)
    t.keep(pick.result, predicate=t.inside)


@_enters(('across', 'for', 0))
def _a_guard_in_a_loop(t):
    """Once, ahead of the loop."""
    with t.b.for_(0, 4, hint='i') as loop:
        t.keep(t.across, at=loop.induction, predicate=t.inside)


@_enters(('y', 'store', 1))
def _a_guard_in_the_loop_that_computes_it(t):
    with t.b.for_(0, 4, hint='i') as loop:
        y = t.b.op('add', F32, t.across, t.b.load(
            t.glb, loop.induction, hint='x'), hint='y')
        t.keep(y, at=loop.induction, predicate=t.inside)


@_enters(('across', 'store', 0))
def _two_guards(t):
    """Once, ahead of the first; and nothing of what is computed from it
    behind the pin."""
    t.keep(t.across, predicate=t.inside)
    t.keep(t.across, at=16, predicate=t.inside)
    t.keep(t.twice(t.across), at=32, predicate=t.inside)


@_enters(('across', 'for', 0))
def _a_pin_that_leaves_another_nothing_to_do(t):
    """`y` is met first and `across`, which it is computed from, behind it:
    the pin of `across` stands ahead of the loop, and `y` needs none."""
    with t.b.for_(0, 4, hint='i') as loop:
        t.keep(t.b.op('add', F32, t.across, t.b.load(
            t.glb, loop.induction, hint='x'), hint='y'),
            at=loop.induction, predicate=t.inside)
        t.keep(t.across, at=32, predicate=t.inside)


@_enters(('across', 'for', 0))
def _an_element_a_loop_fills(t):
    """Every other one of them, and the branch reads the third."""
    r = t.registers(10)
    with t.b.for_(0, 5, hint='i') as loop:
        t.b.store(r, t.across, t.b.op('mul', INDEX, loop.induction, 2))
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 4, hint='back'))


@_enters(('across', 'store', 0))
def _an_element_a_loop_reads(t):
    """In its last trip."""
    r = t.registers(10)
    t.b.store(r, t.across, 9)
    with t.b.for_(0, 5, hint='i') as loop:
        at = t.b.op('add', INDEX, 1, t.b.op('mul', INDEX, loop.induction, 2))
        with t.b.if_(t.inside):
            t.keep(t.b.load(r, at, hint='back'), at=loop.induction)


@_enters(('across', 'store', 0))
def _an_element_by_two_indices(t):
    """`r[1, 2]` of 3 x 4 is `r[7]`."""
    r = t.registers(3, 4)
    t.b.store(r, t.across, 1, 2)
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 7, hint='back'))


@_enters(('pair', 'store', 0))
def _the_second_of_two_numbers_stored_at_once(t):
    r = t.registers(4)
    t.b.store(r, t.b.pack(ScalarType(Datatype.F32, 2), t.own, t.across,
                          hint='pair'), 0, align=8)
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 1, hint='back'))


@_enters(('across', 'store', 0))
def _an_element_the_lane_picks(t):
    """It may be any."""
    r = t.registers()
    t.b.store(r, t.across, 0)
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, t.b.op('rem', INDEX, t.lane, 2), hint='back'))


@_enters(('across', 'for', 0))
def _an_element_of_a_loop_whose_trips_nothing_counts(t):
    r = t.registers()
    with t.b.for_(0, t.b.extern_value('m', INDEX), hint='i') as loop:
        t.b.store(r, t.across, loop.induction)
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 1, hint='back'))


@pytest.mark.parametrize('name', ENTERS)
def test_what_enters_a_guard_is_pinned_ahead_of_it(name):
    build, pins = ENTERS[name]
    t = _Body()
    build(t)
    body = t.b.finish()
    with pytest.raises(IRError, match='enters a lane guard with'):
        check_crosslane_pins(body)
    out = pin_crosslane_sources(body)
    assert _pins(out) == pins
    check_crosslane_pins(out)
    assert verify(out, strict=False) == []
    # The statements are the body's, and nothing but the pins is new.
    kept = [s for s in walk_stmts(out) if s.text != PIN]
    assert [(s.op, s.target) for s in kept] == [
        (s.op, s.target) for s in walk_stmts(body)]
    # The text says the same, to a reader that knows nothing of the IR.
    assert exposed(_text(body)) and not exposed(_text(out))


@pytest.mark.parametrize('split', [True, False])
def test_a_load_under_a_predicate_pins_what_it_takes_from_registers(split):
    """A select over what a register holds: that is pinned between the read
    and the select, which the read is written ahead of for it, whatever
    `Options.split_predicated_load` says."""
    t = _Body()
    r = t.registers()
    t.b.store(r, t.across, 0)
    t.keep(t.b.load(r, 0, predicate=t.inside, hint='y'))
    body = t.b.finish()
    with pytest.raises(IRError, match='what .*y.* is selected from'):
        check_crosslane_pins(body)
    out = pin_crosslane_sources(body)
    assert _pins(out) == []
    check_crosslane_pins(out)
    src = _text(out, split_predicated_load=split)
    assert re.search(r'float (\w+) = \w+\[0\];\n'
                     r'\s*tensorforge::pin\(\1\);\n'
                     r'\s*float \w+ = \w+ \? \(\1\) : ', src), src
    assert exposed(_text(body)) and not exposed(src)


def test_a_slot_of_the_lane_is_a_register():
    """What a lane keeps for itself in shared memory (`alloc(own=True)`, as
    `budget.spill_shared` does) is what it stored there, and a compiler may
    compute it where it is loaded."""
    t = _Body()
    slot = t.b.alloc(Datatype.F32, (1,), MemSpace.SHARED, hint='slot',
                     own=True)
    t.b.store(slot, t.across, 0)
    with t.b.if_(t.inside):
        t.keep(t.b.load(slot, 0, hint='back'))
    body = t.b.finish()
    with pytest.raises(IRError, match='enters a lane guard with `store`'):
        check_crosslane_pins(body)
    assert _pins(pin_crosslane_sources(body)) == [('across', 'store', 0)]


def test_a_read_only_some_lanes_make_is_refused():
    """A pin ahead of the guard holds a value, and the read takes a lane of
    a register in the arm, whatever holds that.  Ahead of the guard, where
    `converge_crosslane` takes it, it is a value like any other."""
    t = _Body()
    with t.b.if_(t.inside):
        t.keep(t.late())
    body = t.b.finish()
    assert pin_crosslane_sources(body) is body
    with pytest.raises(IRError, match='late.* by some of them only'):
        check_crosslane_pins(body)
    assert exposed(_text(body))
    out = pin_crosslane_sources(converge_crosslane(body))
    check_crosslane_pins(out)
    assert _pins(out) == [('late', 'if', 0)]
    assert not exposed(_text(out))


def test_a_read_in_an_expression_with_a_condition_is_refused():
    t = _Body()
    t.keep(t.b.rawexpr(
        '{0} ? sycl::group_broadcast(item.get_sub_group(), {1}, 1) : 0.0f',
        t.inside, t.own, type_=F32, hint='y', crosslane=True))
    body = t.b.finish()
    with pytest.raises(IRError, match='y.* by some of them only'):
        check_crosslane_pins(pin_crosslane_sources(body))
    assert exposed(_text(body))


# -- what does not ----------------------------------------------------------- #

KEEPS = {}


def _keeps(build):
    KEEPS[build.__name__[1:]] = build
    return build


@_keeps
def _a_store_of_every_lane(t):
    t.keep(t.across)


@_keeps
def _a_condition_the_lanes_agree_on(t):
    t.keep(t.across, predicate=t.agreed)
    t.keep(t.pick(t.agreed, t.across, 0.0), at=16)
    with t.b.if_(t.agreed):
        t.keep(t.across, at=32)


@_keeps
def _a_read_all_lanes_make(t):
    with t.b.if_(t.agreed):
        t.keep(t.late())


@_keeps
def _a_condition_of_the_multiplication(t):
    """Its lanes agree, and a lane reads no others."""
    active = t.b.extern_value('active', BOOL, uniform=Uniformity.MULT)
    t.keep(t.across, predicate=active)


@_keeps
def _an_elements_mask(t):
    """A whole multiplication skips the element, and no lane reads another
    multiplication's."""
    with t.b.If('batchIdActive0', guard='element'):
        t.keep(t.across)


@_keeps
def _what_a_lane_computed_from_its_own(t):
    t.keep(t.twice(t.own), predicate=t.inside)
    t.keep(t.across, at=16)


@_keeps
def _a_condition_computed_from_it(t):
    """Every lane asks the condition; what it decides on is each lane's
    own."""
    small = t.b.op('lt', BOOL, t.across, 1.0, hint='small')
    t.keep(t.pick(small, t.own, 0.0))
    t.keep(t.own, at=16, predicate=small)


@_keeps
def _a_register_every_lane_loads(t):
    r = t.registers()
    t.b.store(r, t.across, 0)
    t.keep(t.b.load(r, 0, hint='back'))


@_keeps
def _the_element_beside_it(t):
    """A guard reads one element of a register, and the other holds what came
    of the read: the compiler computes nothing of that in the guard.  Nor
    where the guard reads the same element of another register."""
    r, other = t.registers(), t.registers()
    t.b.store(r, t.across, 0)
    t.b.store(r, t.own, 1)
    t.b.store(other, t.own, 0)
    t.keep(t.b.load(r, 0, hint='all'))
    with t.b.if_(t.inside):
        t.keep(t.b.load(r, 1, hint='back'), at=16)
    t.keep(t.b.load(r, 1, predicate=t.inside, hint='some'), at=32)
    t.keep(t.b.load(other, 0, predicate=t.inside, hint='some'), at=48)


@_keeps
def _the_elements_between_those_of_a_loop(t):
    """Two rows of five columns, a row a loop, as a product leaves them: the
    first of every lane, the second of the ones inside."""
    r = t.registers(2, 5)
    for row, v in enumerate((t.across, t.own)):
        with t.b.for_(0, 5, hint='i') as loop:
            at = t.b.op('add', INDEX, row,
                        t.b.op('mul', INDEX, loop.induction, 2))
            t.b.store(r, v, at, predicate=t.inside if row else None)
    for row in range(2):
        with t.b.for_(0, 5, hint='i') as loop:
            at = t.b.op('add', INDEX, row,
                        t.b.op('mul', INDEX, loop.induction, 2))
            t.keep(t.b.load(r, at, hint='back'), at=loop.induction,
                   predicate=t.inside if row else None)


@_keeps
def _a_loop_that_carries_both(t):
    """Of the two values it carries one goes into the guard, and that is the
    lane's own."""
    with t.b.for_(0, 4, inits=(t.own, t.across), types=(F32, F32),
                  hint='i') as loop:
        mine, theirs = loop.iter_args
        t.keep(mine, at=loop.induction, predicate=t.inside)
        loop.yield_(t.twice(mine), theirs)
    t.keep(loop.results[1], at=32)


@_keeps
def _a_loop_all_lanes_run(t):
    with t.b.for_(0, 4, hint='i') as loop:
        t.keep(t.across, at=loop.induction)


@pytest.mark.parametrize('name', KEEPS)
def test_a_body_without_a_guard_stays_as_it_is(name):
    t = _Body()
    KEEPS[name](t)
    body = t.b.finish()
    check_crosslane_pins(body)
    assert pin_crosslane_sources(body) is body
    assert not exposed(_text(body))


def test_a_row_under_a_condition_is_pinned_once():
    """The step that puts the second row into registers pins it, and the ones
    behind compute from what those hold.  The first row stands beside it, is
    no less another lane's, and has no guard.  Pinned again with every step, a
    kernel of sam(oa)^2 for 19 points on 16 lanes had 32 pins where it needs
    18, and took a fifth longer on the Max 1550 than with none."""
    t = _Body()
    held = t.registers()
    for at, v in enumerate((t.late(), t.twice(t.across, 'second'))):
        t.b.store(held, v, at, predicate=t.inside if at else None)
    for _ in range(3):
        after = t.registers()
        for at in range(2):
            t.b.store(after, t.twice(t.b.load(held, at, hint='x'), 'step'), at,
                      predicate=t.inside if at else None)
        held = after
    t.keep(t.b.load(held, 0, hint='x'))
    t.keep(t.b.load(held, 1, predicate=t.inside, hint='x'), at=16,
           predicate=t.inside)
    body = t.b.finish()
    assert exposed(_text(body))
    out = pin_crosslane_sources(body)
    assert _pins(out) == [('second', 'store', 0)]
    check_crosslane_pins(out)
    assert not exposed(_text(out))


# -- what several pins feed ------------------------------------------------- #

GATHERS = {}


def _gathers(*pins):
    def add(build):
        GATHERS[build.__name__[1:]] = build, list(pins)
        return build
    return add


def _term(t, hint, of=None):
    """Another lane's value where the lane is inside, else a zero: the value
    is pinned ahead of the select."""
    return t.pick(t.inside, t.late() if of is None else of, 0.0, hint=hint)


def _sum(t, *terms, hint='sum'):
    return t.b.op('add', F32, *terms, hint=hint)


@_gathers(('late', 'select', 0), ('late', 'select', 0), ('sum', 'store', 0))
def _a_sum_a_guard_takes(t):
    t.keep(_sum(t, _term(t, 'one'), _term(t, 'two')), predicate=t.inside)


@_gathers(('late', 'select', 0), ('late', 'select', 0), ('sum', 'if', 0))
def _a_sum_a_branch_takes(t):
    both = _sum(t, _term(t, 'one'), _term(t, 'two'))
    with t.b.if_(t.inside):
        t.keep(t.twice(both))


@_gathers(('late', 'select', 0), ('late', 'select', 0), ('late', 'select', 0),
          ('sum', 'store', 0), ('more', 'store', 0))
def _a_sum_that_goes_on_behind_its_pin(t):
    """Pinned it is one term of the next."""
    both = _sum(t, _term(t, 'one'), _term(t, 'two'))
    three = _term(t, 'three')
    t.keep(both, predicate=t.inside)
    t.keep(_sum(t, both, three, hint='more'), at=16, predicate=t.inside)


@_gathers(('late', 'select', 1), ('res0', 'store', 0))
def _a_sum_over_the_trips_of_a_loop(t):
    """One pin in the text, and one a trip in the kernel."""
    with t.b.for_(0, 4, inits=(t.b.const(0.0),), types=(F32,),
                  hint='i') as loop:
        loop.yield_(_sum(t, loop.iter_args[0], _term(t, 'one')))
    t.keep(loop.result, predicate=t.inside)


@_gathers(('sum', 'store', 0))
def _a_sum_of_what_two_loads_took_from_registers(t):
    """Each load pins what it takes, ahead of the select over it."""
    terms = []
    for hint in ('one', 'two'):
        r = t.registers()
        t.b.store(r, t.late(), 0)
        terms.append(t.b.load(r, 0, predicate=t.inside, hint=hint))
    t.keep(_sum(t, *terms), predicate=t.inside)


@_gathers(('late', 'select', 0))
def _what_one_pin_feeds(t):
    t.keep(t.twice(_term(t, 'one')), predicate=t.inside)


@_gathers(('across', 'select', 0))
def _a_sum_over_one_pinned_value(t):
    """Moved into the guard, it leaves one register behind as it would
    itself.  Two terms with the same operands would be one value."""
    other = t.pick(t.inside, t.across, 1.0, hint='two')
    t.keep(_sum(t, _term(t, 'one', t.across), other), predicate=t.inside)


@_gathers(('late', 'select', 0), ('late', 'select', 0))
def _a_sum_every_lane_takes(t):
    t.keep(_sum(t, _term(t, 'one'), _term(t, 'two')))


@_gathers(('late', 'select', 0), ('late', 'select', 0))
def _a_condition_on_several(t):
    """A pin takes numbers: `tensorforge::pin` refuses a bool."""
    less = t.b.op('lt', BOOL, _term(t, 'one'), _term(t, 'two'), hint='less')
    t.keep(t.own, predicate=t.b.op('and', BOOL, t.inside, less, hint='both'))


@pytest.mark.parametrize('name', GATHERS)
def test_what_several_pins_feed_is_pinned_ahead_of_a_guard(name):
    """For the registers' sake: IGC would move the sum into the guard and
    leave each term's pin a register until then."""
    build, pins = GATHERS[name]
    t = _Body()
    build(t)
    out = pin_crosslane_sources(t.b.finish())
    assert sorted(_pins(out)) == sorted(pins)
    check_crosslane_pins(out)
    assert verify(out, strict=False) == []


def test_a_sum_over_several_pins_is_right_without_its_own():
    """The check asks for the pins that a kernel is wrong without."""
    t = _Body()
    _a_sum_a_guard_takes(t)
    out = pin_crosslane_sources(t.b.finish())
    without = tuple(s for s in out
                    if not (s.text == PIN and s.args[0].hint == 'sum'))
    assert len(without) == len(out) - 1
    check_crosslane_pins(without)


def test_the_other_place_for_a_pin():
    """`definition`: right behind the value, whatever stands between it and
    the guard."""
    t = _Body()
    y = t.twice(t.across)
    t.keep(t.own, at=16)
    with t.b.if_(t.inside):
        t.keep(y)
    body = t.b.finish()
    assert _pins(pin_crosslane_sources(body)) == [('y', 'if', 0)]
    out = pin_crosslane_sources(body, 'definition')
    order = list(out)
    (at,) = [i for i, s in enumerate(order) if s.text == PIN]
    assert order[at - 1].target == (y,)
    check_crosslane_pins(out)


# -- what the walks know of a body ------------------------------------------- #

BODIES = {**{name: build for name, (build, _) in ENTERS.items()},
          **{name: build for name, (build, _) in GATHERS.items()}, **KEEPS}


def _told(facts, body):
    """All `facts` says of `body`, in the order of its statements."""
    order = walk_stmts(body)
    defined = [v for s in order
               for v in (*s.target, *(a for r in s.regions for a in r.args))]
    return dict(
        of=[None if fact is None else
            {name: getattr(fact, name) for name in fact.__slots__}
            for fact in (facts.of.get(id(s)) for s in order)],
        behind=[id(facts.behind(v)) for v in defined],
        partial=[order.index(s) for s in facts.partial],
        mutable=facts.mutable, made=facts.made, level=facts.level)


@pytest.mark.parametrize('where', ['use', 'definition'])
@pytest.mark.parametrize('name', BODIES)
def test_what_is_known_of_a_body_holds_with_its_pins_in_it(name, where):
    """A pin computes nothing and opens no guard, so the walk behind the one
    that places the first pins, and the check of them all, need not read the
    body again: what they go by is what a body read afresh says."""
    t = _Body()
    BODIES[name](t)
    known = []
    out = pin_crosslane_sources(t.b.finish(), where, known)
    facts, = known
    assert facts.body is out
    assert _told(facts, out) == _told(PinFacts(out), out)
    pins = [s for s in walk_stmts(out) if s.text == PIN]
    assert not any(id(s) in facts.of for s in pins)
    assert len(facts.of) == len(walk_stmts(out)) - len(pins)


def test_a_body_is_read_once_for_its_pins(monkeypatch):
    """What the statements read, write and guard, which the pins, those of
    what several pins feed, and the check each go by: 3 % of the time SeisSol's
    order-6 kernels take to generate for PVC where each finds it for
    itself."""
    read = []
    registers = values._Registers
    monkeypatch.setattr(values, '_Registers', lambda *a: (
        read.append(1), registers(*a))[1])
    t = _Body()
    _a_sum_a_guard_takes(t)
    assert 'tensorforge::pin(' in _text(optimize(t.b.finish(),
                                                 pin_crosslane='use'))
    assert len(read) == 1


def test_what_nothing_reads_any_more_is_let_go(monkeypatch):
    """A loop is walked from a copy of what is loose ahead of it, until a trip
    adds nothing: of a body that goes on for thousands of statements nearly
    all of that is read no more."""
    loose = []
    walked = values._Loose._loop
    monkeypatch.setattr(values._Loose, '_loop', lambda self, *a: (
        loose.append(len(self.loose)), walked(self, *a))[1])
    t = _Body()
    for i in range(8):
        t.keep(t.b.op('mul', F32, t.across, i + 2.0, hint='y'), at=i)
        with t.b.for_(0, 2, hint='i') as loop:
            t.keep(t.own, at=loop.induction)
    t.keep(t.across, predicate=t.inside)
    assert _pins(pin_crosslane_sources(t.b.finish())) == [
        ('across', 'store', 0)]
    assert set(loose) == {1}


def test_a_check_goes_by_the_body_it_is_given():
    """What was found of the body with its pins says nothing of another one,
    which a pass behind them may have made of it."""
    t = _Body()
    t.keep(t.across, predicate=t.inside)
    known = []
    out = pin_crosslane_sources(t.b.finish(), known=known)
    check_crosslane_pins(out, known=known)
    without = tuple(s for s in out if s.text != PIN)
    with pytest.raises(IRError, match='enters a lane guard with `store`'):
        check_crosslane_pins(without, known=known)


# -- in the pipeline --------------------------------------------------------- #

@pytest.mark.parametrize('name', ENTERS)
def test_a_body_is_pinned_behind_the_other_passes(name):
    t = _Body()
    ENTERS[name][0](t)
    src = _text(optimize(t.b.finish(), pin_crosslane='use'))
    assert 'tensorforge::pin(' in src and not exposed(src)
    t = _Body()
    ENTERS[name][0](t)
    assert 'tensorforge::pin(' not in _text(optimize(t.b.finish()))


def test_a_value_the_pins_leave_out_is_refused(monkeypatch):
    monkeypatch.setattr(pipeline, 'pin_crosslane_sources',
                        lambda body, where, known: body)
    t = _Body()
    t.keep(t.across, predicate=t.inside)
    with pytest.raises(IRError, match='somewhere: .*across.* enters a lane '
                                      'guard with `store`'):
        optimize(t.b.finish(), pin_crosslane='use', where='somewhere')


def test_a_guard_put_in_behind_the_pins_fails_the_run():
    """A pass behind them that does not say it keeps them has undone them."""
    t = _Body()
    t.keep(t.across)
    pm = standard_pipeline(pin_crosslane='use')
    pm.add(Rewrite('guards', lambda body: body, preserves=('scheduled',)))
    with pytest.raises(GenerationError, match='pinned'):
        pm.run(BodyContext(t.b.finish()))


def _asked(backend='oneapi', arch='pvc', **options):
    """Where a kernel has its pins, and whether it includes `sycl_spmd.h`,
    which declares what they call, with nothing else in it that would."""
    context = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                      options=Options(sycl_split_broadcast=0,
                                      spmd_block_runs=False, **options))
    return (_pin_crosslane(context),
            'tensorforge_device/sycl_spmd.h' in context.target.headers())


@pytest.mark.parametrize('backend, arch, where', [
    ('oneapi', 'pvc', 'use'), ('esimd', 'pvc', ''), ('acpp', 'pvc', ''),
    ('acpp', 'generic', ''), ('oneapi', 'sm_90', ''), ('cuda', 'sm_90', ''),
    ('hip', 'gfx942', '')])
def test_who_has_the_pins(backend, arch, where):
    """DPC++ on PVC, with the register blocks as values and without."""
    assert _asked(backend, arch) == _asked(backend, arch, register_values=True)
    assert _asked(backend, arch) == (where, bool(where))
    assert _asked(backend, arch, crosslane_pins='none') == ('', False)
    assert _asked(backend, arch, crosslane_pins='definition') == (
        'definition' if where else '', bool(where))


@pytest.mark.parametrize('revision', [
    None, '27642', '39395.13', '39758', '40196.8', '41000.2'])
def test_the_pins_do_not_wait_for_a_compiler_to_need_them(monkeypatch,
                                                          revision):
    """Of the versions tried none is right without, and a JIT build does not
    say which one it gets."""
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: revision)
    assert _asked() == ('use', True)


@pytest.mark.parametrize('revision, where', [
    ('40196.8', ''), ('40196', ''), ('40197', 'use'), ('39758', 'use'),
    (None, 'use')])
def test_a_compiler_that_does_without_the_pins(monkeypatch, revision, where):
    """One entry in the list turns them off for its version alone, and the
    header with them, but not for who asks for them."""
    monkeypatch.setattr(abstract_instruction, 'UNPINNED_REVISIONS', ('40196',))
    monkeypatch.setattr(toolchain, 'intel_neo_revision', lambda *a: revision)
    assert _asked() == (where, bool(where))
    assert _asked(crosslane_pins='use') == ('use', True)
    assert _asked(crosslane_pins='none') == ('', False)


def _device_and_host(head):
    """What the two passes of a SYCL compiler see of the function of the SPMD
    header that starts with `head`."""
    text = HEADER.read_text()
    start = text.index(head)
    body = text[start:text.index('\n}\n', start)]
    before, rest = body.split('#if defined(__SYCL_DEVICE_ONLY__)\n')
    device, rest = rest.split('#else\n')
    host, after = rest.split('#endif')
    return before + device + after, before + host + after


def test_the_asm_of_a_pin_is_one_igc_copies():
    """IGC leaves an asm with an empty text out, and with it the copy of the
    operand into the result, so that what is read behind the pin is a register
    nothing has written.  With a text, "rw" is the one constraint for a
    register it takes, and the host's compiler does not know it.  And it copies
    where the operand is read once more behind the asm alone: in one variable
    with the result, a select between two pins was wrong with 1.0.15468."""
    device, host = _device_and_host('template <typename T> inline void pin(')
    assert re.search(r'const T taken = x;\s*'
                     r'__asm__ volatile\(" " : "\+rw"\(x\)\);\s*'
                     r'__asm__ volatile\("" : : "rw"\(taken\)\);', device)
    assert device.count('__asm__') == 2
    assert 'asm' not in host


def test_a_pin_refuses_a_bool():
    """The OpenCL CPU device keeps a sub-group's bools in one register, a bit a
    lane, and lane 0 read them all behind the asm, 146 where a 0 was due.  No
    kernel pins one."""
    for text in _device_and_host('template <typename T> inline void pin('):
        assert 'static_assert(!std::is_same_v<T, bool>,' in text


def test_a_pinned_vector_goes_element_by_element():
    """IGC takes nothing wider than 8 bytes through an asm.  SeisSol's F32
    `volume` of orders 5 and 6 writes four numbers of an element at once,
    computed from operators broadcast to lanes that hold an element each."""
    device, _ = _device_and_host('template <typename T> inline void pin(')
    narrow, wide = device.split('} else {')
    assert 'sizeof(T) <= 8' in narrow and '__asm__' in narrow
    assert '__asm__' not in wide
    assert re.search(r'Element element = x\[k\];\s*pin\(element\);\s*'
                     r'x\[k\] = element;', wide)
    src = _seissol('elastic-5-s-s1', 'gpu_volume')
    assert re.search(r'sycl::vec<float, 4> (\w+) = \{[^}]*\};\n'
                     r'\s*tensorforge::pin\(\1\);\n', src)


# -- whole kernels ----------------------------------------------------------- #

def _kernel(descrs, dtype, attrs=None, **options):
    """The text of an SPMD SYCL kernel for PVC."""
    gen = Generator(descrs, Context(arch='pvc', backend='oneapi',
                                    fp_type=dtype, options=Options(**options)),
                    attrs=attrs)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    return gen.get_kernel()


def _seissol(capture, name, **options):
    """The text of a kernel SeisSol builds."""
    path = BENCH / 'data' / 'seissol63' / 'oneapi' / f'{capture}.json.xz'
    (w,) = [w for w in suite.from_dump(path) if w.name == name]
    return _kernel(w.descrs(), w.datatype, w.attrs, **options)


CASES = {case.NAME: case for case in _discover_cases()}


def _case(name, **options):
    case = CASES[name]
    return _kernel(case.descr_list(), case.DTYPE, getattr(case, 'ATTRS', None),
                   **{**getattr(case, 'OPTIONS', {}), **options})


@pytest.mark.parametrize('name', CASES)
def test_no_case_leaves_a_value_to_the_lanes_of_a_guard(name):
    try:
        src = _case(name)
    except UNSUPPORTED as refused:
        pytest.skip(str(refused))
    assert not exposed(src)


#: Texts with `v2`, a value of lane 0, in an array, and whether they leave it
#: to the lanes of a guard: what the reader of the text itself has to know.
_IN_A_GUARD = 'if (v0 < 1) {\n  m[0] = r[1];\n}\n'
_ARRAYS = {
    'the element read in a guard': (
        True, 'double r[2]{};\nr[1] = v2;\n' + _IN_A_GUARD),
    'the one beside it': (
        False, 'double r[2]{};\nr[0] = v2;\nr[1] = v1;\n' + _IN_A_GUARD),
    'by numbers that say their type': (
        False, 'double r[2]{};\nr[0_i32] = v2;\nr[1_i32] = v1;\n'
               + _IN_A_GUARD),
    'the array of that name in another block': (
        False, '{\ndouble r[2]{};\nr[1] = v1;\n' + _IN_A_GUARD + '}\n'
               '{\ndouble r[2]{};\nr[1] = v2;\n}\n'),
    'the second of two of one name': (
        True, '{\ndouble r[2]{};\nr[1] = v1;\n' + _IN_A_GUARD + '}\n'
              '{\ndouble r[2]{};\nr[1] = v2;\n' + _IN_A_GUARD + '}\n')}


@pytest.mark.parametrize('name', _ARRAYS)
def test_what_the_reader_of_the_text_makes_of_an_array(name):
    left, uses = _ARRAYS[name]
    src = ('cgh.parallel_for(range, [=](sycl::nd_item<3> item) {\n'
           'int32_t v0 = item.get_local_id(2);\n'
           'double v1 = m[v0];\n'
           'double v2 = v1 * sycl::group_broadcast(item.get_sub_group(), v1, '
           '0);\n' + uses + '});\n')
    assert bool(exposed(src)) == left


@pytest.mark.parametrize('kernel', [_at_once, _in_two_steps, _by_a_diagonal])
def test_the_weighted_sums(kernel):
    """Three that were wrong on the Max 1550 until these values were pinned."""
    assert not exposed(_kernel(kernel(8), Datatype.F64))
    assert exposed(_kernel(kernel(8), Datatype.F64, crosslane_pins='none'))


def _where_it_is_large():
    """`Y = where(S > 0.001, S, 0)` with `S = A X`: the product and the truth
    values are temporaries."""
    s, large = _tensor('S', (8, 3), tmp=True), _tensor('L', (8, 3), tmp=True)
    large.datatype = Datatype.BOOL
    return [_product(s, (_tensor('A', (8, 8)), [0, -1]),
                     (_tensor('X', (8, 3)), [-1, 1])),
            ElementwiseDescr(Operation.GT, SubTensor(large),
                             [SubTensor(s), 0.001]),
            ElementwiseDescr(Operation.SELECT, SubTensor(_tensor('Y', (8, 3))),
                             [SubTensor(s), 0.0, SubTensor(large)])]


def test_what_a_mask_picks():
    """sam(oa)^2's flux limiter.  The comparison goes into registers as a
    number and comes back from them as the condition, every lane's own."""
    assert not exposed(_kernel(_where_it_is_large(), Datatype.F64))
    assert exposed(_kernel(_where_it_is_large(), Datatype.F64,
                           crosslane_pins='none'))


def _pointwise(steps, rows=19, columns=5, modes=15):
    """`S = M Q`, `T = N P`, and a step `S += c T E` at every point."""
    shape = (rows, columns)
    s, t = (_tensor(name, shape, tmp=True) for name in 'ST')
    return [
        *(_product(out, (_tensor(a, (rows, modes)), [0, -1]),
                   (_tensor(b, (modes, columns)), [-1, 1]))
          for out, a, b in ((s, 'M', 'Q'), (t, 'N', 'P'))),
        *(_product(s, (t, [0, 1]), (_tensor(f'E{i}', shape), [0, 1]),
                   (_tensor(f'c{i}', (), data=np.asarray(-2.0 - i)), []),
                   add=True) for i in range(steps)),
        _product(_tensor('G', shape), (s, [0, 1]), (_tensor('one', ()), []))]


@pytest.mark.parametrize('steps', [1, 3])
def test_a_step_pins_what_it_adds_and_not_what_is_there(steps):
    """The last three of 19 points are a row of their own on 16 lanes, under a
    condition.  `S` has a pin for its product and one for what each step adds,
    and what it holds of the steps before has gone through one."""
    src = _kernel(_pointwise(steps), Datatype.F64)
    assert 'reqd_sub_group_size(16)' in src
    assert src.count('tensorforge::pin(') == 1 + steps
    assert not exposed(src)


@pytest.mark.parametrize('capture, name', [
    ('elastic-3-s-s1', 'gpu_volume'), ('elastic-3-d-s1', 'gpu_fsgKernel[0]')])
@pytest.mark.parametrize('options', [{}, {'register_values': True}],
                         ids=['default', 'values'])
def test_a_seissol_kernel(capture, name, options):
    """Two that IGC 2.41.5 compiled with reads of overwritten registers: the
    text without the pins leaves values to the guards, and with them none."""
    assert not exposed(_seissol(capture, name, **options))
    assert exposed(_seissol(capture, name, crosslane_pins='none', **options))

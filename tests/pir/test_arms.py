# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What one arm of a selection alone needs is formed where it is taken.

`x = c ? exp(v) w : v + w` has every lane form an exponential, and few may
take it.  Under the condition these form it, and no wave does that holds none
of them (`pir.arms`).  What belongs to the one arm is asked of bodies that are
put together by hand, and what the lanes are left with of kernels.
"""

from __future__ import annotations

import re

import pytest

from small_lists import Operations
from tensorforge.backend.pir import IRBuilder
from tensorforge.backend.pir.arms import branch_arms
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Op,
                                          walk_stmts)
from tensorforge.backend.symbol import Symbol, SymbolType
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.operation import Operation as Fn

F32, F64 = Datatype.F32, Datatype.F64


def _body(write, datatype=F32, **how):
    """The body that stores what `write` makes of two numbers and of a
    condition, each the lane's own, with its branches."""
    b = IRBuilder(fptype=datatype, context=Context(
        arch='sm_90', backend='cuda', fp_type=datatype))
    given, b.left = (b.alloc(datatype, (64,), MemSpace.GLOBAL, hint=name,
                             extern=name) for name in ('given', 'left'))
    lane = b.thread_id('x')
    v = b.load(given, lane)
    w = b.load(given, b.op('add', INDEX, lane, 32))
    b.store(b.left, write(b, v, w, b.op('lt', BOOL, v, w)), lane)
    return branch_arms(b.finish(), **how)


def _branches(body):
    return [s for s in walk_stmts(body) if s.op == Op.IF]


def _formed(write, datatype=F32):
    """What each branch of the body computes in its arms, by name."""
    return [tuple(sorted(s.attr('fn').name.lower() if s.op == Op.MATH
                         else s.op for s in walk_stmts(r.body)
                         if s.op == Op.MATH or s.op in Op.ARITH)
                  for r in s.regions)
            for s in _branches(_body(write, datatype))]


def _exp(b, v):
    return b.math(Fn.EXP, v.type, v)


def _held(b, value):
    """A register that has `value`."""
    held = b.alloc(F32, (1,), MemSpace.REGISTER, hint='r1', extern='r1')
    b.store(held, value, 0)
    return held


def test_what_one_arm_alone_needs_is_formed_there():
    def write(b, v, w, c):
        return b.op('select', v.type, c,
                    b.op('mul', v.type, _exp(b, v), w),
                    b.op('add', v.type, v, w))
    assert _formed(write) == [(['exp', 'mul'], ['add'])]


@pytest.mark.parametrize('functions,datatype,branches', [
    ([Fn.EXP], F32, 1), ([Fn.SQRT], F32, 0), ([Fn.SQRT] * 2, F32, 1),
    ([Fn.SQRT], F64, 1), ([Fn.ABS] * 24, F32, 0)],
    ids=['an_exponential', 'a_root', 'two_roots', 'a_root_of_a_double',
         'instructions'])
def test_a_branch_has_to_pay(functions, datatype, branches):
    def write(b, v, w, c):
        far = v
        for fn in functions:
            far = b.math(fn, v.type, far)
        return b.op('select', v.type, c, far, w)
    assert len(_formed(write, datatype)) == branches


# -- what somebody else needs ------------------------------------------------ #

def _behind_the_selection(b, v, w, c):
    dear = _exp(b, v)
    return b.op('add', v.type, b.op('select', v.type, c, dear, w), dear)


def _in_the_other_arm(b, v, w, c):
    dear = _exp(b, v)
    return b.op('select', v.type, c, b.op('mul', v.type, dear, w),
                b.op('add', v.type, dear, w))


def _in_the_condition(b, v, w, c):
    dear = _exp(b, v)
    return b.op('select', v.type, b.op('lt', BOOL, dear, w), dear, w)


def _as_the_other_arm(b, v, w, c):
    dear = _exp(b, v)
    return b.op('select', v.type, c, dear, dear)


def _by_its_name_in_a_text(b, v, w, c):
    dear = _exp(b, v)
    return b.op('add', v.type, b.op('select', v.type, c, dear, w),
                b.rawexpr(f'2.0f * {dear}', type_=v.type))


def _by_its_register_s_name_in_a_text(b, v, w, c):
    held = _held(b, _exp(b, v))
    return b.op('add', v.type, b.op('select', v.type, c, b.load(held, 0), w),
                b.rawexpr('2.0f * r1[0]', type_=v.type))


def _half_of_it_behind_the_selection(b, v, w, c):
    """And the other half alone does not pay."""
    root = b.math(Fn.SQRT, v.type, v)
    return b.op('add', v.type, b.op('select', v.type, c, b.math(
        Fn.SQRT, v.type, root), w), root)


@pytest.mark.parametrize('write', [
    _behind_the_selection, _in_the_other_arm, _as_the_other_arm,
    _in_the_condition, _by_its_name_in_a_text,
    _by_its_register_s_name_in_a_text, _half_of_it_behind_the_selection],
    ids=lambda f: f.__name__.strip('_'))
def test_what_is_read_elsewhere_is_formed_ahead(write):
    assert _formed(write) == []


def test_memory_is_read_ahead():
    def write(b, v, w, c):
        return b.op('select', v.type, c, _exp(b, b.load(b.left, 40)), w)
    branch, = _branches(_body(write))
    assert [s.op for s in branch.regions[0].body] == [Op.MATH, Op.YIELD]


# -- by way of a register ---------------------------------------------------- #

@pytest.mark.parametrize('elsewhere', ['nowhere', 'by itself', 'by a symbol'])
def test_a_register_is_written_where_all_its_readers_are(elsewhere):
    """An access names its register by the value that declares it or by a
    symbol, which is no value the statement uses."""
    def write(b, v, w, c):
        held = _held(b, _exp(b, v))
        name = held
        if elsewhere == 'by a symbol':
            name = Symbol('r1', SymbolType.Register, None)
            name.set_pir_buffer(b, held)
        if elsewhere != 'nowhere':
            b.store(b.left, b.load(name, 0), 40)
            b.store(b.left, w, 41)
        return b.op('select', v.type, c, b.load(held, 0), w)
    assert _formed(write) == ([(['exp'], [])] if elsewhere == 'nowhere'
                              else [])


def test_a_register_is_read_ahead_of_who_writes_it_next():
    """And what is computed of the number read goes all the same."""
    def write(b, v, w, c):
        held = _held(b, w)
        dear = _exp(b, b.load(held, 0))
        b.store(held, v, 0)
        return b.op('select', v.type, c, dear, v)
    branch, = _branches(_body(write))
    assert [s.op for s in branch.regions[0].body] == [Op.MATH, Op.YIELD]


# -- in loops, and one in another -------------------------------------------- #

@pytest.mark.parametrize('trips', [1, 3])
def test_a_loop_of_one_trip_is_no_loop(trips):
    """What stands ahead of a selection is looked for in its own list, and
    nothing goes from there into a loop."""
    def write(b, v, w, c):
        held = _held(b, _exp(b, v))
        out = b.alloc(F32, (trips,), MemSpace.REGISTER, hint='r2',
                      extern='r2')
        with b.for_(0, trips) as loop:
            b.store(out, b.op('select', v.type, c, b.load(held, 0), w),
                    loop.induction)
        return b.load(out, 0)
    assert _formed(write) == ([(['exp'], [])] if trips == 1 else [])


def test_a_register_that_the_next_trip_reads_is_written_on_each():
    def write(b, v, w, c):
        held = _held(b, v)
        out = b.alloc(F32, (3,), MemSpace.REGISTER, hint='r2', extern='r2')
        with b.for_(0, 3) as loop:
            b.store(held, _exp(b, b.load(held, 0)), 0)
            b.store(out, b.op('select', v.type, c, b.load(held, 0), w),
                    loop.induction)
        return b.load(out, 0)
    assert _formed(write) == []


@pytest.mark.parametrize('trips,branches', [(1, 0), (2, 1)])
def test_a_loop_goes_as_a_whole_and_weighs_as_often_as_it_runs(trips,
                                                               branches):
    def write(b, v, w, c):
        out = b.alloc(F32, (trips,), MemSpace.REGISTER, hint='r2',
                      extern='r2')
        with b.for_(0, trips) as loop:
            b.store(out, b.math(Fn.SQRT, v.type, v), loop.induction)
        return b.op('select', v.type, c, b.load(out, 0), w)
    found = _branches(_body(write))
    assert len(found) == branches
    for branch in found:
        assert Op.FOR in [s.op for s in branch.regions[0].body]


def test_an_arm_has_branches_of_its_own():
    def write(b, v, w, c):
        near = b.op('select', v.type, b.op('gt', BOOL, w, 1.0), _exp(b, w), w)
        return b.op('select', v.type, c, near, v)
    assert _formed(write) == [(['exp', 'gt'], []), (['exp'], [])]


def test_what_was_branched_is_reported():
    said = []
    _body(lambda b, v, w, c: b.op('select', v.type, c, _exp(b, v), w),
          report=said)
    assert len(said) == 1 and said[0].endswith('branches, 16 and 0')


# -- kernels ----------------------------------------------------------------- #

def _far_out(points=32):
    """x = a > 0.5 ? exp(a) : a, for as many points as there are lanes."""
    ops = Operations(temporaries='u', by_cells='far', shapes={
        x: (points,) for x in ('a', 'u', 'x', 'far')})
    ops.cellwise('far', Fn.GT, 'a', 0.5)
    ops.cellwise('u', Fn.EXP, 'a')
    ops.cellwise('x', Fn.SELECT, 'u', 'a', 'far')
    return ops


@pytest.mark.parametrize('arch,backend,lanes', [
    ('sm_90', 'cuda', 32), ('gfx942', 'hip', 32), ('gfx1100', 'hip', 32),
    ('sm_86', 'acpp', 32), ('pvc', 'oneapi', 16)])
def test_a_lane_forms_what_it_takes(arch, backend, lanes):
    races = []
    assert _far_out(lanes).wrong(arch, races, backend=backend) == {}
    assert races == []
    within = re.compile(r'(\bif \([^{;]*|\belse) \{([^{}]|\{\})*\bexpf?\(')
    texts = [_far_out(lanes).build(arch, backend=backend, branch_arms=on)
             .get_kernel() for on in (True, False)]
    assert [bool(within.search(text)) for text in texts] == [True, False]


@pytest.mark.parametrize('points', [16, 32])
def test_the_explicit_vector_has_no_branch_for_its_lanes(points):
    """The text is the same with the option and without, but for the
    kernel's name and what it says of its options."""
    texts = {re.sub(r'//.*|_[0-9a-f]{16}', '', _far_out(points).build(
        'pvc', backend='esimd', branch_arms=on).get_kernel())
        for on in (True, False)}
    assert len(texts) == 1

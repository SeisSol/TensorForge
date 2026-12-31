# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which store every load of a body reads, lane by lane (`pir.flow`), asked
of bodies built by hand.

The relation is the ground the passes that forward through memory stand on:
a load said to read one store for certain, where it may read another, is a
value replaced by the wrong one.  So the cases here are the ways a read can
be uncertain -- a lane the store skipped, a guard the read is not under, a
loop that runs again, a write nothing can place -- and the ways it is not.
"""

from __future__ import annotations

import sys

import pytest

from tensorforge.backend.pir import IRBuilder, flow, shards, verify
from tensorforge.backend.pir.core import (BOOL, INDEX, SIZE, BufferType,
                                          Effect, MemSpace, Op, ScalarType,
                                          Uniformity, walk_stmts)
from tensorforge.backend.pir.flow import INITIAL, Flow, TooLarge
from tensorforge.backend.symbol import Symbol, SymbolType
from tensorforge.common.basic_types import Datatype

F32 = Datatype.F32
LANES = 32
ROWS = 24
COLS = 4
REAL = ScalarType(F32)


class Body:
    """A builder with an element's two buffers bound: `q`, `ROWS x COLS`
    of them, and `p`, one a lane."""

    def __init__(self):
        b = self.b = IRBuilder(fptype=F32, arena='shrMem')
        k = b.extern_value('element', SIZE, uniform=Uniformity.MULT, hint='k')
        self.q = b.decl_expr(
            'float *const __restrict__ glb_m0', '&m0[{0} * 96]',
            BufferType(F32, (ROWS * COLS,), MemSpace.GLOBAL), 'm0', args=(k,),
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m0',
            extern='glb_m0')
        self.p = b.decl_expr(
            'float *const __restrict__ glb_m1', '&m1[{0} * 32]',
            BufferType(F32, (LANES,), MemSpace.GLOBAL), 'm1', args=(k,),
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m1',
            extern='glb_m1')
        self.lane = b.op('rem', INDEX, b.thread_id('x'), LANES, hint='lead')
        self.valid = b.op('lt', BOOL, self.lane, ROWS, hint='g')

    def element(self, j, lane=None):
        b = self.b
        return b.op('add', INDEX, self.lane if lane is None else lane,
                    b.op('mul', INDEX, j, ROWS), hint='a')

    def registers(self, name, n=COLS):
        return self.b.alloc(F32, (n,), MemSpace.REGISTER, hint=name,
                            extern=name, init='{}')

    def flow(self):
        body = self.b.finish()
        verify(body)
        self.body = body
        return Flow(body, LANES, arena='shrMem')


def _stmts(flow, op, space):
    return [s for s in walk_stmts(flow.body) if s.op == op and s.accesses
            and s.accesses[0].space is space]


def _reaches(flow, load):
    return [r for n in flow.executions(load) for r in flow.reach[n]]


def test_a_register_read_reads_the_store_of_its_trip():
    """`r[j] = f(j)` in one unrolled loop, `g(r[j])` in another: each trip
    of the second reads the store of the same trip of the first."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    with b.for_(0, COLS, 1, unroll=True) as hop:
        b.store(r, b.op('mul', REAL, 2.0, 3.0), hop.induction)
    with b.for_(0, COLS, 1, unroll=True) as hop:
        b.store(t.p, b.load(r, hop.induction), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    store, = _stmts(f, Op.STORE, MemSpace.REGISTER)
    for n in f.executions(load):
        (reach,) = f.reach[n]
        assert reach.certain and reach.mask == f.full
        w = f.insts[reach.writer]
        assert w.stmt is store and w.hops[-1][1] == f.insts[n].hops[-1][1]


def test_lanes_a_store_skips_read_what_was_there():
    """A store under `lane < ROWS` leaves the lanes past it with what the
    allocation put there, and only the lanes below read the store."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    with b.if_(t.valid):
        b.store(r, 1.0, 0)
    b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    stored = (1 << ROWS) - 1
    by = {r.mask: r for r in _reaches(f, load)}
    assert set(by) == {stored, f.full & ~stored}
    assert f.insts[by[stored].writer].stmt.op == Op.STORE
    assert f.insts[by[f.full & ~stored].writer].stmt.op == Op.ALLOC


def test_a_store_under_a_guard_spelled_in_text_is_certain_only_under_it():
    """`if (active)` is the same wherever the body tests it: a load under it
    reads the store under it for certain, a load outside may read either."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 2.0, 0)
    with b.Block('if (active)'):
        b.store(r, 1.0, 0)
        b.store(t.p, b.load(r, 0), t.lane)
    b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    inside, outside = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    (a,) = _reaches(f, inside)
    assert a.certain
    (o,) = _reaches(f, outside)
    assert not o.certain and o.maybe


def test_memory_tells_the_lane_that_stored_from_another():
    """A lane that reads back its own element finds its own store; one that
    reads its neighbor's finds another lane's."""
    t = Body()
    b = t.b
    b.store(t.q, 1.0, t.element(0))
    b.store(t.p, b.load(t.q, t.element(0)), t.lane)
    nxt = b.op('rem', INDEX, b.op('add', INDEX, t.lane, 1), LANES)
    b.store(t.p, b.load(t.q, t.element(0, nxt)), t.lane)
    f = t.flow()
    own, other = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    assert all(r.own and r.certain for r in _reaches(f, own))
    lanes_past = [r for r in _reaches(f, other)
                  if r.writer != INITIAL]
    assert lanes_past and not any(r.own for r in lanes_past)


def test_a_broadcast_tells_the_lane_that_stored_from_the_others():
    """Every lane reads `q[0]`, which lane 5 stored: lane 5 reads its own
    store, the others what lane 5 stored."""
    t = Body()
    b = t.b
    with b.if_(b.op('eq', BOOL, t.lane, 5)):
        b.store(t.q, 1.0, 0)
    b.store(t.p, b.load(t.q, 0), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    reaches = _reaches(f, load)
    assert sum(bin(r.mask).count('1') for r in reaches) == LANES
    own = [r for r in reaches if r.own]
    assert len(own) == 1 and own[0].mask == 1 << 5
    assert all(r.certain and r.writer != INITIAL for r in reaches)
    assert all(r.by == 5 for r in reaches if not r.own)


def test_an_access_counts_once_against_the_budget():
    """A read every lane makes of one element, and a store of an element a
    lane, count once each, whatever their lanes reach: the two run on a
    budget of 2, not on 1."""
    t = Body()
    b = t.b
    b.store(t.p, b.load(t.q, 0), t.lane)
    body = b.finish()
    verify(body)
    assert Flow(body, LANES, budget=2).insts
    with pytest.raises(TooLarge):
        Flow(body, LANES, budget=1)


def test_a_broadcast_takes_what_each_lane_loaded_before_lane_by_lane():
    """Each lane loaded its own element of `q` into `r` before; of the
    lanes that then all read `q[0]`, lane 0 loaded it, and reads it from
    `r`, and no other lane does."""
    t = Body()
    b = t.b
    r = t.registers('r', 1)
    b.store(r, b.load(t.q, t.lane), 0)
    b.store(t.p, b.load(t.q, 0), t.lane)
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem', values=True, before=False)
    load = [s for s in walk_stmts(body) if s.op == Op.LOAD and s.accesses
            and s.accesses[0].space is MemSpace.GLOBAL][1]
    found = [(m, o) for n in f.executions(load) for m, o in f.forward.get(n, ())]
    assert [(m, o[0]) for m, o in found] == [(1, 'reg')]


def test_a_read_takes_what_some_of_its_lanes_loaded_before():
    """The lanes below 8 loaded their own element of `q` into `r` before; of
    all the lanes that then read theirs, those 8 read it from `r`."""
    t = Body()
    b = t.b
    r = t.registers('r', 1)
    with b.if_(b.op('lt', BOOL, t.lane, 8)):
        b.store(r, b.load(t.q, t.lane), 0)
    b.store(t.p, b.load(t.q, t.lane), t.lane)
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem', values=True, before=False)
    load = [s for s in walk_stmts(body) if s.op == Op.LOAD and s.accesses
            and s.accesses[0].space is MemSpace.GLOBAL][1]
    found = [(m, o) for n in f.executions(load) for m, o in f.forward.get(n, ())]
    assert [(m, o[0]) for m, o in found] == [(0xFF, 'reg')]


def _condition(t, name):
    return t.b.extern_value(name, BOOL, uniform=Uniformity.MULT, hint=name)


def _found_in(flow, registers):
    """Per load of memory, in order, which of `registers` hold what it
    reads."""
    return [{k for k, r in enumerate(registers)
             for n in flow.executions(load)
             for _, o in flow.forward.get(n, ())
             if o[0] == 'reg' and o[1][0][1] == id(r)}
            for load in _stmts(flow, Op.LOAD, MemSpace.GLOBAL)]


def _in_turn(conditions):
    """The same under one condition after another: each lane loads its
    element of `q` into a register of the condition's own, and again."""
    t = Body()
    b = t.b
    registers = [t.registers(f'r{k}', 1) for k in range(conditions)]
    for k, r in enumerate(registers):
        with b.if_(_condition(t, f'c{k}')):
            b.store(r, b.load(t.q, t.lane), 0)
            b.store(t.p, b.load(t.q, t.lane), t.lane)
    return b.finish(), registers


def test_a_read_looks_at_the_loads_it_may_find_a_register_of(monkeypatch):
    """Not at those under another condition: a kernel with one after another
    asks as much for each, however many went ahead."""
    asked = []
    compare = Flow._same_elements
    monkeypatch.setattr(Flow, '_same_elements', lambda *a: (
        asked.append(1), compare(*a))[1])
    counts = []
    for conditions in (4, 8, 16):
        body, registers = _in_turn(conditions)
        verify(body)
        del asked[:]
        f = Flow(body, LANES, arena='shrMem', values=True, before=False)
        counts.append(len(asked))
        assert _found_in(f, registers)[1::2] == [
            {k} for k in range(conditions)]
    assert counts == [counts[0], 2 * counts[0], 4 * counts[0]]


def test_the_first_load_of_an_element_is_taken():
    """Ahead of the one under the condition the read stands under, too; and
    a value that went into a register under one condition, and into another
    under the next, was loaded where it first did."""
    t = Body()
    b = t.b
    registers = first, second, third = [
        t.registers(f'r{k}', 1) for k in range(3)]
    b.store(first, b.load(t.q, t.lane), 0)
    with b.if_(_condition(t, 'c')):
        b.store(second, b.load(t.q, t.lane), 0)
        b.store(t.p, b.load(t.q, t.lane), t.lane)
    ahead = b.load(t.q, t.element(1))
    with b.if_(_condition(t, 'd')):
        b.store(first, ahead, 0)
    with b.if_(_condition(t, 'e')):
        b.store(second, b.load(t.q, t.element(1)), 0)
        b.store(third, ahead, 0)
        b.store(t.p, b.load(t.q, t.element(1)), t.lane)
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem', values=True, before=False)
    found = _found_in(f, registers)
    assert (found[2], found[-1]) == ({0}, {2})


def test_an_index_that_picks_by_lane_is_asked_lane_by_lane():
    """Lanes below 16 store their own element of `q`, the others the one 32
    past theirs.  Each then reads the element 32 past its own: a lane above
    reads its own store, a lane below an element nobody stored."""
    t = Body()
    b = t.b
    low = b.op('lt', BOOL, t.lane, 16, hint='low')
    past = b.op('add', INDEX, t.lane, 32, hint='past')
    b.store(t.q, 1.0, b.op('select', INDEX, low, t.lane, past, hint='at'))
    b.store(t.p, b.load(t.q, past), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    reaches = _reaches(f, load)
    lanes = sorted(l for r in reaches for l in range(LANES) if r.mask >> l & 1)
    assert lanes == list(range(LANES))
    for r in reaches:
        if r.mask >> 16:
            assert r.mask & 0xFFFF == 0
            assert r.own and r.certain and r.writer != INITIAL
        else:
            assert r.writer == INITIAL


# -- memory, the lanes of an access as one (`_Cells`) -------------------------

def test_the_lanes_that_read_their_own_stores_alike_read_in_one_reach():
    """Every valid lane stores its element of a column of `q` and reads it
    back: one reach for all of them, each lane's own store, and the element
    each lane read."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, t.element(2))
        b.store(t.p, b.load(t.q, t.element(2)), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    (r,) = _reaches(f, load)
    assert r.mask == (1 << ROWS) - 1 and r.own and r.certain
    assert r.cell_at(3)[1] == (3 + 2 * ROWS,)


def test_a_read_of_another_lanes_store_names_the_lane_that_stored():
    """Lane `l` reads the element lane `l + 1` stored: each lane apart, with
    the lane that stored it."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, t.lane)
    with b.if_(b.op('lt', BOOL, t.lane, ROWS - 1)):
        b.store(t.p, b.load(t.q, b.op('add', INDEX, t.lane, 1)), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    reaches = _reaches(f, load)
    assert sorted(r.mask for r in reaches) == [1 << l for l in range(ROWS - 1)]
    assert all(not r.own and r.certain and r.by == r.mask.bit_length()
               for r in reaches)


def test_a_store_over_some_elements_of_a_read_tells_its_lanes_apart():
    """The valid lanes store their elements, those below 8 once more: read
    back, those find the second store, the others the first."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, t.lane)
    with b.if_(b.op('lt', BOOL, t.lane, 8)):
        b.store(t.q, 2.0, t.lane)
    with b.if_(t.valid):
        b.store(t.p, b.load(t.q, t.lane), t.lane)
    f = t.flow()
    second = _stmts(f, Op.STORE, MemSpace.GLOBAL)[1]
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    by = {f.insts[r.writer].stmt is second: r for r in _reaches(f, load)}
    assert by[True].mask == 0xFF
    assert by[False].mask == (1 << ROWS) - 1 & ~0xFF
    assert all(r.own and r.certain for r in by.values())


def test_elements_in_two_blocks_are_read_in_one_reach():
    """`q[l + 50]`: the lanes' elements lie in two blocks of 64, and the
    lanes read their own stores in one reach all the same."""
    t = Body()
    b = t.b
    at = b.op('add', INDEX, t.lane, 50)
    with b.if_(t.valid):
        b.store(t.q, 1.0, at)
        b.store(t.p, b.load(t.q, at), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    (r,) = _reaches(f, load)
    assert r.mask == (1 << ROWS) - 1 and r.own and r.certain


def test_an_element_keeps_its_last_writes_of_uncertain_standing():
    """Nine stores of `q[l]`, each under a guard of its own: a read under
    none may read the last eight, and the first has gone out of sight."""
    t = Body()
    b = t.b
    for i in range(9):
        with b.Block(f'if (flag{i})'):
            b.store(t.q, float(i), t.lane)
    b.store(t.p, b.load(t.q, t.lane), t.lane)
    f = t.flow()
    stores = _stmts(f, Op.STORE, MemSpace.GLOBAL)[:9]
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    (r,) = _reaches(f, load)
    assert r.writer == INITIAL and r.mask == f.full
    assert {id(f.insts[w].stmt) for w in r.maybe} == {id(s) for s in stores[1:]}


def test_a_store_of_one_element_by_every_lane_is_the_last_lanes():
    """Every valid lane stores `q[0]`: memory holds the last lane's, which
    that lane reads as its own and every other one as lane 23's; and each
    lane's store replaced the one of the lane before it."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, 0)
    b.store(t.p, b.load(t.q, 0), t.lane)
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem')
    store = _stmts(f, Op.STORE, MemSpace.GLOBAL)[0]
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    reaches = _reaches(f, load)
    own = [r for r in reaches if r.own]
    assert len(own) == 1 and own[0].mask == 1 << (ROWS - 1)
    assert all(r.by == ROWS - 1 for r in reaches if not r.own)
    n, = f.executions(store)
    cell = f.cells_of(n)[0][1]
    assert f.before[n][(0, cell)] == (INITIAL, True)
    assert all(f.before[n][(lane, cell)] == (n, True)
               for lane in range(1, ROWS))


def test_a_loop_that_runs_again_tells_the_lanes_it_writes_for_apart():
    """A batch loop reads `q[l]`, which a store ahead of it wrote, and its
    lanes below 8 store it anew behind the read: those may read that store
    of the run before and take nothing; the others take the number of the
    first."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, t.lane)
    n = b.extern_value('numElements', SIZE, uniform=Uniformity.GRID, hint='n')
    with b.for_(0, n, 1):
        with b.if_(t.valid):
            b.store(t.p, b.load(t.q, t.lane), t.lane)
        with b.if_(b.op('lt', BOOL, t.lane, 8)):
            b.store(t.q, 2.0, t.lane)
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem', values=True, before=False)
    load, = [s for s in walk_stmts(body) if s.op == Op.LOAD]
    reaches = _reaches(f, load)
    low = [r for r in reaches if r.mask & 0xFF]
    high = [r for r in reaches if r.mask & ~0xFF]
    assert [r.mask for r in low] == [0xFF] and not low[0].certain
    assert [r.mask for r in high] == [(1 << ROWS) - 1 & ~0xFF]
    assert high[0].certain
    found = [(m, o) for x in f.executions(load) for m, o in f.forward.get(x, ())]
    lanes = 0
    for m, o in found:
        assert o == ('const', 1.0)
        lanes |= m
    assert lanes == (1 << ROWS) - 1 & ~0xFF


def test_a_loop_that_runs_again_hands_on_only_the_elements_it_writes():
    """A batch loop reads `q[l]`, which a store ahead of it wrote, and stores
    `q[l + 32]` behind the read, in the same block of memory: nothing the
    loop writes is what the read reads, and it stays certain."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        b.store(t.q, 1.0, t.lane)
    n = b.extern_value('numElements', SIZE, uniform=Uniformity.GRID, hint='n')
    with b.for_(0, n, 1):
        with b.if_(t.valid):
            b.store(t.p, b.load(t.q, t.lane), t.lane)
            b.store(t.q, 2.0, b.op('add', INDEX, t.lane, 32))
    body = b.finish()
    verify(body)
    f = Flow(body, LANES, arena='shrMem', before=False)
    load, = [s for s in walk_stmts(body) if s.op == Op.LOAD]
    (r,) = _reaches(f, load)
    assert r.certain and r.own and r.mask == (1 << ROWS) - 1


def test_a_store_through_the_symbol_is_read_through_the_binding():
    """A store names the buffer's symbol, a load the value bound for it:
    one buffer.  Asked of the generator's own shape, where the store's
    first operand is the symbol and the load's the binding."""
    t = Body()
    b = t.b
    b.store(t.q, 1.0, t.element(1))
    b.store(t.p, b.load(t.q, t.element(1)), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    assert all(r.certain and r.writer != INITIAL for r in _reaches(f, load))


def test_a_loop_that_runs_again_reads_what_its_last_run_left():
    """A register the batch loop's body reads before it writes it holds, on
    every run but the first, what the run before left there."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 1.0, 0)
    n = b.extern_value('numElements', SIZE, uniform=Uniformity.GRID, hint='n')
    with b.for_(0, n, 1):
        b.store(t.p, b.load(r, 0), t.lane)
        b.store(r, 2.0, 0)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    (reach,) = _reaches(f, load)
    assert not reach.certain
    late = [s for s in _stmts(f, Op.STORE, MemSpace.REGISTER)
            if s.args[1] == 2.0][0]
    assert any(f.insts[w].stmt is late for w in reach.maybe)


def test_what_text_reads_escapes_and_what_it_writes_is_possible():
    """An access only its text names reads every element of its buffer, and
    may have written any of them."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 1.0, 0)
    first = b.load(r, 0)
    b.access_stmt('touch(r0);', r, Effect.READ | Effect.WRITE)
    b.store(t.p, b.load(r, 0), t.lane)
    b.store(t.p, first, t.lane)
    f = t.flow()
    store = _stmts(f, Op.STORE, MemSpace.REGISTER)[0]
    (w,) = f.executions(store)
    assert w in f.escaped
    second = _stmts(f, Op.LOAD, MemSpace.REGISTER)[1]
    (reach,) = _reaches(f, second)
    assert not reach.certain


def _versioned(t, guard=True):
    """`if (blocks) {...} else {...}` as `BatchLoop._emit_versions` opens
    it: the two arms of the element's check, which exclude each other."""
    b = t.b
    blocks = b.extern_value('blocks', BOOL, uniform=Uniformity.MULT,
                            hint='blocks')
    return b.if_else(blocks, [], attrs=(('guard', 'element_blocks'),)
                     if guard else ())


@pytest.mark.parametrize('guard', [True, False],
                         ids=['element-blocks', 'any-other'])
def test_the_arms_of_the_element_check_exclude_each_other(guard):
    """A store in the block body is no store to a read of the fallback: the
    read reads what was stored before the branch, for certain.  Under a
    branch that says nothing of its arms the store stays one it may read."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 2.0, 0)
    branch = _versioned(t, guard)
    with branch.then():
        b.store(r, 1.0, 0)
        b.store(t.p, b.load(r, 0), t.lane)
    with branch.otherwise():
        b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    mine, other = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    (own,) = _reaches(f, mine)
    assert own.certain and f.insts[own.writer].stmt.args[1] == 1.0
    (reach,) = _reaches(f, other)
    assert reach.certain is guard
    first = _stmts(f, Op.STORE, MemSpace.REGISTER)[0]
    assert f.insts[reach.writer].stmt is first


def test_the_arms_exclude_each_other_one_run_at_a_time():
    """The branch in a loop of two trips: the fallback's read on the second
    trip may read what the block body stored on the first."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 2.0, 0)
    with b.for_(0, 2, 1):
        branch = _versioned(t)
        with branch.then():
            b.store(r, 1.0, 0)
        with branch.otherwise():
            b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    first, second = ([r for r in f.reach[n]] for n in f.executions(load))
    assert [r.certain for r in first] == [True]
    assert not any(r.certain for r in second)


def test_a_loop_that_runs_again_hands_the_other_arm_on():
    """A batch loop around the branch: what the block body stored on one
    run is what the fallback's read may find on the next."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    b.store(r, 2.0, 0)
    n = b.extern_value('numElements', SIZE, uniform=Uniformity.GRID, hint='n')
    with b.for_(0, n, 1):
        branch = _versioned(t)
        with branch.then():
            b.store(r, 1.0, 0)
        with branch.otherwise():
            b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.REGISTER)
    (reach,) = _reaches(f, load)
    assert not reach.certain
    late = [s for s in _stmts(f, Op.STORE, MemSpace.REGISTER)
            if s.args[1] == 1.0][0]
    assert any(f.insts[w].stmt is late for w in reach.maybe)


def test_a_store_knows_what_it_replaced():
    """A store's record of what the element held right before it."""
    t = Body()
    b = t.b
    b.store(t.q, 1.0, t.element(0))
    b.store(t.q, 2.0, t.element(0))
    f = t.flow()
    first, second = _stmts(f, Op.STORE, MemSpace.GLOBAL)
    (n1,) = f.executions(first)
    (n2,) = f.executions(second)
    assert all(v == (INITIAL, True) for v in f.before[n1].values())
    assert all(v == (n1, True) for v in f.before[n2].values())
    assert n2 in f.final and n1 not in f.final


def test_a_store_behind_one_under_a_guard_is_unsure_what_it_replaced():
    """A store under a guard spelled in text, and one outside it: what the
    second replaces is the first's where the guard holds and what was there
    before where it does not."""
    t = Body()
    b = t.b
    with b.Block('if (active)'):
        b.store(t.q, 1.0, t.element(0))
    b.store(t.q, 2.0, t.element(0))
    f = t.flow()
    _, second = _stmts(f, Op.STORE, MemSpace.GLOBAL)
    (n2,) = f.executions(second)
    assert f.before[n2]
    assert all(v == (INITIAL, False) for v in f.before[n2].values())


def test_a_register_store_behind_one_under_a_guard_is_unsure_what_it_replaced():
    """The same in a register: what the second store replaces is the
    first's where the guard holds, and the zeros of the allocation where it
    does not."""
    t = Body()
    b = t.b
    r = t.registers('r0')
    with b.Block('if (active)'):
        b.store(r, 1.0, 0)
    b.store(r, 2.0, 0)
    f = t.flow()
    alloc, = [s for s in walk_stmts(f.body) if s.op == Op.ALLOC
              and s.target[0] is r]
    (zeros,) = f.executions(alloc)
    _, second = _stmts(f, Op.STORE, MemSpace.REGISTER)
    (n2,) = f.executions(second)
    assert f.before[n2]
    assert all(v == (zeros, False) for v in f.before[n2].values())


def test_a_buffer_defined_anew_holds_nothing_of_before():
    """After a `mark defines`, a read of the buffer finds no store of
    before it."""
    t = Body()
    b = t.b
    s = b.alloc(F32, (LANES,), MemSpace.SHARED, hint='s', extern='s0',
                arena='shrMem')
    b.store(s, 1.0, t.lane)
    b.mark('defines', s)
    b.store(t.p, b.load(s, t.lane), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.SHARED)
    assert all(r.writer == INITIAL for r in _reaches(f, load))


def _window(t):
    """A window of the multiplication's shared memory: the value that
    declares it, which the transfers into it name, and the symbol that
    stands for it, which the reads of it name."""
    window = t.b.alloc(F32, (LANES,), MemSpace.SHARED, hint='s', extern='s0',
                       arena='shrMem')
    symbol = Symbol('s0', SymbolType.SharedMem, None)
    symbol.set_pir_buffer(t.b, window)
    return window, symbol


def _anywhere(t):
    """An index the body says nothing about."""
    return t.b.extern_value('n', INDEX, uniform=Uniformity.MULT, hint='n')


@pytest.mark.parametrize('known', [True, False], ids=['placed', 'unplaced'])
@pytest.mark.parametrize('space', [MemSpace.SHARED, MemSpace.REGISTER],
                         ids=['shared', 'registers'])
def test_a_half_that_defines_a_buffer_leaves_the_store_of_the_other(space,
                                                                   known):
    """`if (c) s = 1` and `if (!c) s = 1`, each saying that it defines the
    buffer: a read behind the two finds the store of either, the first one's
    also where nothing knows which element it wrote."""
    t = Body()
    b = t.b
    shared = space is MemSpace.SHARED
    s, at = (_window(t)[0], t.lane) if shared else (t.registers('r0'), 0)
    for half, index in (('if (c)', at if known else _anywhere(t)),
                        ('if (!c)', at)):
        with b.Block(half):
            b.mark('defines', s)
            b.store(s, 1.0, index)
    b.store(t.p, b.load(s, at), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, space)
    found = [r.maybe for r in _reaches(f, load)]
    first, second = _stmts(f, Op.STORE, space)
    for store in (first, second):
        assert found and all(set(f.executions(store)) <= m for m in found)


def test_and_ends_what_its_own_half_stored():
    """What a half stored before it defines the buffer no read finds, in the
    half or behind it."""
    t = Body()
    b = t.b
    s, _ = _window(t)
    with b.Block('if (c)'):
        b.store(s, 1.0, t.lane)
        b.store(s, 1.0, _anywhere(t))
        b.mark('defines', s)
        b.store(t.p, b.load(s, t.lane), t.lane)
    b.store(t.p, b.load(s, t.lane), t.lane)
    f = t.flow()
    loads = _stmts(f, Op.LOAD, MemSpace.SHARED)
    assert len(loads) == 2
    assert all(r.writer == INITIAL and not r.maybe
               for load in loads for r in _reaches(f, load))


@pytest.mark.parametrize('read', [0, 1], ids=['by-value', 'by-symbol'])
@pytest.mark.parametrize('stored', [0, 1], ids=['value', 'symbol'])
def test_a_window_is_one_buffer_by_its_value_and_by_its_symbol(stored, read):
    """Whichever of the two a store names and whichever a load: the load
    reads the store."""
    t = Body()
    b = t.b
    names = _window(t)
    b.store(names[stored], 1.0, t.lane)
    b.store(t.p, b.load(names[read], t.lane), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.SHARED)
    store, = _stmts(f, Op.STORE, MemSpace.SHARED)
    (r,) = _reaches(f, load)
    assert f.insts[r.writer].stmt is store
    assert r.own and r.certain and r.mask == f.full


@pytest.mark.parametrize('counted', [True, False],
                         ids=['counted', 'uncounted'])
def test_a_window_a_loop_declares_is_another_buffer_every_trip(counted):
    """Declared in the loop, a window holds nothing of the trip before; read
    by its symbol as well.  Neither does it in a loop whose trips are not
    known, which is run once as any of its runs."""
    t = Body()
    b = t.b
    trips = 2 if counted else b.extern_value(
        'numElements', SIZE, uniform=Uniformity.GRID, hint='n')
    with b.for_(0, trips, 1, rolled=True):
        window, symbol = _window(t)
        b.store(t.p, b.load(symbol, t.lane), t.lane)
        b.store(window, 1.0, t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.SHARED)
    assert all(r.writer == INITIAL and not r.maybe
               for r in _reaches(f, load))


@pytest.mark.parametrize('through', ['load', 'store'])
def test_a_pointer_into_a_window_reaches_all_of_it(through):
    """`at = &s0[8]` points somewhere into the window: a load through it may
    read what any store of the window wrote, and a load of the window what a
    store through it did."""
    t = Body()
    b = t.b
    window, _ = _window(t)
    b.store(window, 1.0, t.lane)
    at = b.decl_expr('float *const at', '&{0}[8]',
                     BufferType(F32, (LANES - 8,), MemSpace.SHARED), window,
                     args=(window,), kind=Effect.NONE, space=MemSpace.SHARED,
                     hint='at', extern='at')
    low = b.op('lt', BOOL, t.lane, LANES - 8, hint='low')
    with b.if_(low):
        if through == 'load':
            b.store(t.p, b.load(at, t.lane), t.lane)
        else:
            b.store(at, 2.0, t.lane)
    if through == 'store':
        b.store(t.p, b.load(window, t.lane), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.SHARED)
    store = _stmts(f, Op.STORE, MemSpace.SHARED)[0]
    if through == 'load':
        assert not any(f.reach.get(n) for n in f.executions(load))
        assert set(f.executions(store)) <= f.escaped
    else:
        assert not any(r.certain for r in _reaches(f, load))


def test_a_binding_a_loop_computes_is_another_buffer_every_trip():
    """A binding computed in a loop -- a table's member, the next element --
    points somewhere else every trip: a store of one trip is not what the
    next trip reads through it."""
    t = Body()
    b = t.b
    with b.for_(0, 2, 1, rolled=True) as trip:
        m = b.decl_expr(
            'float *const t', '&m2[{0} * 32]',
            BufferType(F32, (LANES,), MemSpace.GLOBAL), 'm2',
            args=(trip.induction,), kind=Effect.READ, space=MemSpace.GLOBAL,
            hint='t', extern='t')
        b.store(t.p, b.load(m, t.lane), t.lane)
        b.store(m, 1.0, t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    assert all(r.writer == INITIAL for r in _reaches(f, load))


def test_a_body_that_places_more_than_its_budget_is_too_large():
    """What `Flow` keeps grows with the accesses a body places, trip by
    trip, and they count against its budget: `ROWS` lanes storing an
    element each in each of `COLS` trips place 4, which a budget of 4 runs
    and one of 3 does not."""
    t = Body()
    b = t.b
    with b.if_(t.valid):
        with b.for_(0, COLS, 1, unroll=True) as hop:
            b.store(t.q, 1.0, t.element(hop.induction))
    body = b.finish()
    verify(body)
    assert Flow(body, LANES, budget=COLS).insts
    with pytest.raises(TooLarge):
        Flow(body, LANES, budget=COLS - 1)


def test_a_promise_of_a_zero_reads_the_store_it_speaks_of():
    """A store on every lane, and behind it a promise that the lanes past
    `ROWS` hold a zero (`IRBuilder.promise_zero`).  A load reads the store
    below them and the promise past them; and the promise reads the store,
    whose value the zero is, in the lanes it speaks of."""
    t = Body()
    b = t.b
    r = t.registers('r0', 1)
    b.store(r, b.op('mul', REAL, 2.0, b.load(t.p, t.lane)), 0)
    b.promise_zero(r, 0, predicate=b.op('ge', BOOL, t.lane, ROWS, hint='o'))
    b.store(t.p, b.load(r, 0), t.lane)
    f = t.flow()
    (stored,), (said,), (loaded,) = (
        f.executions(s) for op in (Op.STORE, Op.MARK, Op.LOAD)
        for s in _stmts(f, op, MemSpace.REGISTER))
    rows = (1 << ROWS) - 1
    assert sorted(f.readers[stored]) == [(said, f.full & ~rows),
                                         (loaded, rows)]
    assert f.readers[said] == [(loaded, f.full & ~rows)]


# -- what a trip of a loop costs, and what it does not ------------------------

def _counted(trips, arithmetic=3, moved=False):
    """`trips` trips of a loop that reads an element of `q` a lane, computes
    with it in `arithmetic` statements and stores what comes out into `p`;
    with `moved`, it reads another column every trip."""
    t = Body()
    b = t.b
    with b.for_(0, trips, 1, unroll=True) as hop:
        x = b.load(t.q, t.element(hop.induction) if moved else t.lane)
        for _ in range(arithmetic):
            x = b.op('mul', REAL, x, x)
        b.store(t.p, x, t.lane)
    body = b.finish()
    verify(body)
    return body


def _lines(body):
    """How many lines of `pir.flow` and `pir.shards` a flow over `body`
    runs: its work, the same on every machine."""
    ran = []

    def line(frame, event, arg):
        if event == 'line':
            ran.append(1)
        return line

    def call(frame, event, arg):
        ours = frame.f_code.co_filename in (flow.__file__, shards.__file__)
        return line if ours else None

    before = sys.gettrace()
    sys.settrace(call)
    try:
        Flow(body, LANES, arena='shrMem')
    finally:
        sys.settrace(before)
    return len(ran)


def test_a_trip_of_a_loop_costs_what_it_touches():
    """A counted loop is run trip by trip, and most of what stands in one is
    arithmetic: another trip asks the statements that read or write an
    element, and no other."""
    few, many = (_lines(_counted(16, n)) - _lines(_counted(2, n))
                 for n in (3, 300))
    assert few == many


@pytest.mark.parametrize('moved', [False, True], ids=['stays', 'moved'])
def test_an_access_no_trip_moves_is_placed_once(monkeypatch, moved):
    """What the lanes reach is asked of an index once for all the trips of
    the loops around it that are not in it, and trip by trip for the others."""
    asked = []
    evaluate = shards._Indices.evaluate_lanes
    monkeypatch.setattr(shards._Indices, 'evaluate_lanes', lambda *a: (
        asked.append(1), evaluate(*a))[1])
    counts = []
    for trips in (2, 16):
        del asked[:]
        Flow(_counted(trips, moved=moved), LANES, arena='shrMem')
        counts.append(len(asked))
    assert (counts[0] < counts[1]) == moved


def test_a_guard_of_the_trip_is_asked_every_trip():
    """`lane < 8 (hop + 1)` holds for the lanes below 8 in the first trip
    and for those below 16 in the second."""
    t = Body()
    b = t.b
    r = t.registers('r0', 1)
    with b.for_(0, 2, 1, unroll=True) as hop:
        bound = b.op('mul', INDEX, b.op('add', INDEX, hop.induction, 1), 8)
        with b.if_(b.op('lt', BOOL, t.lane, bound)):
            b.store(r, 1.0, 0)
    f = t.flow()
    store, = _stmts(f, Op.STORE, MemSpace.REGISTER)
    assert [f.insts[n].mask for n in f.executions(store)] == [0xFF, 0xFFFF]


def test_a_wide_read_and_a_narrow_one_from_one_start_reach_their_own():
    """Each lane below 12 stores `q[2 l]` and then `q[2 l + 1]`: a read of
    `q[2 l]` finds the first store, ahead of a read of the pair and behind
    it, and the read of the pair finds both."""
    t = Body()
    b = t.b
    at = b.op('mul', INDEX, t.lane, 2)
    with b.if_(b.op('lt', BOOL, t.lane, 12)):
        b.store(t.q, 1.0, at)
        b.store(t.q, 2.0, b.op('add', INDEX, at, 1))
        for type_ in (REAL, ScalarType(F32, 2), REAL):
            b.load(t.q, at, type_=type_, align=8)
    f = t.flow()
    stores = [n for s in _stmts(f, Op.STORE, MemSpace.GLOBAL)
              for n in f.executions(s)]
    found = [{r.writer for r in _reaches(f, load)}
             for load in _stmts(f, Op.LOAD, MemSpace.GLOBAL)]
    assert found == [{stores[0]}, set(stores), {stores[0]}]


def test_lanes_with_others_between_them_reach_elements_side_by_side():
    """Every other lane stores `q[l / 2]` and reads it back: elements next
    to each other, of lanes that are not."""
    t = Body()
    b = t.b
    at = b.op('div', INDEX, t.lane, 2)
    with b.if_(b.op('eq', BOOL, b.op('rem', INDEX, t.lane, 2), 0)):
        b.store(t.q, 1.0, at)
        b.store(t.p, b.load(t.q, at), t.lane)
    f = t.flow()
    load, = _stmts(f, Op.LOAD, MemSpace.GLOBAL)
    (r,) = _reaches(f, load)
    assert r.own and r.certain and r.mask == 0x55555555


def test_a_flow_answers_for_the_loads_it_is_asked_of():
    """Without `registers`, for a load of memory as with them -- the number
    behind the register the store read -- and for one of a register not."""
    t = Body()
    b = t.b
    r = t.registers('r0', 1)
    b.store(r, 2.0, 0)
    b.store(t.q, b.load(r, 0), t.lane)
    b.store(t.p, b.load(t.q, t.lane), t.lane)
    body = b.finish()
    verify(body)
    every, memory = (
        Flow(body, LANES, arena='shrMem', values=True, before=False, **asked)
        for asked in ({}, {'registers': False}))
    (own,), (read,) = (every.executions(s) for s in walk_stmts(body)
                       if s.op == Op.LOAD)
    assert every.forward[own] and every.forward[read]
    assert memory.forward == {read: every.forward[read]}
    assert memory.numbers == {read: every.numbers[read]}

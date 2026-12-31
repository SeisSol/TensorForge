# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop whose index picks what a trip does, written out (`pir.picks`,
`Options.write_out_picks`).

Bodies are drawn at random, loops around one another with branches on their
indices and on numbers from memory, and run before and after (`_run`): what
they leave in memory is the same, and no branch is left that the index of a
counted loop decides.  By example then what is written out and what stays.
"""
from __future__ import annotations

import operator

import numpy as np
import pytest

from tensorforge.backend.pir import (BOOL, INDEX, IRBuilder, MemSpace, Op,
                                     optimize, verify, write_out_picks)
from tensorforge.backend.pir.core import ScalarType, Value, walk_stmts
from tensorforge.common.basic_types import Datatype

F32 = ScalarType(Datatype.F32)

#: What the bodies here are made of.
DOES = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul,
        'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt,
        'le': operator.le, 'gt': operator.gt, 'ge': operator.ge,
        'and': lambda x, y: x and y, 'or': lambda x, y: x or y}


def _builder():
    return IRBuilder(fptype=Datatype.F32, arena='shrMem')


def _memory(b, volume=64, space=MemSpace.GLOBAL, **how):
    return b.alloc(Datatype.F32, (volume,), space, **how)


def _image(b, volume=64):
    return _memory(b, volume, MemSpace.REGISTER, extern='r1', init='{}')


def _ops(body, *ops):
    return [s for s in walk_stmts(body) if s.op in ops]


def _run(body):
    """What `body` leaves in its buffers, one statement after the other.  A
    place nobody has written holds a number of its own."""
    memory, held = {}, {}

    def get(x):
        return held[x.id] if isinstance(x, Value) else x

    def region(stmts):
        for s in stmts:
            if s.op == Op.YIELD:
                return [get(x) for x in s.args]
            if s.op == Op.CONST:
                held[s.target[0].id] = s.attr('value')
            elif s.op == Op.LOAD:
                at = s.args[0].id, get(s.args[1])
                held[s.target[0].id] = memory.get(at, (at[1] * 37 % 11) / 8)
            elif s.op == Op.STORE:
                memory[s.args[0].id, get(s.args[2])] = get(s.args[1])
            elif s.op == Op.IF:
                arm = s.regions[0 if get(s.cond) else 1:][:1]
                given = region(arm[0].body) if arm else []
                held.update(zip((r.id for r in s.target), given))
            elif s.op == Op.FOR:
                carried = [get(x) for x in s.loop_inits]
                for trip in range(*map(get, s.loop_bounds)):
                    held[s.induction.id] = trip
                    held.update(zip((a.id for a in s.iter_args), carried))
                    carried = region(s.regions[0].body) or carried
                held.update(zip((r.id for r in s.target), carried))
            elif s.op != Op.ALLOC:
                held[s.target[0].id] = DOES[s.op](*map(get, s.args))
        return []
    region(body)
    return memory


def _picking(body):
    """The loops of `body` that hold a branch which their own index decides,
    alone or with numbers."""
    numbers = {s.target[0].id for s in _ops(body, Op.CONST)}
    out = []
    for loop in _ops(body, Op.FOR):
        known = {loop.induction.id}
        for s in walk_stmts(loop.regions[0].body):
            if s.op in DOES:
                asked = {x.id for x in s.args if isinstance(x, Value)}
                if asked & known and asked <= known | numbers:
                    known.add(s.target[0].id)
            elif s.op == Op.IF and s.cond.id in known:
                out.append(loop)
                break
    return out


class Drawn:
    """A body drawn at random: `body`."""

    def __init__(self, seed):
        self.draw = np.random.default_rng(seed)
        self.b = _builder()
        self.source = _memory(self.b, hint='g')
        self.places = [_memory(self.b, hint='o'), _image(self.b)]
        x = self.steps(self.b.load(self.source, 0, hint='x'), ())
        self.b.store(self.places[0], x, 63)
        self.body = self.b.finish()

    def one_of(self, *these):
        return these[self.draw.integers(len(these))]

    def index(self, loops):
        """A number, or a sum of steps along the loops."""
        at = self.b.const(int(self.draw.integers(4)), INDEX)
        for i in loops[-2:]:
            at = self.b.op(self.one_of('add', 'add', 'sub'), INDEX, at,
                           self.b.op('mul', INDEX, i, self.one_of(1, 1, 2)))
        return at

    def asks(self, loops):
        """A condition on the loops, on a number in memory, or on both."""
        b = self.b
        by_loops = b.op(self.one_of('eq', 'eq', 'ne', 'lt', 'le', 'gt', 'ge'),
                        BOOL, self.index(loops), int(self.draw.integers(4)))
        if self.draw.random() < 0.6:
            return by_loops
        other = (b.op('gt', BOOL, b.load(self.source, self.index(())), 0.5)
                 if self.draw.random() < 0.6 else
                 b.op('eq', BOOL, self.index(loops), 1))
        return b.op(self.one_of('and', 'or'), BOOL, by_loops, other)

    def steps(self, x, loops):
        """Some statements one after the other, on from the value `x`."""
        b = self.b
        for _ in range(self.draw.integers(1, 4)):
            what = self.one_of('load', 'store', 'loop', 'pick', 'guard')
            if what in ('loop', 'pick') and len(loops) > 2:
                what = 'load'
            if what == 'load':
                x = b.op('add', F32, x, b.load(self.source,
                                               self.index(loops)))
            elif what == 'store':
                b.store(self.one_of(*self.places), x, self.index(loops))
            elif what == 'loop':
                low = int(self.draw.integers(3))
                bounds = low, low + int(self.draw.integers(5))
                step = self.one_of(1, 1, 2)
                if self.draw.random() < 0.5:
                    with b.for_(*bounds, step, inits=(x,), types=(F32,),
                                hint='i') as loop:
                        loop.yield_(self.steps(
                            loop.iter_args[0], (*loops, loop.induction)))
                    x = loop.result
                else:
                    with b.for_(*bounds, step, hint='i') as loop:
                        self.steps(x, (*loops, loop.induction))
            elif what == 'pick':
                taken = b.if_else(self.asks(loops), (F32,))
                with taken.then():
                    taken.yield_(self.steps(x, loops))
                with taken.otherwise():
                    taken.yield_(b.op('mul', F32, x, 2.0))
                x = taken.result
            else:
                with b.if_(self.asks(loops)):
                    b.store(self.one_of(*self.places), x, self.index(loops))
        return x


@pytest.mark.parametrize('first', range(0, 400, 100))
def test_a_body_does_the_same_written_out(first):
    changed = carried = kept = 0
    for seed in range(first, first + 100):
        drawn = Drawn(seed)
        before = drawn.body
        body = write_out_picks(before, drawn.b.scratch)
        assert verify(body, strict=False) == [], seed
        assert _run(body) == _run(before), seed
        picking = _picking(before)
        assert (body is before) is not picking, seed
        assert not _picking(body), seed
        changed += bool(picking)
        carried += any(loop.target for loop in picking)
        kept += bool(picking) and bool(_ops(body, Op.FOR))
    assert changed > 20 and carried > 10 and kept > 3


# -- by example ------------------------------------------------------------- #

def _chain(b, at, entries, held):
    """What a read of the sparse operand `held` picks at the index `at`: of
    the places of `entries` the one it is at, and zero past them."""
    x = b.const(0.0)
    for n, place in enumerate(entries):
        taken = b.if_else(b.op('eq', BOOL, at, n), (F32,))
        with taken.then():
            taken.yield_(b.load(held, place, hint='x'))
        with taken.otherwise():
            taken.yield_(x)
        x = taken.result
    return x


def _written_out(b):
    """The body of `b` before and after, and what the pass reports."""
    before, report = b.finish(), []
    body = write_out_picks(before, b.scratch, report=report)
    assert verify(body, strict=False) == []
    assert _run(body) == _run(before)
    return before, body, report


def test_a_trip_reads_the_entry_it_is_at():
    b = _builder()
    image, held = _image(b), _memory(b)
    with b.for_(0, 4, hint='i') as loop:
        i = loop.induction
        b.store(image, _chain(b, i, (5, 9), held), i)
    _, body, report = _written_out(b)
    assert not _ops(body, Op.FOR, Op.IF)
    assert [s.args[1] for s in _ops(body, Op.LOAD)] == [5, 9]
    assert len(_ops(body, Op.STORE)) == 4
    assert report == [f'picks: wrote out the 4 trips of %{i}']


def test_a_loop_with_no_such_branch_stays():
    """One on a number from memory, and one on the index and such a number."""
    b = _builder()
    image, source = _image(b), _memory(b)
    with b.for_(0, 4, hint='i') as loop:
        x = b.load(source, loop.induction)
        with b.if_(b.op('gt', BOOL, x, 0.5)):
            b.store(image, x, loop.induction)
        with b.if_(b.op('lt', BOOL, b.op('mul', F32, x, loop.induction),
                        2.0)):
            b.store(image, x, 7)
    before, body, report = _written_out(b)
    assert body is before and report == []


def test_a_loop_of_trips_nobody_counted_stays():
    b = _builder()
    image, held = _image(b), _memory(b)
    end = b.load(held, 0, type_=INDEX)
    with b.for_(0, end, hint='i') as loop:
        i = loop.induction
        b.store(image, _chain(b, i, (5, 9), held), i)
    before = b.finish()
    assert write_out_picks(before, b.scratch) is before


@pytest.mark.parametrize('by', ['the inner', 'the outer', 'both'])
def test_of_two_loops_the_one_that_picks_is_written_out(by):
    """Inside of another each trip has it written out once, and around
    another each copy has its own; and where the two pick together, the one
    inside picks once the other is a number."""
    b = _builder()
    image, held = _image(b), _memory(b)
    with b.for_(0, 3, hint='i') as outer:
        with b.for_(0, 4, hint='j') as inner:
            i, j = outer.induction, inner.induction
            at = b.op('add', INDEX, b.op('mul', INDEX, i, 4), j)
            x = _chain(b, j if by == 'the inner' else i, (5, 9), held)
            if by == 'both':
                x = b.op('add', F32, x,
                         _chain(b, at, (2, 3, 4, 5, 6), held))
            b.store(image, x, at)
    before, body, _ = _written_out(b)
    assert not _ops(body, Op.IF)
    left = [len(range(*s.loop_bounds)) for s in _ops(body, Op.FOR)]
    assert left == {'the inner': [3], 'the outer': [4, 4, 4], 'both': []}[by]


def test_a_branch_of_the_lanes_stays_in_every_copy():
    """Which arm the index takes is known, which one a lane takes is not."""
    b = _builder()
    image, held = _image(b), _memory(b)
    low = b.op('lt', BOOL, b.load(held, 3), 0.75)
    with b.for_(0, 2, hint='i') as loop:
        i = loop.induction
        with b.if_(low):
            b.store(image, _chain(b, i, (5, 9), held), i)
    _, body, _ = _written_out(b)
    assert not _ops(body, Op.FOR)
    guards = _ops(body, Op.IF)
    assert [s.cond for s in guards] == [low, low]
    assert [len(_ops(s.regions[0].body, Op.LOAD)) for s in guards] == [1, 1]


def test_what_a_loop_carries_is_handed_on():
    b = _builder()
    image, held = _image(b), _memory(b)
    with b.for_(0, 3, inits=(b.const(1.0),), types=(F32,), hint='i') as loop:
        x = _chain(b, loop.induction, (5, 9), held)
        loop.yield_(b.op('add', F32, loop.iter_args[0], x))
    b.store(image, loop.result, 0)
    _, body, _ = _written_out(b)
    assert not _ops(body, Op.FOR, Op.IF)
    sums = _ops(body, 'add')
    assert [s.args[0] for s in sums[1:]] == [s.target[0] for s in sums[:-1]]
    assert _ops(body, Op.STORE)[0].args[1] is sums[-1].target[0]


def test_what_the_other_arm_gives_is_handed_on():
    """The loop yields what a branch gives, which is no value any more."""
    b = _builder()
    image = _image(b)
    with b.for_(0, 3, inits=(b.const(1.0),), types=(F32,), hint='i') as loop:
        taken = b.if_else(b.op('eq', BOOL, loop.induction, 1), (F32,))
        with taken.then():
            taken.yield_(b.load(image, 9))
        with taken.otherwise():
            taken.yield_(loop.iter_args[0])
        loop.yield_(taken.result)
    b.store(image, loop.result, 0)
    _, body, _ = _written_out(b)
    load, = _ops(body, Op.LOAD)
    assert _ops(body, Op.STORE)[0].args[1] is load.target[0]


def test_a_merged_run_stays():
    """It is a loop because its code written out would be too long."""
    b = _builder()
    image, held = _image(b), _memory(b)
    with b.for_(0, 4, hint='i', rolled=True) as loop:
        i = loop.induction
        b.store(image, _chain(b, i, (5, 9), held), i)
    before = b.finish()
    assert write_out_picks(before, b.scratch) is before


@pytest.mark.parametrize('text', ['break;', 'log({});'])
def test_a_loop_that_raw_text_ends_or_names_the_index_of_stays(text):
    b = _builder()
    image, held = _image(b), _memory(b)
    with b.for_(0, 4, hint='i') as loop:
        i = loop.induction
        b.store(image, _chain(b, i, (5, 9), held), i)
        b(text.format(i), i, accesses=())
    before = b.finish()
    assert write_out_picks(before, b.scratch) is before


def test_a_branch_that_says_something_of_itself_stays():
    """Attributes of a branch are its own (`IRBuilder.if_`), and with it
    they would be gone."""
    b = _builder()
    image = _image(b)
    with b.for_(0, 2, hint='i') as loop:
        with b.if_(b.op('eq', BOOL, loop.induction, 1),
                   attrs=(('likely', True),)):
            b.store(image, 1.0, loop.induction)
    _, body, _ = _written_out(b)
    assert not _ops(body, Op.FOR)
    assert len(_ops(body, Op.IF)) == 2


def test_the_pass_runs_where_it_is_asked_for():
    for asked in (False, True):
        b = _builder()
        image, held = _image(b), _memory(b)
        with b.for_(0, 4, hint='i') as loop:
            i = loop.induction
            b.store(image, _chain(b, i, (5, 9), held), i)
        b.store(_memory(b, hint='o'),
                b.load(image, b.load(held, 0, type_=INDEX)), 0)
        body = b.finish()
        if asked:
            body = optimize(body, picks=lambda s: write_out_picks(
                s, b.scratch))
        else:
            body = optimize(body)
        assert bool(_ops(body, Op.FOR)) is not asked

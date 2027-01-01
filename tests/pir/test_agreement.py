# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A value is said to be the same for no more threads than what it is made of.

How many threads enter a region together is read off its condition, and with
it which barrier may stand in it (`passes.verify`).  A flag of an element that
claims to be the same for the whole launch lets a barrier of the block through
that some of the block's threads never reach.  And a pass that asks whether
every lane holds the same (`core.lanes_agree`) reads one lane's number for all
of them.

So whoever makes a value says how far the threads agree on all that it is made
of, a loop settles that for what it carries when it closes, and `verify` holds
the claims against each other.
"""

from __future__ import annotations

import itertools

import pytest

from small_lists import Operations
from tensorforge.backend import pir
from tensorforge.backend.pir import insist
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, SCALAR_LAYOUT, SIZE,
                                          BufferType, IRError, LaneAxis,
                                          MemSpace, Op, Participants,
                                          RegisterLayout, ScalarType,
                                          Uniformity, lanes_agree, replace,
                                          walk_stmts)
from tensorforge.backend.pir.passes import lower_claims, verify
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context

F32 = Datatype.F32
ONE = ScalarType(F32)
LANE, MULT, BLOCK, GRID = (Uniformity.LANE, Uniformity.MULT, Uniformity.BLOCK,
                           Uniformity.GRID)
LEVELS = (LANE, MULT, BLOCK, GRID)
SPREAD = RegisterLayout((LaneAxis(32),))


_NUMBERS = itertools.count()


@pytest.fixture
def b():
    return IRBuilder(fptype=F32, arena='shrMem',
                     context=Context(arch='sm_90', backend='cuda',
                                     fp_type=F32))


def _known(b, level, type_=ONE):
    """A number that the threads agree on as far as `level`."""
    return b.extern_value(f'n{next(_NUMBERS)}', type_, uniform=level, hint='n')


def _pointer(b, element):
    """The address of `element`'s numbers in global memory."""
    return b.decl_expr('const float *const glb_A', '&A[{0} * 64]',
                       BufferType(F32, (64,), MemSpace.GLOBAL, readonly=True),
                       'A', args=(element,), space=MemSpace.GLOBAL,
                       extern='glb_A')


# --------------------------------------------------------------------------- #
# What is said where a value is made
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('yielded', LEVELS)
@pytest.mark.parametrize('decided', LEVELS)
def test_a_branch_hands_on_what_was_decided_and_yielded(b, decided, yielded):
    arms = b.if_else(_known(b, decided, BOOL), (ONE,))
    with arms.then():
        arms.yield_(_known(b, yielded))
    with arms.otherwise():
        arms.yield_(b.const(0.0, ONE))
    assert arms.result.uniformity is min(decided, yielded)


@pytest.mark.parametrize('level', LEVELS)
def test_an_address_is_its_elements_and_so_is_what_stands_there(b, level):
    at = _pointer(b, _known(b, level, SIZE))
    assert at.uniformity is level
    assert b.load(at, 0).uniformity is level
    assert b.load(at, b.thread_id('x')).uniformity is LANE


def test_whoever_declares_an_address_says_no_more_of_it(b):
    element = _known(b, MULT, SIZE)
    assert b.decl_expr('int k', '{0}', INDEX, None, args=(element,),
                       extern='k', uniform=LANE).uniformity is LANE
    with pytest.raises(IRError, match='never widen'):
        b.decl_expr('int n', '{0}', INDEX, None, args=(element,), extern='n',
                    uniform=GRID)


def test_a_declaration_promises_nothing(b):
    """What will be written to it nobody knows, but whoever declares it."""
    assert b.declare(ONE).uniformity is LANE
    assert b.declare(ONE, layout=SCALAR_LAYOUT).uniformity is MULT
    assert b.declare(ONE, uniform=BLOCK).uniformity is BLOCK


def test_registers_are_each_lanes_own(b):
    """The lanes agree on the index, which is all that the address says."""
    r = b.alloc(F32, (4,), MemSpace.REGISTER, hint='r')
    assert b.load(r, 0).uniformity is LANE
    assert b.load(r, 0, layout=SCALAR_LAYOUT).uniformity is MULT
    assert b.load_expr('r[0]', r, ONE).uniformity is LANE
    assert b.load_expr('r[0]', r, ONE, layout=SCALAR_LAYOUT).uniformity is MULT


@pytest.mark.parametrize('arena,level', [('totalShrMem', BLOCK),
                                         ('shrMem', MULT)])
def test_shared_memory_is_the_blocks_or_a_multiplications(b, arena, level):
    s = b.alloc(F32, (4,), MemSpace.SHARED, hint='s', arena=arena)
    assert s.uniformity is level
    assert b.load(s, 0).uniformity is level


def test_a_lane_held_off_has_what_is_stated(b):
    """Without a word it has nothing, and nobody asks."""
    at = _pointer(b, _known(b, GRID, SIZE))
    some = b.op('lt', BOOL, b.thread_id('x'), 4)
    assert b.load(at, 0, predicate=some).uniformity is GRID
    assert b.load(at, 0, predicate=some,
                  other=b.const(0.0, ONE)).uniformity is LANE


@pytest.mark.parametrize('level', LEVELS)
def test_two_halves_are_what_the_whole_is(b, level):
    halves = b.split_op('tensorforge::splitFloatTF32', (ONE, ONE),
                        _known(b, level))
    assert [v.uniformity for v in halves] == [level] * 2


def test_whether_the_lanes_agree(b):
    assert [lanes_agree(_known(b, level)) for level in LEVELS] == [
        False, True, True, True]
    assert lanes_agree(1.0) and lanes_agree(None)


# --------------------------------------------------------------------------- #
# What a loop carries
# --------------------------------------------------------------------------- #

def _uniform(*values):
    return [v.uniformity for v in values]


@pytest.mark.parametrize('level', LEVELS)
def test_a_sum_is_what_its_terms_are(b, level):
    """It starts at zero, on which everybody agrees, and so it is taken to be
    until the trip is written down: with all that is made of it."""
    with b.for_(0, 4, 1, inits=(b.const(0.0, ONE),), types=(ONE,)) as f:
        twice = b.op('mul', ONE, f.iter_args[0], 2.0)
        assert twice.uniformity is GRID
        f.yield_(b.op('add', ONE, twice, _known(b, level)))
    assert _uniform(twice, *f.iter_args, *f.results) == [level] * 3
    assert verify(b.finish(), strict=False) == []


@pytest.mark.parametrize('n', [2, 3])
def test_those_that_change_places(b, n):
    """What the last one starts with has come to the first by the `n`-th
    trip."""
    inits = (b.const(0.0, ONE),) * (n - 1) + (_known(b, LANE),)
    with b.for_(0, 4, 1, inits=inits, types=(ONE,) * n) as f:
        f.yield_(*f.iter_args[1:], f.iter_args[0])
    assert _uniform(*f.iter_args, *f.results) == [LANE] * 2 * n
    assert [v.layout for v in (*f.iter_args, *f.results)] == [None] * 2 * n


def test_a_loop_in_a_loop_starts_from_what_the_outer_one_carries(b):
    zero = b.const(0.0, ONE)
    with b.for_(0, 4, 1, inits=(zero,), types=(ONE,)) as outer:
        with b.for_(0, 4, 1, inits=outer.iter_args, types=(ONE,)) as inner:
            inner.yield_(b.op('add', ONE, *inner.iter_args, 1.0))
        assert _uniform(*inner.iter_args, *inner.results) == [GRID] * 2
        outer.yield_(b.op('add', ONE, *inner.results, _known(b, MULT)))
    assert _uniform(*outer.iter_args, *inner.iter_args, *inner.results,
                    *outer.results) == [MULT] * 4
    assert verify(b.finish(), strict=False) == []


def test_what_starts_the_same_and_goes_apart_is_spread(b):
    """Zero is a scalar in every lane, and the sum of what each one reads is a
    number a lane: the loop declares its variable by that."""
    at = _pointer(b, _known(b, MULT, SIZE))
    lane = b.thread_id('x')
    with b.for_(0, 4, 1, inits=(b.const(0.0, ONE),), types=(ONE,)) as f:
        assert f.iter_args[0].layout == SCALAR_LAYOUT
        f.yield_(b.op('add', ONE, *f.iter_args,
                      b.load(at, lane, layout=SPREAD)))
    assert [v.layout for v in (*f.iter_args, *f.results)] == [SPREAD] * 2
    assert _uniform(*f.iter_args, *f.results) == [LANE] * 2


def test_lanes_that_leave_at_trips_of_their_own_have_sums_of_their_own(b):
    most = _known(b, LANE, INDEX)
    with b.for_(0, most, 1, inits=(b.const(0.0, ONE),), types=(ONE,)) as f:
        f.yield_(b.op('add', ONE, *f.iter_args, 1.0))
    assert _uniform(*f.iter_args, *f.results) == [GRID, LANE]
    assert verify(b.finish(), strict=False) == []


def test_what_is_made_of_a_number_that_says_less_says_less(b):
    """`lower_claims`, for a pass that puts another number there: an address,
    a flag, what is read there under it, and the sum of that over a loop.
    The body that was there before says what it said."""
    n = _known(b, MULT, SIZE)
    at, few = _pointer(b, n), b.op('lt', BOOL, n, 3)
    beside = b.op('add', ONE, _known(b, BLOCK), 1.0)
    with b.for_(0, 4, 1, inits=(b.const(0.0, ONE),), types=(ONE,)) as f:
        read = b.load(at, f.induction, predicate=few, other=0.0)
        f.yield_(b.op('add', ONE, *f.iter_args, read))
    twice = b.op('mul', ONE, *f.results, 2.0)
    body = b.finish()
    less = lower_claims(
        body, {n.id: replace(n, uniformity=LANE, layout=None)})
    assert verify(less, strict=False) == verify(body, strict=False) == []
    now = {v.id: v for s in walk_stmts(less)
           for v in (*s.target, *(a for r in s.regions for a in r.args))}
    made = (n, at, few, read, *f.iter_args, *f.results, twice)
    assert _uniform(*made) == [MULT] * 7
    assert _uniform(*(now[v.id] for v in made)) == [LANE] * 7
    assert now[beside.id] is beside
    load, = [s for s in walk_stmts(less) if s.op == Op.LOAD]
    assert load.args[0] is now[at.id] and load.predicate is now[few.id]


def test_who_builds_a_loop_or_a_branch_may_say_less_of_it(b):
    zero = b.const(0.0, ONE)
    with b.for_(0, 4, 1, inits=(zero,), types=(ONE,), carried=MULT) as f:
        arms = b.if_else(b.op('lt', BOOL, f.induction, 2), (ONE,),
                         uniform=BLOCK)
        with arms.then():
            arms.yield_(b.const(1.0, ONE))
        with arms.otherwise():
            arms.yield_(zero)
        f.yield_(arms.result)
    assert _uniform(*f.iter_args, *arms.results, *f.results) == [
        MULT, BLOCK, MULT]


# --------------------------------------------------------------------------- #
# What the verifier finds
# --------------------------------------------------------------------------- #

def _a_sum(b):
    return b.op('add', ONE, _known(b, LANE), 1.0)


def _an_element(b):
    return b.load(_pointer(b, _known(b, MULT, SIZE)), 0)


def _an_address(b):
    return _pointer(b, _known(b, MULT, SIZE))


def _a_result(b):
    arms = b.if_else(_known(b, LANE, BOOL), (ONE,))
    with arms.then():
        arms.yield_(b.const(1.0, ONE))
    with arms.otherwise():
        arms.yield_(b.const(0.0, ONE))
    return arms.result


def _summed(b, term, trips=4):
    with b.for_(0, trips, 1, inits=(b.const(0.0, ONE),), types=(ONE,)) as f:
        f.yield_(b.op('add', ONE, *f.iter_args, term))
    return f


def _what_is_carried(b):
    return _summed(b, _known(b, LANE)).iter_args[0]


def _what_is_left(b):
    return _summed(b, 1.0, trips=_known(b, LANE, INDEX)).results[0]


def _the_counter(b):
    with b.for_(_known(b, MULT, INDEX), 4, 1, uniform=MULT) as f:
        b.store(b.alloc(F32, (4,), MemSpace.REGISTER, hint='r'), 1.0, 0)
    return f.induction


def _what_is_assigned(b):
    v = b.declare(ONE)
    b.assign(v, _known(b, LANE))
    return v


def _what_some_assign(b):
    v = b.declare(ONE)
    with b.if_(_known(b, LANE, BOOL)):
        b.assign(v, 1.0)
    return v


def _what_a_call_adds_to(b):
    v = b.declare(ONE)
    b.call_stmt('add_to', v, _known(b, LANE), writes=(v,))
    return v


def _what_a_call_leaves_with_some(b):
    v = b.declare(ONE)
    with b.if_(_known(b, LANE, BOOL)):
        b.call_stmt('fill', v, 1.0, writes=(v,), alike=True)
    return v


@pytest.mark.parametrize('made,found', [
    (_a_sum, 'add: value'), (_an_element, 'load: value'),
    (_an_address, 'rawexpr: value'), (_a_result, 'if: result'),
    (_what_is_carried, 'for: carried value'), (_what_is_left, 'for: result'),
    (_the_counter, 'for: counter'), (_what_is_assigned, 'call: declared value'),
    (_what_some_assign, 'call: declared value'),
    (_what_a_call_adds_to, 'call: declared value'),
    (_what_a_call_leaves_with_some, 'call: declared value')],
    ids=lambda x: getattr(x, '__name__', None))
def test_who_says_too_much_is_found(b, made, found):
    value = made(b)
    level = value.uniformity
    body = b.finish()
    assert verify(body, strict=False) == []
    for claim in (Uniformity(level + 1), GRID):
        object.__setattr__(value, 'uniformity', claim)
        said, = verify(body, strict=False)
        assert said.startswith(found), said
        assert said.endswith(f'{claim.name.lower()}-wide, and what it is made '
                             f'of is so {level.name.lower()}-wide')


def test_a_place_that_all_who_declared_it_reach(b):
    """The level is that of the declaration: in a loop over the elements every
    multiplication has the value for itself, and all of its lanes come to the
    assignment."""
    with b.for_(_known(b, MULT, INDEX), 64, 1, uniform=MULT):
        v = b.declare(ONE, uniform=GRID)
        b.assign(v, 1.0)
    assert verify(b.finish(), strict=False) == []


def test_a_call_that_leaves_the_same_with_all(b):
    """A register that a work-item has for all of its lanes, filled out of a
    vector of them."""
    own = b.load(_pointer(b, _known(b, MULT, SIZE)), b.thread_id('x'),
                 layout=SPREAD)
    whole = b.declare(ONE, layout=SCALAR_LAYOUT)
    assert whole.uniformity == MULT
    b.call_stmt('fill', whole, own, writes=(whole,), alike=True)
    assert verify(b.finish(), strict=False) == []


def test_what_one_lane_hands_to_all_is_asked_of_nobody(b):
    """Every lane has it, whoever it was read of."""
    own = b.load(_pointer(b, _known(b, MULT, SIZE)), b.thread_id('x'),
                 layout=SPREAD)
    each = [b.lane_broadcast(own, 3, 32),
            b.all_reduce('sum({0})', own),
            b.rawexpr('first({0})', own, layout=SCALAR_LAYOUT, pure=True,
                      crosslane=True)]
    r = b.alloc(F32, (32,), MemSpace.REGISTER, hint='r')
    b.store(r, each[0], b.thread_id('x'))
    # What a pass knows of a register: every lane has put the same there,
    # wherever it has.
    each.append(b.load(r, b.thread_id('x'), uniform=MULT))
    assert verify(b.finish(), strict=False) == []


def test_a_barrier_of_the_block_under_a_flag_of_the_element(b):
    """Each multiplication of a block reads its own, at an address that it
    made for its element."""
    flag = b.load(_pointer(b, _known(b, MULT, SIZE)), 0, hint='flag')
    with b.if_(b.op('ne', BOOL, flag, 0.0)):
        b.barrier(Participants.BLOCK)
    found, = verify(b.finish(), strict=False)
    assert ('block-wide barrier in a region only reached uniformly at mult '
            'level') in found


# --------------------------------------------------------------------------- #
# In a kernel
# --------------------------------------------------------------------------- #

def _flagged(monkeypatch, when, *args, **options):
    """How far the threads agree on the flag that a kernel reads of its
    element, and the kernel."""
    bodies = []
    monkeypatch.setattr(pir, 'insist',
                        lambda *asked: (bodies.append(asked[0]),
                                        insist(*asked)))
    ops = Operations(flags=when, shapes={m: (16, 16) for m in 'ABC'})
    ops.product('C', 'A', 'B', when=when)
    built = ops.build(*args, ir_verify='ends', **options)
    return ({s.cond.uniformity for s in walk_stmts(bodies[-1])
             if s.op == Op.IF and s.attr('guard') == 'element'},
            built.get_kernel())


@pytest.mark.parametrize('lanes,level', [(16, MULT), (32, BLOCK)])
@pytest.mark.parametrize('ahead', [False, True])
def test_a_flag_is_the_blocks_where_that_is_one_multiplication(
        monkeypatch, ahead, lanes, level):
    """32 lanes on sub-groups of 16 meet at a barrier of the block, which
    then holds that one multiplication (`BatchLoop.index_uniformity`).

    A transfer that is issued a trip `ahead` takes the element's flag along,
    from trip to trip, and the first one's is read ahead of the loop.  Not
    where the product has a condition of its own.
    """
    flags, text = _flagged(monkeypatch, '' if ahead else 'P', 'pvc',
                           backend='acpp', lanes_per_mult=lanes)
    assert flags == {level}
    assert ('flagWordFirst' in text) == ahead

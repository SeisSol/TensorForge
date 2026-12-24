# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where the threads of a multiplication meet, decided on the final body.

`pir.barriers` reads the order the accesses ended up in and puts a barrier in
front of the first statement that needs one: a read of shared memory written
since the last barrier, a write over bytes read since then -- the buffer's own
or another one the allocation put on the same bytes -- a write over bytes
another buffer was written on, a store on either side of a clearing store, a
store over one of other lanes, a value one lane stores for all of them, and in
global memory a cell that is one lane's in one access and another's in the
next, by the tensor's name or through the pointer of a merged run.  These pin
each rule on the smallest body that shows it, the place it goes, and what it
does not do: put a barrier where nothing is outstanding.
"""

from __future__ import annotations

import pytest

from tensorforge.backend.pir.barriers import BLOCK, MULT, Arena, place_barriers
from tensorforge.backend.pir.build import IRBuilder, barrier_stmt
from tensorforge.backend.pir.engines import object_of
from tensorforge.backend.pir.core import (BOOL, INDEX, SIZE, Access,
                                          AliasClass, BufferType, CellAxis,
                                          Effect, MemSpace, Op, Participants,
                                          Uniformity)
from tensorforge.common.basic_types import Datatype

ARENA = Arena({'shrMem': (MULT, 0), 'block': (BLOCK, 0)})
WAVE = 32


def _make(handoff, block):
    if block:
        return barrier_stmt(Participants.BLOCK, WAVE, handoff=handoff)
    return barrier_stmt(Participants.MULT, WAVE, 16, handoff)


def _place(body, handoff=frozenset(), lanes=1):
    return place_barriers(tuple(body), arena=ARENA, make_barrier=_make,
                          arrival=Uniformity.MULT, handoff=handoff,
                          lanes=lanes)


def _builder():
    return IRBuilder(fptype=Datatype.F32, arena='shrMem')


def _ops(body, depth=0):
    """The statements as `(depth, op)`, nested regions flattened."""
    out = []
    for s in body:
        out.append((depth, s.op))
        for r in s.regions:
            out.extend(_ops(r.body, depth + 1))
    return out


def _barriers(body):
    return [k for k, (_, op) in enumerate(_ops(body)) if op == Op.BARRIER]


def _between(body, first, second):
    """Whether a barrier sits between the first statement `first` picks and
    the first one after it `second` picks, in the flattened order."""
    flat = []

    def walk(stmts):
        for s in stmts:
            flat.append(s)
            for r in s.regions:
                walk(r.body)
    walk(body)
    i = next(k for k, s in enumerate(flat) if first(s))
    j = next(k for k, s in enumerate(flat) if k > i and second(s))
    return any(s.op == Op.BARRIER for s in flat[i + 1:j])


def _is(op):
    return lambda s: s.op == op


def _flatten(body):
    out = []
    for s in body:
        out.append(s)
        for r in s.regions:
            out.extend(_flatten(r.body))
    return out


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #

def test_a_read_of_what_another_lane_wrote_waits_for_it():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    b.load(buf, lane, hint='d')
    out = _place(b.finish())
    assert _between(out, _is(Op.STORE), _is(Op.LOAD))


def test_two_reads_need_nothing():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.load(buf, lane, hint='d')
    b.load(buf, lane, hint='d')
    assert _barriers(_place(b.finish())) == []


def test_a_write_over_bytes_read_since_the_last_barrier_waits():
    """Another buffer, on the bytes the allocation gave both."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a', offset=0)
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c', offset=16)
    b.load(a, lane, hint='d')
    b.store(c, b.const(1.0), lane)
    assert _between(_place(b.finish()), _is(Op.LOAD), _is(Op.STORE))


def test_a_write_over_other_bytes_needs_nothing():
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a', offset=0)
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c', offset=32)
    b.load(a, lane, hint='d')
    b.store(c, b.const(1.0), lane)
    assert _barriers(_place(b.finish())) == []


def test_two_stores_need_nothing_by_themselves():
    """The cells two stores of one buffer share are the cells something
    reads in between, and that read is the reason.  These do not say whose a
    cell is: `test_a_store_over_one_of_other_lanes_waits_for_it`."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    b.store(buf, b.const(2.0), lane)
    assert _barriers(_place(b.finish())) == []


def test_a_write_over_bytes_another_buffer_was_written_on_waits():
    """What the first buffer holds is read by nobody, so no read has put a
    barrier behind its store, and the bytes are the second one's by then: a
    lane late with the first store would put it over what the second holds.
    """
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a', offset=0)
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c', offset=16)
    b.store(a, b.const(1.0), lane)
    b.store(c, b.const(2.0), lane)
    out = _place(b.finish())
    assert len(_barriers(out)) == 1
    assert _between(out, _is(Op.STORE), _is(Op.STORE))


def test_a_write_beside_what_another_buffer_was_written_on_needs_nothing():
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a', offset=0)
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c', offset=32)
    b.store(a, b.const(1.0), lane)
    b.store(c, b.const(2.0), lane)
    assert _barriers(_place(b.finish())) == []


def test_two_windows_of_one_buffer_are_one_buffer():
    """The cells they share are the cells something reads in between, as for
    two stores through one window."""
    b = _builder()
    lane = b.thread_id('x')
    owner = object()
    for offset in (0, 16):
        w = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='w',
                    offset=offset, identity=owner)
        b.store(w, b.const(1.0), lane)
    assert _barriers(_place(b.finish())) == []


def test_a_buffer_whose_windows_do_not_agree_sits_anywhere():
    """What the store went through is one of them, and its key the buffer's:
    the other's bytes may be the ones it wrote."""
    b = _builder()
    lane = b.thread_id('x')
    owner = object()
    near = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='near',
                   offset=0, identity=owner)
    b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='far', offset=64,
            identity=owner)
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c', offset=64)
    b.store(near, b.const(1.0), lane)
    b.store(c, b.const(2.0), lane)
    assert len(_barriers(_place(b.finish()))) == 1


def test_a_store_after_a_clearing_store_waits():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.mark('clears', buf)
    b.store(buf, b.const(0.0), lane)
    b.mark('cleared', buf)
    b.store(buf, b.const(2.0), lane)
    out = _place(b.finish())
    assert len(_barriers(out)) == 1
    assert _between(out, lambda s: s.op == Op.MARK
                    and s.attr('mark') == 'cleared', _is(Op.STORE))


def test_a_clearing_store_after_a_store_waits():
    """The zeros are what the buffer holds where nothing was computed, and a
    store from another lane landing after them would put its value back."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    b.mark('clears', buf)
    b.store(buf, b.const(0.0), lane)
    b.mark('cleared', buf)
    out = _place(b.finish())
    assert len(_barriers(out)) == 1
    assert _between(out, _is(Op.STORE), lambda s: s.op == Op.MARK
                    and s.attr('mark') == 'clears')


def test_a_value_one_lane_stores_for_all_of_them_is_handed_off():
    b = _builder()
    lane = b.thread_id('x')
    owner = object()
    buf = b.alloc(Datatype.F32, (1,), MemSpace.SHARED, hint='one', offset=0,
                  identity=owner)
    with b.if_(b.op('eq', BOOL, lane, 0, hint='g')):
        b.store(buf, b.const(1.0), 0)
    b.load(buf, 0, hint='d')
    out = _place(b.finish(), handoff=frozenset({owner}))
    found = [s for s in _flatten(out) if s.op == Op.BARRIER]
    assert len(found) == 1 and found[0].attr('handoff')


def test_the_block_s_memory_is_met_by_a_block_barrier():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='op', offset=0,
                  arena='block')
    b.store(buf, b.const(1.0), lane)
    b.load(buf, lane, hint='d')
    found = [s for s in _flatten(_place(b.finish())) if s.op == Op.BARRIER]
    assert len(found) == 1
    assert object_of(found[0]).participants == Participants.BLOCK


def test_a_statement_that_says_nothing_is_taken_to_touch_everything():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    b('opaque();')
    assert _between(_place(b.finish()), _is(Op.STORE), _is(Op.RAWSTMT))


def test_the_wait_is_the_write_of_an_asynchronous_copy():
    """The copy lands at the wait, visible to its own lane: the barrier goes
    behind the wait, and one between the issue and the wait fences nothing."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    src = b.alloc(Datatype.F32, (32,), MemSpace.GLOBAL, hint='g')
    tok = b.copy_async(buf, src, dst_index=(lane,), src_index=(lane,))
    b.wait(tok)
    b.load(buf, lane, hint='d')
    out = _place(b.finish())
    assert _between(out, _is(Op.WAIT), _is(Op.LOAD))
    assert not _between(out, _is(Op.COPY_ASYNC), _is(Op.WAIT))


# --------------------------------------------------------------------------- #
# A cell of global memory two lanes are at
# --------------------------------------------------------------------------- #

LANES = 32

#: Whose a row is: lane ``l`` at the rows ``l``, ``32 + l``, ..., the same 16
#: rows further on, and every lane at the same one.
ROWS = (CellAxis(0, 1, LANES),)
SHIFTED = (CellAxis(0, 1, LANES, first=16),)
ALL = ()


def _tensor(b, name='m0'):
    return b.alloc(Datatype.F32, (64,), MemSpace.GLOBAL, hint=name)


def _write(b, buf, cells, lane, **kinds):
    b.store(buf, b.const(1.0), lane, cells=cells, **kinds)


def _read(b, buf, cells, lane):
    b.load(buf, lane, hint='d', cells=cells)


def _order(b, lanes=LANES):
    """What is left of the placed body: `(depth, op)` of the accesses, the
    barriers and the statements that only say what is touched."""
    kept = (Op.STORE, Op.LOAD, Op.BARRIER, Op.RAWSTMT)
    return [(depth, op) for depth, op in _ops(_place(b.finish(), lanes=lanes))
            if op in kept]


@pytest.mark.parametrize('wrote,read,meet', [
    (ROWS, ROWS, False),
    (SHIFTED, SHIFTED, False),
    (ROWS, SHIFTED, True),
    (ROWS, ALL, True),
    (ALL, ROWS, True),
    (ALL, ALL, True),
    (ROWS, None, True),
    (None, None, True),
    ((CellAxis(0, 1, LANES, width=2),), ROWS, True),
    ((CellAxis(1, 64, LANES),), ROWS, True),
], ids=['as-stored', 'as-stored-from-16', 'from-16-on', 'by-all',
        'one-row-for-all', 'one-row-by-all', 'read-unstated', 'unstated',
        'two-rows-a-lane', 'other-axis'])
def test_a_row_another_lane_stored_is_waited_for(wrote, read, meet):
    """A store of global memory ahead of a read of the same tensor, and the
    read ahead of the store.  The order of a lane's own program is enough
    where the two agree whose a row is; one barrier stands between them where
    they do not, or do not say."""
    between = [(0, Op.BARRIER)] if meet else []
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, wrote, lane)
    _read(b, buf, read, lane)
    assert _order(b) == [(0, Op.STORE), *between, (0, Op.LOAD)]
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _read(b, buf, read, lane)
    _write(b, buf, wrote, lane)
    assert _order(b) == [(0, Op.LOAD), *between, (0, Op.STORE)]


def test_lanes_a_share_does_not_tell_apart_meet_at_its_rows():
    """Sixteen rows a round and thirty-two lanes: lanes 0 and 16 are at the
    same rows, in either access.  With sixteen lanes a row has one, and with
    the half a lane is of saying which column."""
    half = (CellAxis(0, 1, 16),)
    both = (CellAxis(0, 1, 16), CellAxis(1, 64, 2, stride=16))
    for cells, lanes, meet in ((half, 32, True), (half, 16, False),
                               (both, 32, False)):
        b = _builder()
        lane, buf = b.thread_id('x'), _tensor(b)
        _write(b, buf, cells, lane)
        _read(b, buf, cells, lane)
        assert ((0, Op.BARRIER) in _order(b, lanes)) is meet, (cells, lanes)


def test_a_row_is_handed_off():
    """The lanes of one wave are never ahead of each other, so the barrier
    may cost no instruction there.  The compiler is owed a fence all the
    same: to the lane it looks at, the two addresses never meet."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    _read(b, buf, SHIFTED, lane)
    found = [s for s in _flatten(_place(b.finish(), lanes=LANES))
             if s.op == Op.BARRIER]
    assert len(found) == 1 and found[0].attr('handoff')


#: Sixteen rows a round, which lanes 16 to 31 have as well, and two a lane.
HALF = (CellAxis(0, 1, 16),)
PAIRS = (CellAxis(0, 1, 16, width=2),)


@pytest.mark.parametrize('space', [MemSpace.GLOBAL, MemSpace.SHARED],
                         ids=['global', 'shared'])
@pytest.mark.parametrize('first,second,meet', [
    (ROWS, ROWS, False),
    (HALF, HALF, False),
    (ROWS, SHIFTED, True),
    (ROWS, HALF, True),
    (HALF, PAIRS, True),
    (ROWS, ALL, False),
    (ALL, ALL, False),
    (SHIFTED, None, False),
], ids=['as-stored', 'as-stored-by-two', 'from-16-on', 'by-two-lanes',
        'two-rows-a-lane', 'one-row-by-all', 'by-all', 'unstated'])
def test_a_store_over_one_of_other_lanes_waits_for_it(first, second, meet,
                                                      space):
    """Two stores into one tensor and nothing that reads in between, in
    either order.  What the second one stores has to stay, and where another
    lane stored a cell first, nothing but a barrier says that it does.  Two
    that agree are in the order of each lane's program, also where a cell is
    two lanes'; of a store that does not say, or that every lane makes, there
    is no other lane to wait for that anyone knows of."""
    between = [(0, Op.BARRIER)] if meet else []
    for one, other in ((first, second), (second, first)):
        b = _builder()
        lane = b.thread_id('x')
        buf = b.alloc(Datatype.F32, (64,), space, hint='m', offset=0)
        _write(b, buf, one, lane)
        _write(b, buf, other, lane)
        assert _order(b) == [(0, Op.STORE), *between, (0, Op.STORE)]


def test_a_store_over_one_of_other_lanes_is_handed_off():
    """The wave that runs in step owes the compiler a fence here too: a lane's
    two addresses never meet, and it may swap the stores."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='s', offset=0)
    _write(b, buf, ROWS, lane)
    _write(b, buf, SHIFTED, lane)
    found = [s for s in _flatten(_place(b.finish(), lanes=LANES))
             if s.op == Op.BARRIER]
    assert len(found) == 1 and found[0].attr('handoff')


def test_stores_of_other_lanes_into_two_buffers_need_nothing():
    b = _builder()
    lane = b.thread_id('x')
    first, second = [b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='s',
                             offset=at) for at in (0, 64)]
    _write(b, first, ROWS, lane)
    _write(b, second, SHIFTED, lane)
    assert _order(b) == [(0, Op.STORE), (0, Op.STORE)]


def test_a_read_of_shared_memory_meets_a_store_of_its_own_lane_too():
    """Shared memory is where the lanes hand values to each other, and what
    a read of it says of its cells is not asked."""
    for one, other in ((_write, _read), (_read, _write)):
        b = _builder()
        lane = b.thread_id('x')
        buf = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='s',
                      offset=0)
        one(b, buf, ROWS, lane)
        other(b, buf, ROWS, lane)
        _, between, _ = _order(b)
        assert between == (0, Op.BARRIER)


def test_one_thread_an_element_meets_no_other():
    for behind in (_read, _write):
        b = _builder()
        lane, buf = b.thread_id('x'), _tensor(b)
        _write(b, buf, ROWS, lane)
        behind(b, buf, SHIFTED, lane)
        assert len(_order(b, lanes=1)) == 2


def test_two_tensors_share_no_row():
    """The read is of another tensor than the store ahead of it; the store
    behind it is into the rows other lanes have read."""
    b = _builder()
    lane, first, second = b.thread_id('x'), _tensor(b), _tensor(b, 'm1')
    _write(b, first, ROWS, lane)
    _read(b, second, SHIFTED, lane)
    _write(b, second, ROWS, lane)
    assert _order(b) == [(0, Op.STORE), (0, Op.LOAD), (0, Op.BARRIER),
                         (0, Op.STORE)]


def test_only_the_read_that_disagrees_waits():
    """An accumulation reads each row in the lane that stores it, and nothing
    stands between its rounds.  The rows read 16 further on wait for the
    last."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    for _ in range(3):
        _read(b, buf, ROWS, lane)
        _write(b, buf, ROWS, lane)
    _read(b, buf, SHIFTED, lane)
    assert _order(b) == ([(0, Op.LOAD), (0, Op.STORE)] * 3
                         + [(0, Op.BARRIER), (0, Op.LOAD)])


def test_atomic_updates_order_themselves():
    """Two lanes add to a cell in either order.  What one of them stored is
    another matter, and so is what a lane reads of the sum."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    _write(b, buf, SHIFTED, lane, atomic=True)
    _write(b, buf, ALL, lane, atomic=True)
    _read(b, buf, ROWS, lane)
    assert _order(b) == [(0, Op.STORE), (0, Op.BARRIER), (0, Op.STORE),
                         (0, Op.STORE), (0, Op.BARRIER), (0, Op.LOAD)]


def test_an_update_reads_what_another_lane_stored():
    """Lanes 0 and 16 have the same rows, and each adds to what both have
    stored there.  A second store in place of the update would not wait."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, HALF, lane)
    _write(b, buf, HALF, lane, atomic=True)
    assert _order(b) == [(0, Op.STORE), (0, Op.BARRIER), (0, Op.STORE)]


def test_a_barrier_shared_memory_needs_is_enough():
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    window = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='s', offset=0)
    _write(b, buf, ROWS, lane)
    b.store(window, b.const(1.0), lane)
    b.load(window, lane, hint='d')
    _read(b, buf, SHIFTED, lane)
    assert [op for _, op in _order(b)].count(Op.BARRIER) == 1


def test_a_statement_that_says_nothing_may_be_at_any_row():
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    b('something(glb_m0);')
    assert _order(b) == [(0, Op.STORE), (0, Op.BARRIER), (0, Op.RAWSTMT)]


def test_a_row_stored_under_a_guard_is_waited_for_behind_it():
    """Some lanes skip the store, so no barrier may stand beside it."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    with b.if_(b.op('lt', BOOL, lane, 8, hint='g')):
        _write(b, buf, ROWS, lane)
    _read(b, buf, SHIFTED, lane)
    assert _order(b) == [(1, Op.STORE), (0, Op.BARRIER), (0, Op.LOAD)]


def _pointer(b, index, name='glb_m0', base='m0'):
    """A pointer to the data of element `index`, as `GetElementPtr` has it."""
    return b.decl_expr(f'float *const {name}', f'&{base}[{{0}} * 64]',
                       BufferType(Datatype.F32, (64,), MemSpace.GLOBAL), base,
                       args=(index,), kind=Effect.READ, space=MemSpace.GLOBAL,
                       hint=name, extern=name)


@pytest.mark.parametrize('index,bound,next_trip', [
    (SIZE, 'to the trip', False), (SIZE, 'ahead', True),
    (SIZE, 'to one element', True), (INDEX, 'to the trip', True)],
    ids=['an-element-each', 'one-for-all-elements', 'one-on-every-trip',
         'a-counter'])
def test_the_next_trip_s_rows_are_others_where_it_has_another_element(
        index, bound, next_trip):
    """Read 16 rows on at the top of a loop, stored at its bottom.  The store
    waits for the read.  Whether the next trip's read waits for this one's
    store depends on whose rows it reads: another element's, where the loop is
    over the elements and binds the pointer on every trip; the same, where the
    pointer is bound outside or to the same element each time, and maybe,
    where the loop counts something else."""
    b = _builder()
    lane = b.thread_id('x')
    held = _pointer(b, b.const(0, SIZE)) if bound == 'ahead' else None
    with b.for_(0, 4, 1, index_type=index) as loop:
        element = loop.induction if bound == 'to the trip' else b.const(0, SIZE)
        buf = _pointer(b, element) if held is None else held
        _read(b, buf, SHIFTED, lane)
        _write(b, buf, ROWS, lane)
    top = [(1, Op.BARRIER)] if next_trip else []
    assert _order(b) == [*top, (1, Op.LOAD), (1, Op.BARRIER), (1, Op.STORE)]


def test_a_traversal_spelled_as_text_has_an_element_a_trip_too():
    b = _builder()
    lane = b.thread_id('x')
    with b.For('size_t e = 0; e < 4; ++e', uniform=Uniformity.MULT,
               batch=True):
        buf = _pointer(b, b.extern_value('e', SIZE, hint='e'))
        _read(b, buf, SHIFTED, lane)
        _write(b, buf, ROWS, lane)
    assert _order(b) == [(1, Op.LOAD), (1, Op.BARRIER), (1, Op.STORE)]


def _claim(b, buf, kind=Effect.READ | Effect.WRITE, through=None):
    b.touches([Access(kind, MemSpace.GLOBAL, buf)], through)


def test_a_merged_run_meets_what_stands_around_it():
    """A run says once a trip which tensors its pointers reach.  Where nothing
    says whose their rows are, that is waited for in front of the run and
    behind it, once each.  Between its trips it says nothing new, since the
    level its pointers have is ordered by a rule of its own.  A barrier of the
    trip stands behind the claim and may stand ahead of the store the claim is
    about, so it settles nothing of it."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    with b.for_(0, 3, 1, rolled=True):
        _claim(b, buf)
        _claim(b, buf, Effect.READ)
        b.barrier(Participants.MULT, threads=16)
    _read(b, buf, ROWS, lane)
    assert _order(b) == [
        (0, Op.STORE), (0, Op.BARRIER),
        (1, Op.RAWSTMT), (1, Op.RAWSTMT), (1, Op.BARRIER),
        (0, Op.BARRIER), (0, Op.LOAD)]


def _selected(b, root, name='glb_v0'):
    """The pointer a trip of a merged run has, as `GetElementPtr` binds it
    out of a table: what goes through it is recorded against `root`."""
    return b.decl_expr(f'float *const {name}', 'v0Table',
                       BufferType(Datatype.F32, (64,), MemSpace.GLOBAL), 'v0',
                       kind=Effect.READ, space=MemSpace.GLOBAL, hint=name,
                       extern=name, alias_root=root)


@pytest.mark.parametrize('stores,meet', [
    ((ROWS,), False), ((ROWS, ROWS), False), ((SHIFTED,), True),
    ((ROWS, None), True), ((None, ROWS), True)],
    ids=['as-around-it', 'twice', 'from-16-on', 'last-unstated',
         'first-unstated'])
def test_a_run_has_the_rows_its_stores_have(stores, meet):
    """What a run says of the tensors it reaches it says of their rows as
    well, where everything that goes through the pointer has them alike: a
    row its lane stored ahead of the run, stores in it and reads behind it is
    waited for nowhere.  Where one access has them otherwise, or does not
    say, the run is waited for on both sides."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    with b.for_(0, 3, 1, rolled=True):
        _claim(b, buf, through='v0')
        pointer = _selected(b, 'v0')
        for cells in stores:
            _write(b, pointer, cells, lane)
    _read(b, buf, ROWS, lane)
    between = [(0, Op.BARRIER)] if meet else []
    assert _order(b) == [(0, Op.STORE), *between, (1, Op.RAWSTMT),
                         *[(1, Op.STORE)] * len(stores), *between,
                         (0, Op.LOAD)]


@pytest.mark.parametrize('stores', [(ROWS, SHIFTED), (SHIFTED, ROWS)],
                         ids=['first-alike', 'last-alike'])
def test_two_stores_of_a_run_by_other_lanes_wait_for_each_other(stores):
    """In the trip, and from one trip to the next, where the pointer may be
    at the same tensor again.  The barrier at the head of a trip stands for
    what is ahead of the run as well, and what reads behind the run waits for
    its last trip."""
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    _write(b, buf, ROWS, lane)
    with b.for_(0, 3, 1, rolled=True):
        _claim(b, buf, through='v0')
        pointer = _selected(b, 'v0')
        for cells in stores:
            _write(b, pointer, cells, lane)
    _read(b, buf, ROWS, lane)
    assert _order(b) == [
        (0, Op.STORE), (1, Op.BARRIER), (1, Op.RAWSTMT), (1, Op.STORE),
        (1, Op.BARRIER), (1, Op.STORE), (0, Op.BARRIER), (0, Op.LOAD)]


@pytest.mark.parametrize('first,second,meet', [
    (None, None, True), (ROWS, None, True), (ROWS, SHIFTED, True),
    (ROWS, ROWS, False)],
    ids=['unstated', 'one-unstated', 'from-16-on', 'alike'])
def test_two_merged_runs_meet_at_a_tensor_both_reach(first, second, meet):
    b = _builder()
    lane, buf = b.thread_id('x'), _tensor(b)
    for operand, cells in (('v0', first), ('v1', second)):
        with b.for_(0, 3, 1, rolled=True):
            _claim(b, buf, through=operand)
            _write(b, _selected(b, operand, f'glb_{operand}'), cells, lane)
    between = [(0, Op.BARRIER)] if meet else []
    trip = [(1, Op.RAWSTMT), (1, Op.STORE)]
    assert _order(b) == [*trip, *between, *trip]


@pytest.mark.parametrize('root', [AliasClass('v0Table|v1Table'), 'v0'],
                         ids=['tables-that-meet', 'a-table-alone'])
@pytest.mark.parametrize('selects,read,meet', [
    (True, SHIFTED, True), (True, ROWS, False), (False, SHIFTED, False)],
    ids=['from-16-on', 'as-stored', 'another-tensor'])
def test_a_transfer_peeled_out_of_a_merged_run_meets_what_the_run_does(
        root, selects, read, meet):
    """The first trip's transfer, made again in front of the run, goes
    through the pointer a trip has and names no tensor; the run says, by the
    base it goes by, which it may be.  Where that is the tensor just stored,
    and the transfer has its rows on other lanes, the barrier stands in front
    of it, and is the run's as well: also of a run whose trips read it as it
    was stored."""
    b = _builder()
    lane, stored, other = b.thread_id('x'), _tensor(b), _tensor(b, 'm1')
    _write(b, stored, ROWS, lane)
    _read(b, _selected(b, root), read, lane)
    with b.for_(0, 3, 1, rolled=True):
        _claim(b, stored if selects else other, Effect.READ, through=root)
        _read(b, _selected(b, root), ROWS, lane)
    between = [(0, Op.BARRIER)] if meet else []
    assert _order(b) == [(0, Op.STORE), *between, (0, Op.LOAD),
                         (1, Op.RAWSTMT), (1, Op.LOAD)]


@pytest.mark.parametrize('kind,meet', [(Effect.READ, False),
                                       (Effect.READ | Effect.WRITE, True)],
                         ids=['only-read', 'written'])
def test_a_store_through_a_run_s_pointer_is_into_what_the_run_writes(
        kind, meet):
    """Two tables of a run go by one base, and one of them is only read
    through.  What is read of its tensors behind the run is as it was ahead
    of it."""
    b = _builder()
    lane, level = b.thread_id('x'), AliasClass('v0Table|v1Table')
    read, written = _tensor(b), _tensor(b, 'm1')
    with b.for_(0, 3, 1, rolled=True):
        _claim(b, read, kind, through=level)
        _claim(b, written, through=level)
        _write(b, _selected(b, level), ROWS, lane)
    _read(b, read, SHIFTED, lane)
    between = [(0, Op.BARRIER)] if meet else []
    assert _order(b) == [(1, Op.RAWSTMT), (1, Op.RAWSTMT), (1, Op.STORE),
                         *between, (0, Op.LOAD)]


# --------------------------------------------------------------------------- #
# Where it goes
# --------------------------------------------------------------------------- #

def test_a_barrier_already_there_counts():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    b.barrier(Participants.MULT, threads=16)
    b.load(buf, lane, hint='d')
    assert len(_barriers(_place(b.finish()))) == 1


def test_a_barrier_goes_in_front_of_a_block_some_lanes_skip():
    """A guard on the lane is entered by some lanes only, so a barrier inside
    it would wait for lanes that never arrive: it goes in front of the
    guard."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    with b.if_(b.op('lt', BOOL, lane, 8, hint='g')):
        b.load(buf, lane, hint='d')
    ops = _ops(_place(b.finish()))
    barrier = next(k for k, (_, op) in enumerate(ops) if op == Op.BARRIER)
    guard = next(k for k, (_, op) in enumerate(ops) if op == Op.IF)
    assert barrier < guard and ops[barrier][0] == 0


def test_what_a_loop_leaves_for_its_next_iteration_is_met_inside_it():
    """Read at the top of the body, written at its bottom: the write of one
    iteration meets the read of the next, around the back edge, and only a
    barrier inside the body can stand between them."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    with b.for_(0, 4, 1):
        b.load(buf, lane, hint='d')
        b.store(buf, b.const(1.0), lane)
    ops = _ops(_place(b.finish()))
    assert any(op == Op.BARRIER and depth == 1 for depth, op in ops), ops


def test_nothing_outstanding_at_the_end_of_an_iteration_needs_nothing_inside():
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    with b.for_(0, 4, 1):
        b.load(buf, lane, hint='d')
    assert _barriers(_place(b.finish())) == []


def test_an_index_computation_is_no_access():
    b = _builder()
    lane = b.thread_id('x')
    b.op('add', INDEX, lane, 1, hint='a')
    assert _barriers(_place(b.finish())) == []


def test_a_hazard_where_no_barrier_may_stand_is_reported_once_per_access():
    """Inside a guard on the lane no barrier may stand, so what meets an
    earlier access there is reported rather than fenced: the read of what
    another lane stored, and -- around the back edge of the loop -- the store
    over what an earlier iteration read.  Each once, however often the walks
    pass it."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    with b.if_(b.op('lt', BOOL, lane, 8, hint='g')):
        with b.for_(0, 4, 1):
            b.store(buf, b.const(1.0), lane)
            b.load(buf, lane, hint='d')
    report = []
    place_barriers(tuple(b.finish()), arena=ARENA, make_barrier=_make,
                   arrival=Uniformity.MULT, report=report)
    assert report == ['2 access(es) meet an earlier one of another lane '
                      'inside a block no barrier may be placed in, and '
                      'nothing there fences them']


def test_what_meets_a_loop_on_its_way_in_is_met_in_front_of_it():
    """A store outstanding at a nest of loops that only read: one barrier in
    front of the nest rather than one in every iteration.  Weighing the two
    places the outer loop under the store and under the barrier, and the
    inner one under each of those -- each placement for its own state."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    with b.for_(0, 4, 1):
        with b.for_(0, 2, 1):
            b.load(buf, lane, hint='d')
    ops = _ops(_place(b.finish()))
    assert [depth for depth, op in ops if op == Op.BARRIER] == [0], ops


def test_a_guard_in_a_loop_is_met_in_front_of_the_loop():
    """The read sits under a guard on the lane, where no barrier may stand,
    so meeting the store inside the loop puts one in front of the guard in
    every iteration; in front of the loop it is one.  The guard is weighed
    under both states, and has nothing to meet under the second."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    b.store(buf, b.const(1.0), lane)
    with b.for_(0, 4, 1):
        with b.if_(b.op('lt', BOOL, lane, 8, hint='g')):
            b.load(buf, lane, hint='d')
    ops = _ops(_place(b.finish()))
    assert [depth for depth, op in ops if op == Op.BARRIER] == [0], ops


def test_what_a_loop_clears_again_waits_for_its_last_iteration():
    """Around the back edge alone: within an iteration the clearing store
    follows nothing, but the next iteration's clearing store follows this
    one's zeros, so a barrier stands in the body."""
    b = _builder()
    lane = b.thread_id('x')
    buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='buf', offset=0)
    with b.for_(0, 4, 1):
        b.mark('clears', buf)
        b.store(buf, b.const(0.0), lane)
        b.mark('cleared', buf)
    ops = _ops(_place(b.finish()))
    assert [depth for depth, op in ops if op == Op.BARRIER] == [1], ops


def test_a_lanes_own_slots_owe_no_barrier():
    """`own_buffers`: where the allocation says every lane reads only what
    it stored there, and the buffer shares its bytes with nothing (held for
    the whole body), a load behind a store takes no barrier -- any other
    shared buffer one (`budget.spill_shared`'s slots)."""
    for own in (True, False):
        b = _builder()
        buf = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='s',
                      lifetime='body', own=own)
        out = b.alloc(Datatype.F32, (64,), MemSpace.GLOBAL, hint='out')
        lane = b.thread_id('x')
        x = b.load(out, lane)
        b.store(buf, b.op('mul', x.type, x, 2.0), lane)
        b.store(out, b.load(buf, lane), lane)
        assert bool(_barriers(_place(b.finish()))) is not own, own

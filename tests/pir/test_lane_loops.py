# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop that each lane leaves for itself: what it reads, what waits in it.

Behind its first trip some of the lanes have left (`Stmt.each_lane`).  What
is the same on every trip is read once, ahead of it (`passes.licm`), and no
fence in it is one that waits for the whole warp: the lanes that are done
would never come (`Emitter._emit_while`).
"""

from __future__ import annotations

import pytest

from tensorforge.backend.pir import IRBuilder, passes
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Op,
                                          ScalarType, Uniformity, walk_stmts)
from tensorforge.backend.pir.emit import Emitter
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context


LANES = 32


def _loop(uniform=Uniformity.LANE, left_first=False):
    """`x = x a[0]` until it is past nine, for each lane's own `x` or for one
    that all of them have: the body, its context, and the two buffers."""
    context = Context(arch='sm_90', backend='cuda', fp_type=Datatype.F32)
    b = IRBuilder(fptype=Datatype.F32, context=context)
    x, a = (b.alloc(Datatype.F32, (LANES,), MemSpace.GLOBAL, hint=name,
                    extern=name) for name in 'xa')
    lane = b.op('rem', INDEX, b.thread_id('x'), LANES, hint='lead')
    at = lane if uniform is Uniformity.LANE else 0
    with b.while_(0, hint='trip', index_type=INDEX, uniform=uniform) as loop:
        old = b.load(x, at)
        if left_first:
            loop.exit_when(b.op('gt', BOOL, old, 9.0, hint='past'))
        new = b.op('mul', ScalarType(Datatype.F32), old, b.load(a, 0))
        b.store(x, new, at)
        if not left_first:
            loop.exit_when(b.op('gt', BOOL, new, 9.0, hint='past'))
        loop.yield_(b.op('add', INDEX, loop.induction, 1, hint='trips'))
    b.store(a, b.load(x, at), at)
    return b.finish(), context, x, a


def _reads(body, buffer):
    """How many loads of `buffer` the loop holds, and what is around it."""
    def count(stmts):
        return sum(s.op == Op.LOAD and s.args[0].id == buffer.id
                   for s in walk_stmts(stmts))
    loop, = (s for s in body if s.op == Op.WHILE)
    within = count(loop.regions[0].body)
    return within, count(body) - within


def test_what_no_trip_changes_is_read_ahead_of_the_loop():
    body, _, x, a = _loop()
    body = passes.licm(body)
    assert _reads(body, a) == (0, 1)
    assert _reads(body, x) == (1, 1)                # its own, and behind it


@pytest.mark.parametrize('stated', [dict(uniform=Uniformity.MULT),
                                    dict(left_first=True)],
                         ids=['left_together', 'behind_an_exit'])
def test_what_a_trip_may_not_get_to_is_read_where_it_stands(stated):
    """And what belongs to the element a trip is at."""
    body, _, _, a = _loop(**stated)
    assert _reads(passes.licm(body), a) == (1, 0)


@pytest.mark.parametrize('uniform,fences', [(Uniformity.LANE, (0, 1)),
                                            (Uniformity.MULT, (2, 1))])
def test_no_lane_waits_in_the_loop_for_one_that_left(uniform, fences):
    """A fence ahead of every load (`Options.pin_loads`)."""
    body, context, _, _ = _loop(uniform)
    context.pin_loads = 1
    writer = Writer()
    Emitter(writer, context).run(body)
    text = writer.get_src()
    within = text[text.index('while (true)'):text.index('break;')]
    behind = text[text.index('break;'):]
    assert (within.count('__syncwarp'), behind.count('__syncwarp')) == fences

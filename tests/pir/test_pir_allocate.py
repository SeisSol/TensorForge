# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Where each shared buffer goes, decided once the body is in its final order.

A shared alloc is a window into the arena the launch is sized for, never an
array of its own: `__shared__ float buf[N];` written inside a body would be
memory the occupancy calculation does not know about, which compiles and
silently costs blocks.  So a window has no offset until `pir.allocate` gives
it one, and the emitter refuses a window nobody placed.

Two buffers may share bytes where no statement occupies both, and a buffer is
occupied where it is touched and where it is live -- read further on before
something defines it anew.  What defines a buffer anew is said by the
instruction that writes it whole (`mark defines`): a write alone does not,
since a buffer assembled from slices is still wanted for the earlier ones.
"""

from __future__ import annotations

import re

import pytest

from harness import places
from tensorforge.backend.pir import emit
from tensorforge.backend.pir.allocate import BLOCK, MULT, allocate
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (INDEX, TOKEN, IRError, MemSpace,
                                          Op, ScalarType, walk)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.target import Target

ARENA = 'shrMem'


def _builder(fptype=Datatype.F32):
    return IRBuilder(fptype=fptype, arena=ARENA)


def _layout(body, align=1, **kw):
    arenas = kw.pop('arenas', {ARENA: MULT})
    out, layout = allocate(tuple(body), arenas=arenas, align=align, **kw)
    offsets = {}
    for s, _ in walk(out):
        if s.op == Op.ALLOC and s.target and s.attr('arena') is not None:
            offsets[s.target[0].hint] = s.attr('offset')
    return out, layout, offsets


def _burst(b, buf, lane, defines=True):
    """Write `buf` whole and read it back: one stretch it is occupied for.

    Saying so first, as every instruction that writes a buffer whole does: a
    store alone does not end what the buffer held, and without the mark its
    value starts at its window."""
    if defines:
        b.mark('defines', buf)
    b.store(buf, b.const(1.0), lane)
    return b.load(buf, lane, hint='d')


def _src(body) -> str:
    w = Writer()
    emit(body, w, Target('sm_86', 'cuda'))
    return w.get_src()


# --------------------------------------------------------------------------- #
# What a shared buffer is
# --------------------------------------------------------------------------- #

def test_a_shared_buffer_is_a_window_into_the_arena():
    """The regression this whole module exists for: no array of its own."""
    b = _builder()
    lane = b.thread_id('x')
    tile = b.alloc(Datatype.F32, (16, 4), MemSpace.SHARED, hint='tile')
    _burst(b, tile, lane)
    out, _, _ = _layout(b.finish())
    src = _src(out)
    assert '__shared__' not in src
    assert re.search(r'\*\s*\w+_tile\s*=\s*&shrMem\[0\]', src), src


def test_a_window_nobody_placed_is_refused_at_emission():
    b = _builder()
    tile = b.alloc(Datatype.F32, (8,), MemSpace.SHARED, hint='tile')
    b.store(tile, b.const(1.0), b.thread_id('x'))
    with pytest.raises(IRError, match='nothing placed'):
        _src(b.finish())


def test_register_and_global_buffers_are_not_the_allocator_s():
    b = _builder()
    b.alloc(Datatype.F32, (8,), MemSpace.REGISTER, hint='r')
    b.alloc(Datatype.F32, (8,), MemSpace.GLOBAL, hint='g')
    out, layout, offsets = _layout(b.finish())
    assert offsets == {}
    assert layout.per_mult == 0


# --------------------------------------------------------------------------- #
# Who shares bytes with whom
# --------------------------------------------------------------------------- #

def test_buffers_occupied_together_get_bytes_of_their_own():
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    b.store(a, b.const(1.0), lane)
    b.store(c, b.const(2.0), lane)
    b.load(a, lane, hint='d')
    b.load(c, lane, hint='d')
    _, layout, offsets = _layout(b.finish())
    assert offsets == {'a': 0, 'c': 64}
    assert layout.per_mult == 96


def test_buffers_never_occupied_together_share_bytes():
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    _burst(b, a, lane)
    _burst(b, c, lane)
    _, layout, offsets = _layout(b.finish())
    assert offsets == {'a': 0, 'c': 0}
    assert layout.per_mult == 64


@pytest.mark.parametrize('defines', [False, True])
def test_a_value_ends_where_the_writer_says_the_buffer_is_defined_anew(defines):
    """`a` is written in two bursts with `c` in between.  A write alone does
    not end the first burst's value -- `a` may be assembled from both -- so
    without the mark `a` is occupied throughout and `c` gets its own bytes.
    With it, the stretch between the bursts holds nothing anybody wants."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (64,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    _burst(b, a, lane)
    _burst(b, c, lane)
    _burst(b, a, lane, defines=defines)
    _, layout, offsets = _layout(b.finish())
    if defines:
        assert offsets == {'a': 0, 'c': 0}
    else:
        assert offsets['c'] >= 64 or offsets['a'] >= 32


@pytest.mark.parametrize('nested', [False, True])
def test_a_value_begins_at_the_first_write_behind_its_mark(nested):
    """Nothing touches `a` between its mark and its first write, which is
    behind a loop -- where the carry stores an accumulator it took over
    (`pir.carry`), leaving the mark where the instruction put it.  `a` holds
    nothing anybody wants up to that write, so `c`, used in the loop, may
    share its bytes.  The write may stand in a nest of its own."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    b.mark('defines', a)
    with b.for_(0, 4, 1):
        _burst(b, c, lane)
    if nested:
        with b.for_(0, 2, 1):
            b.store(a, b.const(1.0), lane)
    else:
        b.store(a, b.const(1.0), lane)
    b.load(a, lane, hint='d')
    _, layout, offsets = _layout(b.finish())
    assert offsets == {'a': 0, 'c': 0}
    assert layout.per_mult == 32


@pytest.mark.parametrize('first', ['read', 'atomic', 'loop'])
def test_a_value_read_before_its_first_write_begins_at_its_mark(first):
    """What reads `a` ahead of its first write behind the mark -- a load, an
    atomic update, a loop that reads it -- keeps `a` occupied from the mark
    on, and `c` away from its bytes."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    b.mark('defines', a)
    with b.for_(0, 4, 1):
        _burst(b, c, lane)
    if first == 'read':
        b.load(a, lane, hint='d')
    elif first == 'atomic':
        b.store(a, b.const(1.0), lane, atomic=True)
    else:
        with b.for_(0, 2, 1):
            b.load(a, lane, hint='d')
            b.store(a, b.const(1.0), lane)
    b.store(a, b.const(1.0), lane)
    b.load(a, lane, hint='d')
    _, _, offsets = _layout(b.finish())
    assert offsets['a'] != offsets['c']


def test_a_buffer_carried_around_a_back_edge_is_occupied_throughout():
    """Read at the top of the body before anything defines it there: the
    value comes from the previous iteration, so `c`, used in between, may
    not take its bytes."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    b.mark('defines', a)
    b.store(a, b.const(0.0), lane)
    with b.for_(0, 4, 1):
        b.load(a, lane, hint='d')
        _burst(b, c, lane)
        b.store(a, b.const(1.0), lane)
    _, _, offsets = _layout(b.finish())
    assert offsets['a'] != offsets['c']


@pytest.mark.parametrize('ahead', [False, True])
def test_a_copy_that_nobody_reads_keeps_its_bytes_to_its_wait(ahead):
    """It lands any time up to there: over what `c` holds in between, issued
    in the trip or in the one before (`ahead`)."""
    b = _builder()
    lane = b.thread_id('x')
    glb = b.alloc(Datatype.F32, (4096,), MemSpace.GLOBAL, hint='g')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')

    def issue():
        b.mark('defines', a)
        return b.copy_async(a, glb, dst_index=(lane,), src_index=(lane,))
    first = issue()
    if ahead:
        with b.for_(0, 4, 1, inits=(first,), types=(TOKEN,)) as trip:
            _burst(b, c, lane)
            b.wait(trip.iter_args[0])
            b.yield_(issue())
        b.wait(trip.results[0])
    else:
        _burst(b, c, lane)
        b.wait(first)
    _, _, offsets = _layout(b.finish())
    assert offsets['a'] != offsets['c']


def test_a_statement_that_does_not_say_what_it_touches_reads_everything():
    """So nothing shares bytes across it: `a` is live there."""
    b = _builder()
    lane = b.thread_id('x')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    b.mark('defines', a)
    b.store(a, b.const(0.0), lane)
    b('opaque();')
    b.mark('defines', c)
    _burst(b, c, lane)
    _, _, offsets = _layout(b.finish())
    assert offsets['a'] != offsets['c']


def test_a_buffer_nothing_touches_takes_no_room():
    b = _builder()
    lane = b.thread_id('x')
    b.alloc(Datatype.F32, (1024,), MemSpace.SHARED, hint='unused')
    a = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='a')
    _burst(b, a, lane)
    _, layout, _ = _layout(b.finish())
    assert layout.per_mult == 32


def test_the_windows_of_one_buffer_are_placed_once():
    """Two windows naming one buffer as their identity are the same bytes:
    a later user writes through the window an earlier one declared."""
    b = _builder()
    lane = b.thread_id('x')
    owner = object()
    first = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='first',
                    identity=owner)
    other = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='other')
    b.store(first, b.const(0.0), lane)
    _burst(b, other, lane)
    second = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='second',
                     identity=owner)
    b.load(second, lane, hint='d')
    _, _, offsets = _layout(b.finish())
    assert offsets['first'] == offsets['second']
    assert offsets['other'] != offsets['first']


# --------------------------------------------------------------------------- #
# Where a buffer may start
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('dtype,align', [(Datatype.F32, 4), (Datatype.F64, 2)])
def test_every_buffer_starts_on_sixteen_bytes(dtype, align):
    """`nvidia.matmul` stores through `float4`; an unaligned window faults.
    In elements, so it depends on the element size."""
    b = _builder(dtype)
    lane = b.thread_id('x')
    odd = b.alloc(dtype, (3,), MemSpace.SHARED, hint='odd')
    nxt = b.alloc(dtype, (8,), MemSpace.SHARED, hint='next')
    b.store(odd, b.const(1.0), lane)
    b.store(nxt, b.const(1.0), lane)
    b.load(odd, lane, hint='d')
    b.load(nxt, lane, hint='d')
    _, _, offsets = _layout(b.finish(), align=align)
    assert all(o % align == 0 for o in offsets.values()), offsets
    assert offsets['next'] >= 3 or offsets['odd'] >= 8


def test_a_window_may_ask_for_more():
    b = _builder()
    lane = b.thread_id('x')
    big = b.alloc(Datatype.F32, (5,), MemSpace.SHARED, hint='big')
    wide = b.alloc(Datatype.F32, (4,), MemSpace.SHARED, hint='wide',
                   place_align=8)
    b.store(big, b.const(1.0), lane)
    b.store(wide, b.const(1.0), lane)
    b.load(big, lane, hint='d')
    b.load(wide, lane, hint='d')
    _, _, offsets = _layout(b.finish())
    assert offsets['wide'] % 8 == 0


def test_a_buffer_with_two_stages_takes_both_and_names_its_stage():
    """Both stages reserved, and the window's offset the stage's: its
    operand, which the emitter spells."""
    b = _builder()
    lane = b.thread_id('x')
    stage = b.op('bitand', INDEX, lane, 1, hint='stage')
    owner = object()
    w = b.alloc(Datatype.F32, (16,), MemSpace.SHARED, hint='w',
                identity=owner, stages=2, stage=stage)
    other = b.alloc(Datatype.F32, (8,), MemSpace.SHARED, hint='other')
    b.store(w, b.const(1.0), lane)
    b.store(other, b.const(1.0), lane)
    b.load(w, lane, hint='d')
    b.load(other, lane, hint='d')
    out, layout, offsets = _layout(b.finish())
    assert offsets['w'] == '0 + ({0}) * 16'
    assert offsets['other'] == 32
    assert layout.per_mult == 40
    writer = Writer()
    emit(out, writer, Target('sm_86', 'cuda'))
    assert '= &shrMem[0 + ((threadIdx.x & 1)) * 16];' in writer.get_src(), (
        writer.get_src())


def test_the_block_s_buffers_are_back_to_back_in_allocation_order():
    """Written ahead of everything that reads them and read to the end, so
    there is nothing to share: each starts where the one before it ends."""
    b = _builder()
    lane = b.thread_id('x')
    first = b.alloc(Datatype.F32, (10,), MemSpace.SHARED, hint='first',
                    arena='block')
    second = b.alloc(Datatype.F32, (6,), MemSpace.SHARED, hint='second',
                     arena='block')
    for buf in (first, second):
        b.store(buf, b.const(1.0), lane)
    for buf in (first, second):
        b.load(buf, lane, hint='d')
    _, layout, offsets = _layout(b.finish(), arenas={'block': BLOCK},
                                 block_align=4)
    assert offsets == {'first': 0, 'second': 12}
    assert layout.block == 18


# --------------------------------------------------------------------------- #
# Buffers of another element than the arena's
# --------------------------------------------------------------------------- #

def _wide(b):
    return b.const(1.0, ScalarType(Datatype.F64))


def test_a_wider_buffer_takes_as_many_arena_elements_as_hold_it():
    """A double buffer in the float arena -- the temporary a widening cast
    writes, in a kernel that reads floats -- takes two floats an element, and
    the buffer occupied together with it starts behind all of them.  Counted
    in its own elements, SeisSol's `toCanonical` from order 5 in single
    precision wrote 315 doubles into a window of 320 floats."""
    b = _builder()
    lane = b.thread_id('x')
    wide = b.alloc(Datatype.F64, (35, 9), MemSpace.SHARED, hint='wide')
    other = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='other')
    b.store(wide, _wide(b), lane)
    b.store(other, b.const(1.0), lane)
    b.load(wide, lane, hint='d')
    b.load(other, lane, hint='d')
    _, layout, offsets = _layout(b.finish(), unit=4)
    assert offsets == {'wide': 0, 'other': 630}
    assert layout.per_mult == 662


def test_a_buffer_no_wider_than_the_arena_s_element_keeps_its_count():
    b = _builder()
    lane = b.thread_id('x')
    flags = b.alloc(Datatype.BOOL, (64,), MemSpace.SHARED, hint='flags')
    b.store(flags, b.const(True, ScalarType(Datatype.BOOL)), lane)
    b.load(flags, lane, hint='d')
    _, layout, _ = _layout(b.finish(), unit=4)
    assert layout.per_mult == 64


def test_the_stages_of_a_wider_buffer_are_as_far_apart_as_it_takes():
    b = _builder()
    lane = b.thread_id('x')
    stage = b.op('bitand', INDEX, lane, 1, hint='stage')
    w = b.alloc(Datatype.F64, (16,), MemSpace.SHARED, hint='w',
                identity=object(), stages=2, stage=stage)
    b.store(w, _wide(b), lane)
    b.load(w, lane, hint='d')
    _, layout, offsets = _layout(b.finish(), unit=4)
    assert offsets['w'] == '0 + ({0}) * 32'
    assert layout.per_mult == 64


# --------------------------------------------------------------------------- #
# What the generator makes of it
# --------------------------------------------------------------------------- #

def _sections(case: str, **options):
    import importlib.util

    from tensorforge.common.context import Context
    from tensorforge.common.options import Options
    from tensorforge.generators.generator import Generator

    path = next((places.TESTS / 'cases').rglob(case))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch='sm_86', backend='cuda',
                  fp_type=getattr(mod, 'DTYPE', None) or Datatype.F32,
                  options=Options(**options))
    gen = Generator(mod.descr_list(), ctx)
    gen.generate()
    return gen._sections


def _windows(section):
    out = {}
    for s, _ in walk(section.body):
        if (s.op == Op.ALLOC and s.target
                and getattr(s.target[0].type, 'space', None)
                == MemSpace.SHARED and s.attr('offset') is not None):
            out[s.target[0].hint] = (s.attr('offset'), s.target[0].type.volume)
    return out


def test_the_epilogue_tile_goes_over_the_staging_tiles():
    """`nvidia.matmul` writes `C` in the epilogue, after the last read of `A`
    and `B`, and says so in front of each burst -- so the three tiles share
    bytes without anything stating the packing by hand."""
    for section in _sections('rectangular.py', tensor_cores=True):
        tiles = {k: v for k, v in _windows(section).items()
                 if k in ('atile', 'btile', 'ctile')}
        if not tiles:
            continue
        (co, cn), (ao, an) = tiles['ctile'], tiles['atile']
        assert co < ao + an and ao < co + cn, tiles
        return
    pytest.fail('no staging tiles: the matrix path was not taken')


# --------------------------------------------------------------------------- #
# The block's buffers, sharing bytes where the caller asks (`share_block`)
# --------------------------------------------------------------------------- #

def _block(b, hint, n, **kw):
    return b.alloc(Datatype.F32, (n,), MemSpace.SHARED, hint=hint,
                   arena='block', **kw)


def _blocks(body, share_block=True, **kw):
    return _layout(body, arenas={ARENA: MULT, 'block': BLOCK}, align=4,
                   block_align=4, share_block=share_block, **kw)


def test_the_block_s_buffers_share_bytes_where_asked():
    """Two of the block's buffers never occupied together -- the first dead
    before the second is written, as an order's buffer of a chained section
    is once the next order has read it: on the same bytes where the caller
    asks, back to back where it does not."""
    def body():
        b = _builder()
        lane = b.thread_id('x')
        first = _block(b, 'first', 10)
        second = _block(b, 'second', 6)
        _burst(b, first, lane)
        _burst(b, second, lane)
        return b.finish()

    _, layout, offsets = _blocks(body(), share_block=False)
    assert offsets == {'first': 0, 'second': 12} and layout.block == 18
    _, layout, offsets = _blocks(body())
    assert offsets == {'first': 0, 'second': 0} and layout.block == 10


def test_the_block_s_buffers_occupied_together_keep_bytes_of_their_own():
    b = _builder()
    lane = b.thread_id('x')
    first = _block(b, 'first', 10)
    second = _block(b, 'second', 6)
    for buf in (first, second):
        b.store(buf, b.const(1.0), lane)
    for buf in (first, second):
        b.load(buf, lane, hint='d')
    _, layout, offsets = _blocks(b.finish())
    assert offsets == {'first': 0, 'second': 12} and layout.block == 18


def test_an_operator_staged_ahead_of_the_trips_shares_with_nothing_in_them():
    """What the block's arena held alone before -- an operator written once
    ahead of the loop and read in every trip -- is occupied through the
    loop, around its back edge; two buffers of a trip, the one dead before
    the other is written, share bytes beside it."""
    b = _builder()
    lane = b.thread_id('x')
    op = _block(b, 'op', 8)
    x = _block(b, 'x', 8)
    y = _block(b, 'y', 8)
    b.mark('defines', op)
    b.store(op, b.const(1.0), lane)
    with b.for_(0, 4, 1, hint='t'):
        b.load(op, lane, hint='k')
        _burst(b, x, lane)
        _burst(b, y, lane)
    _, layout, offsets = _blocks(b.finish())
    assert offsets == {'op': 0, 'x': 8, 'y': 8} and layout.block == 16


def test_a_block_buffer_held_for_the_body_shares_with_nothing():
    """A buffer that holds something for the whole body (`lifetime`) is
    occupied with every other, in the block's arena too."""
    b = _builder()
    lane = b.thread_id('x')
    held = _block(b, 'held', 4, lifetime='body')
    other = _block(b, 'other', 4)
    _burst(b, held, lane)
    _burst(b, other, lane)
    _, layout, offsets = _blocks(b.finish())
    assert offsets['held'] != offsets['other'] and layout.block == 8


def test_a_statement_that_says_nothing_keeps_the_block_s_buffers_apart():
    """As in the multiplication's arena: what a statement touches unsaid is
    taken to be every buffer, so nothing shares bytes across it."""
    b = _builder()
    lane = b.thread_id('x')
    first = _block(b, 'first', 4)
    second = _block(b, 'second', 4)
    b.mark('defines', first)
    b.store(first, b.const(0.0), lane)
    b('opaque();')
    _burst(b, second, lane)
    _, layout, offsets = _blocks(b.finish())
    assert offsets['first'] != offsets['second'] and layout.block == 8


def test_the_two_arenas_are_placed_apart():
    """The multiplication's buffer and the block's are in different memory:
    occupied together, each starts at its arena's beginning, and neither
    pushes the other off."""
    b = _builder()
    lane = b.thread_id('x')
    mine = b.alloc(Datatype.F32, (12,), MemSpace.SHARED, hint='mine')
    ours = _block(b, 'ours', 8)
    for buf in (mine, ours):
        b.store(buf, b.const(1.0), lane)
    for buf in (mine, ours):
        b.load(buf, lane, hint='d')
    _, layout, offsets = _blocks(b.finish())
    assert offsets == {'mine': 0, 'ours': 0}
    assert (layout.per_mult, layout.block) == (12, 8)


def test_a_block_buffer_nothing_touches_takes_no_room():
    b = _builder()
    lane = b.thread_id('x')
    _block(b, 'idle', 32)
    used = _block(b, 'used', 4)
    _burst(b, used, lane)
    _, layout, offsets = _blocks(b.finish())
    assert offsets['used'] == 0 and layout.block == 4


@pytest.mark.parametrize('share_block', [False, True])
def test_the_block_s_buffers_start_behind_the_room_ahead_of_them(share_block):
    """What a lane reads ahead of the first (`pir.reach`): each on its own
    alignment still, and a multiplication's from its arena's beginning.  A
    block with no buffer of its own is the room alone, and the first
    multiplication's arena is behind it."""
    b = _builder()
    lane = b.thread_id('x')
    mine = b.alloc(Datatype.F32, (12,), MemSpace.SHARED, hint='mine')
    ours = (_block(b, 'first', 10, place_align=8), _block(b, 'second', 6))
    for buf in (mine, *ours):
        b.store(buf, b.const(1.0), lane)
    for buf in (mine, *ours):
        b.load(buf, lane, hint='d')
    _, layout, offsets = _blocks(b.finish(), share_block, front=3)
    assert offsets == {'mine': 0, 'first': 8, 'second': 20}
    assert (layout.per_mult, layout.block) == (12, 26)
    _, layout, _ = _blocks((), share_block, front=3)
    assert (layout.per_mult, layout.block) == (0, 4)


def test_the_barriers_behind_fence_a_write_over_bytes_another_buffer_was_read_from():
    """The block's threads reach a statement at different times: where the
    allocator lays the second buffer over the first, the barrier placement
    behind it -- which the option is taken with -- puts a block barrier
    between the last read of the first and the first write of the second.
    On bytes of their own nothing is owed there.  The two differ in size, so
    that only their overlap ties them, not equal extents."""
    from tensorforge.backend.pir.barriers import Arena, place_barriers
    from tensorforge.backend.pir.build import barrier_stmt
    from tensorforge.backend.pir.core import Participants, Uniformity

    def make(block):
        if block:
            return barrier_stmt(Participants.BLOCK, 32)
        return barrier_stmt(Participants.MULT, 32, 16)

    def fenced(share_block):
        b = _builder()
        lane = b.thread_id('x')
        first = _block(b, 'first', 10)
        second = _block(b, 'second', 6)
        b.mark('defines', first)
        b.store(first, b.const(1.0), lane)
        b.barrier(Participants.BLOCK)
        b.load(first, lane, hint='d')
        b.mark('defines', second)
        b.store(second, b.const(2.0), lane)
        b.load(second, lane, hint='d')
        body, _, offsets = _blocks(b.finish(), share_block=share_block)
        assert (offsets['first'] == offsets['second']) is share_block
        placed = place_barriers(
            tuple(body), arena=Arena({ARENA: (MULT, 0), 'block': (BLOCK, 0)}),
            make_barrier=make, arrival=Uniformity.MULT)
        flat = [s for s, _ in walk(placed)]

        def touches(s, op, hint):
            return s.op == op and any(getattr(a.base, 'hint', None) == hint
                                      for a in s.accesses)
        read = next(k for k, s in enumerate(flat)
                    if touches(s, Op.LOAD, 'first'))
        write = next(k for k, s in enumerate(flat)
                     if touches(s, Op.STORE, 'second'))
        return any(s.op == Op.BARRIER for s in flat[read:write])

    assert fenced(share_block=True)
    assert not fenced(share_block=False)

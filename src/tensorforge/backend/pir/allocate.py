# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: where each buffer in shared memory goes.

A buffer is an `Op.ALLOC` with no offset; this pass hands the offsets out,
once the body is in its final order.  Before it, a pass that moves a transfer
moves the stretch its buffer is occupied, and one that gives a buffer a
second stage doubles it -- both decisions the placement has to follow rather
than precede.

Two arenas, as the hardware has them.  Each multiplication owns a copy of
one, and what is placed there may share bytes with any buffer it is never
occupied at the same time as.  The other is the block's, for what every
multiplication of a block reads -- an operator preloaded once, a staged
member of a merged run -- written ahead of everything that reads it and read
to the end, so it is laid out back to back, in the order it is allocated.
Unless the caller asks for the block's buffers to share bytes as the
multiplication's do (`share_block`): a block that runs phases one after
another -- the multi-element layout's chained sections, where an order's
buffer is dead once the next order has read it -- holds buffers the one
answer of liveness lays over each other.  The block's threads reach a
statement at different times, so two of its buffers on the same bytes are
safe only where a block barrier stands between the last access of the one
and the first of the other; placing the barriers behind this pass sees the
bytes the buffers share and fences such a write (`pir.barriers`: "write
after read ... another's that the allocation placed on the same bytes"), so
the caller asks for the sharing only where that placement runs.

When a buffer is occupied is liveness over the body, with one thing the body
cannot say by itself: where a value of a buffer *ends*.  A write does not, in
general -- a buffer assembled from slices, or written in bursts of one element
per store, is still wanted for what the earlier writes put there -- and an
analysis that knew only the accesses would keep every buffer alive from its
first write to its last read, across every burst.  So the instruction that
writes a buffer whole says so, with a `mark defines` in front of its first
write: the buffer holds nothing anybody wants up to there.  An `Op.ALLOC`
says the same of a buffer that has no other window.  And up to the first
statement behind the mark that writes the buffer without reading it, where
nothing in between touches it, it still holds nothing anybody wants: that is
where the value begins (`_Liveness.begin`), however far a pass moved the
writes from the mark.

The answer is per statement and around every back edge: a buffer is occupied
where it is live -- read further on before something defines it anew --
and where it is touched.  Two buffers may share bytes when no statement
occupies both.  An asynchronous copy lands any time up to its wait, whether
anything reads it or not, and its buffer is occupied until then.  A raw block
whose head the IR cannot read may run its body any number of times, so it is
treated as a loop, which can only add occupancy; and a statement that does
not say what it touches reads every buffer, which keeps all of them where
they are.  A buffer nothing touches occupies nothing, and takes no room.  One
that holds something for the whole body says so (`lifetime`), and is occupied
together with every other.

The layout is the largest buffer first, each at the lowest offset clear of
every buffer it is occupied together with, on the alignment every buffer
starts on.  Equal sizes keep the order of their allocation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .core import (BufferType, Effect, MemSpace, Op, Stmt, Value, replace,
                   retires, walk_stmts)

#: The flags `info` tests, as plain integers (a flag's `&` builds a flag).
_WRITTEN = int(Effect.WRITE | Effect.ATOMIC)
_READ = int(Effect.READ)
_ATOMIC = int(Effect.ATOMIC)

#: The two arenas.
MULT = 'mult'
BLOCK = 'block'

#: What every buffer starts on, in bytes, and what one multiplication's arena
#: is padded to.  The arena itself is the launch's dynamic shared memory,
#: which the runtime gives at least this; what the placement adds is that
#: every buffer start and the per-multiplication stride keep it.  Without
#: that the guarantee is an accident of the sizes, and nothing that reads a
#: buffer wide could rely on it: `nvidia.matmul` stores through `float4`, a
#: wide read of a staged operand needs its base on 16 bytes, and
#: `MultilinearDescr` states this alignment for a temporary, which is the
#: generator's own storage.
SHARED_ALIGN_BYTES = 16


@dataclass
class Layout:
    """What the placement arrived at: the end of each arena, in elements,
    and where every buffer starts."""
    per_mult: int
    block: int
    offsets: Dict[Any, int]


class _Buffer:
    """One buffer: every window of it, its arena, how much it needs and on
    what it starts."""

    __slots__ = ('key', 'arena', 'size', 'align', 'index', 'windows')

    def __init__(self, key, arena, index):
        self.key = key
        self.arena = arena
        self.size = 0
        self.align = 1
        self.index = index
        self.windows: List[Stmt] = []


def _key(s: Stmt) -> Any:
    identity = s.attr('identity')
    if identity is not None:
        return ('o', id(identity))
    return ('v', s.target[0].id)


def _binds(s: Stmt) -> bool:
    """Whether `s` binds a window of an arena, whose accesses are its
    window's.  Not a buffer of tensor memory: no arena holds it, and the
    statement that allocates one (`Op.TMEM_ALLOC`) touches the shared slot
    it hands the address through, which has to be occupied there."""
    for t in s.target:
        if (isinstance(t.type, BufferType)
                and t.type.space is not MemSpace.TMEM):
            return True
    return False


def _loops(s: Stmt) -> bool:
    if s.op in (Op.FOR, Op.WHILE):
        return True
    if s.op != Op.RAWBLOCK:
        return False
    head = (s.text or '').lstrip()
    return bool(re.match(r'(?:#pragma[^\n]*\n\s*)?(?:for|while)\b', head))


def _bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


class _Liveness:
    """Occupancy of the buffers of the arenas placed by it -- the
    multiplication's, and the block's where they share bytes too -- as bit
    masks."""

    def __init__(self, buffers: Dict[Any, _Buffer], value_key: Dict[int, Any],
                 single: set, arenas: Tuple[str, ...] = (MULT,)):
        self.bit = {}
        for b in buffers.values():
            if b.arena in arenas:
                self.bit[b.key] = len(self.bit)
        self.value_key = value_key
        self.single = single
        self.everything = (1 << len(self.bit)) - 1
        self.neighbors = [0] * len(self.bit)
        self.touched = 0
        self.recording = False
        #: The buffers whose value begins at a statement, by its id (`begin`).
        self.begins: Dict[int, int] = {}

    def _mask(self, base) -> int:
        """The buffer an access names, by its window or by the buffer a
        window is one of (`identity`)."""
        if isinstance(base, Value):
            key = self.value_key.get(base.id)
        else:
            key = ('o', id(base))
        bit = self.bit.get(key)
        return 0 if bit is None else 1 << bit

    def info(self, s: Stmt) -> Tuple[int, int, int]:
        """`(uses, defs, kills)` of a statement without regions."""
        if s.op == Op.ALLOC:
            if s.target and s.target[0].id in self.single:
                kill = self._mask(s.target[0])
                return 0, 0, kill
            return 0, 0, 0
        if s.op == Op.MARK:
            if s.attr('mark') == 'defines':
                kill = 0
                for a in s.args:
                    kill |= self._mask(a)
                return 0, 0, kill
            return 0, 0, 0
        accesses = s.accesses
        if _binds(s):
            # A binding's own access is its window's, and says nothing about
            # when the buffer behind it is occupied.  What it states beyond
            # that (`IRBuilder.decl_expr`'s `also`) are buffers of their
            # own: the members of the table a merged run picks its window out
            # of (`ptr_manip.GetElementPtr._member_accesses`), which it may
            # read and write on any trip -- stated for the allocator as for
            # the layout check.  Skipped here, the allocator placed by less
            # than the check checks: the bindings of LSW's in-place
            # recurrences claiming their slots read, the check found the
            # second slots of all fourteen on the one offset the allocator
            # had put them on.
            accesses = s.accesses[1:]
            if not accesses:
                return 0, 0, 0
        uses = defs = 0
        for a in accesses:
            if a.space == MemSpace.UNKNOWN or (a.space == MemSpace.SHARED
                                               and a.base is None):
                uses |= self.everything
                continue
            if a.space != MemSpace.SHARED:
                continue
            m = self._mask(a.base)
            if not m:
                continue
            kind = int(a.kind)
            if kind & _WRITTEN:
                defs |= m
            if kind & _READ:
                uses |= m
        if retires(s):
            # A wait writes what its copies land (`IRBuilder.copy_async`),
            # whose bytes are theirs from the issue on, read or not.
            uses |= defs
        return uses, defs, 0

    def begin(self, body: Sequence[Stmt]) -> None:
        """Where a buffer's value begins behind its `mark defines`: at the
        first statement after the mark that touches it, where that one --
        a loop or a branch with everything in it -- writes it and reads
        nothing of it, adding onto it included, with nothing in between
        touching it.  Up to that write the buffer holds nothing anybody
        wants, as it holds nothing up to the mark.  A pass that takes the
        definition's first writes away from the mark leaves the mark where
        the instruction put it -- the carry stores an accumulator behind its
        loop instead of ahead of it (`pir.carry`) -- and the buffer would
        be occupied over the whole loop for nothing."""
        # Per statement, what everything in it without regions of its own
        # does -- asked of every statement at every depth of the walk, so
        # kept: a loop's figure is that of its contents, each counted once.
        memo: Dict[int, Tuple[int, int, int]] = {}

        def effects(s: Stmt) -> Tuple[int, int, int]:
            got = memo.get(id(s))
            if got is not None:
                return got
            uses = defs = kills = 0
            if s.regions:
                for r in s.regions:
                    for x in r.body:
                        u, d, k = effects(x)
                        uses, defs, kills = uses | u, defs | d, kills | k
            else:
                uses, defs, kills = self.info(s)
                for a in s.accesses:
                    if int(a.kind) & _ATOMIC:
                        uses |= (self._mask(a.base) if a.base is not None
                                 else self.everything)
            got = memo[id(s)] = (uses, defs, kills)
            return got

        def walk(stmts: Sequence[Stmt]) -> None:
            pending = 0
            for s in stmts:
                uses, defs, kills = effects(s)
                if s.regions:
                    for r in s.regions:
                        walk(r.body)
                elif kills:
                    pending |= kills
                    continue
                hit = pending & defs & ~uses
                if hit:
                    self.begins[id(s)] = hit
                pending &= ~(uses | defs | kills)

        walk(body)

    def record(self, occupied: int) -> None:
        if not self.recording or not occupied:
            return
        self.touched |= occupied
        for b in _bits(occupied):
            self.neighbors[b] |= occupied

    def backward(self, body: Sequence[Stmt], live: int) -> int:
        for s in reversed(body):
            if s.regions:
                live = self.region(s, live) & ~self.begins.get(id(s), 0)
                continue
            uses, defs, kills = self.info(s)
            kills |= self.begins.get(id(s), 0)
            self.record(live | uses | defs)
            live = (live & ~kills) | uses
        return live

    def region(self, s: Stmt, live_out: int) -> int:
        if not _loops(s):
            live = 0
            for r in s.regions:
                live |= self.backward(r.body, live_out)
            if s.op != Op.IF or len(s.regions) == 1:
                # a guard that is not taken, or a raw head that may not run
                live |= live_out
            return live
        recording, self.recording = self.recording, False
        head = live_out
        for _ in range(len(self.bit) + 2):
            entry = live_out
            for r in s.regions:
                entry |= self.backward(r.body, head)
            if entry == head:
                break
            head = entry
        self.recording = recording
        for r in s.regions:
            self.backward(r.body, head)
        return head


def _units(t, unit: int) -> int:
    """The arena elements a buffer of type `t` takes: its own elements, or as
    many of the arena's as hold them where its elements are wider.

    The arena is an array of the kernel's floating-point type, and a buffer
    of another element is a window of that type into it (`emit`).  One no
    larger -- the boolean a comparison writes -- fits in as many arena
    elements as it has.  One wider does not: the double temporary that a
    widening cast writes, in a kernel that reads floats, takes two floats an
    element, and counted in its own elements it ran past its window into the
    next multiplication's (SeisSol's `toCanonical` from order 5 in single
    precision, 315 doubles in 320 floats).  `unit` is the arena's element in
    bytes; 0 where it is not known, and the buffer is taken as no wider."""
    volume = t.volume
    if not unit:
        return volume
    elem = getattr(t.elem, 'base', t.elem)
    try:
        size = elem.size()
    except (AttributeError, ValueError):  # no byte size of its own
        return volume
    if not size or size <= unit:
        return volume
    return -(-volume * size // unit)


def _collect(body: Sequence[Stmt], arenas: Mapping[str, str],
             default_align: Mapping[str, int], unit: int = 0):
    buffers: Dict[Any, _Buffer] = {}
    value_key: Dict[int, Any] = {}
    windows_of: Dict[Any, int] = {}
    for s in walk_stmts(body):
        if s.op != Op.ALLOC or not s.target:
            continue
        v = s.target[0]
        if getattr(v.type, 'space', None) != MemSpace.SHARED:
            continue
        arena = arenas.get(s.attr('arena'))
        if arena is None or s.attr('offset') is not None:
            continue
        key = _key(s)
        b = buffers.get(key)
        if b is None:
            b = buffers[key] = _Buffer(key, arena, len(buffers))
            b.align = default_align.get(arena, 1)
        b.windows.append(s)
        stages = s.attr('stages', 1) or 1
        b.size = max(b.size, _units(v.type, unit) * stages)
        b.align = max(b.align, s.attr('place_align', 1) or 1)
        value_key[v.id] = key
        windows_of[key] = windows_of.get(key, 0) + 1
    single = {s.target[0].id for b in buffers.values() for s in b.windows
              if windows_of[b.key] == 1}
    return buffers, value_key, single


def _aligned(n: int, align: int) -> int:
    return -(-n // align) * align


def allocate(body: Tuple[Stmt, ...], *, arenas: Mapping[str, str],
             align: int = 1, block_align: int = 1,
             report: Optional[List[str]] = None, unit: int = 0,
             share_block: bool = False, front: int = 0
             ) -> Tuple[Tuple[Stmt, ...], Layout]:
    """`body` with every unplaced shared buffer at an offset, and where the
    arenas end.

    ``arenas`` maps the arena an `Op.ALLOC` names to `MULT` or `BLOCK`;
    ``align`` is what every buffer of the multiplication's arena starts on,
    ``block_align`` the block's, both in elements -- a window may ask for more
    (`place_align`).  ``unit`` is the arena's element in bytes, which a
    buffer of a wider element takes several of (`_units`); 0 counts every
    buffer in its own elements.  ``share_block`` places the block's buffers
    by occupancy as well, as the multiplication's: asked for only where the
    barriers are placed behind this pass, which fence a write over bytes
    another buffer was read from (see the module).  ``front`` elements ahead
    of the block's first buffer stay free, for what reads there (`reach`).
    """
    buffers, value_key, single = _collect(
        body, arenas, {MULT: max(1, align), BLOCK: max(1, block_align)}, unit)
    offsets: Dict[Any, int] = {}
    tracked = (MULT, BLOCK) if share_block else (MULT,)

    # The block's, back to back in the order allocated -- unless they share
    # bytes as the multiplication's do.
    end_block = _aligned(front, max(1, block_align))
    for b in sorted((b for b in buffers.values()
                     if b.arena == BLOCK and not share_block),
                    key=lambda b: b.index):
        at = _aligned(end_block, b.align)
        offsets[b.key] = at
        end_block = at + b.size

    # The multiplication's, by occupancy -- and the block's where asked.
    live = _Liveness(buffers, value_key, single, tracked)
    live.begin(body)
    live.recording = True
    live.backward(body, 0)
    # A buffer that holds something for the whole body -- the barrier a bulk
    # copy completes on, armed once and counting phases from then on
    # (`IRBuilder.bulk_channel`) -- is occupied together with every other,
    # whatever its accesses say.
    for b in buffers.values():
        if b.arena in tracked and any(w.attr('lifetime') == 'body'
                                      for w in b.windows):
            bit = live.bit[b.key]
            live.touched |= 1 << bit
            live.neighbors[bit] = live.everything
            for n in range(len(live.neighbors)):
                live.neighbors[n] |= 1 << bit
    end_mult = _by_occupancy([b for b in buffers.values() if b.arena == MULT],
                             live, offsets)
    if share_block:
        end_block = _by_occupancy(
            [b for b in buffers.values() if b.arena == BLOCK], live, offsets,
            end_block)

    out = _place(body, value_key, offsets, buffers, unit)
    return out, Layout(end_mult, end_block, offsets)


def _by_occupancy(arena: Sequence[_Buffer], live: _Liveness,
                  offsets: Dict[Any, int], front: int = 0) -> int:
    """Offsets for the buffers of one arena from their occupancy (`live`):
    the largest first, each at the lowest offset from `front` on clear of
    every buffer of the arena it is occupied together with -- those of the
    other arena are elsewhere -- and one nothing touches at 0, taking no
    room.  The arena's end."""
    by_bit = {live.bit[b.key]: b for b in arena}
    placed: Dict[int, int] = {}
    end = front
    for b in sorted(arena, key=lambda b: (-b.size, b.index)):
        bit = live.bit[b.key]
        if not live.touched >> bit & 1:
            offsets[b.key] = 0
            continue
        taken = sorted((placed[n], placed[n] + by_bit[n].size)
                       for n in _bits(live.neighbors[bit])
                       if n != bit and n in placed)
        at = _aligned(front, b.align)
        for lo, hi in taken:
            if at + b.size <= lo:
                break
            at = max(at, _aligned(hi, b.align))
        placed[bit] = at
        offsets[b.key] = at
        end = max(end, at + b.size)
    return end


def _offset_of(s: Stmt, base: int, buffer: _Buffer, unit: int = 0):
    """Where window `s` of `buffer` starts: at the buffer, or one stage
    further per count of the stage it names.

    The stage is the window's operand -- a value the loop carries -- so the
    offset is text the emitter completes: ``{0}`` is that operand.  A stage
    is as many arena elements apart as the window takes (`_units`).
    """
    if not s.args:
        return base
    size = _units(s.target[0].type, unit)
    return f'{base} + ({{0}}) * {size}'


def _place(body: Tuple[Stmt, ...], value_key, offsets, buffers,
           unit: int = 0):
    out: List[Stmt] = []
    for s in body:
        if s.regions:
            s = replace(s, regions=tuple(
                replace(r, body=_place(r.body, value_key, offsets, buffers,
                                       unit))
                for r in s.regions))
        elif s.op == Op.ALLOC and s.target:
            key = value_key.get(s.target[0].id)
            if key is not None and key in offsets:
                s = s.with_attr('offset', _offset_of(s, offsets[key],
                                                     buffers[key], unit))
        out.append(s)
    return tuple(out)

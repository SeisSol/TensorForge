# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Pseudo-IR: register blocks as values.

A block (`blocks.split_register_images`) is still memory to the IR: a buffer
with loads and stores, live from its allocation to its last access whatever
it holds in between.  Here it becomes what it holds.  Walked in the order the
body runs, a store makes what it stores the block's value, and a load is the
value the block holds where the load stands:

* a store of the whole block is its value; of part of it, the value with the
  part inserted (`Op.INSERT`) -- under the explicit vector, of a full-lane
  tail (`valid`), the lanes it writes;
* a load of the whole block is the value; of part of it, the part
  (`Op.SLICE`) -- under the explicit vector, of a full-lane tail, the lanes it
  reads in zeros;
* under a predicate, a store is a select between what it stores and what the
  block held, and a load one between what it reads and what it gives where
  the predicate does not hold (`other`);
* before any store, the block holds the zeros it was allocated with: a splat
  (`IRBuilder.splat`), which the emitters spell as the vector it is.

Where a block is stored in a branch or a loop that stays and read behind it,
its value is handed out: a result of the `if`, each arm yielding what the
block holds at its end and an arm that is not there what came in; an
argument of the `for`, the first trip starting from what came in and each
next from what the last yielded, and a result behind it.  That is how the
batch loop carries the image of the next element its wrap loads at the end of
a trip.

Not where a store stands in a loop whose trips are queried (`while`) or in a
block of raw text, which cannot hand a value out; not in a loop whose raw text
may leave a trip, which would leave without yielding; and not where a load is
named for raw text, or what is stored is of another type than the block holds
-- a mask written into a number's image.  Such a block keeps its buffer.

What the passes behind see then is a value a column, with a definition and
uses: which column is live where, and across what (`passes.pressure`).
"""

from __future__ import annotations

import functools
import itertools
import math
import operator
import re
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .blocks import _JUMPS, _Body, _comment, _flat, _is_buffer, _width
from .core import (BOOL, SCALAR_LAYOUT, Effect, IRError, LaneAxis, MemSpace,
                   Op, Operand, Region, RegisterLayout, ScalarType, Stmt,
                   Uniformity, Value, walk, walk_stmts)


class _Block:
    """A block taken to values: its name, its width in elements, and the
    type and layout a value of all of it has."""

    __slots__ = ('name', 'width', 'type', 'layout', 'uniformity', 'offsets')

    def __init__(self, name: str, width: int, type_, layout, uniformity,
                 offsets: Dict[int, int]):
        self.name = name
        self.width = width
        self.type = type_
        self.layout = layout
        self.uniformity = uniformity
        #: The element each access of it starts at, by the access's id.
        self.offsets = offsets


def block_values(body: Tuple[Stmt, ...], scratch, *,
                 explicit_simd: bool = False, predicated: bool = True,
                 report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with every register block that can be taken to values taken
    to them (see the module): its allocation a zero splat, its stores and
    loads gone into what they define and read, and the values a branch or a
    loop hands out results of it.

    A block is a register image every access of which has a known offset
    and lies inside it, under the restrictions `blocks.split_register_images`
    takes an image apart under, an access under a predicate included unless
    `predicated` is False (`blocks.RegisterBlocks.select_predicated`): one
    the split made (`block_of`), or one whose widest access spans it.
    `scratch` makes the builder the values are numbered by; `report`
    collects what was taken and why the rest was not.
    """
    seen = _Body(body, explicit_simd)
    refused: Dict[str, str] = {}
    images = [im for im in seen.images(written_out=True, refused=refused,
                                       predicated=True, whole=True)
              if im.block == im.value.type.volume]
    blocks, why = _blocks(seen, body, images, explicit_simd, predicated)
    if report is not None:
        for name, reason in why.items():
            report.append(f'values: - {name}: {reason}')
    if not blocks:
        return body
    walker = _Values(seen, blocks, scratch, explicit_simd)
    out, _ = walker.walk(body, {})
    if report is not None:
        kinds = walker.kinds
        count = {k: sum(1 for b in blocks if k in kinds.get(b, ()))
                 for k in ('part', 'pred', 'if', 'for')}
        straight = sum(1 for b in blocks
                       if not {'if', 'for'} & kinds.get(b, set()))
        report.append(f'values: {len(blocks)} block(s) as values: '
                      f'{straight} in one list, {count["if"]} through '
                      f'results of a branch, {count["for"]} through '
                      f'arguments of a loop; {count["part"]} with a part '
                      f'accessed, {count["pred"]} under a predicate; '
                      f'{walker.results} result(s), {walker.carried} '
                      f'argument(s), {walker.selects} select(s)')
    return tuple(out)


def _blocks(seen: _Body, body: Tuple[Stmt, ...], images, explicit_simd: bool,
            predicated: bool = True
            ) -> Tuple[Dict[str, _Block], Dict[str, str]]:
    """The blocks of `images` that can be taken to values, by name, and why
    the others cannot -- not one an access under a predicate reaches unless
    `predicated`."""
    where: Dict[int, Tuple[Stmt, ...]] = {}
    for s, parents in walk(body):
        where[id(s)] = parents
    out: Dict[str, _Block] = {}
    why: Dict[str, str] = {}
    for im in images:
        n = im.block
        elem = im.value.type.elem
        whole = []
        reason = None
        around = where[id(im.alloc)]
        for s, flats in im.accesses:
            value = s.target[0] if s.op == Op.LOAD else s.args[1]
            if isinstance(value, Value):
                if value.type.base != elem:
                    reason = (f'a {s.op} of a {value.type.base} where it '
                              f'holds {elem}')
                    break
                if _width(value, explicit_simd) == n:
                    whole.append(value)
            if s.op == Op.LOAD and (s.attr('extern') or s.attr('escapes')):
                reason = 'a load raw text names'
                break
            if s.predicate is not None and not predicated:
                reason = 'an access under a predicate, which would be a select'
                break
            if s.op == Op.STORE:
                inside = where[id(s)][len(around):]
                reason = _stays(inside)
                if reason:
                    break
        if reason is None and len({v.type for v in whole}) > 1:
            reason = 'the whole block in two types'
        if reason is not None:
            why[im.name] = reason
            continue
        if whole:
            ref = whole[0]
            type_, layout, uniformity = ref.type, ref.layout, ref.uniformity
        else:
            if explicit_simd:
                type_ = ScalarType(elem)
                layout = (RegisterLayout((LaneAxis(n),)) if n > 1
                          else SCALAR_LAYOUT)
            else:
                type_ = ScalarType(elem, n if n > 1 else None)
                layout = SCALAR_LAYOUT
            # What a lane holds of its own, as far as anything can tell.
            uniformity = Uniformity.LANE
        out[im.name] = _Block(im.name, n, type_, layout, uniformity,
                              {id(s): flats[0] for s, flats in im.accesses})
    return out, why


def _stays(around: Sequence[Stmt]) -> Optional[str]:
    """Why a store under the statements `around` -- from the block's own
    list inwards -- cannot hand its value out of them, or None."""
    for s in around:
        if s.op == Op.WHILE:
            return 'a store in a loop whose trips are queried'
        if s.op == Op.RAWBLOCK:
            return 'a store in a block of raw text'
        if s.op == Op.FOR and any(
                x.text and not _comment(x) and _JUMPS.search(x.text)
                for x in walk_stmts(s.regions[0].body)):
            return 'a store in a loop raw text may leave'
        if s.op not in (Op.IF, Op.FOR):
            return f'a store in a `{s.op}`'
    return None


class _Values:
    """One walk over a body, in the order it runs, with what each block
    holds."""

    def __init__(self, seen: _Body, blocks: Dict[str, _Block], scratch,
                 explicit_simd: bool):
        self.seen = seen
        self.blocks = blocks
        self.simd = explicit_simd
        self.b = scratch()
        #: What a load that is gone was: the value the block held.
        self.mapping: Dict[int, Operand] = {}
        #: The values that are a block's zeros, which a part of is zeros.
        self.zeros: Set[int] = set()
        self._stored: Dict[int, frozenset] = {}
        self.results = self.carried = self.selects = 0
        #: What each block went through, by name: `part`, `pred`, `if`, `for`.
        self.kinds: Dict[str, Set[str]] = {}

    # -- what a statement touches ------------------------------------------- #

    def _block(self, s: Stmt) -> Optional[_Block]:
        """The block `s` loads or stores, or None."""
        if s.op not in (Op.LOAD, Op.STORE) or not s.args:
            return None
        base = s.args[0]
        if not _is_buffer(base):
            return None
        return self.blocks.get(self.seen.name_of(base))

    def _stored_in(self, s: Stmt) -> frozenset:
        got = self._stored.get(id(s))
        if got is None:
            names = set()
            for x in walk_stmts((s,)):
                if x.op == Op.STORE:
                    blk = self._block(x)
                    if blk is not None:
                        names.add(blk.name)
            got = self._stored[id(s)] = frozenset(names)
        return got

    # -- values ------------------------------------------------------------- #

    def _sub(self, x):
        while isinstance(x, Value) and x.id in self.mapping:
            x = self.mapping[x.id]
        return x

    def _substituted(self, s: Stmt) -> Stmt:
        """`s` reading what the loads that are gone were, in its operands,
        its predicate and its attributes -- `other`, a loop's `next`."""
        if not self.mapping:
            return s
        args = tuple(self._sub(a) for a in s.args)
        pred = self._sub(s.predicate) if s.predicate is not None else None
        attrs = tuple((k, self._sub(v)) for k, v in s.attrs)
        if (all(a is b for a, b in zip(args, s.args)) and pred is s.predicate
                and all(a[1] is b[1] for a, b in zip(attrs, s.attrs))):
            return s
        return replace(s, args=args, predicate=pred, attrs=attrs)

    def _fresh(self, type_, layout, hint: str, uniformity=None) -> Value:
        if uniformity is None:
            return self.b.value(type_, hint=hint, layout=layout)
        return self.b.value(type_, hint=hint, layout=layout,
                            uniform=uniformity)

    def _of(self, blk: _Block, hint: str) -> Value:
        return self._fresh(blk.type, blk.layout, hint, blk.uniformity)

    def _zero(self, type_, layout, hint: str, out: List[Stmt]) -> Value:
        v = self._fresh(type_, layout, hint)
        zero = 0.0 if type_.base.name.startswith(('F', 'BF', 'TF')) else 0
        out.append(Stmt(op=Op.CONST, target=(v,), attrs=(('value', zero),)))
        self.zeros.add(v.id)
        return v

    def _like(self, x: Value, hint: str) -> Value:
        return self._fresh(x.type, x.layout, hint, x.uniformity)

    def _op(self, op: str, target: Value, args, out: List[Stmt]) -> Value:
        out.append(Stmt(op=op, target=(target,), args=tuple(args)))
        return target

    def _part(self, vec: Value, offset: int, type_, layout, hint: str,
              out: List[Stmt]) -> Value:
        """`vec`'s elements from `offset` on, as many as `type_` and `layout`
        span; zeros of a block's zeros."""
        if vec.id in self.zeros:
            return self._zero(type_, layout, hint, out)
        return self._op(Op.SLICE, self._fresh(type_, layout, hint),
                        (vec, offset), out)

    def _narrowed(self, s: Stmt, value) -> Optional[int]:
        """The elements of `value` a full-lane tail's access to it touches,
        where fewer than it spans -- under the explicit vector, whose emitter
        holds the access to them (`EsimdEmitter._valid_width`)."""
        valid = s.attr('valid')
        if not self.simd or valid is None or not isinstance(value, Value):
            return None
        part = valid * (value.type.length or 1)
        return part if part < _width(value, True) else None

    def _lanes(self, value: Value, width: int):
        """The type and layout of `width` of `value`'s elements."""
        if not self.simd or width == 1:
            return ScalarType(value.type.base), SCALAR_LAYOUT
        return (ScalarType(value.type.base),
                RegisterLayout((LaneAxis(width),)))

    # -- the walk ----------------------------------------------------------- #

    def walk(self, stmts: Sequence[Stmt], cur: Dict[str, Value]
             ) -> Tuple[List[Stmt], Dict[str, Value]]:
        out: List[Stmt] = []
        for orig in stmts:
            s = self._substituted(orig)
            if (s.op == Op.ALLOC and s.target
                    and self.seen.name_of(s.target[0]) in self.blocks):
                blk = self.blocks[self.seen.name_of(s.target[0])]
                cur[blk.name] = self._zero(blk.type, blk.layout,
                                           f'{blk.name}_0', out)
                continue
            blk = self._block(s)
            if blk is not None and s.op == Op.STORE:
                cur[blk.name] = self._store(orig, s, blk, cur[blk.name], out)
                continue
            if blk is not None:
                self._load(orig, s, blk, cur[blk.name], out)
                continue
            if s.regions:
                out.append(self._regions(orig, s, cur))
                continue
            out.append(s)
        return out, cur

    def _store(self, orig: Stmt, s: Stmt, blk: _Block, held: Value,
               out: List[Stmt]) -> Value:
        """What `blk` holds behind the store `s`."""
        value = s.args[1]
        offset = blk.offsets[id(orig)]
        if not isinstance(value, Value):
            # A number is one element, the block's element.
            elem = ScalarType(blk.type.base)
            value = self._fresh(elem, SCALAR_LAYOUT, f'{blk.name}_n')
            out.append(Stmt(op=Op.CONST, target=(value,),
                            attrs=(('value', s.args[1]),)))
        width = _width(value, self.simd)
        narrow = self._narrowed(s, value)
        if narrow is not None:
            type_, layout = self._lanes(value, narrow)
            value = self._part(value, 0, type_, layout, f'{blk.name}_p', out)
            width = narrow
        whole = width == blk.width
        if not whole:
            self.kinds.setdefault(blk.name, set()).add('part')
        if s.predicate is not None:
            self.selects += 1
            self.kinds.setdefault(blk.name, set()).add('pred')
            if whole:
                return self._op('select', self._of(blk, blk.name),
                                (s.predicate, value, held), out)
            old = self._part(held, offset, value.type, value.layout,
                             f'{blk.name}_o', out)
            value = self._op('select', self._like(value, f'{blk.name}_s'),
                             (s.predicate, value, old), out)
        if whole:
            return value
        return self._op(Op.INSERT, self._of(blk, blk.name),
                        (held, value, offset), out)

    def _load(self, orig: Stmt, s: Stmt, blk: _Block, held: Value,
              out: List[Stmt]) -> None:
        """The load `s` gone into what `blk` holds where it stands."""
        x = s.target[0]
        offset = blk.offsets[id(orig)]
        width = _width(x, self.simd)
        narrow = self._narrowed(s, x)
        if narrow is not None:
            # The lanes up to `valid`, zeros past them.
            type_, layout = self._lanes(x, narrow)
            part = self._part(held, offset, type_, layout, f'{blk.name}_p',
                              out)
            zero = self._zero(x.type, x.layout, f'{blk.name}_z', out)
            got = self._op(Op.INSERT, self._like(x, x.hint), (zero, part, 0),
                           out)
        elif width == blk.width:
            got = held
        else:
            got = self._part(held, offset, x.type, x.layout, x.hint, out)
        if narrow is not None or width != blk.width:
            self.kinds.setdefault(blk.name, set()).add('part')
        if s.predicate is not None:
            self.selects += 1
            self.kinds.setdefault(blk.name, set()).add('pred')
            other = s.attr('other')
            other = (self._sub(other) if other is not None
                     else self._zero(x.type, x.layout, f'{x.hint}_z', out))
            got = self._op('select', self._like(x, x.hint),
                           (s.predicate, got, other), out)
        self.mapping[x.id] = got

    # -- control flow ------------------------------------------------------- #

    def _regions(self, orig: Stmt, s: Stmt, cur: Dict[str, Value]) -> Stmt:
        """`s`, a statement with regions, walked: what a block holds behind
        it handed out of it where it is stored inside."""
        written = sorted(self._stored_in(orig) & cur.keys())
        if not written:
            regions = tuple(
                replace(r, body=tuple(self.walk(r.body, dict(cur))[0]))
                for r in orig.regions)
            return replace(s, regions=regions)
        if s.op == Op.IF:
            return self._if(orig, s, cur, written)
        assert s.op == Op.FOR, s.op
        return self._for(orig, s, cur, written)

    def _arm(self, region: Region, cur: Dict[str, Value],
             written: List[str]) -> Region:
        """`region` walked from `cur`, yielding what it yielded and then what
        each block of `written` holds at its end."""
        last = region.terminator
        body = region.body[:-1] if last is not None else region.body
        out, after = self.walk(body, dict(cur))
        handed = tuple(after[b] for b in written)
        if last is not None:
            y = replace(last, args=tuple(self._sub(a) for a in last.args)
                        + handed)
        else:
            y = Stmt(op=Op.YIELD, args=handed, pure=False, movable=False)
        return replace(region, body=tuple(out) + (y,))

    def _if(self, orig: Stmt, s: Stmt, cur: Dict[str, Value],
            written: List[str]) -> Stmt:
        arms = [self._arm(r, cur, written) for r in orig.regions]
        if len(arms) == 1:
            # The arm that is not there hands on what came in.
            assert not s.target, 'an `if` with results and one arm'
            arms.append(Region(body=(Stmt(
                op=Op.YIELD, args=tuple(cur[b] for b in written),
                pure=False, movable=False),)))
        results = tuple(self._of(self.blocks[b], self.blocks[b].name)
                        for b in written)
        self.results += len(results)
        for b, v in zip(written, results):
            cur[b] = v
            self.kinds.setdefault(b, set()).add('if')
        return replace(s, target=s.target + results, regions=tuple(arms))

    def _for(self, orig: Stmt, s: Stmt, cur: Dict[str, Value],
             written: List[str]) -> Stmt:
        region = orig.regions[0]
        inits = tuple(cur[b] for b in written)
        args = tuple(self._of(self.blocks[b], self.blocks[b].name)
                     for b in written)
        inner = dict(cur)
        inner.update(zip(written, args))
        arm = self._arm(region, inner, written)
        results = tuple(self._of(self.blocks[b], self.blocks[b].name)
                        for b in written)
        self.carried += len(results)
        for b, v in zip(written, results):
            cur[b] = v
            self.kinds.setdefault(b, set()).add('for')
        return replace(s, args=s.args + inits, target=s.target + results,
                       regions=(replace(arm, args=region.args + args),))


def unguard_register_stores(body: Tuple[Stmt, ...], *, threads: int,
                            arena: Optional[str] = None,
                            sub_group: Optional[int] = None,
                            report: Optional[List[str]] = None
                            ) -> Tuple[Stmt, ...]:
    """`body` with the lane predicate dropped from every store into a
    register buffer where the lanes it leaves out are lanes no read takes
    what the buffer held there before: the store then writes every lane.

    The lanes a read takes are those anything reads of what it loads
    (`demand.Demand`), and a read takes what the buffer held before the store
    where the write it finds there is not one behind the store -- at any
    execution of the read, before the store or after it, where a loop hands
    one trip's registers to the next.  A predicated store keeps the block
    whose image it writes from becoming a value under SPMD on Intel
    (`block_values` without `predicated`): a window of an image written by
    an operation, a sum its epilogue writes to the window's rows alone, a
    copy of a window into the next operation's image.  Where what is stored
    comes of a cross-lane read, the guard is also what IGC 2.40.13 to
    2.42.6 moves the read into (`pin_crosslane_sources`); and the order-6
    dense time derivative reads all but a few of those windows only by
    broadcasts from the window's own rows.  A body too large for the flow
    (`flow.TooLarge`) is left as it is."""
    from .demand import Demand
    from .flow import Flow, TooLarge

    def lane_guard(s: Stmt) -> bool:
        return (s.op == Op.STORE and isinstance(s.predicate, Value)
                and len(s.accesses) == 1
                and s.accesses[0].space is MemSpace.REGISTER
                and s.predicate.uniformity <= Uniformity.LANE)
    stores = [s for s in walk_stmts(body) if lane_guard(s)]
    if not stores:
        return body
    # Only buffers every statement reaches by a load or store of one element
    # the flow places: what else touches one may read any lane of it.
    plain: Dict[int, bool] = {}
    loads: Dict[int, List[Stmt]] = {}
    for s in walk_stmts(body):
        for a in s.accesses:
            if a.space is not MemSpace.REGISTER or a.base is None:
                continue
            ok = (s.op in (Op.LOAD, Op.STORE) and len(s.accesses) == 1
                  and (s.op == Op.STORE or len(s.target) == 1))
            plain[id(a.base)] = plain.get(id(a.base), True) and ok
            if ok and s.op == Op.LOAD:
                loads.setdefault(id(a.base), []).append(s)
    stores = [s for s in stores if plain.get(id(s.accesses[0].base))]
    if not stores:
        return body
    try:
        flow = Flow(body, threads, arena, masks=True, before=False)
    except TooLarge as why:
        if report is not None:
            report.append(f'unguard: {why}; left as it is')
        return body
    demand = Demand(flow, sub_group)
    dropped: Set[int] = set()
    for s in stores:
        execs = flow.executions(s)
        if not execs or id(s) in flow.opaque:
            continue
        reads = [(r, ld) for ld in loads.get(id(s.accesses[0].base), ())
                 for r in flow.executions(ld)]
        if any(r not in flow.reach for r, _ in reads):
            continue
        if all(_unread_beside(flow, demand, n, reads) for n in execs):
            dropped.add(id(s))
    if not dropped:
        return body
    if report is not None:
        report.append(f'unguard: {len(dropped)} of {len(stores)} stores into '
                      f'registers write every lane; the lanes their guard '
                      f'leaves out are read by nothing')

    def rewrite(stmts: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        out = []
        for s in stmts:
            if s.regions:
                s = replace(s, regions=tuple(replace(r, body=rewrite(r.body))
                                             for r in s.regions))
            if id(s) in dropped:
                s = replace(s, predicate=None)
            out.append(s)
        return tuple(out)
    return rewrite(body)


def _unread_beside(flow, demand, n: int, reads) -> bool:
    """Does no read in `reads`, `(execution, load)`, take in a lane the store
    `n` leaves out what the element held before it?"""
    beside = flow.full & ~flow.insts[n].mask
    if not beside:
        return True
    cells = {cell for _, cell in flow.cells_of(n)}
    for r, ld in reads:
        for reach in flow.reach[r]:
            lanes = reach.mask & beside
            if not lanes or reach.cell not in cells:
                continue
            if reach.writer is not None and reach.writer > n and all(
                    w > n for w in reach.maybe):
                # A write behind the store: what the element holds there is
                # not the store's to keep or replace.
                continue
            if demand.lanes(ld.target[0], flow.insts[r].env()) & lanes:
                return False
    return True


#: What pins a value (`tensorforge_device/sycl_spmd.h`): an asm it goes through,
#: a copy to the compiler.  Every lane has the value where that stands, and what
#: reads it behind that reads what came out of the asm, which the compiler can
#: neither compute later nor compute again (`pin_crosslane_sources`).
PIN = 'tensorforge::pin({0});'

#: Raw text that may read its operands in some of the lanes only.
_CONDITIONAL = re.compile(r'\?|&&|\|\||\bif\b')


def _asked(s: Stmt) -> Tuple[Operand, ...]:
    """What says whether a lane enters the regions of `s`."""
    if s.op == Op.IF:
        return s.cond,
    if s.op == Op.WHILE:
        return tuple(e.exit_cond for e in s.exits)
    return tuple(s.loop_bounds) if s.op == Op.FOR else ()


def _reads_lanes(s: Stmt) -> bool:
    """Does `s` read the registers of other lanes?"""
    return bool(s.attr('crosslane')) or s.op == Op.RELAYOUT


def _pinned(s: Stmt) -> Optional[Value]:
    """The value `s` pins, or None where it is no pin."""
    return s.args[0] if s.op == Op.RAWSTMT and s.text == PIN else None


#: The most elements an access of a register buffer is followed to over the
#: trips of the loops around it: past them the buffer is one as a whole.
_FOLLOWED = 4096


class _Registers:
    """What each statement of a body stores into its register buffers and what
    it loads from them, as the bits of an integer: one an element.

    An access says which elements it reaches where its index is known once the
    counted loops around it are written out, and all their trips are taken
    together.  A load takes what was stored into the elements it reads and
    nothing of the ones beside them, whether the compiler takes the buffer
    apart or keeps it.  A buffer with an access that does not say -- an index
    a lane or an element's data makes, a loop whose trips are not counted, a
    statement that is neither a load nor a store -- is one element.  So is,
    in the slots a register spills to, each value spilled: others hold the
    same slot before and after."""

    def __init__(self, body: Tuple[Stmt, ...], order: Sequence[Stmt],
                 own: Set[int]):
        self.seen = _Body(body, False)
        #: By a statement's id.
        self.fills: Dict[int, int] = {}
        self.takes: Dict[int, int] = {}
        found: Dict = {}
        for s in order:
            for a in s.accesses:
                key = self._buffer(s, a, own)
                if key is not None:
                    found.setdefault(key, []).append(
                        (s, a, self._elements(s, a)))
        free = 0
        for accesses in found.values():
            apart = all(bits is not None for _, _, bits in accesses)
            for s, a, bits in accesses:
                into = self.fills if a.writes else self.takes
                into[id(s)] = (into.get(id(s), 0)
                               | (bits if apart else 1) << free)
            free += (max(bits.bit_length() for _, _, bits in accesses)
                     if apart else 1)

    @staticmethod
    def _buffer(s: Stmt, a, own: Set[int]):
        """The register buffer `a` reaches, or None where it reaches none."""
        value = isinstance(a.base, Value)
        if a.space is MemSpace.REGISTER:
            if value and isinstance(a.base.type, ScalarType):
                return None                 # a value written in place
        elif not (a.space is MemSpace.SHARED and value and a.base.id in own):
            return None
        spilled = s.attr('spilled')
        if spilled is not None:
            return 'slot', spilled
        return a.base.id if value else ('at', id(a.base))

    def _elements(self, s: Stmt, a) -> Optional[int]:
        """The elements of its buffer the access `a` of `s` reaches, or None
        where it does not say."""
        if (a.space is not MemSpace.REGISTER or len(s.accesses) != 1
                or s.op not in (Op.LOAD, Op.STORE)
                or s.attr('spilled') is not None):
            return None
        value, index = ((s.target[0], s.args[1:]) if s.op == Op.LOAD
                        else (s.args[1], s.args[2:]))
        reads: Set[int] = set()
        for i in index:
            got = self.seen.reads(i)
            if got is None:
                return None
            reads |= got
        trips = []
        for loop in map(self.seen.loops.get, reads):
            bounds = loop.loop_bounds
            if not bounds[2] or not all(type(x) is int for x in bounds):
                return None
            trips.append(range(*bounds))
        if math.prod(map(len, trips)) > _FOLLOWED:
            return None
        bits = 0
        for trip in itertools.product(*trips):
            at = dict(zip(reads, trip))
            first = _flat(s.args[0], [self.seen.value(i, at) for i in index])
            if first < 0:
                return None
            bits |= ((1 << _width(value, False)) - 1) << first
        return bits


class _Fact:
    """What a walk of `_Loose` asks of a statement, once."""

    __slots__ = ('splits', 'masked', 'under', 'arms', 'crosses', 'fills',
                 'takes', 'within', 'written')

    def __init__(self, s: Stmt, registers: _Registers, alike,
                 entry_uniformity):
        #: Whether some lanes skip its regions.  An element's mask splits no
        #: multiplication, and a lane reads no other multiplication's lanes.
        self.splits = (bool(s.regions) and s.attr('guard') != 'element'
                       and (entry_uniformity(s) <= Uniformity.LANE
                            or not all(map(alike, _asked(s)))))
        #: Whether its predicate holds in some lanes only.
        self.masked = not alike(s.predicate)
        #: Whether some lanes only read its operands.
        self.under = bool(
            (s.op != Op.YIELD and self.masked)
            or (self.splits and s.op != Op.IF)
            or (s.text and s.op in (Op.RAWEXPR, Op.RAWSTMT)
                and _CONDITIONAL.search(s.text)))
        #: Whether some lanes only read all but the first of them.
        self.arms = (s.op in ('select', 'and', 'or')
                     and not alike(s.args[0]))
        self.crosses = _reads_lanes(s)
        #: What it stores into register buffers and what it loads from them,
        #: how many guards stand around the innermost load of what it stores
        #: (`_Loose`), and the declared values it assigns to or adds into.
        self.fills = registers.fills.get(id(s), 0)
        self.takes = registers.takes.get(id(s), 0)
        self.within = 0
        self.written = [
            a.base.id for a in s.accesses
            if a.space is MemSpace.REGISTER and a.writes
            and isinstance(a.base, Value)
            and isinstance(a.base.type, ScalarType)]


class _Loose:
    """Walks over a body, in the order it runs, for what the lanes of a guard
    may compute from the registers of others.

    What comes of a cross-lane read is loose: the compiler may compute it
    anywhere between that and its use, and reads the other lane's register
    where it does.  It is followed through all that is computed from it,
    through the results and the arguments of branches and loops, through
    values written in place, and through register buffers, which IGC sees
    through -- element by element where the accesses say which
    (`_Registers`), but not store by store: what an element was once given
    counts until the end.  The slots a register spills to in shared memory
    (`budget.spill_shared`) count as register buffers: a lane stores there
    what it loads back.  A pin ends it: what comes out of one is computed
    nowhere else.

    `meet(value, statement)` is called where some lanes only read a loose
    value that was made ahead of what tells them apart:

    * in a region the lanes do not agree on entering
      (`passes._entry_uniformity`), or by the store that puts it into a
      register buffer, where that is loaded in such a region;
    * under a predicate of the lane's, around which the emitter writes an
      `if` or a conditional expression, and in raw text with a condition in
      it;
    * as an arm of a select, or on the right of `&&` and `||`, where the
      lanes do not agree on the condition;
    * by a load under such a predicate from a register buffer, a select over
      what that holds: `meet(None, load)`.

    A select over names is no branch as it is written, and becomes part of
    one all the same: behind a branch on its condition, or in a loop the
    compiler has taken the condition out of, it is what either arm hands on,
    and what nothing but the select reads is computed in the arm.

    The lanes agree on a condition where its value says so and nothing it is
    computed from was read out of registers, which are each lane's own
    (`flow._Alike`).

    `partial` lists the cross-lane reads that only some lanes make.  No pin
    helps one: it stands in the arm itself."""

    def __init__(self, body: Tuple[Stmt, ...], meet=None):
        from .flow import _Alike
        from .passes import _entry_uniformity
        self.body = body
        self.meet = meet
        #: The values pinned right ahead of a statement, by its `id`, and the
        #: loads that pin what they select from.
        self.placed: Dict[int, List[Value]] = {}
        self.loads: Set[int] = set()
        order = walk_stmts(body)
        own = {s.target[0].id for s in order
               if s.op == Op.ALLOC and s.target and s.attr('own')}
        registers = _Registers(body, order, own)
        defs = {v.id: s for s in order
                for v in itertools.chain(s.target, *(r.args for r in s.regions))}
        alike = _Alike(defs)
        self.facts = {id(s): _Fact(s, registers, alike, _entry_uniformity)
                      for s in order}
        #: The values that are written in place, by id.
        self.mutable = {t.id for s in order if s.op == Op.DECLARE
                        for t in s.target}
        #: What is loaded from register buffers under how many guards.
        loaded: Dict[int, int] = {}

        def look(stmts, guards: int):
            for s in stmts:
                fact = self.facts[id(s)]
                if guards and fact.takes:
                    loaded[guards] = loaded.get(guards, 0) | fact.takes
                for r in s.regions:
                    look(r.body, guards + fact.splits)
        look(body, 0)
        for fact in self.facts.values():
            fact.within = max((guards for guards, taken in loaded.items()
                               if taken & fact.fills), default=0)

    def walk(self) -> bool:
        """Walk the body once.  Has a loose value been met?"""
        self.loose: Set[int] = set()
        #: The elements of register buffers that hold one (`_Registers`).
        self.filled = 0
        #: By a value's id: how many guards stand around its definition, how
        #: many statements, and what follows it there.
        self.made: Dict[int, int] = {}
        self.level: Dict[int, int] = {}
        self.behind: Dict[int, Optional[Stmt]] = {}
        #: The statement the walk is at, behind the ones around it.
        self.path: List[Stmt] = []
        #: What of `placed` and `loads` found something loose.
        self.needed: Set = set()
        #: The cross-lane reads some lanes do not make.
        self.partial: List[Stmt] = []
        self.met = False
        self._list(self.body, 0)
        return self.met

    def place(self, v: Value, where: str) -> Stmt:
        """The statement a pin of `v` goes ahead of, met where the walk is:
        the first of `v`'s own list that takes it into a guard (`use`), or
        the one behind its definition (`definition`).  Of a value written in
        place, the one that opens the guard: each write makes it another."""
        around = self.path[self.level.get(v.id, 0):]
        if v.id in self.mutable:
            return next((s for s in around if self.facts[id(s)].splits),
                        around[-1])
        if where == 'definition':
            return self.behind.get(v.id) or around[0]
        return around[0]

    def _met(self, v: Optional[Value], s: Stmt) -> None:
        self.met = True
        self.meet(v, s)

    def _held(self, v: Value) -> None:
        """A pin takes `v` and hands it on."""
        self.loose.discard(v.id)

    def _comes(self, s: Stmt) -> bool:
        """Do the operands of `s` make what it computes loose?"""
        return any(v.id in self.loose for v in s.operands())

    def _read(self, v, s: Stmt, guards: int) -> None:
        """`v` is read by `s` under `guards` guards."""
        if (isinstance(v, Value) and v.id in self.loose
                and self.made.get(v.id, 0) < guards):
            self._met(v, s)
            self.loose.discard(v.id)

    def _list(self, stmts: Tuple[Stmt, ...], guards: int) -> List[int]:
        """Walk one list under `guards` guards; the ids it defines."""
        defined: List[int] = []
        for j, s in enumerate(stmts):
            self.path.append(s)
            for v in self.placed.get(id(s), ()):
                if v.id in self.loose:
                    self.needed.add((id(s), v.id))
                    self._held(v)
            loose = self._statement(s, self.facts[id(s)], guards)
            self.path.pop()
            for t, hit in zip(s.target, loose):
                (self.loose.add if hit else self.loose.discard)(t.id)
                self.made[t.id] = guards
                self.level[t.id] = len(self.path)
                self.behind[t.id] = stmts[j + 1] if j + 1 < len(stmts) else None
                defined.append(t.id)
        return defined

    def _statement(self, s: Stmt, fact: _Fact, guards: int) -> List[bool]:
        """Walk `s`; whether each of its results is loose."""
        pinned = _pinned(s)
        if pinned is not None:
            self._held(pinned)
            return []
        under = guards + fact.under
        if fact.crosses and under:
            self.partial.append(s)
        under = max(under, fact.within)
        for i, v in enumerate(s.args):
            self._read(v, s, under + (fact.arms and i > 0))
        self._read(s.predicate, s, guards)
        self._read(s.attr('other'), s, under)
        hit = self._comes(s)
        if self.filled & fact.takes:
            if s.op != Op.LOAD or not fact.masked:
                hit = True
            elif id(s) in self.loads:
                self.needed.add((id(s), None))
            elif not s.attr('pinned'):
                self._met(None, s)
        if hit:
            self.filled |= fact.fills
            self.loose.update(fact.written)
        if not s.regions:
            return [hit or fact.crosses] * len(s.target)
        if s.op == Op.IF:
            return self._branch(s, guards + fact.splits)
        return self._loop(s, guards + fact.splits)

    def _region(self, r: Region, guards: int, args: Sequence[bool]
                ) -> List[bool]:
        """Walk the region `r` of the statement the walk is at, its arguments
        loose as `args` says; whether each value it yields is."""
        for v, hit in zip(r.args, args):
            (self.loose.add if hit else self.loose.discard)(v.id)
            self.made[v.id] = guards
            self.level[v.id] = len(self.path)
            self.behind[v.id] = r.body[0] if r.body else None
        defined = self._list(r.body, guards)
        handed = [isinstance(v, Value) and v.id in self.loose
                  for v in r.yielded]
        # Nothing behind the region reads what it defines.
        self.loose.difference_update(defined, (v.id for v in r.args))
        return handed

    def _branch(self, s: Stmt, guards: int) -> List[bool]:
        before = self.loose, self.filled
        ends, handed = ([before] if len(s.regions) < 2 else []), []
        for r in s.regions:
            self.loose, self.filled = set(before[0]), before[1]
            handed.append(self._region(r, guards, ()))
            ends.append((self.loose, self.filled))
        self.loose = set().union(*(loose for loose, _ in ends))
        # What a register was given counts until the end: the arms add to it.
        self.filled = functools.reduce(operator.or_,
                                       (filled for _, filled in ends))
        return [any(h[i] for h in handed if i < len(h))
                for i in range(len(s.target))]

    def _loop(self, s: Stmt, guards: int) -> List[bool]:
        """A loop, or a block of raw text that may be one: walked until a trip
        adds nothing to what the next one starts from."""
        given = [isinstance(a, Value) and a.id in self.loose for a in s.args]
        region = s.regions[0]
        # Argument by argument where each has its own; else all as one.
        apart = (s.op == Op.FOR and len(s.regions) == 1
                 and len(region.args) - 1 == len(s.args) - 3
                 == len(s.target) == len(region.yielded))
        args = ([any(given[:3])] + given[3:] if apart
                else [any(given)] * max(len(r.args) for r in s.regions))
        loose, filled = self.loose, self.filled
        while True:
            self.loose, self.filled = set(loose), filled
            after = list(args)
            for r in s.regions:
                handed = self._region(r, guards, args)
                if apart:
                    after[1:] = [a or h for a, h in zip(after[1:], handed)]
                elif any(handed):
                    after = [True] * len(after)
            if (self.loose <= loose and self.filled == filled
                    and after == args):
                break
            loose, filled, args = (loose | self.loose, filled | self.filled,
                                   after)
        self.loose, self.filled = loose, filled
        return args[1:] if apart else [any(args)] * len(s.target)


class _Gathered(_Loose):
    """The same walk over a body that has its pins, for what is computed from
    more than one of them: that is loose here as well.

    IGC moves what only a guarded statement reads into the guard, with all it
    is computed from, but for an asm, which stays where it is.  A sum whose
    terms are pinned one by one, the arms of a select in each, goes there
    without them, and every one holds a register until then.  In the sum over
    a diagonal operator that sam(oa)^2 has, 200 did: 36 KB of spills and 4.4
    times the time on the Max 1550.  Pinned itself the sum stays ahead of the
    guard and takes each term up where it is made, and nothing spills.

    A condition is none of these: a pin takes numbers."""

    def walk(self) -> bool:
        #: By a value's id: the one pin it is computed from.
        self.only: Dict[int, int] = {}
        return super().walk()

    def _held(self, v: Value) -> None:
        super()._held(v)
        self.only[v.id] = v.id

    def _comes(self, s: Stmt) -> bool:
        if any(t.type == BOOL for t in s.target):
            return False
        pins = {self.only[v.id] for v in s.operands() if v.id in self.only}
        if s.attr('pinned'):
            pins.add(s.target[0].id)
        if super()._comes(s) or len(pins) > 1:
            return True
        if pins and not s.regions:
            self.only.update((t.id, min(pins)) for t in s.target)
        return False

    def _region(self, r: Region, guards: int, args: Sequence[bool]
                ) -> List[bool]:
        handed = super()._region(r, guards, args)
        if self.path[-1].op != Op.FOR:
            return handed
        # What a loop hands on may have a pin of every trip in it.
        return [hit or isinstance(v, Value) and v.id in self.only
                for v, hit in zip(r.yielded, handed)]


def pin_crosslane_sources(body: Tuple[Stmt, ...],
                          where: str = 'use') -> Tuple[Stmt, ...]:
    """`body` with every value that comes of a cross-lane read handed through
    a volatile asm (`PIN`) ahead of the lane guard it enters (`_Loose`).

    IGC reads a lane of another register (`sycl::group_broadcast` of a
    constant lane) as a scalar region of the register that holds it, and does
    so where the value is used: a sum of such products that only a guarded
    statement reads is computed in the arm of the branch.  The arms of a
    branch run one after the other, each for its lanes, and the register
    allocator lets them share registers, as one lane runs only one of them.
    A scalar region is no lane's own read, though.  Where the arm laid out
    first writes the register the other one reads a lane of -- the zero a
    value has in the lanes a guard leaves out, an address, anything -- the
    read finds that instead.  IGC 2.40.13, 2.41.5, 2.42.6 and 2.42.14 do so,
    with their optimizer and, up to 2.41.5, without, and the driver 1.3.27642
    as well.

    On the Max 1550 a sum over two reduced axes came out up to 18 % off that
    way, SeisSol's F32 `volume` of orders 3 and 5 as well; and with the
    register blocks as values (`Options.register_values`) the order-6 dense
    derivative's dQ(1) came out as the right value less exactly the products
    broadcast from the lanes the guard leaves out.

    Every lane has to have what goes through the asm, so it is computed ahead
    of the guard with all it is computed from; and what the guarded statement
    reads is the asm's result, so nothing of it is computed again inside --
    a broadcast that is read under the guard itself, which the asm as a mere
    use of the value leaves in the arm.  What the arms write then does not
    matter: neither of them reads another lane.  A pin is a move at most, and
    makes a register with a number a lane of a broadcast, which is one number
    until then.

    `where` it stands: right ahead of the first statement of the value's list
    that takes it into a guard (`use`), so that IGC may compute it as late as
    that, or right behind the value (`definition`).  The two were a line apart
    in SeisSol's kernels, and their listings and times the same on the Max
    1550 (order-6 dense `derivative` as values, -12.3 and -13.3 %, job
    561193).  A load under a predicate pins what it takes from the buffer
    itself, ahead of the select over it (`pinned`).

    What a guard takes and several pins feed gets one more, for the registers'
    sake alone (`_Gathered`)."""
    if not any(_reads_lanes(s) for s in walk_stmts(body)):
        return body
    return _with_pins(_Gathered, _with_pins(_Loose, body, where), where)


def _with_pins(follow, body: Tuple[Stmt, ...], where: str
               ) -> Tuple[Stmt, ...]:
    """`body` with a pin for each value the walk `follow` meets."""
    walk = follow(body)

    def meet(v: Optional[Value], s: Stmt) -> None:
        if v is None:
            walk.loads.add(id(s))
            return
        at = walk.placed.setdefault(id(walk.place(v, where)), [])
        if v not in at:
            at.append(v)
    walk.meet = meet
    placed = 0
    while walk.walk():
        # Once more with the pins where they are: one placed ahead of a loop
        # may leave another nothing to do, and that is dropped.
        before, placed = placed, len(walk.loads) + sum(
            len(at) for at in walk.placed.values())
        if placed == before:
            raise IRError('a value enters a lane guard behind its own pin')
    if not walk.needed:
        return body

    def rewrite(stmts: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        out: List[Stmt] = []
        for s in stmts:
            out.extend(Stmt(op=Op.RAWSTMT, target=(), args=(v,), text=PIN,
                            pure=False, movable=False, effect=Effect.UNKNOWN,
                            accesses=(), attrs=(('fmt', True),))
                       for v in walk.placed.get(id(s), ())
                       if (id(s), v.id) in walk.needed)
            pinned = (id(s), None) in walk.needed
            if s.regions:
                s = replace(s, regions=tuple(replace(r, body=rewrite(r.body))
                                             for r in s.regions))
            out.append(s.with_attr('pinned', True) if pinned else s)
        return tuple(out)

    return rewrite(body)


def check_crosslane_pins(body: Tuple[Stmt, ...], where: str = '') -> None:
    """Raise where a value that comes of a cross-lane read enters a lane guard
    unpinned (`pin_crosslane_sources`): IGC may compute it in the lanes of the
    guard alone, from registers the other arm has written, and the kernel
    would be wrong without a word.  And where the read itself stands in a
    guard, which `passes.converge_crosslane` takes out of one wherever it can.
    `where` names what built the body."""
    if not any(_reads_lanes(s) for s in walk_stmts(body)):
        return
    named = where + ': ' if where else ''

    def refuse(v: Optional[Value], s: Stmt) -> None:
        what = (f'{v!r}' if v is not None else
                f'what {s.target[0]!r} is selected from')
        raise IRError(f'{named}{what} comes of a cross-lane read and enters a '
                      f'lane guard with `{s.op}`, and nothing pins it ahead: '
                      f'IGC may compute it in the lanes of the guard alone, '
                      f'from registers the other lanes have overwritten')
    walk = _Loose(body, refuse)
    walk.walk()
    if walk.partial:
        s = walk.partial[0]
        raise IRError(f'{named}{s.target[0] if s.target else s.op!r} is read '
                      f'across the lanes by some of them only: the others '
                      f'may have overwritten by then what it reads')

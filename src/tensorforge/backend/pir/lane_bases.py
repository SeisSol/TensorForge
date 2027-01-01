# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Global memory, addressed from each lane's own place in it.

An access to global memory carries an address of eight bytes a lane, and the
address is a sum of three: the pointer to the element's data, what the lane
adds to it, and a number the lanes agree on -- `glb_m0 + lead + 56 * column`.
The last two are the same for every element of the batch.  IGC adds them up
ahead of the loop over the batch, for every access of the body, and holds the
sums through it, 128 bytes each for a sub-group of sixteen; and it shares
them between the loads at the head of the body and the stores at its end.
SeisSol's order-5 `volume` with eight simulations in single precision took
72 kB of scratch space a thread, and takes 30 kB without such sums (IGC
1.0.15468, 128 registers).

So the lane's part goes to the pointer here, once an element:
`glb_m0_lane = glb_m0 + lead`, read at `[56 * column]`.  The address of an
access is then the pointer and a number, and there is nothing to add up ahead
of the loop.  Three things go with it.

The lane's part is every addend of the index that differs from lane to lane,
wherever it stands in the sum: of an operand stored the other way round it is
the column.

A compiler forms a sum that stands in two places once, and holds it from the
first to the second.  Where an address comes again further on -- an operator
the next step reads, a place that is read ahead and written at the end -- it
is one of another pointer (`_Base`): the lane's place, and a zero with the
counter of the loop that no compiler can prove to be one (`zero`).  So is
every address of an operator of the batch, whose pointer is the same for all
elements.

A lane without a row drops what its load gets, and what it reads has to be
there.  That was the first number of the buffer, `q[row ? at : 0]`: an index
that differs from lane to lane for every load.  Now it is what the lane would
read with a row, where the buffer goes that far, and the place of another
lane otherwise, `q + (row ? lead : 0)`: read at the number all lanes agree on
either way.  No index is a choice between two numbers then, which IGC gets
wrong: of `p[a ? 1 : 0]` and `p[b ? 1 : 0]` it forms the second address from
the first, by a difference with the wrong sign (1.0.15468 and 2.42.6).

Which accesses are taken is for the caller to say (`lane_bases`): under
DPC++ `element_accesses`.
"""

from __future__ import annotations

from typing import (Any, Callable, Dict, List, Mapping, NamedTuple, Optional,
                    Sequence, Set, Tuple)

from . import block_reads
from .core import (SIZE, BufferType, MemSpace, Op, Operand, Stmt, Uniformity,
                   Value, replace, walk_stmts)

#: How deep an index is taken apart.
DEPTH = 32

#: The bits an element count is shifted by for a zero: it is a `size_t`, and
#: no batch has 2^62 elements.
SHIFT = 62

#: How many statements apart two accesses stand whose address is formed anew
#: for the second: two instructions, or 128 bytes held that long.  With no
#: limit SeisSol's kernels with eight simulations take 1.10 times as long
#: under IGC 1.0.15468, 2.1 times at worst, and the ones with one simulation
#: 1.03 times under 2.42.6, 1.7 at worst; with 64 the 22 kernels that differ
#: 1.02 and 1.01 times (geometric means, SNG2 583499, 583501 and 583507).
FAR = 256

#: The address of an access in a loop the compiler writes out: some.
ANY = None


def zero(b, count: Operand) -> Tuple[Value, Stmt]:
    """A zero no compiler can prove to be one, the upper bits of an element
    count, by the builder `b`; and the statement that defines it.

    To be multiplied by the counter of the loop a pointer is to change in.
    The matrix engine's reads have a zero that needs no product, the
    counter's top bit (`intel_spmd._Product._anchor`).  A compiler knows that
    one to be 0 or 1, and IGC 2.42.6 forms the address of every access from
    two sums then, a scalar one and a narrow offset: 4 to 9 % more
    instructions in SeisSol's order-5 and order-6 kernels.

    The same for everybody, also where a block counts the elements of its
    own part of the batch (`Options.sycl_core_threads`)."""
    nothing = b.value(SIZE, hint='nothing', uniform=Uniformity.GRID)
    return nothing, Stmt(op=Op.RAWEXPR, target=(nothing,), args=(count,),
                         text=f'({{0}} >> {SHIFT})',
                         attrs=(('alike', True),))


def written_out(loop: Stmt) -> bool:
    """Whether the compiler writes the trips of `loop` out, so that its
    counter is a number in each: told to, and with bounds that are
    numbers."""
    return (loop.op == Op.FOR and bool(loop.attr('unroll'))
            and all(isinstance(x, int) for x in loop.loop_bounds))


class _Sum(NamedTuple):
    """An index as a sum: values, each times a number, and a number."""

    terms: Dict[int, Tuple[Value, int]]
    number: int = 0

    def plus(self, other: '_Sum') -> '_Sum':
        terms = dict(self.terms)
        for key, (value, times) in other.terms.items():
            times += terms.get(key, (value, 0))[1]
            terms[key] = (value, times)
        return _Sum({k: t for k, t in terms.items() if t[1]},
                    self.number + other.number)

    def times(self, n: int) -> '_Sum':
        return _Sum({k: (v, t * n) for k, (v, t) in self.terms.items() if n},
                    self.number * n)

    @property
    def key(self) -> Tuple:
        return (tuple(sorted((k, t) for k, (_, t) in self.terms.items())),
                self.number)


class _Place(NamedTuple):
    """A lane's place in a buffer: the pointer to it and what the lane adds;
    `away` for a lane that `guard` holds back, if there is one."""

    pointer: Value
    lane: Tuple[Tuple[Value, int], ...]
    guard: Optional[Value] = None
    away: int = 0

    @property
    def key(self) -> Tuple:
        return (self.pointer.id, tuple((v.id, n) for v, n in self.lane),
                None if self.guard is None else self.guard.id, self.away)

    @property
    def needs(self) -> Set[int]:
        """What has to be defined where it is."""
        return ({self.pointer.id} | {v.id for v, _ in self.lane}
                | ({self.guard.id} if self.guard is not None else set()))


class _Base:
    """A pointer to a lane's place, and where which address of it was last
    formed.  `fixed` in a loop the compiler writes out, all of whose accesses
    go through one."""

    def __init__(self, value: Value, fixed: bool = False):
        self.value = value
        self.fixed = fixed
        self._at: Dict[Optional[Tuple], int] = {}

    def fits(self, address: Optional[Tuple], now: int) -> bool:
        """Whether no compiler holds `address` for long that forms it from
        this pointer."""
        if self.fixed or not self._at:
            return True
        last = (min(self._at.values()) if address is ANY
                else min(self._at.get(address, now), self._at.get(ANY, now)))
        return now - last <= FAR

    def note(self, address: Optional[Tuple], now: int) -> None:
        self._at[address] = now


def element_accesses(body: Tuple[Stmt, ...], run_lanes: Optional[int] = None
                     ) -> Callable[[Stmt], bool]:
    """Which accesses to global memory DPC++ gets addressed from the lane's
    place: all but the loads a sub-group block read serves.  `run_lanes` is
    given where there may be such (`block_reads.spmd_run_lanes`); they are
    found by the lane in their index."""
    served: Set[int] = set()
    if run_lanes:
        allocs, names = block_reads.allocations(walk_stmts(body))
        served = {id(x) for run in block_reads.plan_spmd_runs(
            body, allocs, names, run_lanes) for x, _ in run.reads}
    return lambda s: id(s) not in served and not block_reads.is_block(s)


def lane_addresses(body: Tuple[Stmt, ...], takes: Callable[[Stmt], bool]
                   ) -> int:
    """How many addresses the accesses of `body` that `takes` says have
    between them for an element, of those the lane is a part of: what a
    compiler adds up ahead of the loop over the batch and holds."""
    return sum(_LaneBases(body, None, takes).addresses(body, {}, ()).values())


def lane_bases(body: Tuple[Stmt, ...], scratch,
               takes: Callable[[Stmt], bool],
               report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with the accesses to global memory that the lane is a part of
    the index of addressed from the lane's own place in the buffer, those
    that `takes` says.

    `scratch` makes the builder the added values are numbered by, and
    `report` takes a line where anything changes.  Behind every pass that
    moves a statement or asks what the lane does to an index.
    """
    return _LaneBases(body, scratch, takes).body(report)


class _LaneBases:

    def __init__(self, body, scratch, takes):
        self._body = body
        self._scratch = scratch
        self._takes = takes
        self._defs = {t.id: s for s in walk_stmts(body) for t in s.target}
        #: The least and the most of a loop's counter, where they are numbers.
        self._spans = {
            s.induction.id: (first, last - 1 - (last - 1 - first) % step)
            for s in walk_stmts(body) if s.op == Op.FOR
            for first, last, step in (s.loop_bounds,)
            if all(isinstance(x, int) for x in (first, last, step))
            and step > 0 and first < last}
        self._sums: Dict[int, _Sum] = {}
        self._changing: Dict[int, Set[int]] = {}
        self._uses: Dict[int, List[_Place]] = {}
        #: The zero of the batch and whether a pointer has it, and how many
        #: pointers a place has.
        self._nothing: Optional[Value] = None
        self._zeros = False
        self._turns: Dict[Tuple, int] = {}
        #: The statements up to here, the trips of a loop that is written out
        #: one behind the other.
        self._now = 0
        self._count = 0

    def body(self, report) -> Tuple[Stmt, ...]:
        places = self._collect(self._body, {})
        if not places:
            return self._body
        self._b = self._scratch()
        inner = {a.id for s in walk_stmts(self._body) for r in s.regions
                 for a in r.args}
        # What the body is given and does not define.
        seen = {n for p in places for n in p.needs
                if n not in self._defs and n not in inner}
        out = self._rebuilt(self._body, None, {}, seen, {}, 1)
        if report is not None:
            report.append(f'- lane bases: {self._count} accesses to global '
                          f'memory through {sum(self._turns.values())} '
                          f'pointer(s) to the lane\'s place')
        return tuple(out)

    # -- what an access asks for --------------------------------------------

    def _sum(self, v: Any, depth: int = 0) -> Optional[_Sum]:
        """`v` as a sum, down to the values that are none."""
        if isinstance(v, int) and not isinstance(v, bool):
            return _Sum({}, v)
        if not isinstance(v, Value):
            return None
        if v.id not in self._sums:
            self._sums[v.id] = (self._apart(v, depth) if depth < DEPTH
                                else None) or _Sum({v.id: (v, 1)})
        return self._sums[v.id]

    def _apart(self, v: Value, depth: int) -> Optional[_Sum]:
        d = self._defs.get(v.id)
        if d is None or d.predicate is not None:
            return None
        if d.op == Op.CONST:
            n = d.attr('value')
            return (_Sum({}, n) if isinstance(n, int)
                    and not isinstance(n, bool) else None)
        if d.op not in ('add', 'mul') or len(d.args) != 2:
            return None
        a, b = (self._sum(x, depth + 1) for x in d.args)
        if a is None or b is None:
            return None
        if d.op == 'add':
            return a.plus(b)
        if not b.terms:
            return a.times(b.number)
        return b.times(a.number) if not a.terms else None

    def _place(self, s: Stmt, names: Mapping[str, Value]
               ) -> Optional[Tuple[_Place, _Sum]]:
        """The lane's place an access is addressed from, and what its index
        adds to that; None where it stays as it is."""
        at = {Op.LOAD: 1, Op.STORE: 2}.get(s.op)
        if at is None or len(s.args) != at + 1 or not self._takes(s):
            return None
        pointer = s.args[0]
        if not isinstance(pointer, Value):
            # The macro layer's symbol, by the name its pointer is bound to.
            pointer = names.get(getattr(pointer, 'name', None))
        if (pointer is None or not isinstance(pointer.type, BufferType)
                or pointer.type.space not in (MemSpace.GLOBAL,
                                              MemSpace.CONSTANT)
                or pointer.type.swizzle is not None):
            return None
        index = self._sum(s.args[at])
        if index is None:
            return None
        lane = {k: t for k, t in index.terms.items()
                if t[0].uniformity == Uniformity.LANE}
        if not lane:
            return None
        rest = _Sum({k: t for k, t in index.terms.items() if k not in lane},
                    index.number)
        place = _Place(pointer, tuple(lane[k] for k in sorted(lane)))
        if s.op == Op.LOAD and s.predicate is not None:
            if (s.attr('extern') is not None or s.attr('pinned')
                    or s.target[0].type.is_vector):
                return None
            place = self._kept_in(place, s.predicate, rest)
        return None if place is None else (place, rest)

    def _kept_in(self, place: _Place, guard: Value, index: _Sum
                 ) -> Optional[_Place]:
        """`place`, for lanes to read at `index` from it that `guard` holds
        back: what they read has to be in the buffer.  None where that is not
        known."""
        lane = [v for v, _ in place.lane]
        if self._first_reads(guard, lane):
            return place._replace(guard=guard)
        span, size = self._span(index), place.pointer.type.volume
        if span is None:
            return None
        most = self._most(place.lane)
        if span[0] >= 0 and most is not None and span[1] + most < size:
            return place
        away = max(0, -span[0])
        return (place._replace(guard=guard, away=away)
                if span[1] + away < size else None)

    def _span(self, index: _Sum) -> Optional[Tuple[int, int]]:
        """The least and the most `index` stands for, a sum of counters and a
        number; None with anything else in it."""
        least = most = index.number
        for v, times in index.terms.values():
            if v.id not in self._spans:
                return None
            ends = [times * x for x in self._spans[v.id]]
            least, most = least + min(ends), most + max(ends)
        return least, most

    def _most(self, lane) -> Optional[int]:
        """The most the lanes add, as far as each value is a remainder."""
        most = 0
        for v, times in lane:
            d = self._defs.get(v.id)
            n = (self._sum(d.args[1]) if d is not None and d.op == 'rem'
                 and d.predicate is None and len(d.args) == 2 else None)
            if n is None or n.terms or times < 0:
                return None
            most += times * (n.number - 1)
        return most

    def _first_reads(self, guard: Value, lane) -> bool:
        """Whether the first lane of a multiplication, for which the values of
        `lane` are 0, is one that `guard` lets read: then what it reads is
        there for all."""
        d = self._defs.get(guard.id)
        if d is None or d.op != 'lt' or d.predicate is not None:
            return False
        low, high = (self._sum(x) for x in d.args)
        return (low is not None and high is not None and not high.terms
                and low.number < high.number
                and all(self._starts_at_zero(v) for v in (
                    *(v for v, _ in low.terms.values()), *lane)))

    def _starts_at_zero(self, v: Value) -> bool:
        """Whether `v` is 0 in the first lane: the lane's number, or what is
        left of it or how often it holds a number."""
        d = self._defs.get(v.id)
        while (d is not None and d.op in ('rem', 'div') and len(d.args) == 2
                and isinstance(d.args[0], Value)):
            d = self._defs.get(d.args[0].id)
        return (d is not None and d.op == Op.CALL
                and d.attr('callee') == 'thread_idx_x')

    def _changes(self, loop: Stmt) -> Set[int]:
        """What is another value from one trip of `loop` to the next, or of a
        loop in it."""
        if id(loop) not in self._changing:
            out = {a.id for r in loop.regions for a in r.args}
            for s in walk_stmts(loop.regions[0].body):
                out.update(a.id for r in s.regions for a in r.args)
                if any(v.id in out for v in s.operands()):
                    out.update(t.id for t in s.target)
            self._changing[id(loop)] = out
        return self._changing[id(loop)]

    # -- the body ------------------------------------------------------------

    @staticmethod
    def _named(s: Stmt, names: Dict[str, Value]) -> None:
        for t in s.target:
            if s.attr('extern') and isinstance(t.type, BufferType):
                names[s.attr('extern')] = t

    def _collect(self, stmts: Sequence[Stmt], names: Mapping[str, Value]
                 ) -> List[_Place]:
        """The places the accesses of `stmts` are addressed from, noted for
        every statement they stand in."""
        names, out = dict(names), []
        for s in stmts:
            found = self._place(s, names)
            here = [found[0]] if found is not None else []
            for r in s.regions:
                here += self._collect(r.body, names)
            if here:
                self._uses[id(s)] = here
                out += here
            self._named(s, names)
        return out

    def addresses(self, stmts: Sequence[Stmt], names: Mapping[str, Value],
                  loops: Tuple[Tuple[Set[int], int], ...]) -> Dict[Tuple, int]:
        """The addresses the accesses of `stmts` have, and how many each is in
        `loops`, those the compiler writes out: what every trip changes, and
        the trips."""
        names, out = dict(names), {}
        for s in stmts:
            found = self._place(s, names)
            if found is not None:
                place, index = found
                times = 1
                for changing, trips in loops:
                    if not changing.isdisjoint(index.terms):
                        times *= trips
                # Whether a guard holds a lane back or not: one address.
                key = place._replace(guard=None, away=0).key, index.key
                out[key] = max(times, out.get(key, 0))
            inside = loops
            if written_out(s):
                inside += ((self._changes(s), self._trips(s)),)
            for r in s.regions:
                for key, times in self.addresses(r.body, names,
                                                 inside).items():
                    out[key] = max(times, out.get(key, 0))
            self._named(s, names)
        return out

    @staticmethod
    def _trips(loop: Stmt) -> int:
        first, last, step = loop.loop_bounds
        return max(1, (last - first) // step)

    def _rebuilt(self, stmts: Sequence[Stmt], loop: Optional[Stmt],
                 names: Mapping[str, Value], seen: Set[int],
                 bases: Mapping[Tuple, _Base], trips: int) -> List[Stmt]:
        """`stmts`, in `loop`, the innermost one the compiler keeps, through
        the pointers `bases` and new ones; each stands `trips` times."""
        names, seen, bases = dict(names), set(seen), dict(bases)
        out: List[Stmt] = []
        for s in stmts:
            self._now += trips
            found = self._place(s, names)
            base = (self._base(found[0], found[1].key, loop, seen, bases, out)
                    if found is not None else None)
            if base is not None:
                self._moved(out, s, base, found[1])
            elif s.regions and id(s) in self._uses:
                self._within(out, s, loop, names, seen, bases, trips)
            else:
                out.append(s)
            self._named(s, names)
            seen.update(t.id for t in s.target)
        return out

    def _within(self, out: List[Stmt], s: Stmt, loop: Optional[Stmt],
                names, seen, bases, trips: int) -> None:
        """The statement `s` with what it holds rebuilt."""
        inside, define = dict(bases), None
        if written_out(s):
            # All of its trips through one pointer, that of the first.
            trips *= self._trips(s)
            for place in self._uses[id(s)]:
                value = self._base(place, ANY, loop, seen, bases, out)
                if value is not None:
                    inside[place.key] = _Base(value, fixed=True)
        elif s.op in (Op.FOR, Op.WHILE):
            # What is formed in it is formed anew on every trip.
            inside = {}
            if s.op == Op.FOR:
                loop = s
                if s.induction.type == SIZE:
                    # The loop over the batch: its bound is the count of the
                    # elements, or of the groups of them it makes.
                    self._nothing, define = zero(self._b, s.loop_bounds[1])
        s = replace(s, regions=tuple(
            replace(r, body=tuple(self._rebuilt(
                r.body, loop, names, seen | {a.id for a in r.args}, inside,
                trips)))
            for r in s.regions))
        if define is not None:
            if self._zeros:
                out.append(define)
            self._nothing, self._zeros = None, False
        out.append(s)

    def _base(self, place: _Place, address: Optional[Tuple],
              loop: Optional[Stmt], seen: Set[int],
              bases: Dict[Tuple, _Base], out: List[Stmt]) -> Optional[Value]:
        """The pointer to go through for `address` from `place` on: the one
        in use, or another one where that would have the compiler hold the
        address from far ahead.  None where the place is not known yet."""
        base = bases.get(place.key)
        if base is None or not (base.fits(address, self._now)
                                or self._nothing is None):
            if not place.needs <= seen:
                return None
            base = bases[place.key] = _Base(self._pointer(place, loop, out))
        base.note(address, self._now)
        return base.value

    def _pointer(self, place: _Place, loop: Optional[Stmt],
                 out: List[Stmt]) -> Value:
        """Another pointer to `place`, defined behind `out`."""
        base, type_ = place.pointer, place.pointer.type
        lane = self._added(out, place.lane, 0, place.lane[0][0].type)
        if place.guard is not None:
            lane = self._made(out, 'select', lane.type,
                              (place.guard, lane, place.away),
                              Uniformity.LANE)
        parts = [lane]
        turn = self._turns.get(place.key, 0)
        self._turns[place.key] = turn + 1
        if self._nothing is not None:
            times = turn + (place.pointer.id not in self._changes(loop))
            if times:
                self._zeros = True
                nil = self._made(out, 'mul', SIZE,
                                 (loop.induction, self._nothing))
                parts.append(nil if times == 1 else
                             self._made(out, 'mul', SIZE, (nil, times)))
        hint = f'{base.hint or "glb"}_lane'
        for i, part in enumerate(parts, 1):
            last = ({'lane_base': True, 'no_inline': True}
                    if i == len(parts) else {})
            base = self._made(out, 'add', type_, (base, part), hint=hint,
                              **last)
        return base

    def _made(self, out: List[Stmt], op: str, type_, args,
              uniform: Optional[Uniformity] = None, hint: str = '',
              **attrs) -> Value:
        """`op` over `args` as a value, behind the statements `out`."""
        if uniform is None:
            uniform = min(v.uniformity for v in args if isinstance(v, Value))
        value = self._b.value(type_, hint=hint, uniform=uniform)
        out.append(Stmt(op=op, target=(value,), args=tuple(args), pure=True,
                        movable=True, attrs=tuple(attrs.items())))
        return value

    def _added(self, out: List[Stmt], terms, number: int, type_) -> Any:
        """The sum of `terms` and `number`."""
        parts: List[Any] = [v if n == 1 else
                            self._made(out, 'mul', type_, (v, n))
                            for v, n in terms]
        if number or not parts:
            parts.append(number)
        total = parts[0]
        for part in parts[1:]:
            total = self._made(out, 'add', type_, (total, part))
        return total

    def _moved(self, out: List[Stmt], s: Stmt, base: Value,
               index: _Sum) -> None:
        """The access `s` at `index` from `base`, behind the statements
        `out`."""
        self._count += 1
        at = self._added(out, index.terms.values(), index.number,
                         s.args[-1].type)
        s = replace(s, args=(base,) + s.args[1:-1] + (at,))
        if s.op != Op.LOAD or s.predicate is None:
            out.append(s)
            return
        # Every lane reads, and one without a row takes what it had to.
        guard, got = s.predicate, s.target[0]
        read = self._b.value(got.type, hint='read', uniform=got.uniformity,
                             layout=got.layout, quals=got.quals)
        other = s.attr('other')
        out.append(replace(s, target=(read,), predicate=None, attrs=tuple(
            (k, v) for k, v in s.attrs if k not in ('other', 'unstored'))))
        out.append(Stmt(op='select', target=s.target,
                        args=(guard, read, 0 if other is None else other),
                        pure=True, movable=True))

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: a load that reads what its own lane stored takes it from where
the store took it, one that reads what its lanes loaded before from where
that load put it, and a store nothing reads goes.

A body hands values from one operation to the next through memory -- a
result stored to global memory and loaded back by the operation that reads
it, a register image copied into another before it is stored, an operand
each operation loads anew from where it lives.  Asked of every load,
execution by execution and lane by lane (`flow.Flow`, with `values`):
where the store it reads for certain was the lane's own -- or another
lane's, where every lane stored the same, a number or a value the same on
all of them -- and its value is

* a number, the load is that number;
* a value of the body that stands where the load does, the load is that
  value -- read as a truth value out of a buffer of them, whether the value
  is not zero, as the store made it;
* what a load read from a register that holds it still where the load
  stands, the load reads that register -- at an index the hops of the loops
  around the load give, of loops that are unrolled, so that the compiler
  names the register (`_fit`); read as a truth value out of a buffer of
  them, whether the number the register holds is not zero.

A value a select picks over a condition of the lanes is, for each lane,
the arm that lane takes (`Flow._origin`): a store that pads the rows it
writes with zeros past them is read as the register in the lanes that hold
rows, and as the zero in the others.

The last holds as well where the lanes loaded the element before and found
the same write there: the load reads the register that earlier load's value
went into, where it holds it still -- and, where the lanes are within one
exchange and reach the load together, where one other lane stored what
every lane reads: the value it stored, or the register it stored from and
holds still, of that lane, handed to every lane (`_Forward._across`).
Where that register holds a value the same on every lane, every lane reads
its own.

Every execution and every lane the load runs for has to agree: one number,
one value, one register array -- every lane anything reads the load's value
in (`demand.Demand`).  A lane nothing reads may take what the others take
instead of what the load gives it: a register that does not hold the number
there, a value where the load's predicate gives a zero, a lane that read
nothing for certain -- unless another load the same round takes reads that
lane after all, from the registers the load's value goes into: of two such
loads the round takes one (`_Forward._clashes`).  A promise that a register
holds a zero (`mark zeros`) reads the lanes it speaks of: this round's loads
go by it, and the next one's.  Then the stores: one that nothing reads and
that leaves nothing behind -- no element of global memory the body ends with,
nothing another multiplication reads -- goes, and a promise of what it stored
with it.


An element's mask is taken to hold where the body keeps its contract
(`Flow` with `masks`): the store under a batch element's guard is what the
load outside it reads, on AMD, where every store to global memory stands
under one and no load does.

Under the explicit vector (`simd`), a load is one vector, and it takes only
what is the same vector: the value a store wrote, spread over the lanes as
the load's is, or the register a store took it from, read as the vector the
load is.  Not a number, which would stand for a vector; not under a
predicate, which is a mask of the vector; not as a truth value, whose vector
is a mask too; and every lane of the vector is read (`Flow.simd`) -- but
those past a full-lane tail's `valid`, which the load gives zeros, and the
register read that takes its place as well.
"""

from __future__ import annotations

from functools import cached_property
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .core import (BOOL, Access, BufferType, Effect, IRError, MemSpace, Op,
                   ScalarType, Stmt, Uniformity, Value, lanes_agree, replace,
                   walk_stmts)
from .demand import Demand
from .engines import kept_facts
from .flow import Flow, TooLarge
from .passes import (_map_regions, _strip, _zero_like, dce, lower_claims,
                     substitute)

_SPACES = (MemSpace.GLOBAL, MemSpace.SHARED, MemSpace.REGISTER)

#: How many rounds `forward_memory` runs at most.  A round takes one link
#: of a chain of copies, and a list whose operations hand their results
#: through memory makes chains of three: an operand staged by every
#: operation that reads it, a staging copied into a product's image, the
#: image read by the next product.  Over the corpus no body changes in a
#: fourth round; the fourth that runs is the one that finds nothing.
ROUNDS = 4


def forward_memory(body: Tuple[Stmt, ...], scratch, *, threads: int,
                   arena: Optional[str] = None, masks: bool = True,
                   rounds: int = ROUNDS, registers: bool = True,
                   fetches: Optional[bool] = None,
                   exchange: Optional[int] = None, simd: bool = False,
                   sub_group: Optional[int] = None,
                   report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with its loads taken from what their own lane stored, and its
    stores nothing reads dropped (see the module); `scratch` makes the
    builder new statements are built with.  Until nothing changes, or
    `rounds` times: a load taken from a register may read one that a copy
    filled, which the next round takes from where the copy did -- one link
    of a chain of copies a round (`ROUNDS`).  A body too large for the flow
    (`flow.TooLarge`) is left as it is.

    Without `registers`, only loads of memory, and only from what their own
    lane stored: what the atomics ask runs ahead of the wrap, which counts
    the register copies this would take away, and a load taken from an
    earlier load keeps that load's registers until here
    (`pipeline.standard_pipeline`).  `fetches`, where it is given, says
    apart from that whether a load of memory is taken from what its lanes
    loaded before as well: ahead of the wrap, an operand every operation of
    the body loads anew -- an element's numbers each of SeisSol's `volume`
    products reads -- is loaded once there, since behind it the first load
    is the next element's and no longer the same location.

    With `exchange`, how many lanes one exchange reaches (`Target.
    exchange_reach`), a load every lane runs of what one other lane stored
    from a register it holds still reads that register of that lane
    (`_Forward._across`), where the multiplication's lanes are within one
    exchange.  With `simd`, the body puts the lane in the type: a load takes
    only the same vector (see the module), and reads no other lane.
    `sub_group`, the sub-group a SYCL kernel states, is what a broadcast
    reads a lane of (`demand.Demand`)."""
    for _ in range(rounds):
        # Let the last round's flow go first: two at once would hold twice
        # what the body takes.
        flow = None
        try:
            # A broadcast within the lanes of the multiplication runs on
            # blocks of a power of two (`__shfl_sync`'s width).
            flow = Flow(body, threads, arena, masks=masks, values=True,
                        before=False, registers=registers,
                        fetches=registers if fetches is None else fetches,
                        exchange=exchange is not None and not simd
                        and threads <= exchange
                        and not threads & (threads - 1), simd=simd)
        except TooLarge as why:
            if report is not None:
                report.append(f'forward: {why}; left as it is')
            break
        out = _Forward(flow, scratch, report, registers=registers,
                       exchange=exchange, sub_group=sub_group).run()
        if out is body:
            break
        body = out
    return body


def drop_dead_stores(body: Tuple[Stmt, ...], *, threads: int,
                     arena: Optional[str] = None, masks: bool = True,
                     report: Optional[List[str]] = None
                     ) -> Tuple[Stmt, ...]:
    """`body` without the stores nothing reads and that leave nothing
    behind: no reader in the body, no element of global memory it ends
    with, nothing another multiplication or a statement the analysis cannot
    place may read.  A body too large for the flow is left as it is."""
    try:
        flow = Flow(body, threads, arena, masks=masks, before=False)
    except TooLarge as why:
        if report is not None:
            report.append(f'forward: {why}; left as it is')
        return body
    dead = _dead_stores(flow, set(), set())
    if not dead:
        return body
    if report is not None:
        report.append(f'forward: {len(dead)} stores nothing reads go')
    body = _strip(body, dead | _said_of(flow, dead))
    _check_filled(flow.body, body)
    return _strip(body, _unreached(body))


def _dead_stores(flow: Flow, taken: Set[int], kept: Set[int]) -> Set[int]:
    """The stores, by statement id, every execution of which nothing reads
    -- but the loads in `taken`, which read something else from now on, and
    the promises of a zero (`mark zeros`) nothing else reads either -- and
    that leave nothing behind; the executions in `kept` are read by what
    those loads read instead."""
    dead: Set[int] = set()

    def read(n: int) -> bool:
        """Does a load read execution `n`, or a zero promised of it?"""
        if n not in flow.readers:
            return False
        asked: Set[int] = set()
        left = [n]
        while left:
            for r, _ in flow.readers.get(left.pop(), ()):
                x = flow.insts[r].stmt
                if x.op == Op.MARK:
                    if r not in asked:
                        asked.add(r)
                        left.append(r)
                elif id(x) not in taken:
                    return True
        return False

    for s in walk_stmts(flow.body):
        if s.op != Op.STORE or len(s.accesses) != 1:
            continue
        a = s.accesses[0]
        if a.space not in _SPACES or a.kind != Effect.WRITE:
            continue
        execs = flow.executions(s)
        if not execs or id(s) in flow.opaque:
            continue
        if all(n not in flow.escaped and n not in flow.final and n not in kept
               and not read(n)
               for n in execs):
            dead.add(id(s))
    return dead


def _said_of(flow: Flow, stores: Set[int]) -> Set[int]:
    """The promises of a zero (`mark zeros`) that stand on what `stores`
    left, by statement id.  They go with them: without the store the
    registers hold what they held before it."""
    if not stores:
        return set()
    return {id(flow.insts[r].stmt) for s in walk_stmts(flow.body)
            if id(s) in stores for n in flow.executions(s)
            for r, _ in flow.readers.get(n, ())
            if flow.insts[r].stmt.op == Op.MARK}


def _check_filled(before: Sequence[Stmt], after: Sequence[Stmt]) -> None:
    """Refuse a body that still reads a buffer of shared memory whose every
    write went.

    A store goes where the flow finds no reader of it.  A flow that takes one
    buffer for two, by the names the store and the load give it, finds none
    for the copy of a staged operand, and the kernel would compute with what
    the memory held before it ran."""
    writes = int(Effect.WRITE | Effect.ATOMIC)
    reads = int(Effect.READ | Effect.ATOMIC)

    def touched(body):
        """What `body` does with each shared buffer."""
        found: Dict[int, Tuple[object, int]] = {}
        for s in walk_stmts(body):
            if s.op in (Op.ALLOC, Op.MARK):
                continue
            for a in s.accesses:
                if a.space is MemSpace.SHARED and a.base is not None:
                    _, kinds = found.get(id(a.base), (None, 0))
                    found[id(a.base)] = a.base, kinds | int(a.kind)
        return found

    left = touched(after)
    for key, (base, kinds) in touched(before).items():
        now = left.get(key, (None, 0))[1]
        if kinds & writes and now & reads and not now & writes:
            raise IRError(f'{base}: shared memory the body reads, and every '
                          f'store into it was taken for one nothing reads')


def _unreached(body: Sequence[Stmt]) -> Set[int]:
    """The shared buffers the body declares that nothing reaches any more
    but a `mark` -- one that says a store defines the buffer, which the
    store went before -- by the ids of the statements that go with them: the
    marks and the declaration.  Left behind, the declaration would name a
    window of an arena in which the allocator, finding nothing to place,
    lays out nothing."""
    buffers: Dict[int, Stmt] = {}
    for s in walk_stmts(body):
        if (s.op == Op.ALLOC and len(s.target) == 1
                and getattr(s.target[0].type, 'space', None)
                is MemSpace.SHARED):
            buffers[s.target[0].id] = s
    if not buffers:
        return set()
    names = {}
    for sid, s in buffers.items():
        for key in (s.attr('identity'), s.attr('extern')):
            if key is not None:
                names[id(key) if not isinstance(key, str) else key] = sid
    marks: Dict[int, List[int]] = {}
    reached: Set[int] = set()
    for s in walk_stmts(body):
        if s.op == Op.ALLOC and s.target and s.target[0].id in buffers:
            continue
        hit = {v.id for v in s.operands() if v.id in buffers}
        for a in s.accesses:
            base = a.base
            if isinstance(base, Value) and base.id in buffers:
                hit.add(base.id)
            elif base is not None:
                key = base if isinstance(base, str) else id(base)
                name = getattr(base, 'name', None)
                for k in (key, name):
                    if k in names:
                        hit.add(names[k])
        if not hit:
            continue
        if s.op == Op.MARK:
            for b in hit:
                marks.setdefault(b, []).append(id(s))
        else:
            reached |= hit
    out: Set[int] = set()
    for b, alloc in buffers.items():
        if b in reached:
            continue
        out.add(id(alloc))
        out.update(marks.get(b, ()))
    return out


def drop_promises(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """`body` without the zeros its producers promised (`mark zeros`,
    `IRBuilder.promise_zero`): said for this pass, they would otherwise keep
    the lane conditions they stand under alive to the emitter."""
    dead = {id(x) for x in walk_stmts(body)
            if x.op == Op.MARK and x.attr('mark') == 'zeros'}
    return dce(_strip(body, dead)) if dead else body


class _Forward:
    """One round over the loads of a body."""

    def __init__(self, flow: Flow, scratch, report: Optional[List[str]],
                 registers: bool = True, exchange: Optional[int] = None,
                 sub_group: Optional[int] = None):
        self.flow = flow
        self.scratch = scratch
        self.report = report
        #: Whether a load of registers is taken as well as one of memory.
        self.registers = registers
        #: How many lanes one exchange reaches, where loads are read across
        #: the lanes (`_across`).
        self.exchange = exchange
        #: Loads that become another load, by statement id.
        self.rebuilt: Dict[int, List[Stmt]] = {}
        #: Loads whose value is another, by the id of their target.
        self.mapped: Dict[int, Value] = {}
        #: Loads of memory that become one of the lanes' own registers and
        #: are said to be less alike for it, by the id of their target.
        self.own: Dict[int, Value] = {}
        #: The stores whose registers a load reads from now on.
        self.kept: Set[int] = set()
        #: Which lanes of a load's value anything reads; under the explicit
        #: vector, every one (`_read`).
        self.demand = None if flow.simd else Demand(flow, sub_group)
        #: Per execution of a load this round takes, the lanes it gives
        #: something other than what memory holds -- lanes nothing read when
        #: the round began (`_clashes`).
        self.loose: Dict[int, int] = {}
        #: Per store into registers, the lanes whose registers a load this
        #: round takes reads from now on (`_clashes`).
        self.relied: Dict[int, int] = {}

    # What only a load that is taken asks for, and most rounds take none.

    @cached_property
    def allocs(self) -> Dict[int, Stmt]:
        """The declaration of each buffer the body declares, by its id."""
        return {id(s.target[0]): s for s in walk_stmts(self.flow.body)
                if s.op == Op.ALLOC and s.target}

    @cached_property
    def where(self) -> '_Positions':
        return _Positions(self.flow.body)

    @cached_property
    def held(self) -> Dict[int, Tuple[Tuple[int, Tuple, int], ...]]:
        """Per execution of a load of memory, the stores into registers of
        what it read (`Flow.held`).  Empty where the flow lists no loads that
        earlier loads stand for (`fetches`)."""
        return self.flow.held()

    @cached_property
    def feeds(self) -> Dict[int, int]:
        """Per store of `held`, the load's execution it stores."""
        return {store: n for n, found in self.held.items()
                for _, _, store in found}

    def run(self) -> Tuple[Stmt, ...]:
        said: List[Value] = []
        for s in walk_stmts(self.flow.body):
            if self._candidate(s) and (
                    self.registers
                    or s.accesses[0].space is not MemSpace.REGISTER):
                loose, sources = self._shape(s)
                if self._clashes(loose, sources):
                    continue
                if self._take(s):
                    said.append(s.target[0])
                    self.loose.update(loose)
                    for store, lanes in sources:
                        self.relied[store] = self.relied.get(store, 0) | lanes
        dead = _dead_stores(self.flow, set(self.rebuilt), self.kept)
        if not self.rebuilt and not dead:
            return self.flow.body
        if self.report is not None:
            if self.rebuilt:
                self.report.append(f'forward: {len(self.rebuilt)} loads read '
                                   f'what their lane stored where the store '
                                   f'took it')
            if dead:
                self.report.append(f'forward: {len(dead)} stores nothing '
                                   f'reads go')
        body = _strip(self._rewrite(self.flow.body),
                      dead | _said_of(self.flow, dead))
        _check_filled(self.flow.body, body)
        body = _strip(body, _unreached(body))
        mapped = self.mapped
        for k, v in mapped.items():
            # A load taken from the value of another load the same round
            # takes: what that one became, which stands where it stood.
            while v.id in mapped:
                v = mapped[v.id]
            mapped[k] = v
        less = {mapped[t.id].id for t in said if t.id in mapped
                and mapped[t.id].uniformity < t.uniformity}
        body = substitute(body, mapped) if mapped else body
        return lower_claims(body, self.own, less) if less or self.own else body

    @staticmethod
    def _candidate(s: Stmt) -> bool:
        if s.op != Op.LOAD or len(s.accesses) != 1 or len(s.target) != 1:
            return False
        if s.attr('escapes') or s.accesses[0].space not in _SPACES:
            return False
        return getattr(s.target[0].type, 'length', None) is None

    # -- two loads one round takes, which only one of may -------------------- #

    def _shape(self, s: Stmt) -> Tuple[Dict[int, int], List[Tuple[int, int]]]:
        """What taking `s` changes that another load of the round may hang
        on: per execution, the lanes the flow lists nothing for -- which the
        load, taken, gives whatever its new source holds there, where nothing
        read them (`_take`) -- and the stores into registers it would read
        from now on, each with the lanes it reads of them."""
        flow = self.flow
        loose: Dict[int, int] = {}
        sources: List[Tuple[int, int]] = []
        for n in flow.executions(s):
            covered = 0
            for m, o in flow.forward.get(n, ()):
                covered |= m
                lanes = m
                if o[0] == 'lane':
                    # Another lane's register: that lane's.
                    lanes, o = 1 << o[1], o[2]
                if o[0] == 'reg':
                    sources.append((o[2], lanes))
            rest = flow.insts[n].mask & ~covered
            if rest:
                loose[n] = rest
        return loose, sources

    def _clashes(self, loose: Dict[int, int],
                 sources: List[Tuple[int, int]]) -> bool:
        """Would taking a load read what a load the round took undid, or
        undo what a load the round took reads?

        A round decides every load against the flow as the round found it,
        and two of its decisions can hang on each other: a load whose lanes
        nothing reads may be taken where the lanes read agree (`_take`), and
        a load of what the lanes loaded before reads the registers that
        load's value went into (`Flow._fetches`).  SeisSol's poroelastic
        space-time predictor updates its quantities one after another, each
        its own column of the predictor.  Quantity 12's update is stored from
        a register, and quantity 11's stage of the predictor spans columns 11
        and 12, of which only column 12 is read: the stage is taken as a read
        of that register in every execution, column 11's included, which
        nothing read.  Quantity 11's bias is column 11, which nothing stored,
        and its load is taken from the stage's cells of column 11 -- which
        the stage, taken, fills with column 12.  Each holds alone; together,
        every update after the first added onto quantity 12's.

        So the one of the two the walk meets second is refused, lane by lane
        and execution by execution: the next round finds the first one's
        load no longer a load of memory, and the second is a load of memory
        still."""
        # The stage first, as the predictor's walk meets them: a load that
        # would read registers a store filled from the value of a load this
        # round took, in lanes that load gives something else than memory
        # now.
        for store, lanes in sources:
            load = self.feeds.get(store)
            if load is not None and self.loose.get(load, 0) & lanes:
                return True
        # The bias first, which only a loop orders so -- a trip's read of
        # column 11 taken from the stage the trip before staged, which comes
        # later in the walk: a load that would be taken onto lanes nothing
        # read, where a store of its value fills registers a load this round
        # took reads in those lanes.
        if self.relied:
            for n, rest in loose.items():
                for m, _, store in self.held.get(n, ()):
                    if self.relied.get(store, 0) & rest & m:
                        return True
        return False

    def _take(self, s: Stmt) -> bool:
        flow = self.flow
        if flow.simd and s.predicate is not None:
            # A predicate of the vector is a mask over its lanes, which what
            # the load becomes would have to be merged under.
            return False
        if any(o[0] == 'lane' for n in flow.executions(s)
               for _, o in flow.forward.get(n, ())):
            return self._take_across(s)
        kinds: Set[str] = set()
        consts: Set = set()
        values: Set[int] = set()
        value: Optional[Value] = None
        bases: Set[int] = set()
        writers: Set[int] = set()
        points: List[Tuple[Dict[int, int], Tuple]] = []
        #: Per execution, its hops and the lanes it takes from registers.
        lanes: List[Tuple[Dict[int, int], int, int]] = []
        #: Per execution: the execution, the register it takes, and the
        #: lanes that take it.
        taken: List[Tuple[int, Tuple, int]] = []
        for n in flow.executions(s):
            inst = flow.insts[n]
            covered = held = 0
            cells: Set[Tuple] = set()
            for m, o in flow.forward.get(n, ()):
                covered |= m
                kinds.add(o[0])
                if o[0] == 'const':
                    consts.add(o[1])
                elif o[0] == 'value':
                    values.add(o[1].id)
                    value = o[1]
                else:
                    cells.add(o[1])
                    writers.add(o[2])
                    held |= m
            need = inst.mask & self._read(s, n)
            if covered & need != need:
                return False
            if cells:
                if len(cells) != 1:
                    return False
                cell, = cells
                bases.add(cell[0][1])
                points.append((inst.env(), cell[1]))
                taken.append((n, cell, held & inst.mask))
            lanes.append((inst.env(), inst.mask, held & inst.mask))
        if flow.simd and 'const' in kinds:
            # A number where the load is a vector.
            return False
        if (kinds == {'reg', 'const'} and len(consts) == 1 and len(bases) == 1
                and len(taken) == len(lanes)
                and self._holding(next(iter(consts)), taken, lambda n, h:
                                  flow.insts[n].mask & ~h & self._read(s, n))):
            # The lanes that take the number find it in the register as
            # well, or nothing reads them: the register, in every lane.
            if self._register(s, next(iter(bases)), points, taken):
                self.kept |= writers
                return True
            return False
        if kinds == {'reg', 'const'} and len(consts) == 1 and len(bases) == 1:
            # Some lanes from a register, the rest a number: where a
            # condition of the lanes tells them apart, a select.
            if s.attr('extern') is None and self._mixed(
                    s, next(iter(bases)), points, next(iter(consts)), lanes):
                self.kept |= writers
                return True
            return False
        if len(kinds) != 1:
            return False
        kind, = kinds
        if kind != 'reg' and s.attr('extern') is not None:
            # Text names the load's value: a register load keeps the name,
            # a number or another value does not.
            return False
        if kind == 'const':
            return len(consts) == 1 and self._const(s, next(iter(consts)))
        if kind == 'value':
            return len(values) == 1 and self._value(s, value)
        if len(bases) == 1 and self._register(s, next(iter(bases)), points,
                                              taken):
            self.kept |= writers
            return True
        return False

    # -- what a load becomes --------------------------------------------- #

    def _const(self, s: Stmt, c) -> bool:
        t = s.target[0].type
        if not isinstance(c, (int, float)) or isinstance(c, bool):
            return False
        b = self.scratch()
        number = b.const(c, t)
        self.rebuilt[id(s)] = list(b.finish())
        self.mapped[s.target[0].id] = self._unless(s, number)
        return True

    def _value(self, s: Stmt, v: Value) -> bool:
        truth = v.type != s.target[0].type and _truth_of(s, v.type)
        if (v.type != s.target[0].type and not truth) or not self._stands(v, s):
            return False
        if self.flow.simd and (truth or v.layout != s.target[0].layout
                               or s.attr('valid') is not None):
            # Under the explicit vector only the same vector: spread over
            # the lanes as the load is, and not a mask for numbers -- nor
            # for a full-lane tail, which gives zeros past `valid` where the
            # value holds what it holds.
            return False
        b = self.scratch()
        if truth:
            # What the store made of the number: whether it is not zero.
            v = b.op('ne', BOOL, v, b.const(_zero_like(v.type), v.type),
                     hint='fwd')
        out = v if self._unread_outside(s) else self._select(b, s, v)
        self.rebuilt[id(s)] = list(b.finish())
        self.mapped[s.target[0].id] = out
        return True

    def _register(self, s: Stmt, base: int, points, taken) -> bool:
        read = self._register_read(s, base, points, truth=True)
        if read is None:
            return False
        lead, slot, image = read
        # Under the explicit vector a full-lane tail's lanes past `valid`
        # are zeros, and the register read gives them zeros as well.
        attrs = kept_facts(s, 'other', 'extern',
                           *(('valid',) if self.flow.simd else ()))
        predicate = s.predicate
        if predicate is not None and self._idle(s, taken):
            # Where the predicate leaves a lane out, the register holds what
            # the load gives there: the register, in every lane.
            predicate = None
            attrs = tuple((k, v) for k, v in attrs if k != 'other')
        held = ScalarType(image.type.elem)
        said = s.target[0]
        if lanes_agree(said) and not self._alike(s):
            # Every lane read one element, and reads a register of its own
            # now: in a lane that nothing reads the load in, another number.
            said = replace(said, uniformity=Uniformity.LANE, layout=None)
        if held != said.type:
            # A number the store made a truth value: the register read as
            # the number it holds, and whether that is not zero -- but for a
            # vector, whose truth values are a mask.
            if predicate is not None or self.flow.simd:
                return False
            b = self.scratch()
            v = b.load(image, slot, type_=held, hint='fwd',
                       uniform=said.uniformity)
            self.mapped[said.id] = b.op(
                'ne', BOOL, v, b.const(_zero_like(held), held), hint='fwd')
            self.rebuilt[id(s)] = lead + list(b.finish())
            return True
        self.rebuilt[id(s)] = lead + [replace(
            s, args=(image, slot),
            accesses=(Access(Effect.READ, MemSpace.REGISTER, image),),
            attrs=attrs, predicate=predicate)]
        if said is not s.target[0]:
            self.own[said.id] = said
        return True

    def _alike(self, s: Stmt) -> bool:
        """Do the registers that the load `s` is taken from hold the same in
        every lane that runs it: one store filled them in all of these lanes,
        with a number or a value that they agree on?  Under the explicit
        vector the load is the same vector as before."""
        flow = self.flow

        def filled(lanes: int, found) -> bool:
            stores = {o[2] for _, o in found if o[0] == 'reg'}
            if len(stores) != 1 or any(o[0] != 'reg' for _, o in found):
                return False
            store, = stores
            put = flow.origin.get(store, ())
            return not lanes & ~flow.insts[store].mask and bool(put) and (
                all(flow._same_on_every_lane(o) for _, o in put)
                or filled(lanes, put))

        return flow.simd or all(
            filled(flow.insts[n].mask, flow.forward.get(n, ()))
            for n in flow.executions(s))

    def _take_across(self, s: Stmt) -> bool:
        """`s` where its lanes read what another lane stored
        (`Flow._forwards`, `('lane', ...)`): from registers that hold what
        every lane holds alike, that value; else where the lanes of the
        multiplication reach it together (`_converged`), every lane anything
        reads takes the one lane's value or register -- that lane its own --
        and one value, or one register image, holds it."""
        flow = self.flow
        sources: Set[int] = set()
        #: The lanes that read what they stored themselves.
        own = 0
        origins: List[Tuple] = []
        points: List[Tuple[Dict[int, int], Tuple]] = []
        writers: Set[int] = set()
        for n in flow.executions(s):
            inst = flow.insts[n]
            covered = 0
            found: Set[Tuple] = set()
            for m, o in flow.forward.get(n, ()):
                if o[0] == 'lane':
                    sources.add(o[1])
                    o = o[2]
                else:
                    own |= m
                covered |= m
                found.add(o)
            need = inst.mask & self._read(s, n)
            if covered & need != need or len(found) != 1:
                return False
            o, = found
            origins.append((n, o))
            if o[0] == 'reg':
                points.append((inst.env(), o[1][1]))
                writers.add(o[2])
        if all(o[0] == 'reg' for _, o in origins):
            held = self._held_alike(origins)
            if held is not None:
                # The registers hold what every lane holds alike: every lane
                # reads its own, whichever lane stored it.
                return self._value(s, held)
        if len(sources) != 1 or not self._converged(s):
            return False
        lane, = sources
        if own & ~(1 << lane):
            # A lane other than the one read reads its own: not one lane's.
            return False
        if any(o[0] == 'reg' for _, o in origins):
            if any(o[0] != 'reg' for _, o in origins) or len(
                    {o[1][0][1] for _, o in origins}) != 1:
                return False
            if not self._across(s, lane, None, origins[0][1][1][0][1],
                                points):
                return False
            self.kept |= writers
            return True
        if len({o[1].id for _, o in origins}) != 1:
            return False
        return self._across(s, lane, origins[0][1][1], None, points)

    def _held_alike(self, origins) -> Optional[Value]:
        """The value the registers of `origins`, `(execution, ('reg', cell,
        writer))` each, hold where their stores took one value from the
        same place, the same on every lane, and in the trip the execution
        reads it in."""
        flow = self.flow
        held: Dict[int, Value] = {}
        for n, (_, _, writer) in origins:
            found = flow.origin.get(writer, ())
            if not found:
                return None
            for _, o in found:
                if (o[0] != 'value' or not lanes_agree(o[1])
                        or not flow._one_trip(o[1], writer, n)):
                    return None
                held[o[1].id] = o[1]
        return next(iter(held.values())) if len(held) == 1 else None

    def _converged(self, s: Stmt) -> bool:
        """Do the lanes of the multiplication reach `s` together: inside no
        branch on what differs between them, no loop of a count they may
        not share, and no block whose head is text?  An exchange reads the
        registers of the lanes that take part, and a lane a branch leaves
        out takes no part."""
        flow = self.flow
        for p in flow.parents(s):
            if p.op == Op.IF:
                if not lanes_agree(p.cond):
                    return False
            elif p.op == Op.FOR:
                if not all(map(lanes_agree, p.loop_bounds)):
                    return False
            elif p.op != Op.RAWBLOCK or p.text:
                return False
        return True

    def _across(self, s: Stmt, lane: int, value: Optional[Value],
                base: Optional[int], points) -> bool:
        """The load as `value`, or else as the register of `base` that
        `points` give, of lane `lane`, handed to every lane of the
        multiplication: a broadcast within its lanes
        (`IRBuilder.lane_broadcast`).  Every lane runs it, so that the one it
        reads does too."""
        if s.attr('extern') is not None:
            # Text names the load's value, and a broadcast does not keep it.
            return False
        b = self.scratch()
        lead: List[Stmt] = []
        if value is not None:
            if value.type != s.target[0].type or not self._stands(value, s):
                return False
            v = value
        else:
            read = self._register_read(s, base, points)
            if read is None:
                return False
            lead, slot, image = read
            v = b.load(image, slot, type_=s.target[0].type, hint='fwd')
        threads = self.flow.threads
        out = b.lane_broadcast(v, lane,
                               None if threads == self.exchange else threads,
                               hint='fwd', whole=True)
        if not self._unread_outside(s):
            out = self._select(b, s, out)
        self.rebuilt[id(s)] = lead + list(b.finish())
        self.mapped[s.target[0].id] = out
        return True

    def _holding(self, number, taken, lanes_of) -> bool:
        """Does the register each execution of `taken` takes hold `number`
        for certain in the lanes `lanes_of(execution, lanes taken)` gives?
        """
        for n, cell, held in taken:
            want = lanes_of(n, held)
            have = self.flow.numbers.get(n, {}).get(cell, {})
            if not want:
                continue
            got = 0
            for value, m in have.items():
                if value == number and not isinstance(value, bool):
                    got |= m
            if want & ~got:
                return False
        return True

    def _idle(self, s: Stmt, taken) -> bool:
        """Do the lanes the predicate of `s` leaves out find in the register
        each execution takes what the load gives them, the else-value -- or
        read nothing of it?  Only where the flow told those lanes apart
        (`Flow.whole`)."""
        flow = self.flow
        if self._unread_outside(s):
            return True
        other = s.attr('other')
        if other is None:
            other = 0
        if not isinstance(other, (int, float)) or isinstance(other, bool):
            return False
        if any(n not in flow.whole for n, _, _ in taken):
            return False
        return self._holding(other, taken, lambda n, h:
                             flow.whole[n] & ~flow.insts[n].mask
                             & self._read(s, n))

    def _read(self, s: Stmt, n: int) -> int:
        """The lanes of what execution `n` of `s` loads anything reads --
        under the explicit vector, every lane of the vector, but those past
        a full-lane tail's `valid`: zeros, whatever the load reads."""
        if self.flow.simd:
            v = s.target[0]
            if v.layout is not None and v.layout.is_distributed:
                lanes = (1 << v.lane_span()) - 1
                valid = s.attr('valid')
                return lanes if valid is None else lanes & ((1 << valid) - 1)
            return self.flow.full
        return self.demand.lanes(s.target[0], self.flow.insts[n].env())

    def _unread_outside(self, s: Stmt) -> bool:
        """Does nothing read what `s` loads in the lanes its predicate
        leaves out, at any execution?  Only where the flow told those lanes
        apart (`Flow.whole`)."""
        flow = self.flow
        if s.predicate is None:
            return True
        execs = flow.executions(s)
        return bool(execs) and all(
            n in flow.whole
            and not flow.whole[n] & ~flow.insts[n].mask & self._read(s, n)
            for n in execs)

    def _mixed(self, s: Stmt, base: int, points, c, lanes) -> bool:
        """The load as a register where a condition of the lanes holds and
        the number `c` where it does not -- a condition the body tests
        already, that tells the lanes apart at every execution."""
        if not isinstance(c, (int, float)) or isinstance(c, bool):
            return False
        flow = self.flow
        for g, register_lanes in self._lane_conditions():
            if not self._stands(g, s):
                continue
            if all(flow._lanes_where(g, env, mask)
                   == (held if register_lanes else mask & ~held)
                   for env, mask, held in lanes):
                break
        else:
            return False
        read = self._register_read(s, base, points)
        if read is None:
            return False
        lead, slot, image = read
        t = s.target[0].type
        b = self.scratch()
        v = b.load(image, slot, type_=t, hint='fwd')
        number = b.const(c, t)
        picked = (b.op('select', t, g, v, number, hint='fwd') if register_lanes
                  else b.op('select', t, g, number, v, hint='fwd'))
        out = picked if self._unread_outside(s) else self._select(b, s, picked)
        self.rebuilt[id(s)] = lead + list(b.finish())
        self.mapped[s.target[0].id] = out
        return True

    def _lane_conditions(self):
        """The conditions of the body's branches that a lane decides alone,
        each twice: as holding for the lanes that read a register, and as
        holding for the others."""
        if not hasattr(self, '_conds'):
            found = []
            seen: Set[int] = set()
            for x in walk_stmts(self.flow.body):
                cond = x.cond if x.op == Op.IF else None
                if not isinstance(cond, Value) or cond.id in seen:
                    continue
                seen.add(cond.id)
                try:
                    if self.flow._ix.leaves(cond) != frozenset({'x'}):
                        continue
                except Exception:  # noqa: BLE001 -- not a lane's own
                    continue
                found += [(cond, True), (cond, False)]
            self._conds = found
        return self._conds

    def _register_read(self, s: Stmt, base: int, points, truth=False):
        """`(statements, index, image)` reading the register of `base` that
        `points` give at the hops of `s`, or None.  An image of numbers, for
        a load of truth values that a store made of them, with `truth`.

        What is read there is the lane's own, and the index, which all lanes
        name alike, does not say so (`IRBuilder.load`): who builds the read
        states how far the lanes agree on it."""
        alloc = self.allocs.get(base)
        if alloc is None or not self.where.dominates(alloc, s):
            return None
        image = alloc.target[0]
        if getattr(s.target[0].type, 'base', None) != getattr(
                image.type, 'elem', None) and not (
                    truth and _truth_of(s, ScalarType(image.type.elem))):
            return None
        if any(len(addr) != 1 for _, addr in points):
            return None
        loops = self.flow.loops(s)
        unrolled = {l.induction.id for l in loops if l.attr('unroll')}
        fit = _fit([(env, addr[0]) for env, addr in points])
        if fit is None or set(fit[1]) - unrolled:
            return None
        inductions = {l.induction.id: l.induction for l in loops}
        b = self.scratch()
        slot = _slot(b, fit, inductions)
        return list(b.finish()), slot, image

    def _unless(self, s: Stmt, v):
        """`v` where the load's predicate holds, and what the load gives
        where it does not -- where anything reads it there."""
        if s.predicate is None or self._unread_outside(s):
            return v
        b = self.scratch()
        out = self._select(b, s, v)
        self.rebuilt[id(s)] = self.rebuilt.get(id(s), []) + list(b.finish())
        return out

    @staticmethod
    def _select(b, s: Stmt, v):
        if s.predicate is None:
            return v
        t = s.target[0].type
        other = s.attr('other')
        if other is None:
            other = _zero_like(t)
        return b.op('select', t, s.predicate, v, other, hint='fwd')

    def _stands(self, v: Value, s: Stmt) -> bool:
        """Does `v` stand where `s` does: defined ahead of it, in a region
        around it?"""
        d = self.flow.defs.get(v.id)
        if d is None:
            return True
        if any(t is v for t in d.target):
            return self.where.dominates(d, s)
        # An argument of a region: inside it.
        return d in self.flow.parents(s)

    # -- the rewrite ------------------------------------------------------ #

    def _rewrite(self, stmts: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        out: List[Stmt] = []
        changed = False
        for s in stmts:
            new = self.rebuilt.get(id(s))
            if new is not None:
                out.extend(new)
                changed = True
                continue
            t = _map_regions(s, self._rewrite)
            changed = changed or t is not s
            out.append(t)
        return tuple(out) if changed else stmts


class _Positions:
    """Where every statement of a body stands: the list it is in, and its
    place there, and the same for every statement around it."""

    def __init__(self, body: Sequence[Stmt]):
        self.chain: Dict[int, Tuple[Tuple[int, int], ...]] = {}
        self._index(tuple(body), ())

    def _index(self, stmts: Tuple[Stmt, ...], up: Tuple) -> None:
        for i, s in enumerate(stmts):
            here = up + ((id(stmts), i),)
            self.chain[id(s)] = here
            for r in s.regions:
                self._index(tuple(r.body), here)

    def dominates(self, a: Stmt, b: Stmt) -> bool:
        """Is `a` ahead of `b` in a list `b` stands in, or around?"""
        ca, cb = self.chain.get(id(a)), self.chain.get(id(b))
        if ca is None or cb is None:
            return False
        k = len(ca) - 1
        if len(cb) <= k or cb[:k] != ca[:k]:
            return False
        return cb[k][0] == ca[k][0] and cb[k][1] > ca[k][1]


def _fit(points) -> Optional[Tuple[int, Dict[int, int]]]:
    """`(c, {induction: a})` with `c` plus the sum of `a` times each hop the
    index of every point `(hops, index)`, or None."""
    if not points:
        return None
    keys = sorted(points[0][0])
    env0, r0 = points[0]
    coef: Dict[int, int] = {}
    for k in keys:
        coef[k] = 0
        for env, r in points[1:]:
            if env.get(k) != env0.get(k) and all(
                    env.get(j) == env0.get(j) for j in keys if j != k):
                step = env[k] - env0[k]
                if (r - r0) % step:
                    return None
                coef[k] = (r - r0) // step
                break
    c = r0 - sum(coef[k] * env0[k] for k in keys)
    for env, r in points:
        if c + sum(coef[k] * env.get(k, 0) for k in keys) != r:
            return None
    return c, {k: a for k, a in coef.items() if a}


def _slot(b, fit, inductions: Dict[int, Value]):
    """The index `fit` gives, as an operand: a number, or arithmetic over
    the inductions built with `b`."""
    c, coef = fit
    terms = []
    for k, a in sorted(coef.items()):
        induction = inductions[k]
        terms.append(induction if a == 1 else
                     b.op('mul', induction.type, induction, a, hint='slot'))
    if not terms:
        return c
    out = terms[0]
    for t in terms[1:]:
        out = b.op('add', out.type, out, t, hint='slot')
    if c:
        out = b.op('add', out.type, out, c, hint='slot')
    return out


def _truth_of(s: Stmt, stored) -> bool:
    """Does the load `s` read a number of type `stored` as a truth value:
    does it read a buffer of truth values, which a store of the number
    holds as whether it is not zero?"""
    base = s.accesses[0].base if len(s.accesses) == 1 else None
    t = getattr(base, 'type', None)
    return (s.target[0].type == BOOL and isinstance(t, BufferType)
            and t.elem == BOOL.base and _zero_like(stored) is not None
            and stored != BOOL)

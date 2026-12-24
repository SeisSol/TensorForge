# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: where the threads of a multiplication have to meet.

Shared memory is where lanes hand values to each other, and a barrier is what
makes the hand-over safe.  Where one is needed is a question about the *final*
order of the accesses, so it is answered once the body is in that order --
behind every pass that moves a statement -- and for the body as a whole.
Every pass in front reasons about one thread, and may move an access past a
point where another lane writes, because no barrier stands there yet; the
barriers then go where the order those passes arrived at needs them.

The accesses name a buffer and no index, so the rules are about buffers, and
they assume the worst about lanes -- what one lane writes, another reads:

* **read after write**: a read of a buffer written since the last barrier.
  An asynchronous copy writes its buffer at the wait that retires it, and the
  wait makes it visible to the issuing lane only, so the wait is a write too,
  and a barrier between the issue and the wait fences nothing of it.  A bulk
  copy is no such write, nor its wait: every lane waits for it on the barrier
  it completes on, which makes it visible to each (`IRBuilder.copy_bulk`).
* **write after read**: a write over memory read since the last barrier, the
  buffer's own or another's that the allocation placed on the same bytes.
  The wait is no such write: whatever reads the buffer between the issue and
  the wait reads a copy in flight, and no barrier in front of the wait would
  change that.
* **a write over bytes another buffer was written on** since the last
  barrier.  A store that is read has a barrier behind it for that; one that
  nothing reads -- into the shared copy of an operand that is updated and not
  read again -- has none, and the bytes are the next buffer's by then: a lane
  late with the store puts it over what that one holds.
* **a store over a clearing store**, and a clearing store over a store: the
  zeros an assignment owes go out on the clearing nest's lanes, and a store
  into the same buffer on either side of them writes some of those cells from
  other lanes (`mark clears` in front of the clearing store, `mark cleared`
  behind it).  Zeros nothing computed are read as what the buffer holds, and
  only the order of the writes says they are.
* **a store over a store of other lanes**: two stores into one tensor, in
  shared or in global memory, that each say whose a cell is and do not say
  the same (`Access.cells`, `core.other_lanes`).  A product stores row `r`
  from lane `r`; a pointwise result that goes into the rows from the second
  on has its first row in lane 0.  A cell both write holds what comes last,
  and nothing says what that is: a lane of another warp may be late with the
  first store, and to one lane its two addresses never meet, so the compiler
  may take the second one above it.  Two stores are otherwise no reason.
  Where they agree, a lane writes its own cells twice, in order; and where
  one of them does not say, the cells they share are as a rule the cells
  something reads in between, and that read is the reason.
* **a one-lane store**: a value without axes, stored into shared memory by
  its owner lane and read back by all of them.  The barrier is marked as one
  that carries such a store (`handoff`).
* **a merged run's level, read after it was written**: the members of a
  run's tables in global memory (`AliasClass`), which one trip writes and the
  next reads -- a chain's next level.  A row is stored by the lane that holds
  it and read by whichever lane's copy it falls in; read after write only, as
  a handoff, since a read of one level and a write of the next are different
  members of the one family.  Fetched for the next trip behind the write
  (`pir.wrap`) and nothing between, SeisSol's viscoelastic derivative at 128
  lanes on the matrix path read its next order stale a column at a time: the
  warps past the rows have nothing to store and reach the copy first.
* **a cell of global memory two lanes are at**: a tensor the body writes
  there and reads again, where the two accesses do not agree whose a cell is
  (`Access.cells`, `core.one_lane`) -- rows each lane reads 16 further on
  than it stored them, a row stored by its lane and read by all, a value
  without axes its owner stored.  Read after
  write and write after read, as a handoff, and between the accesses that
  disagree alone: where a lane reads what it stored itself, the order of its
  own program is all it takes.  Within one wave no lane is ahead of another,
  and the barrier is owed all the same: to one lane its two addresses differ
  by a constant and never meet, so the compiler may take the load above the
  store.  ptxas did (CUDA 12.4, sm_86) in SeisSol's poroelastic space-time
  predictor of order 6 in single precision, which stores the rows of one
  degree and reads them, 16 lanes on, for the degree below: the read found
  the rows as they were before, and the lowest 20 rows of the result were
  wrong by up to 93 %.  A merged run says once a trip which tensors its
  pointers reach (`IRBuilder.touches`).  Its level is the rule above; what
  stands in front of the run or behind it meets the run as the accesses
  through the pointer have the cells, where they all have them alike, and
  all of it where they do not (`_Claim`).  So does a transfer of the run
  made again outside it: SeisSol's anelastic derivative stores its first
  level and copies it into shared memory ahead of the run (`pir.wrap`),
  through the pointer of a trip and not by the tensor's name, and nothing
  between the two said that they meet (`_Runs.reach`).

A barrier that is no instruction is placed like any other.  The lanes of one
of AMD's waves run in step, so a barrier that meets no more than them waits
for nobody, and the emitter writes a fence for the compiler in its place
(`engines._meeting`, `Lexic.handoff_fence`): the cell a neighbor stored and
the one a lane loads are two addresses to it that differ by a constant, and
it may take the load above the store.

A barrier goes in front of the first statement that needs it, at the
innermost level of the structure where every thread it waits for arrives:
that level is the entry uniformity (`passes._entry_uniformity`), and a block
whose head the IR cannot read is entered per lane unless it says otherwise.
A hazard between what happened before a construct and the first thing inside
it is met in front of the construct; one around a loop's back edge -- what
the end of an iteration leaves for the beginning of the next -- inside the
body, from a fixed point over it.  Not what it did to a tensor in global
memory whose pointer the loop binds anew on every trip (`_rebound`): the next
trip's is another element's.

Barriers already in the body stay where they are and count: those an
instruction places around its own staging, the block barrier a preload ends
in, the one a persistent loop ends in.  A barrier spelled for one
multiplication meets that multiplication only, so what the other
multiplications of the block wrote to the block-wide arena is fenced by a
block barrier alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import (Any, Callable, Dict, FrozenSet, List, Mapping, Optional,
                    Sequence, Tuple)

from .core import (SIZE, AliasClass, BufferType, CellLanes, Effect, MemSpace,
                   Op, Stmt, Uniformity, Value, one_lane, other_lanes, retires,
                   walk_stmts)
from .engines import completes_on_barrier, settles

#: The two kinds of shared memory a window is part of: one copy per
#: multiplication, and one for the whole block.
MULT = 'mult'
BLOCK = 'block'

#: Where nothing says: anywhere, in any arena.
_ANYWHERE = (None, None, None)

#: Where a merged run's level lies: global memory, apart from every window
#: of shared memory, and read after write alone.
_LEVEL = ('level', None, None)

#: The buffer a statement touches that does not say which: any of them.
_OPAQUE = ('opaque',)

# `Effect` is an `IntFlag`, and a test on one goes through `enum.Flag` --
# two orders of magnitude slower than on an int (`core._M_WRITES`).  The
# walks below test a statement once for every state they carry to it.
_M_READ = int(Effect.READ)
_M_WRITE = int(Effect.WRITE)
_M_ATOMIC = int(Effect.ATOMIC)
_M_READS = _M_READ | _M_ATOMIC
_M_WRITES = _M_WRITE | _M_ATOMIC


@dataclass(frozen=True)
class Arena:
    """Where the windows of a body sit.

    ``windows`` maps an arena name -- the `arena` an `Op.ALLOC` names -- to the
    shared memory it is part of and where it starts there, in elements.  A
    window into an arena not listed may overlap anything.
    """
    windows: Mapping[str, Tuple[str, int]]

    def extents(self, body: Sequence[Stmt]) -> Dict[int, Tuple]:
        """value id -> ``(root, lo, hi)`` for every shared buffer allocated
        in `body`; ``lo`` and ``hi`` are None where the offset is no number."""
        out: Dict[int, Tuple] = {}
        for s in walk_stmts(body):
            if s.op != Op.ALLOC or not s.target:
                continue
            v = s.target[0]
            if getattr(v.type, 'space', None) != MemSpace.SHARED:
                continue
            root, base = self.windows.get(s.attr('arena'), (None, 0))
            offset = s.attr('offset', 0)
            span = v.type.volume
            if isinstance(offset, int):
                out[v.id] = (root, base + offset, base + offset + span)
                continue
            # A window into one stage of several, `576 + ({0}) * 96`:
            # somewhere in all of them, from the leading constant on.
            m = re.match(r'\s*(\d+)\s*\+', str(offset))
            stages = s.attr('stages', 1) or 1
            out[v.id] = ((root, base + int(m.group(1)),
                          base + int(m.group(1)) + stages * span)
                         if m else (root, None, None))
        return out


@dataclass
class _State:
    """What is outstanding since the last barrier.

    ``writes``: buffer key -> (whether one lane wrote it, its root);
    ``cleared``: buffer key -> root, for what a clearing store wrote;
    ``reads``: buffer key -> where the buffer sits;
    ``cells``: the accesses at whose cells other lanes are too, by their keys
    in `meeting_cells`.
    """

    writes: Dict[Any, Tuple[bool, str]]
    cleared: Dict[Any, str]
    reads: Dict[Any, Tuple]
    cells: FrozenSet[Tuple] = frozenset()

    @staticmethod
    def empty() -> '_State':
        return _State({}, {}, {})

    def copy(self) -> '_State':
        return _State(dict(self.writes), dict(self.cleared), dict(self.reads),
                      self.cells)

    def is_empty(self) -> bool:
        return not (self.writes or self.cleared or self.reads or self.cells)

    def frozen(self) -> Tuple:
        """The state as a value: what the walks of `_Pass` key what they
        found by."""
        return (frozenset(self.writes.items()), frozenset(self.cleared.items()),
                frozenset(self.reads.items()), self.cells)

    def without(self, buffers: FrozenSet) -> '_State':
        """The state with nothing outstanding on the cells of `buffers`, by
        key: tensors in global memory that are another element's from here
        on."""
        if not (self.cells and buffers):
            return self
        out = self.copy()
        out.cells = frozenset(k for k in self.cells if k[1] not in buffers)
        return out

    def touching(self, cells: FrozenSet[Tuple]) -> '_State':
        """The state with `cells` outstanding as well."""
        if cells <= self.cells:
            return self
        out = self.copy()
        out.cells |= cells
        return out

    def merge(self, other: '_State') -> '_State':
        writes = dict(self.writes)
        for k, (handoff, root) in other.writes.items():
            mine = writes.get(k)
            writes[k] = (handoff or (mine is not None and mine[0]), root)
        cleared = dict(self.cleared)
        cleared.update(other.cleared)
        reads = dict(self.reads)
        reads.update(other.reads)
        return _State(writes, cleared, reads, self.cells | other.cells)

    def covers(self, other: '_State') -> bool:
        return (all(k in self.writes and (self.writes[k][0] or not h)
                    for k, (h, _) in other.writes.items())
                and set(other.cleared) <= set(self.cleared)
                and set(other.reads) <= set(self.reads)
                and other.cells <= self.cells)

    def fence(self, scope: Uniformity) -> '_State':
        """What is still outstanding past a barrier of `scope`: a block-wide
        one settles everything, a narrower one what its multiplication did to
        its own memory, and to its element's in global memory: no other
        multiplication of the block is at that."""
        if scope >= Uniformity.BLOCK:
            return _State.empty()
        return _State({k: v for k, v in self.writes.items() if v[1] == BLOCK},
                      {k: v for k, v in self.cleared.items() if v == BLOCK},
                      {k: v for k, v in self.reads.items() if v[0] == BLOCK})


def _overlap(a: Tuple, b: Tuple) -> bool:
    ra, la, ha = a
    rb, lb, hb = b
    if ra is not None and rb is not None and ra != rb:
        return False
    if None in (la, ha, lb, hb):
        return True
    return la < hb and lb < ha


def _binds(s: Stmt) -> bool:
    """Does `s` compute an address rather than touch memory?

    A window or a pointer is declared with an access to what it is a view of,
    so that no pass moves a write through the underlying buffer past the
    binding.  The binding itself reads nothing a lane could have written.
    """
    return any(isinstance(t.type, BufferType) for t in s.target)


def _key(base, identity: Mapping[int, Any]) -> Any:
    """What a buffer goes by: the token its allocation gives it, else the
    value or the object it is."""
    if isinstance(base, Value):
        return identity.get(base.id, ('v', base.id))
    return ('o', id(base))


@dataclass(frozen=True, slots=True)
class _Claim:
    """Whose a cell is, as a merged run says it of the tensors its counter
    selects from (`IRBuilder.touches`), at some point of the trips of run
    `run`: the lane's that `cells` gives it, where every access through the
    selected pointer has them so.  What the loop does to the operand it names
    it does to each member alike, since they are stored alike
    (`antiunify.OperandKey`).  Somebody's, where two accesses disagree or one
    does not say.  How the trips hand a cell on is the matter of the accesses
    themselves, which the run orders by its level."""

    run: int
    cells: Optional[CellLanes] = None


@dataclass(frozen=True)
class _Runs:
    """What the merged runs of a body say of the tensors their counters
    select from.

    ``claims``: the statements that say it, by `id`, each with what it says
    of the cells.  ``reach``: by the key of what the accesses through a
    selected pointer are recorded against, the tensors the pointer may be at:
    what the run may do there, the tensor, the claim.
    """

    claims: Mapping[int, _Claim]
    reach: Mapping[Any, FrozenSet[Tuple[int, Any, _Claim]]]


def _at_no_cell(s: Stmt) -> bool:
    """Does `s` touch no memory where it stands -- an address that is only
    computed, a hint, or the wait for a copy, whose read was at its issue?"""
    return (not s.accesses or s.op in (Op.ALLOC, Op.MARK, Op.PREFETCH)
            or _binds(s) or retires(s))


def _runs(body: Sequence[Stmt], key) -> _Runs:
    """The merged runs of `body`, by what they claim (`IRBuilder.touches`)."""
    said: List[Tuple[Stmt, int, Any]] = []
    runs = 0

    def visit(stmts, run):
        nonlocal runs
        for s in stmts:
            if run is not None and s.op == Op.RAWSTMT and not s.text:
                through = s.attr('through')
                said.append((s, run, None if through is None
                             else key(through)))
            if s.regions:
                inner = run
                if s.op == Op.FOR and s.attr('rolled'):
                    inner, runs = runs, runs + 1
                for r in s.regions:
                    visit(r.body, inner)
    visit(body, None)

    # How the accesses through each selected pointer have the cells, those
    # that stand outside their run among them.
    spreads: Dict[Any, set] = {at: set() for _, _, at in said
                               if at is not None}
    for s in walk_stmts(body) if spreads else ():
        if _at_no_cell(s):
            continue
        for a in s.accesses:
            if a.space == MemSpace.GLOBAL and a.base is not None:
                at = key(a.base)
                if at in spreads:
                    spreads[at].add(a.cells)

    claims: Dict[int, _Claim] = {}
    reach: Dict[Any, set] = {}
    for s, run, at in said:
        spread = spreads.get(at, ())
        claim = claims[id(s)] = _Claim(run, *spread) if len(spread) == 1 \
            else _Claim(run)
        if at is not None:
            reach.setdefault(at, set()).update(
                (int(a.kind) | (_M_ATOMIC if int(a.kind) & _M_WRITE else 0),
                 key(a.base), claim)
                for a in s.accesses
                if a.space == MemSpace.GLOBAL and a.base is not None)
    return _Runs(claims, {k: frozenset(v) for k, v in reach.items()})


#: A body without any.
_NO_RUNS = _Runs({}, {})


def _cell_keys(s: Stmt, key, runs: _Runs) -> List[Tuple]:
    """The accesses of `s` to global memory, each as what it is to another
    lane: what it does, the buffer and which lane is at which cell.  A
    statement that does not say what it touches reads and writes any buffer.
    Of shared memory the stores that say whose a cell is, for what they are
    to each other: its reads meet every store, whichever lanes have them.

    An access through a pointer a merged run selects is one to every tensor
    the pointer may be at, as the run has it.  In the run it says no more
    than the claim at the head of the trip; the transfer of a trip that a
    pass made again outside is met by nothing else.  The run's level itself
    has a rule of its own."""
    if _at_no_cell(s):
        return []
    claim = runs.claims.get(id(s))
    out = []
    for a in s.accesses:
        if a.space == MemSpace.UNKNOWN or (a.space == MemSpace.GLOBAL
                                           and a.base is None):
            out.append((_M_READ | _M_WRITE, _OPAQUE, None))
        elif a.space == MemSpace.SHARED:
            if a.cells and a.base is not None and int(a.kind) & _M_WRITES:
                out.append((int(a.kind) & _M_WRITES, key(a.base), a.cells))
        elif a.space == MemSpace.GLOBAL:
            kind = int(a.kind) & (_M_READ | _M_WRITES)
            buffer = key(a.base)
            if not isinstance(a.base, AliasClass):
                out.append((kind, buffer, a.cells if claim is None else claim))
            out.extend((kind & does, tensor, said)
                       for does, tensor, said in runs.reach.get(buffer, ())
                       if kind & does)
    return out


def _handed_on(a: Tuple, b: Tuple, lanes: int) -> bool:
    """Whether a cell may pass from one lane to another between `a` and `b`,
    two accesses as `_cell_keys` has them: one writes what the other reads,
    and they do not say that a cell is one lane's in both; or both write, and
    say that it is not (`core.other_lanes`).

    Two atomic updates order themselves, and what one merged run says twice
    is no two accesses."""
    reads = (a[0] & _M_WRITES and b[0] & _M_READS
             or b[0] & _M_WRITES and a[0] & _M_READS)
    if not reads and not (a[0] & _M_WRITES and b[0] & _M_WRITES):
        return False
    if a[0] == b[0] == _M_ATOMIC:
        return False
    mine, other = a[2], b[2]
    if isinstance(mine, _Claim) and isinstance(other, _Claim) \
       and mine.run == other.run:
        return False
    mine, other = (x.cells if isinstance(x, _Claim) else x
                   for x in (mine, other))
    return (not one_lane(mine, other, lanes) if reads
            else other_lanes(mine, other))


def meeting_cells(body: Sequence[Stmt], key, lanes: int, runs: _Runs
                  ) -> Dict[Tuple, FrozenSet[Tuple]]:
    """The accesses in `body` that may be at a cell another lane is at in
    another access, by what `_cell_keys` calls them, each with those
    (`_handed_on`)."""
    by: Dict[Any, List[Tuple]] = {}
    for k in {k: None for s in walk_stmts(body)
              for k in _cell_keys(s, key, runs)}:
        by.setdefault(k[1], []).append(k)
    anywhere = by.pop(_OPAQUE, [])
    meets: Dict[Tuple, set] = {}
    for group in [*by.values(), anywhere]:
        others = group if group is anywhere else group + anywhere
        for a in group:
            for b in others:
                if _handed_on(a, b, lanes):
                    meets.setdefault(a, set()).add(b)
                    meets.setdefault(b, set()).add(a)
    return {k: frozenset(v) for k, v in meets.items()}


def _rebound(s: Stmt, key) -> FrozenSet:
    """The buffers of global memory that are others on every trip of `s`, a
    loop over the elements: the body binds a pointer to them that comes of
    the trip -- of its index, or of anything computed from it -- or stands in
    a traversal spelled as text, whose index is a name.

    Of no other loop: a merged run picks its operands by its counter as well,
    and a tensor it wrote may come again under another one."""
    out, moving = set(), set()
    named = bool(s.attr('batch'))
    for r in s.regions:
        if not (named or any(v.type == SIZE for v in r.args)):
            continue
        moving.update(v.id for v in r.args)
        for x in walk_stmts(r.body):
            if not (named or any(isinstance(v, Value) and v.id in moving
                                 for v in x.operands())):
                continue
            moving.update(t.id for t in x.target)
            if _binds(x):
                out.update(key(a.base) for a in x.accesses
                           if a.space == MemSpace.GLOBAL
                           and a.base is not None)
    return frozenset(out)


def _loops(s: Stmt) -> bool:
    """Is `s` a loop -- a counted or queried one, or a raw block whose head
    iterates?"""
    if s.op in (Op.FOR, Op.WHILE):
        return True
    if s.op != Op.RAWBLOCK:
        return False
    head = (s.text or '').lstrip()
    return bool(re.match(r'(?:#pragma[^\n]*\n\s*)?(?:for|while)\b', head))


def _may_skip(s: Stmt) -> bool:
    """Can control pass `s` without entering any of its regions?"""
    return _loops(s) or s.op == Op.RAWBLOCK or (
        s.op == Op.IF and len(s.regions) == 1)


class _Pass:
    """The walks over one body.

    They come back to a statement once for every state they carry to it,
    and to a construct once for every placement it is part of: a barrier
    inside it weighed against one in front of it, and each round of the
    fixed point around a loop it stands in -- mostly under a state they
    arrived with before.  So what a statement reads and writes is worked out
    once, and what a construct comes to under a state is kept: each of these
    is a function of the statement and the state alone.  The statements are
    kept with what was found for them, so that no other object takes their
    `id` while the walks run.
    """

    def __init__(self, extents, identity, handoff, make_barrier, arrival,
                 own=frozenset(), meets=None, runs=_NO_RUNS):
        self.extents = extents
        self.identity = identity
        #: Where each shared buffer sits, by its key; anywhere in its arena
        #: where the windows onto it do not agree.
        self.places: Dict[Any, Tuple] = {}
        for vid, ext in extents.items():
            key = identity.get(vid, ('v', vid))
            if self.places.setdefault(key, ext) != ext:
                self.places[key] = (ext[0], None, None)
        #: The buffers every lane reads only what it wrote itself, by value
        #: id (`own_buffers`): no hand-over, nothing to meet for.
        self.own = own
        self.handoff = handoff
        self.make_barrier = make_barrier
        self.arrival = arrival
        #: The accesses that meet another one at a cell in two lanes, by key,
        #: each with the ones it meets (`meeting_cells`).
        self.meets: Dict[Tuple, FrozenSet[Tuple]] = meets or {}
        #: What the merged runs say they reach.
        self.runs = runs
        self._claimed: Dict[int, Tuple] = {}
        self._cells: Dict[int, Tuple] = {}
        self._moving: Dict[int, Tuple] = {}
        self._accesses: Dict[int, Tuple] = {}
        self._entries: Dict[Tuple, Tuple] = {}
        self._placed: Dict[Tuple, Tuple] = {}

    # -- what a statement does ------------------------------------------- #

    def key(self, base) -> Any:
        return _key(base, self.identity)

    def cells(self, s: Stmt) -> FrozenSet[Tuple]:
        """The accesses of `s` to cells another lane is at as well, somewhere
        in the body, by key."""
        if not self.meets:
            return frozenset()
        hit = self._cells.get(id(s))
        if hit is None:
            hit = self._cells[id(s)] = (s, frozenset(
                k for k in _cell_keys(s, self.key, self.runs)
                if k in self.meets))
        return hit[1]

    def rebound(self, s: Stmt) -> FrozenSet:
        """The buffers of global memory the loop `s` binds anew on every trip
        (`_rebound`)."""
        if not self.meets:
            return frozenset()
        hit = self._moving.get(id(s))
        if hit is None:
            hit = self._moving[id(s)] = (s, _rebound(s, self.key))
        return hit[1]

    def claimed(self, s: Stmt) -> FrozenSet[Tuple]:
        """What a trip of the merged run `s` has touched by its end through
        the pointers the counter selects.  The run says so at the head of a
        trip, ahead of the accesses themselves and of the barriers between
        them, so none of those settles it for what comes behind the run."""
        if not (self.runs.claims and s.op == Op.FOR and s.attr('rolled')):
            return frozenset()
        hit = self._claimed.get(id(s))
        if hit is None:
            hit = self._claimed[id(s)] = (s, frozenset(
                k for r in s.regions for x in walk_stmts(r.body)
                if id(x) in self.runs.claims for k in self.cells(x)))
        return hit[1]

    def extent(self, base) -> Tuple:
        if isinstance(base, Value):
            return self.extents.get(base.id, _ANYWHERE)
        return _ANYWHERE

    def accesses(self, s: Stmt):
        """`(reads, writes)` of a statement without regions, as
        `(key, extent, root)`, over shared memory and a merged run's level.

        A statement that does not say what it touches reads and writes any
        buffer of the multiplication."""
        hit = self._accesses.get(id(s))
        if hit is None:
            hit = self._accesses[id(s)] = (s, self._find_accesses(s))
        return hit[1]

    def _find_accesses(self, s: Stmt):
        reads, writes = [], []
        if s.op in (Op.ALLOC, Op.MARK) or _binds(s):
            return reads, writes
        for a in s.accesses:
            if a.space == MemSpace.UNKNOWN or (a.space == MemSpace.SHARED
                                               and a.base is None):
                reads.append((_OPAQUE, _ANYWHERE, MULT))
                writes.append((_OPAQUE, _ANYWHERE, MULT))
                continue
            if a.base is None:
                continue
            if isinstance(a.base, Value) and a.base.id in self.own:
                continue
            key = self.key(a.base)
            if a.space == MemSpace.GLOBAL and isinstance(a.base, AliasClass):
                entry = (key, _LEVEL, MULT)
            elif a.space != MemSpace.SHARED:
                continue
            else:
                ext = self.extent(a.base)
                entry = (key, ext, ext[0] or MULT)
            if int(a.kind) & _M_WRITES:
                writes.append(entry)
            elif int(a.kind) & _M_READ:
                reads.append(entry)
        return reads, writes

    def conflict(self, s: Stmt, state: _State) -> Tuple[bool, bool, bool]:
        """`(needed, handoff, block)` for a statement without regions."""
        if s.op == Op.MARK:
            return self._clears(s, state)
        reads, writes = self.accesses(s)
        needed = handoff = block = False
        if state.cells and any(not self.meets[k].isdisjoint(state.cells)
                               for k in self.cells(s)):
            needed = handoff = True
        for key, _, root in reads:
            if key == _OPAQUE:
                hits = list(state.writes.values())
            else:
                hits = [h for h in (state.writes.get(key),
                                    state.writes.get(_OPAQUE))
                        if h is not None]
            for hit in hits:
                needed = True
                handoff = handoff or hit[0]
                block = block or hit[1] == BLOCK
        if retires(s):
            return needed, handoff, block
        for key, ext, root in writes:
            if ext is _LEVEL:
                # A level is fenced against its reads alone.
                continue
            if key == _OPAQUE:
                cleared = list(state.cleared.values())
            else:
                cleared = [state.cleared[key]] if key in state.cleared else []
            for where in cleared:
                needed = True
                block = block or where == BLOCK
            for rext in state.reads.values():
                if _overlap(ext, rext):
                    needed = True
                    block = block or root == BLOCK
            here = self.places.get(key)
            for other, (_, where) in state.writes.items():
                there = self.places.get(other)
                if (other != key and here is not None and there is not None
                        and _overlap(here, there)):
                    needed = True
                    block = block or BLOCK in (root, where)
        return needed, handoff, block

    def _clears(self, s: Stmt, state: _State) -> Tuple[bool, bool, bool]:
        """A clearing store waits for every store into its buffer since the
        last barrier."""
        needed = block = False
        if s.attr('mark') == 'clears':
            for a in s.args:
                if not isinstance(a, Value):
                    continue
                for hit in (state.writes.get(self.key(a)),
                            state.writes.get(_OPAQUE)):
                    if hit is not None:
                        needed = True
                        block = block or hit[1] == BLOCK
        return needed, False, block

    def transfer(self, s: Stmt, state: _State) -> _State:
        """`state` past a statement without regions."""
        level = settles(s)
        if level is not None:
            return state.fence(level)
        if s.op == Op.MARK:
            if s.attr('mark') != 'cleared':
                return state
            out = state.copy()
            for a in s.args:
                if isinstance(a, Value):
                    out.cleared[self.key(a)] = self.extent(a)[0] or MULT
            return out
        reads, writes = self.accesses(s)
        cells = self.cells(s)
        if not reads and not writes and not cells:
            return state
        if completes_on_barrier(s):
            # A bulk copy, or the wait for one: every thread waits for the
            # copy itself, and the barrier it completes on makes the bytes
            # visible to whoever waits on it -- no lane hands them to another.
            writes = []
        out = state.copy()
        for key, ext, root in writes:
            # A level's rows go from the lane that stores them to others: a
            # handoff, which a rendezvous spelled as nothing still fences.
            out.writes[key] = (key in self.handoff or ext is _LEVEL, root)
        for key, ext, root in reads:
            if ext is not _LEVEL:
                out.reads[key] = ext
        out.cells |= cells
        return out

    def barrier(self, handoff: bool, block: bool, state: _State):
        stmt = self.make_barrier(handoff, block)
        return stmt, state.fence(settles(stmt) or (
            Uniformity.BLOCK if block else self.arrival))

    # -- the hazards a construct meets on the way in ---------------------- #

    def entry_conflict(self, s: Stmt, state: _State):
        """Whether something inside `s` meets what was outstanding before it,
        ahead of any barrier inside that settles it: `(needed, handoff,
        block)`.  Only what came before counts -- a hazard among the
        statements inside is the inside's to meet."""
        key = (id(s), state.frozen())
        hit = self._entries.get(key)
        if hit is None:
            hit = self._entries[key] = (s, self._entry_conflict(s, state))
        return hit[1]

    def _entry_conflict(self, s: Stmt, state: _State):
        found = [False, False, False]

        def visit(body, st) -> Optional[_State]:
            for inner in body:
                if inner.regions:
                    outs = [visit(r.body, st.copy()) for r in inner.regions]
                    outs = [o for o in outs if o is not None]
                    if _may_skip(inner):
                        outs.append(st)
                    if not outs:
                        return None
                    st = outs[0]
                    for o in outs[1:]:
                        st = st.merge(o)
                    continue
                level = settles(inner)
                if level is not None:
                    st = st.fence(level)
                    if st.is_empty():
                        return None
                    continue
                n, h, b = self.conflict(inner, st)
                if n:
                    found[0] = True
                    found[1] = found[1] or h
                    found[2] = found[2] or b
            return st

        for r in s.regions:
            visit(r.body, state.copy())
        return tuple(found)

    # -- a construct nobody may place a barrier in ------------------------ #

    def summary(self, s: Stmt,
                state: _State) -> Tuple[_State, FrozenSet[int]]:
        """`state` past `s`, in order and with a loop's body walked twice, so
        that what it carries around its back edge is in the answer.

        And the accesses inside that meet an earlier one, which nothing there
        fences, by `id` -- collected rather than raised: the pass has nothing
        to add there, and whether the block's author meant its lanes to meet
        some other way is not something it can see."""
        unfenced = set()

        def visit(body, st):
            for inner in body:
                if inner.regions:
                    outs = []
                    for r in inner.regions:
                        o = visit(r.body, st.copy())
                        if _loops(inner):
                            o = visit(r.body, o.without(
                                self.rebound(inner)).merge(st))
                        outs.append(o.touching(self.claimed(inner)))
                    merged = outs[0]
                    for o in outs[1:]:
                        merged = merged.merge(o)
                    st = merged.merge(st) if _may_skip(inner) else merged
                    continue
                if settles(inner) is None:
                    if self.conflict(inner, st)[0]:
                        unfenced.add(id(inner))
                st = self.transfer(inner, st)
            return st
        return visit((s,), state), frozenset(unfenced)

    # -- placement -------------------------------------------------------- #

    def place(self, body: Tuple[Stmt, ...], state: _State, level: Uniformity
              ) -> Tuple[Tuple[Stmt, ...], _State, FrozenSet[int]]:
        """`body` with its barriers, the state past it, and the accesses in
        it nothing fences (`summary`) -- those of the placement taken, where
        two are weighed."""
        from .passes import _entry_uniformity
        out: List[Stmt] = []
        unfenced: FrozenSet[int] = frozenset()
        for s in body:
            if s.op == Op.YIELD:
                out.append(s)
                continue
            if not s.regions:
                if settles(s) is None:
                    needed, handoff, block = self.conflict(s, state)
                    if needed:
                        stmt, state = self.barrier(handoff, block, state)
                        out.append(stmt)
                state = self.transfer(s, state)
                out.append(s)
                continue
            if s.op == Op.IF and s.attr('roles'):
                s, state, missed = self._place_roles(s, state, level)
                unfenced |= missed
                out.append(s)
                continue
            needed, handoff, block = self.entry_conflict(s, state)
            inner = min(level, _entry_uniformity(s))
            if inner < self.arrival:
                if needed:
                    stmt, state = self.barrier(handoff, block, state)
                    out.append(stmt)
                state, missed = self.summary(s, state)
                unfenced |= missed
                out.append(s)
                continue
            if not needed:
                s, state, missed = self.place_region(s, state, inner)
                unfenced |= missed
                out.append(s)
                continue
            # Met inside, by a barrier the construct needs there anyway --
            # what an iteration leaves for the next one is fenced at the same
            # place the entry is -- or in front of it, once, where meeting it
            # inside would take a barrier of its own.
            inside, after, missed_inside = self.place_region(s, state, inner)
            stmt, fenced = self.barrier(handoff, block, state)
            outside, behind, missed_outside = self.place_region(s, fenced,
                                                                inner)
            if _count(inside) <= _count(outside):
                out.append(inside)
                state = after
                unfenced |= missed_inside
                continue
            out.extend((stmt, outside))
            state = behind
            unfenced |= missed_outside
        return tuple(out), state, unfenced

    def _place_roles(self, s: Stmt, state: _State, level: Uniformity
                     ) -> Tuple[Stmt, _State, FrozenSet[int]]:
        """The roles of a block (`IRBuilder.roles`, `split_roles`), every
        one of the N its chain of links holds (`pir.roles.regions`): each
        region placed as a block of its own, at the level the split is
        reached at -- a barrier a role needs is the role's
        (`Participants.ROLE`), since a block's would wait for the other
        roles, which never come.  The roles hand over through a ring's
        barriers alone, which this pass leaves to the ring
        (`completes_on_barrier`); what one role left outstanding, the
        others' barriers do not settle, and a region whose shared accesses
        meet another role's is reported unfenced."""
        from .engines import barrier as barrier_of, object_of, sync_object
        from .core import Participants
        from .roles import rebuild, regions as role_regions
        wave = object_of(self.make_barrier(False, True)).wave
        outer = self.make_barrier
        regions, ends = [], []
        unfenced: FrozenSet[int] = frozenset()
        for role, r in role_regions(s):
            # Every hazard met on the role's barrier: a multiplication's
            # may span the roles, and only the role's is sure to reach its
            # threads alone.
            def make(handoff, block, role=role):
                return barrier_of(sync_object(Participants.ROLE, wave,
                                              role.threads, role.ident),
                                  handoff=handoff)
            self.make_barrier = make
            try:
                body, end, missed = self.place(r.body, state.copy(), level)
            finally:
                self.make_barrier = outer
            regions.append(replace(r, body=body))
            ends.append(end)
            unfenced |= missed
        unfenced |= self._across_roles(regions)
        merged = ends[0]
        for end in ends[1:]:
            merged = merged.merge(end)
        return rebuild(s, regions), merged, unfenced

    def _across_roles(self, regions) -> FrozenSet[int]:
        """The accesses of one role that meet another's: the roles run
        side by side, and no barrier of one orders another -- only a
        ring's, which this pass leaves out (`completes_on_barrier`,
        `handed_buffers`).  Every write of a role against every access of
        each other role, wherever in its region it stands."""
        def touched(body):
            reads, writes = [], []
            for inner in walk_stmts(body):
                if inner.regions or completes_on_barrier(inner):
                    continue
                r, w = self.accesses(inner)
                reads += [(id(inner), key, ext) for key, ext, _ in r]
                writes += [(id(inner), key, ext) for key, ext, _ in w]
            return reads, writes

        roles = [touched(r.body) for r in regions]
        found = set()
        for i, (_, writes_a) in enumerate(roles):
            for j, (reads_b, writes_b) in enumerate(roles):
                if i == j:
                    continue
                for at, key, ext in writes_a:
                    for other, key_b, ext_b in reads_b + writes_b:
                        if ((key == key_b or _OPAQUE in (key, key_b))
                                and _overlap(ext, ext_b)):
                            found |= {at, other}
        return frozenset(found)

    def place_region(self, s: Stmt, state: _State, level: Uniformity
                     ) -> Tuple[Stmt, _State, FrozenSet[int]]:
        key = (id(s), state.frozen(), level)
        hit = self._placed.get(key)
        if hit is None:
            hit = self._placed[key] = (s, self._place_region(s, state, level))
        return hit[1]

    def _place_region(self, s: Stmt, state: _State, level: Uniformity
                      ) -> Tuple[Stmt, _State, FrozenSet[int]]:
        regions = []
        ends: List[_State] = []
        unfenced: FrozenSet[int] = frozenset()
        for r in s.regions:
            if not _loops(s):
                body, end, missed = self.place(r.body, state.copy(), level)
                regions.append(replace(r, body=body))
                ends.append(end)
                unfenced |= missed
                continue
            # Around the back edge: what an iteration leaves outstanding at
            # its end is outstanding at the beginning of the next one -- but
            # for a tensor the next one has another pointer to.
            carried = _State.empty()
            for _ in range(8):
                body, end, missed = self.place(r.body, state.merge(carried),
                                               level)
                left = end.without(self.rebound(s))
                if carried.covers(left):
                    break
                carried = carried.merge(left)
            regions.append(replace(r, body=body))
            ends.append(end.touching(self.claimed(s)))
            unfenced |= missed
        merged = ends[0]
        for e in ends[1:]:
            merged = merged.merge(e)
        if _may_skip(s):
            merged = merged.merge(state)
        return replace(s, regions=tuple(regions)), merged, unfenced


def _count(s: Stmt) -> int:
    """Statements in the regions of `s`, at any depth, that are barriers."""
    n = 0
    for r in s.regions:
        for inner in r.body:
            if settles(inner) is not None:
                n += 1
            if inner.regions:
                n += _count(inner)
    return n


def own_buffers(body: Sequence[Stmt]) -> FrozenSet[int]:
    """The shared buffers, by value id, every lane of which reads only what
    it wrote itself, and which share their bytes with no other buffer: the
    allocation says so (`own`, with `lifetime` `'body'`) -- the slots a
    register spills to (`budget.spill_shared`), one element a lane each.  A
    lane reads its own store in program order, and no barrier is owed
    between the two; a buffer that shared bytes with another would owe one
    to what the other lanes did there."""
    return frozenset(
        s.target[0].id for s in walk_stmts(body)
        if s.op == Op.ALLOC and s.target and s.attr('own')
        and s.attr('lifetime') == 'body')


def handed_buffers(body: Sequence[Stmt]) -> FrozenSet[int]:
    """The windows of a ring's slots, by value id (`IRBuilder.alloc`'s
    `handed`): a producer writes them and its consumers read them, and the
    ring's barriers hand them over -- in both directions, a slot's full
    side and its empty one (`mbarrier_ring`).  No barrier of the block's
    stands in for those, and none is placed."""
    return frozenset(
        s.target[0].id for s in walk_stmts(body)
        if s.op == Op.ALLOC and s.target and s.attr('handed'))


def place_barriers(body: Tuple[Stmt, ...], *, arena: Arena,
                   make_barrier: Callable[[bool, bool], Stmt],
                   arrival: Uniformity,
                   handoff: FrozenSet = frozenset(), lanes: int = 1,
                   report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with a barrier wherever the threads of a multiplication have to
    meet before an access.

    ``make_barrier(handoff, block)`` builds one: whether it also carries a
    one-lane store across, and whether it has to reach the whole block.
    ``arrival`` is who a multiplication's barrier waits for, which is how
    uniformly a block has to be entered for one to sit in it.  ``handoff``
    are the buffers in shared memory one lane stores and all of them read, by
    identity.
    ``lanes`` is how many threads of the multiplication one element's data is
    spread over: with one of them, no cell of it is ever another thread's
    (`meeting_cells`).
    """
    identity: Dict[int, Any] = {}
    for s in walk_stmts(body):
        if s.op == Op.ALLOC and s.target and s.attr('identity') is not None:
            identity[s.target[0].id] = ('o', id(s.attr('identity')))
    runs, meets = _NO_RUNS, {}
    if lanes > 1:
        def key(base):
            return _key(base, identity)
        runs = _runs(body, key)
        meets = meeting_cells(body, key, lanes, runs)
    work = _Pass(arena.extents(body), identity,
                 {('o', id(h)) for h in handoff}, make_barrier, arrival,
                 own_buffers(body) | handed_buffers(body), meets,
                 runs if meets else _NO_RUNS)
    out, _, unfenced = work.place(tuple(body), _State.empty(), Uniformity.GRID)
    if report is not None and unfenced:
        report.append(f'{len(unfenced)} access(es) meet an earlier one of '
                      f'another lane inside a block no barrier may be placed '
                      f'in, and nothing there fences them')
    return out

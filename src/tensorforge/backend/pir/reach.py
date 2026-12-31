# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How far out of a block's shared memory do the reads of a body go?

A lane holds a row, and a read of a column that nothing holds to the rows goes
over every lane of the multiplication, the ones past the last row as well:
AMD's exchange chain reads its operator so, NVIDIA's matrix core what it
contracts over.  What those lanes find is dropped, and mostly it is the next
column, or the buffer behind.  Behind the last buffer of the last
multiplication there is none, and then the launch has to ask for as much more
as they read.  Past what it asks for lies another block's memory, or none at
all: a zero on AMD's CDNA 2 to 4 (ISA guides, 3.6.1), and on RDNA 4 and CDNA 5
a memory violation, which is an exception (3.3.5.1 and 3.3.4.1).

Ahead of its start it is the same memory.  Where the first row that an operand
stores is not the product's, the lanes ahead of it read there all the same:
AMD's matrix instructions take a value from every lane and its exchange chain
reads the operator over all of them, and a lane that holds several rows as a
vector (`Options.lead_vectorize`) reads all of it.  The block's first buffer
has nothing ahead of it, so the placement leaves that much room (`allocate`,
`front`).

`overrun` reads the addresses back off the finished body, as `shards` does for
the operators: the thread's indices, the counters of the loops around a load
and the tables of the file are what an index is made of, and the conditions it
stands under count.  First by intervals, which most loads end with, then
thread by thread for those whose interval reaches past the end.

Loads alone.  A copy into shared memory fills a buffer of the size it copies,
and a store writes a row that the multiplication computed: past the end either
is wrong, whatever the launch asks for.  And a read that states no address --
a matrix engine's, a transfer spelled as text -- is counted and nothing else
(`Overrun.unread`).

An operator that the block's shared memory does not hold, or not all of, the
same lanes read from global memory, and behind its last column is whatever the
caller has there: no launch can ask for it, and where an allocation ends, the
read may end the run.  So the lanes are stopped (`stop_at_end`).  It is done to
the finished body and not where the load is written, since only the finished
body says which columns the block holds and what the lanes stand under -- and
an operator whose rows the caller pads ends behind the last lane, and is left
as it is.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace
from typing import (Any, Callable, Dict, List, Mapping, Optional, Sequence,
                    Tuple)

from .banks import _TABLE_READ, _window_access
from .blocks import _rebuild
from .core import (INDEX, BufferType, Effect, MemSpace, Op, ScalarType, Stmt,
                   Value)
from .engines import width_of
from .shards import _BIN, _Indices, _NotStatic


@dataclass(frozen=True)
class Overrun:
    """What a body reads of shared memory outside its block's."""

    #: Elements of the arena past its end, 0 where every read ends in it.
    elements: int
    #: The buffers read there, each with the elements past the end.
    reads: Tuple[Tuple[str, int], ...] = ()
    #: How many reads of shared memory state no address.
    unread: int = 0
    #: Elements ahead of the start of the arena.
    ahead: int = 0


class _Addresses(_Indices):
    """`_Indices` over NumPy's integers as well, and over the numbers of the
    tables that the file defines (`tables`, by name): the column a gathered
    read takes is one."""

    def __init__(self, body, extents, simd, tables):
        super().__init__(body, extents, simd)
        self._tables = tables

    def table(self, operand) -> Optional[Sequence[int]]:
        """The table `operand` is a number of, None where it is none."""
        s = self._defs.get(operand.id)
        if s is None or s.op != Op.RAWEXPR or len(s.args) != 1:
            return None
        named = _TABLE_READ.match(s.text or '')
        return self._tables.get(named.group(1)) if named else None

    @staticmethod
    def _entry(table, at: int) -> int:
        if not 0 <= at < len(table):
            raise _NotStatic(f'entry {at} of a table of {len(table)}')
        return int(table[at])

    def leaves(self, operand) -> frozenset:
        if isinstance(operand, numbers.Integral):
            return frozenset()
        if isinstance(operand, Value) and operand.id not in self._leaves:
            s = self._defs.get(operand.id)
            if s is not None and s.op == Op.CONST and isinstance(
                    s.attr('value'), numbers.Integral):
                self._leaves[operand.id] = frozenset()
            elif self.table(operand) is not None:
                self._leaves[operand.id] = self.leaves(s.args[0])
        return super().leaves(operand)

    def evaluate(self, operand, env, memo) -> int:
        if (isinstance(operand, Value) and operand.id not in env
                and operand.id not in memo):
            table = self.table(operand)
            if table is not None:
                at = self._defs[operand.id].args[0]
                memo[operand.id] = self._entry(
                    table, self.evaluate(at, env, memo))
        return super().evaluate(operand, env, memo)

    def evaluate_lanes(self, operand, env, lanes, memo, fixed):
        if (isinstance(operand, Value) and operand.id not in env
                and 'x' in self._leaves[operand.id]
                and (operand.id, lanes) not in memo):
            table = self.table(operand)
            if table is not None:
                at = self.evaluate_lanes(self._defs[operand.id].args[0], env,
                                         lanes, memo, fixed)
                memo[operand.id, lanes] = tuple(self._entry(table, i)
                                                for i in at)
        return super().evaluate_lanes(operand, env, lanes, memo, fixed)


@dataclass(frozen=True)
class _Window:
    """Where a buffer lies, in bytes: from where in the first multiplication's
    arena on, how much further on in the next one's, and how large its
    elements are.  Of a ring of stages the last, and `first` the first."""
    first: int
    start: int
    stride: int
    size: int
    name: str


def overrun(body: Sequence[Stmt], arenas: Mapping[str, Tuple[int, int]],
            end: int, threads: Mapping[str, int], unit: int,
            tables: Optional[Mapping[str, Sequence[int]]] = None,
            simd: bool = False) -> Overrun:
    """What `body` reads outside the `end` elements of its block's shared
    memory.

    `arenas` says of each arena its buffers are windows of where the first
    multiplication's starts and how much further on the next one's does --
    nothing, for the one the whole block shares.  `threads` is how many lanes
    a multiplication has (`x`) and how many multiplications a block (`y`),
    and `unit` how many bytes an element of the arenas has.  `simd`: the lanes
    are a vector's, and one load is one message for all of them, or for those
    it says it fills.
    """
    stmts = _with_parents(body)
    windows = _windows(stmts, arenas, unit)
    indices = _Addresses(tuple(body), threads, simd, tables or {})
    known = _counters(stmts)
    found: Dict[str, int] = {}
    unread = ahead = 0
    for s, parents in stmts:
        base = _read(s, windows)
        if base is None:
            continue
        window = windows[base.id]
        index, width = _window_access(s, base) if s.op == Op.LOAD else (None, 0)
        if index is None:
            unread += 1
            continue
        skipped = 0
        if simd and _lanes(index) == 1:
            # One message from one address on: the lanes' elements lie one
            # behind the other, or begin as far apart as it says, and those of
            # the lanes ahead of a window's start are left out.
            lanes = s.attr('valid') or _lanes(s.target[0])
            apart = s.attr('spacing', width)
            skipped = (s.attr('head') or 0) * apart
            width += (lanes - 1) * apart
        room = end * unit - width * window.size
        between = _interval(index, indices, threads, known)
        if between is not None and (
                window.first + (between[0] + skipped) * window.size >= 0
                and window.start + (threads['y'] - 1) * window.stride
                + between[1] * window.size <= room):
            continue
        try:
            ends = _ends(s, index, parents, indices, window, threads)
        except _NotStatic:
            unread += 1
            continue
        if ends is None:
            continue
        nearest, farthest = ends
        ahead = max(ahead, -((nearest + skipped * window.size) // unit))
        if farthest > room:
            found[window.name] = max(found.get(window.name, 0),
                                     -(-(farthest - room) // unit))
    return Overrun(max(found.values(), default=0),
                   tuple(sorted(found.items())), unread, ahead)


def stop_at_end(body: Tuple[Stmt, ...], extents: Mapping[str, int],
                threads: Mapping[str, int], scratch: Callable[[], Any],
                tables: Optional[Mapping[str, Sequence[int]]] = None
                ) -> Tuple[Stmt, ...]:
    """`body` with no load of an operator behind the operator's last number.

    `extents` is how many numbers an operator is stored over, by the name of
    its binding, `threads` as for `overrun`, and `scratch` makes a builder for
    what is added.  The index of a load that some lane makes behind the end is
    held to the last number, `min(index, end - 1)`.  A lane at a row of the
    operator is not past it and reads what it read, and the others drop this
    number as they drop any other: one integer instruction in that load, and
    no branch.  Of several numbers a lane each is read by itself then, since
    the lane at the last row may have the first of them alone.

    A load whose address is not known per thread stays as it is.  Not for the
    explicit vector, whose loads are one message for all lanes.
    """
    stmts = _with_parents(body)
    ends = _operator_ends(stmts, extents)
    if not ends:
        return body
    indices = _Addresses(tuple(body), threads, False, tables or {})
    known = _counters(stmts)
    stopped: Dict[int, Tuple[Stmt, ...]] = {}
    for s, parents in stmts:
        base = s.args[0] if s.op == Op.LOAD else None
        if not isinstance(base, Value) or base.id not in ends:
            continue
        index, width = _window_access(s, base)
        end = ends[base.id]
        between = _interval(index, indices, threads, known)
        if index is None or (between is not None
                             and between[1] + width <= end):
            continue
        try:
            reached = _ends(s, index, parents, indices,
                            _Window(0, 0, 0, 1, ''), threads)
        except _NotStatic:
            reached = None
        if reached is None or reached[1] + width <= end:
            continue
        b, value, each = scratch(), s.target[0], []
        elem, attrs = ScalarType(value.type.base), s.attrs
        if width > 1:
            # Each number's read is as wide as a number, and claims nothing.
            attrs = tuple((k, width_of(elem, base) if k == 'width' else v)
                          for k, v in attrs if k != 'align')
        for n in range(width):
            at = b.op('add', INDEX, index, n, hint='a') if n else index
            at = b.op('min', INDEX, at, end - 1, hint='a')
            each.append(value if width == 1 else b.value(
                elem, hint='data', uniform=value.uniformity,
                layout=value.layout))
            b.emit(replace(s, target=(each[n],), args=(base, at),
                           attrs=attrs))
        if width > 1:
            b.emit(Stmt(Op.PACK, (value,), tuple(each)))
        stopped[id(s)] = b.finish()
    return _rebuild(body, stopped) if stopped else body


def _operator_ends(stmts, extents: Mapping[str, int]) -> Dict[int, int]:
    """How many numbers are behind each binding of an operator, by value:
    what `extents` says by its name -- and for a pointer chosen among
    bindings, a merged run's member through its table, the least any of them
    has."""
    out: Dict[int, int] = {}
    for s, _ in stmts:
        if len(s.target) != 1 or not isinstance(s.target[0].type, BufferType):
            continue
        members = [out.get(a.id) for a in s.args if isinstance(a, Value)
                   and isinstance(a.type, BufferType)]
        if None not in members:
            end = (min(members) if members
                   else extents.get(s.attr('extern')))
            if end is not None:
                out[s.target[0].id] = end
    return out


#: The statements around one, each with the number of the region it is in.
_Parents = Tuple[Tuple[Stmt, int], ...]


def _with_parents(body: Sequence[Stmt]) -> List[Tuple[Stmt, _Parents]]:
    out: List[Tuple[Stmt, _Parents]] = []

    def go(stmts, parents):
        for s in stmts:
            out.append((s, parents))
            for n, r in enumerate(s.regions):
                go(r.body, parents + ((s, n),))
    go(body, ())
    return out


def _windows(stmts, arenas, unit: int) -> Dict[int, _Window]:
    out: Dict[int, _Window] = {}
    for s, _ in stmts:
        if (s.op != Op.ALLOC or s.attr('arena') not in arenas
                or s.attr('offset') is None):
            continue
        value, offset = s.target[0], s.attr('offset')
        if isinstance(offset, str):
            # `base + ({0}) * size`, a stage of a ring (`allocate._offset_of`).
            base, _, step = offset.partition(' + ({0}) * ')
            offset = int(base) + (s.attr('stages') - 1) * int(step)
        else:
            base = offset
        start, stride = arenas[s.attr('arena')]
        elem = getattr(value.type.elem, 'base', value.type.elem)
        out[value.id] = _Window((start + int(base)) * unit,
                                (start + int(offset)) * unit, stride * unit,
                                elem.size(), value.hint or str(value))
    return out


def _read(s: Stmt, windows: Mapping[int, _Window]) -> Optional[Value]:
    """The buffer in shared memory that `s` reads, None where it reads none."""
    if s.op in (Op.ALLOC, Op.MARK) or s.regions:
        return None
    return next((a.base for a in s.accesses
                 if a.kind & Effect.READ and a.space == MemSpace.SHARED
                 and isinstance(a.base, Value) and a.base.id in windows), None)


def _lanes(value) -> int:
    """How many of the lanes of a vector `value` has a number for."""
    axes = getattr(getattr(value, 'layout', None), 'axes', ())
    return math.prod(axis.block for axis in axes)


def _trips(loop: Stmt) -> Optional[range]:
    if loop.op != Op.FOR:
        return None
    lo, hi, step = loop.loop_bounds
    if all(isinstance(x, numbers.Integral) for x in (lo, hi, step)) and step:
        return range(int(lo), int(hi), int(step))
    return None


def _counters(stmts) -> Dict[int, Optional[Tuple[int, int]]]:
    """The least and the greatest number of each loop's counter whose trips
    are known: what `_interval` starts from."""
    known: Dict[int, Optional[Tuple[int, int]]] = {}
    for s, _ in stmts:
        trips = _trips(s)
        if trips:
            known[s.induction.id] = (min(trips[0], trips[-1]),
                                     max(trips[0], trips[-1]))
    return known


def _interval(x, indices: _Addresses, threads: Mapping[str, int],
              known) -> Optional[Tuple[int, int]]:
    """The least and the greatest `x` can be with no condition asked, None
    where that takes more than sums and products.  `known` has the counters
    of the loops, and what was asked before."""
    if isinstance(x, numbers.Integral):
        return int(x), int(x)
    if not isinstance(x, Value):
        return None
    if x.id in known:
        return known[x.id]

    def of(operand):
        return _interval(operand, indices, threads, known)
    out, s = None, indices._defs.get(x.id)
    table = indices.table(x)
    if s is None:
        pass
    elif table is not None:
        out = int(min(table)), int(max(table))
    elif s.op == Op.CONST:
        out = of(s.attr('value'))
    elif s.op == 'select':
        arms = [of(a) for a in s.args[1:]]
        if None not in arms:
            out = min(a[0] for a in arms), max(a[1] for a in arms)
    elif s.op in ('add', 'sub', 'mul', 'min', 'max'):
        a, b = (of(v) for v in s.args)
        if a is not None and b is not None:
            corners = [_BIN[s.op](p, q) for p in a for q in b]
            out = min(corners), max(corners)
    elif s.op == 'rem':
        a, b = (of(v) for v in s.args)
        if a is not None and b is not None and a[0] >= 0 and b[0] == b[1] > 0:
            out = 0, min(a[1], b[0] - 1)
    elif s.op == Op.CALL and not s.args:
        try:
            axis, = indices.leaves(x)
            out = 0, threads[axis] - 1
        except (_NotStatic, ValueError, KeyError):
            pass
    known[x.id] = out
    return out


def _ends(s: Stmt, index, parents: _Parents, indices: _Addresses,
          window: _Window, threads: Mapping[str, int]
          ) -> Optional[Tuple[int, int]]:
    """Where the nearest and the farthest element start that `s` reads at
    `index` of `window`, in bytes, over the lanes, the multiplications and
    the trips that reach it; None where none does.  A condition that cannot
    be read holds nothing back."""
    leaves = indices.leaves(index)
    loops = {p.induction.id: _trips(p) for p, _ in parents if _trips(p)}
    conditions = [(p.cond, not arm) for p, arm in parents if p.op == Op.IF]
    if s.predicate is not None:
        conditions.append((s.predicate, True))
    asked = []
    for condition, met in conditions:
        try:
            of = indices.leaves(condition)
        except _NotStatic:
            continue
        if all(isinstance(leaf, str) or leaf in loops for leaf in of):
            asked.append((condition, met))
            leaves = leaves | of
    # Under the explicit vector a transfer says which of its lanes it fills
    # (`Symbol._valid_access`).
    lanes = tuple(range(s.attr('head') or 0,
                        min(s.attr('valid') or threads['x'], threads['x']))
                  if 'x' in leaves else (0,))

    def each(operand, env, memo, fixed):
        out = indices.evaluate_lanes(operand, env, lanes, memo, fixed)
        return out if isinstance(out, tuple) else (out,) * len(lanes)
    out = None
    for env in indices.domain(leaves - {'x'}, loops):
        memo, fixed = {}, {}
        held = [[bool(v) == met for v in each(condition, env, memo, fixed)]
                for condition, met in asked]
        reached = [i for i, *here in zip(each(index, env, memo, fixed), *held)
                   if all(here)]
        if reached:
            near = (window.first + env.get('y', 0) * window.stride
                    + min(reached) * window.size)
            far = (window.start
                   + env.get('y', threads['y'] - 1) * window.stride
                   + max(reached) * window.size)
            out = ((near, far) if out is None
                   else (min(out[0], near), max(out[1], far)))
    return out

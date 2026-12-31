# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: what one arm of a selection alone needs, under its condition.

`x = c ? a : b` finds both arms computed.  Where what forms one of them is
dear -- an exponential, two roots -- and serves nothing else, the selection
becomes a branch that forms it for the lanes which take it::

    u = exp(v)
    a = u * w                     if (c) { u = exp(v); a = u * w; x = a; }
    x = c ? a : b         =>      else { x = b; }

A wave none of whose lanes takes the arm passes it over.  It pays in a loop
that each lane leaves for itself (`Stmt.each_lane`): the step a Newton
iteration takes where its own leads out of the bounds is one that few points
take in few of the trips, and a warp would form it in every one.  A wave of
which some lanes take each arm computes what it computed before, and the
branch.  On GH200 the slip rate of a rate-and-state fault takes .73 to .82 of
the time so (orders 3 to 7, Vista 1292681).

What goes under the condition is what a list holds ahead of the selection
that computes on the lane's own registers and nothing else, and whose every
reader goes with it: values, and what a register image declared in the same
list is written with.  It is computed where the selection stands, so that no
register it reads may be written in between but by what goes too.  Raw text
may name a value or an image without saying so: what it names stays, and what
says nothing of what it touches keeps every image ahead of it.

A loop of one trip is written out first, where that leaves a list with a
selection to look at: what computes on a column a lane holds alone stands in
one (`elementwise`).
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from tensorforge.common.basic_types import Datatype
from tensorforge.common.operation import Operation

from .ahead import counted
from .block_reads import is_comment
from .core import (Effect, MemSpace, Op, Region, Stmt, Value,
                   collect_accesses, collect_effect, deep_uses, replace,
                   walk_stmts)
from .passes import substitute

#: What a function takes in instructions of a lane, in single precision and
#: in a wider type: what the vendors' libraries take on their usual path.
WEIGHTS: Dict[Operation, Tuple[int, int]] = {
    **dict.fromkeys((Operation.DIV, Operation.RCP, Operation.SQRT,
                     Operation.RSQRT), (8, 16)),
    **dict.fromkeys((
        Operation.MOD, Operation.POW, Operation.EXP, Operation.EXPM1,
        Operation.LOG, Operation.LOG1P, Operation.CBRT, Operation.RCBRT,
        Operation.SIN, Operation.COS, Operation.TAN, Operation.ASIN,
        Operation.ACOS, Operation.ATAN, Operation.SINH, Operation.COSH,
        Operation.TANH, Operation.ASINH, Operation.ACOSH, Operation.ATANH,
        Operation.ERF, Operation.GAMMA), (16, 32)),
}

#: From which weight on an arm gets a branch: an exponential, two roots.  The
#: branch and the place where the lanes meet again take three to four.  What
#: is one instruction has no weight: the arms of a lane's choice among the
#: entries of an operator are a dozen of them, and no branch.
LEAST = 16

_IDENTIFIER = re.compile(r'\b[A-Za-z_]\w*\b')

#: What computes on values and on the lane's registers.
_COMPUTES = Op.ARITH | {Op.CONST, Op.MATH, Op.FUNCTION, Op.PACK, Op.EXTRACT,
                        Op.SLICE, Op.INSERT, Op.LOAD, Op.STORE, Op.ALLOC,
                        Op.FOR, Op.YIELD}


def branch_arms(body: Tuple[Stmt, ...], *, least: int = LEAST,
                report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with the arms that weigh `least` or more under their
    selection's condition (see the module).  `report` collects them."""
    flat = walk_stmts(body)
    if (not any(x.op == 'select' for x in flat)
            or sum(map(_weight, body)) < least):
        return body
    return _Arms(flat, least, report).stmts(tuple(body))


def weight(s: Stmt) -> int:
    """What the function that `s` itself calls takes, in instructions of a
    lane, or zero; nothing of what is in its regions (`_weight`)."""
    if not s.target:
        return 0
    if s.op == Op.FUNCTION:
        # Somebody's own, and as dear as one of those for all that is known.
        return LEAST
    base = getattr(s.target[0].type, 'base', None)
    fn = s.attr('fn') if s.op == Op.MATH else (
        Operation.DIV if s.op in ('div', 'rem') and base in (
            Datatype.F16, Datatype.BF16, Datatype.F32, Datatype.F64) else None)
    return WEIGHTS.get(fn, (0, 0))[base is not None and base.size() > 4]


def _weight(s: Stmt) -> int:
    """What `s` and everything in it take, a loop once for each of its trips
    where these are counted."""
    trips = 1
    if s.op == Op.FOR and counted(s):
        lo, hi, step = s.loop_bounds
        trips = len(range(lo, hi, step))
    return weight(s) + trips * sum(_weight(x) for r in s.regions
                                   for x in r.body)


class _List:
    """Who reads what in a list of statements, by their places in it.
    `named` is what the body's raw text names."""

    def __init__(self, stmts: Tuple[Stmt, ...], named: Set[str]):
        #: Value -> the statements that read it, themselves or inside, and
        #: of a register image those that write it as well.
        self.readers: Dict[int, List[int]] = {}
        #: The register images each statement reads and writes; None where it
        #: says nothing of what it touches.
        self.reads: List[Optional[FrozenSet[int]]] = []
        self.writes: List[Optional[FrozenSet[int]]] = []
        #: Image -> where the list declares it, but for one that raw text
        #: names: that may stand behind the selection.
        self.declared: Dict[int, int] = {}
        for i, s in enumerate(stmts):
            accesses = collect_accesses((s,))
            # An access may name its image by a symbol, which is no value
            # that the statement uses.
            for v in {*deep_uses(s), *(a.base.id for a in accesses
                                       if a.space is MemSpace.REGISTER
                                       and isinstance(a.base, Value))}:
                self.readers.setdefault(v, []).append(i)
            if (s.op == Op.ALLOC
                    and s.target[0].type.space is MemSpace.REGISTER
                    and not named & {str(s.target[0]),
                                     str(s.attr('extern'))}):
                self.declared[s.target[0].id] = i
            unsaid = (collect_effect((s,)) & Effect.UNKNOWN
                      and not accesses) or any(
                a.space is MemSpace.UNKNOWN or a.space is MemSpace.REGISTER
                and not isinstance(a.base, Value) for a in accesses)
            for kinds, held in ((Effect.READ | Effect.ATOMIC, self.reads),
                                (Effect.WRITE | Effect.ATOMIC, self.writes)):
                held.append(None if unsaid else frozenset(
                    a.base.id for a in accesses
                    if a.space is MemSpace.REGISTER and a.kind & kinds))


class _Arms:
    """`branch_arms` over a body whose statements are `flat`."""

    def __init__(self, flat, least: int, report: Optional[List[str]]):
        self.least = least
        self.report = report
        #: What the body's raw text names, which a comment does not.
        self.named: Set[str] = set()
        for x in flat:
            if x.op in Op.RAW and x.text and not is_comment(x):
                self.named.update(_IDENTIFIER.findall(x.text))

    def stmts(self, xs: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        """The list `xs`, and those inside, with their branches."""
        flat = self._written_out(xs)
        new = self._list(flat)
        if new is flat:
            # None: the loops of one trip stay as they are.
            new = xs
        out, changed = [], new is not xs
        for s in new:
            if s.regions:
                bodies = [self.stmts(tuple(r.body)) for r in s.regions]
                if any(b is not r.body for b, r in zip(bodies, s.regions)):
                    s = replace(s, regions=tuple(
                        replace(r, body=b)
                        for b, r in zip(bodies, s.regions)))
                    changed = True
            out.append(s)
        return tuple(out) if changed else xs

    def _written_out(self, xs: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        """`xs` with the loops of one trip written out that hold a selection
        or compute on register images, their counter its one number."""
        out: List[Stmt] = []
        for s in xs:
            if not self._once(s):
                out.append(s)
                continue
            region = s.regions[0]
            trip = tuple(x for x in region.body if not x.is_terminator)
            out.extend(self._written_out(substitute(
                trip, {region.args[0].id: s.loop_bounds[0]})))
        return tuple(out) if len(out) != len(xs) or any(
            a is not b for a, b in zip(out, xs)) else xs

    def _once(self, s: Stmt) -> bool:
        if s.op != Op.FOR or s.target or s.attr('rolled') or not counted(s):
            return False
        region = s.regions[0]
        lo, hi, step = s.loop_bounds
        return (lo + step >= hi and len(region.args) == 1
                and str(region.args[0]) not in self.named
                and str(s.attr('extern')) not in self.named
                and not region.yielded
                and all(x.op in _COMPUTES for x in walk_stmts(region.body)))

    def _list(self, xs: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        """`xs` with its own selections' branches, the last of them first:
        what an arm holds may be a selection of its own, and is looked at
        where it has gone to (`stmts`)."""
        if not any(s.op == 'select' for s in xs):
            return xs
        facts, at = _List(xs, self.named), len(xs)
        while at:
            at -= 1
            s = xs[at]
            if s.op != 'select' or s.predicate is not None:
                continue
            arms = [self._serving(xs, facts, at, n) for n in (1, 2)]
            weights = [sum(_weight(xs[j]) for j in arm) for arm in arms]
            if max(weights) < self.least:
                continue
            gone = set().union(*arms)
            branch = Stmt(
                op=Op.IF, target=s.target, args=(s.args[0],),
                regions=tuple(Region(body=(
                    *(xs[j] for j in sorted(arm)),
                    Stmt(op=Op.YIELD, args=(s.args[n],), pure=False,
                         movable=False)))
                    for n, arm in zip((1, 2), arms)),
                pure=False, movable=False)
            if self.report is not None:
                self.report.append(f'arms: {s.target[0]} branches, '
                                   f'{weights[0]} and {weights[1]}')
            kept = tuple(x for j, x in enumerate(xs[:at]) if j not in gone)
            xs, at = (*kept, branch, *xs[at + 1:]), len(kept)
            facts = _List(xs, self.named)
        return xs

    def _serving(self, xs, facts: _List, at: int, n: int) -> Set[int]:
        """The statements ahead of the selection at `at` that serve its arm
        `n` alone, by their places: from the last to the first, each one all
        of whose readers go."""
        arm, others = xs[at].args[n], [
            x.id for k, x in enumerate(xs[at].args)
            if k != n and isinstance(x, Value)]
        gone: Set[int] = set()
        if not isinstance(arm, Value) or arm.id in others:
            return gone
        for j in range(at - 1, -1, -1):
            s = xs[j]
            if self._goes(s, facts, j, at, gone, arm):
                gone.add(j)
        return gone

    def _goes(self, s: Stmt, facts: _List, j: int, at: int, gone: Set[int],
              arm: Value) -> bool:
        """Does the statement at `j` go with those of `gone`?"""
        reads, writes = facts.reads[j], facts.writes[j]
        if reads is None or writes is None:
            return False
        # What it defines is read by what goes, and by nothing else: an image
        # by nothing behind it, on this trip or, were it declared ahead of
        # the list, on another.
        served = False
        for v in s.target:
            for i in facts.readers.get(v.id, ()):
                if i not in gone and not (i == at and v.id == arm.id):
                    return False
                served = True
        for image in writes:
            behind = [i for i in facts.readers.get(image, ()) if i > j]
            if image not in facts.declared or any(
                    i not in gone for i in behind):
                return False
            served = served or bool(behind)
        if not served or not self._computes(s):
            return False
        # What it reads is what it was, where the selection stands.
        return not (reads or writes) or not any(
            facts.writes[i] is None or facts.writes[i] & reads
            for i in range(j + 1, at) if i not in gone)

    def _computes(self, s: Stmt) -> bool:
        """Is `s` a computation on the lane's registers and nothing else,
        none of whose values raw text names?"""
        for x in walk_stmts((s,)):
            if x.op not in _COMPUTES or any(
                    a.space is not MemSpace.REGISTER for a in x.accesses):
                return False
            if x.op == Op.ALLOC and (
                    x.target[0].type.space is not MemSpace.REGISTER
                    or str(x.attr('extern')) in self.named):
                return False
            if any(str(v) in self.named for v in x.target):
                return False
            if x.op == Op.FOR and not counted(x):
                return False
        return True


__all__ = ['LEAST', 'WEIGHTS', 'branch_arms', 'weight']

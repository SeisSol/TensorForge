# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: which lanes of a value anything reads.

A value of a body is a number in every lane, and most of what reads it reads
its own lane's: arithmetic, a store into the lane's registers and the load
that takes it back.  A cross-lane primitive does not.  A broadcast gives
every lane of a block what one lane of the block holds, and an FMA under a
DPP control multiplies with what one lane of every row holds
(`tensorforge_device/hip.h`, `cuda.h`).  What a lane no read reaches holds
changes nothing the body keeps: it may hold what a load gives it there, or
what a register holds there instead.

`Demand.lanes` follows the uses of a value (`flow.Flow`): through
arithmetic, which reads the lanes its result is read in; through a store
into registers, to the loads that read what it wrote (`Flow.readers`), lane
by lane -- a promise that it wrote zeros (`IRBuilder.promise_zero`) reads
them; through the primitives of `_READS`, to the lane each takes, and
through SYCL's broadcasts under SPMD (`_sycl`), which read one lane of the
work-item's block, or of its sub-group.  Anything else -- a store to memory,
an address, a condition, a call or a text it does not know, a value text may
name -- reads every lane.
"""

from __future__ import annotations

import functools
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import engines
from .core import MemSpace, Op, Stmt, Value
from .flow import Flow

#: The primitives whose lanes are known: the callee, the operand the map is
#: about, whether the map is one of the result's lanes (rather than of every
#: lane the call runs for: an FMA in place), and, from the callee's numbers,
#: the block the map repeats over and the lane of the block that lane `p` of
#: it reads.  Each row is run on `harness.wavesim` by
#: `tests/pir/test_demand.py`.
_READS: Tuple[Tuple[re.Pattern, int, bool,
                    Callable[..., Tuple[int, Callable[[int], int]]]], ...] = (
    # `broadcast<Block, Subblock, Lane>(v)`: lane `Lane * Subblock + p %
    # Subblock` of its block.
    (re.compile(r'tensorforge::broadcast<\s*(\d+)\s*,\s*(\d+)\s*,'
                r'\s*(\d+)\s*>$'), 0, True,
     lambda block, sub, lane: (block, lambda p: lane * sub + p % sub)),
    # `fmacdppN<Row>(c, a, b)`, `c += a * b` with `a` from lane `Row` of
    # every row of `N`; `fmadpp16`, the same in another instruction.
    (re.compile(r'tensorforge::fmac?dpp(4|8|16)<\s*(\d+)\s*>$'), 1, False,
     lambda width, row: (width, lambda p: row)),
    # `movdpp16<Row>(v)`: lane `Row` of every row of sixteen.
    (re.compile(r'tensorforge::movdpp16(?:Kept)?<\s*(\d+)\s*>$'), 0, True,
     lambda row: (16, lambda p: row)),
)

#: A primitive of `_READS` as the text of an expression of its one operand.
_SPELLED = re.compile(r'(tensorforge::\w+<[^<>]*>)\(\{0\}\)$')

#: SYCL's broadcasts under SPMD, as `SyclLexic.broadcast` spells them: lane
#: `lane` of the work-item's block of `Block` -- one `group_broadcast` per
#: block and a select (`split_broadcast<Block, Size>`), or `select_from_group`
#: at the block's base -- and `group_broadcast` from a lane of the sub-group,
#: whose size the text does not name (`Demand.sub_group`).
_SYCL_BLOCK = (
    re.compile(r'tensorforge::split_broadcast<\s*(\d+)\s*,\s*\d+\s*>'
               r'\(item\.get_sub_group\(\), \{0\}, (\d+)\)$'),
    re.compile(r'sycl::select_from_group\(item\.get_sub_group\(\), \{0\}, '
               r'\(item\.get_sub_group\(\)\.get_local_linear_id\(\) / (\d+)\)'
               r' \* \1 \+ \((\d+)\)\)$'),
)
_SYCL_GROUP = re.compile(
    r'sycl::group_broadcast\(item\.get_sub_group\(\), \{0\}, (\d+)\)$')

#: Arithmetic every lane does on its own: what reads a lane of the result
#: reads that lane of every operand.
_LOCAL = Op.ARITH | {Op.MATH}

#: How deep the uses are followed before every lane counts as read.
_DEPTH = 32


@functools.lru_cache(maxsize=None)
def lane_map(callee: str) -> Optional[Tuple[int, bool, int,
                                            Callable[[int], int]]]:
    """`(operand, of_result, block, lane)` for a primitive of `_READS`: lane
    `p` of a block of `block` reads lane `lane(p)` of the block of operand
    `operand` -- `p` a lane of the result where `of_result`, any lane the
    call runs for otherwise.  None for any other callee.  Kept per callee:
    a body names a handful, and every use of every value asks."""
    for pattern, operand, of_result, make in _READS:
        m = pattern.match(callee or '')
        if m:
            block, lane = make(*(int(g) for g in m.groups()))
            return operand, of_result, block, lane
    return None


class Demand:
    """The lanes of the values of a flow's body that anything reads (see
    the module).  Asked of a value at an execution of what computes it."""

    def __init__(self, flow: Flow, sub_group: Optional[int] = None):
        self.flow = flow
        #: The lanes of the sub-group a SYCL kernel states, where it states
        #: one (`Target.sub_group_width`): what a `group_broadcast` reads a
        #: lane of.  None elsewhere, and there such a read reads every lane.
        self.sub_group = sub_group
        self._memo: Dict[Tuple, int] = {}
        self._open: Set[Tuple] = set()
        #: The executions of a statement grouped by their hops (`_by_hops`).
        self._grouped: Dict[Tuple, Any] = {}
        #: The hops an `env` names in their order, the `env` and `(loop,
        #: hop)` each, by its id: what runs in one trip shares it
        #: (`flow.Inst.env`).
        self._hops: Dict[int, Tuple[Dict[int, int], Tuple]] = {}

    def lanes(self, v: Value, env: Dict[int, int], depth: int = 0) -> int:
        """The lanes of `v` anything reads, where `env` holds the hops of
        the counted loops around what computes it: a mask over the flow's
        lanes."""
        full = self.flow.full
        hops = self._hops.get(id(env))
        if hops is None:
            hops = self._hops[id(env)] = (env, tuple(sorted(env.items())))
        key = (v.id, hops[1])
        got = self._memo.get(key)
        if got is not None:
            return got
        if key in self._open or depth > _DEPTH:
            return full
        self._open.add(key)
        try:
            out = self._lanes(v, env, depth)
        finally:
            self._open.discard(key)
        self._memo[key] = out
        return out

    def _lanes(self, v: Value, env: Dict[int, int], depth: int) -> int:
        flow = self.flow
        full = flow.full
        d = flow.defs.get(v.id)
        accumulator = d is not None and d.op == Op.DECLARE
        if (d is None or d.attr('extern') is not None
                or (d.attr('escapes') and not accumulator)):
            # An argument of a region, or a value text may name.
            return full
        out = 0
        for u in flow.uses.get(v.id, ()):
            if u.op == 'select' and len(u.args) == 3 and len(u.target) == 1:
                out |= self._selected(u, v, env, depth)
            elif u.op in _LOCAL and len(u.target) == 1:
                out |= self.lanes(u.target[0], env, depth + 1)
            elif u.op == Op.STORE:
                out |= self._stored(u, v, env, depth)
            elif u.op == Op.CALL and accumulator and self._adds_into(u, v):
                # An FMA in place reads the lanes it writes: what reads the
                # accumulator later reads them.
                continue
            elif u.op == Op.CALL:
                out |= self._called(u, v, env, depth, u.attr('callee'))
            elif u.op == Op.RELAYOUT:
                # The lanes its strategy's call reads, as the call it
                # replaced read them (`engines.relayout_callee`).
                out |= self._called(u, v, env, depth,
                                    engines.relayout_callee(u))
            elif u.op == Op.RAWEXPR and u.attr('crosslane'):
                # The same primitives, spelled as text around the operand,
                # and SYCL's broadcasts.
                m = _SPELLED.match(u.text or '')
                if m is not None:
                    out |= self._called(u, v, env, depth, m.group(1))
                else:
                    known = self._sycl(u.text or '')
                    if known is None:
                        return full
                    out |= self._mapped(u, v, env, depth, known)
            else:
                return full
            if out == full:
                return full
        return out

    def _selected(self, u: Stmt, v: Value, env, depth: int) -> int:
        """What reads lanes of `v` through `u`, a select: an arm in the
        lanes the condition picks it in, where the condition is a function
        of the lane (`Flow._static`); the condition, and an arm under any
        other condition, in every lane the result is read in."""
        flow = self.flow
        wanted = self.lanes(u.target[0], env, depth + 1)
        cond, yes, no = u.args
        if not wanted or cond is v or not flow._static(cond, env):
            return wanted
        where = flow._lanes_where(cond, env, flow.full)
        return ((wanted & where if yes is v else 0)
                | (wanted & ~where if no is v else 0))

    def _stored(self, u: Stmt, v: Value, env, depth: int) -> int:
        """What reads lanes of `v` through `u`, a store of it: into
        registers, the loads that read what it wrote, lane by lane; into
        memory, the lanes the store runs for -- under a guard of the lanes,
        or a predicate, those it holds for (`Inst.mask`)."""
        flow = self.flow
        full = flow.full
        if (len(u.accesses) == 1
                and u.accesses[0].space is not MemSpace.REGISTER
                and len(u.args) >= 2 and u.args[1] is v
                and not any(a is v for a in u.args[2:]) and u.args[0] is not v
                and u.predicate is not v
                and getattr(v.type, 'length', None) is None):
            out = 0
            found = False
            for n in self._executions(u, env):
                found = True
                out |= flow.insts[n].mask
            return out if found else full
        if (len(u.accesses) != 1
                or u.accesses[0].space is not MemSpace.REGISTER
                or len(u.args) < 2 or u.args[1] is not v
                or any(a is v for a in u.args[2:]) or u.args[0] is v
                or getattr(v.type, 'length', None) is not None
                or id(u) in flow.opaque):
            return full
        out = 0
        found = False
        for n in self._executions(u, env):
            found = True
            for r, m in flow.readers.get(n, ()):
                x = flow.insts[r].stmt
                if x.op == Op.MARK:
                    # A promise of a zero in those lanes: what is stored
                    # there has to be one.
                    out |= m
                    continue
                if (x.op != Op.LOAD or len(x.target) != 1 or len(x.accesses) != 1
                        or x.accesses[0].space is not MemSpace.REGISTER):
                    # Anything but a load back: an access the flow cannot
                    # place, which reads every element it may reach.
                    return full
                out |= self.lanes(x.target[0], flow.insts[r].env(),
                                  depth + 1) & m
                if out == full:
                    return full
        return out if found else full

    def _called(self, u: Stmt, v: Value, env, depth: int,
                callee: Optional[str]) -> int:
        """What reads lanes of `v` through `u`, a call of `callee` it is an
        operand of."""
        known = lane_map(callee)
        if known is None:
            return self.flow.full
        return self._mapped(u, v, env, depth, known)

    def _sycl(self, text: str):
        """The lane map (`lane_map`) of a SYCL broadcast spelled `text`, or
        None: lane `p` of a block reads lane `lane` of it, and a plain
        `group_broadcast`'s block is the sub-group (`sub_group`)."""
        for pattern in _SYCL_BLOCK:
            m = pattern.match(text)
            if m:
                block, lane = int(m.group(1)), int(m.group(2))
                break
        else:
            m = _SYCL_GROUP.match(text)
            if m is None or self.sub_group is None:
                return None
            block, lane = self.sub_group, int(m.group(1))
        if not 0 <= lane < block:
            return None
        return 0, True, block, lambda p, lane=lane: lane

    def _mapped(self, u: Stmt, v: Value, env, depth: int, known) -> int:
        """What reads lanes of `v` through `u`, a primitive of the lane map
        `known` (`lane_map`) it is an operand of."""
        flow = self.flow
        full = flow.full
        operand, of_result, block, lane = known
        if (sum(1 for a in u.args if a is v) != 1 or u.predicate is v
                or flow.threads % block):
            return full
        if not of_result and len(u.args) == 3 and u.args[2] is v:
            # The operand an FMA in place multiplies its lane with.
            return self._accumulated(u, env, depth)
        if len(u.args) <= operand or u.args[operand] is not v:
            return full
        if of_result:
            if len(u.target) != 1:
                return full
            wanted = self.lanes(u.target[0], env, depth + 1)
        else:
            wanted = self._accumulated(u, env, depth)
        out = 0
        for p in range(flow.threads):
            if wanted >> p & 1:
                out |= 1 << (p - p % block + lane(p % block))
        return out & full

    def _accumulated(self, u: Stmt, env, depth: int) -> int:
        """The lanes of the accumulator `u`, an FMA in place, adds into that
        anything reads later."""
        acc = u.args[0] if u.args else None
        d = self.flow.defs.get(acc.id) if isinstance(acc, Value) else None
        if d is None or d.op != Op.DECLARE:
            return self.flow.full
        return self.lanes(acc, env, depth + 1)

    @staticmethod
    def _adds_into(u: Stmt, v: Value) -> bool:
        """Is `u` an FMA in place of `_READS` whose accumulator is `v`, and
        nothing else of it?"""
        known = lane_map(u.attr('callee'))
        return (known is not None and not known[1] and len(u.args) == 3
                and u.args[0] is v and u.args[1] is not v
                and u.args[2] is not v and u.predicate is not v)

    def _executions(self, u: Stmt, env: Dict[int, int]) -> Sequence[int]:
        """The executions of `u` at the hops `env` names: those whose hops
        agree with `env` on every loop both name.

        Asked once per use and hop, of stores that run hundreds of times
        inside the unrolled loops of a time derivative, so the executions are
        grouped once per statement and set of loops (`_by_hops`) and looked
        up rather than filtered anew on every question."""
        flow = self.flow
        if not env:
            return flow.executions(u)
        index = self._by_hops(u, tuple(sorted(env)))
        if index is None:
            return [n for n in flow.executions(u)
                    if all(flow.insts[n].env().get(k, x) == x
                           for k, x in env.items())]
        named, groups = index
        return groups.get(tuple(env[k] for k in named), ())

    def _by_hops(self, u: Stmt, keys: Tuple[int, ...]):
        """`(loops, {their hops: executions})` over the executions of `u`:
        the loops of `keys` every execution names -- one that none names
        leaves every execution in.  None where some executions name a loop
        of `keys` and others do not, for which no grouping is exact."""
        memo = self._grouped
        got = memo.get((id(u), keys), memo)
        if got is not memo:
            return got
        flow = self.flow
        execs = flow.executions(u)
        envs = [flow.insts[n].env() for n in execs]
        named: List[int] = []
        out = None
        for k in keys:
            has = sum(1 for e in envs if k in e)
            if has == len(envs):
                named.append(k)
            elif has:
                break
        else:
            groups: Dict[Tuple, List[int]] = {}
            for n, e in zip(execs, envs):
                groups.setdefault(tuple(e[k] for k in named), []).append(n)
            out = (tuple(named), groups)
        memo[(id(u), keys)] = out
        return out

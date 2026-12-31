# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Pseudo-IR: a loop whose index picks what a trip does, written out.

An operand that memory holds by its nonzeros is read at the index of a loop
by asking which of them the trip is at, where no address reaches them all
(`Symbol.encode_values`)::

    for (i = 0; i < 2; ++i) {
      if (i == 0) x = m[lane];
      else        x = 0;                          r[0] = m[lane];
      if (i == 1) y = m[3 + lane];          =>    r[1] = m[3 + lane];
      else        y = x;
      r[i] = y;
    }

Which way a trip takes through that is known.  A compiler that unrolls the
loop finds it out; Intel's leaves the loop one once it is long enough, with a
branch for every nonzero in every trip and the image it fills in memory.  And
where the lanes that fill it are not all of them, it sends the others on past
the loop, and the first broadcast behind it reads what the lanes in the loop
have yet to load: SeisSol's tractions of a fault face came out wrong by that
on the Max 1550, with the driver's compiler and with IGC 2.42.6
(`Options.write_out_picks`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .blocks import _ARITH, _DECIDES, _Body, write_out
from .core import Op, Stmt, Value, walk_stmts


def write_out_picks(body: Tuple[Stmt, ...], scratch, *,
                    report: Optional[List[str]] = None) -> Tuple[Stmt, ...]:
    """`body` with every loop of counted trips written out that holds a
    branch on nothing but its index, each trip with the arm it takes
    (`blocks.write_out`).  `scratch` makes the builder of what that adds,
    `report` collects the loops."""
    while any(s.op == Op.IF for s in walk_stmts(body)):
        seen = _Body(body, explicit_simd=False, carried=True)
        plan = {n for n, loop in seen.loops.items()
                if _picks(loop, seen.consts) and seen.trips(n)[0] is not None}
        if not plan:
            break
        if report is not None:
            report.extend(
                f'picks: wrote out the {len(seen.trips(n)[0])} trips of '
                f'%{seen.loops[n].induction}' for n in sorted(plan))
        body = write_out(body, plan, scratch, dict(seen.consts), arms=True)
        # With the index of that loop a number, one inside it may pick by
        # its own alone what it picked by the two.
    return body


def _picks(loop: Stmt, known: Dict[int, int]) -> bool:
    """Whether `loop` holds a branch that its index and numbers decide."""
    follows = {loop.induction.id}
    for s in walk_stmts(loop.regions[0].body):
        if s.op == Op.IF:
            if isinstance(s.cond, Value) and s.cond.id in follows:
                return True
        elif (s.op in _ARITH | _DECIDES and s.predicate is None
              and all(x.id in follows or x.id in known
                      if isinstance(x, Value) else isinstance(x, int)
                      for x in s.args)
              and any(isinstance(x, Value) and x.id in follows
                      for x in s.args)):
            follows.add(s.target[0].id)
    return False

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Phases of a chained section each of which computes its output from the one
ahead as that one does its own, over fewer rows (`Series`): the orders of
SeisSol's predictor.  In its modal basis, sorted by polynomial degree, a
derivative takes a row from rows of a higher degree alone, and the operators
of an order are the first columns of those of the order ahead.

What such a phase does is then the beginning of what the first one does, and
the slot form has that once, in a loop whose trips leave it where their
operand ends (`multi_element.slots`)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

from tensorforge.plan.element_group.lanes import Lanes
from tensorforge.plan.element_group.model import (Cones, GroupSection, Kind,
                                                  Phase)


class Part(NamedTuple):
    """The contraction indices from `low` up to `high` of a series' walk: how
    many of its trips, from the first one on, take them, and the rows of the
    output they add to."""

    low: int
    high: int
    trips: int
    rows: Tuple[int, ...]


@dataclass(frozen=True)
class Series:
    """A run of phases of a chained section (`GroupSection.phases`), from the
    number `first` on, that are the trips of one loop."""

    first: int
    #: The walk of the first phase, cut where a later one ends.
    parts: Tuple[Part, ...]
    #: The rows of a trip's operand that a later one than the first reads:
    #: the lanes hold them in registers from one trip to the next.
    rows: Tuple[int, ...]
    #: The most numbers a lane holds at once of the operand and of the output:
    #: of a row that no index reads any more once one adds to it, one.
    held: int
    #: The tensor of the element that the first phase reads.
    operand: object = field(compare=False)

    @property
    def trips(self) -> int:
        return self.parts[0].trips

    @property
    def phases(self) -> range:
        """The numbers of its phases."""
        return range(self.first, self.first + self.trips)


class _Walk(NamedTuple):
    """How a phase computes its output: at each contraction index the entry
    that each mixing step gives a lane, times the operators' numbers there."""

    #: The tensor of the element whose columns the steps mix, the output, and
    #: the rows of it that the phase writes.
    operand: object
    output: object
    rows: Tuple[int, int]
    #: What the phases of a series have in common, whatever rows they have:
    #: the lanes' layout and shuffles, the small operands and the windows.
    shape: tuple
    #: By contraction index the numbers, `(product, row, number)`, and of the
    #: mixing steps they multiply the products that have that row, `(step,
    #: product)`.
    at: Dict[int, Tuple[tuple, tuple]]


def _walk(section: GroupSection, phase: Phase, plan: Optional[Lanes]
          ) -> Optional[_Walk]:
    """The walk of a phase that mixes the columns of one tensor of the element
    and sums operators times that into an output it assigns, or None: any
    other phase, and one that some elements or lanes alone go through or that
    takes its rows a few at a time."""
    if (not phase.main or plan is None or plan.part or plan.first is not None
            or any(step.when or step.shift or not step.assigns
                   for step in phase.main)):
        return None
    *mixing, last = phase.main
    cones = Cones(section.phase_section(phase))
    place = {id(step): n for n, step in enumerate(mixing)}
    mixes = [p for step in mixing for p in step.products]
    operands = {id(p.first.tensor): p.first.tensor for p in mixes}
    if (last.kind is not Kind.OPERATOR or last.dest.is_tmp
            or len(operands) != 1
            or any(step.kind is not Kind.MIXING for step in mixing)
            or any(p.scalar is not None for p in (*mixes, *last.products))
            or any(cones.source(p) is not None for p in mixes)
            or any(id(cones.source(p)) not in place for p in last.products)):
        return None
    shape = (plan.mapping, plan.exchange, last.cols,
             tuple(tuple((id(p.second.tensor), p.depth, p.cols)
                         for p in step.products) for step in mixing),
             tuple((place[id(cones.source(p))], p.cols)
                   for p in last.products))
    at: Dict[int, list] = {}
    for n, p in enumerate(last.products):
        for i, numbers in sorted(cones.nonzeros[id(p)].items()):
            for k, number in numbers:
                at.setdefault(k, []).append((n, i, number))
    taken = [place[id(cones.source(p))] for p in last.products]
    return _Walk(next(iter(operands.values())), last.dest, plan.ranges[0],
                 shape, {k: (tuple(at[k]), tuple(
                     (m, n) for m in sorted({taken[n] for n, _, _ in at[k]})
                     for n, p in enumerate(mixing[m].products)
                     if p.rows[0] <= k < p.rows[1])) for k in sorted(at)})


def _goes_on(walk: _Walk, after: _Walk) -> bool:
    """Whether `after` computes from the output of `walk` what `walk` does
    from its operand, as far as that has rows, and reads none that `walk`
    leaves as it was."""
    end = max(after.at, default=-1) + 1
    return (bool(after.at) and after.operand is walk.output
            and after.shape == walk.shape
            and walk.rows[0] <= min(after.at) and end <= walk.rows[1]
            and after.at == {k: here for k, here in walk.at.items()
                             if k < end})


def series_of(section: GroupSection, plans: Sequence[Optional[Lanes]]
              ) -> Optional[Series]:
    """The longest series among the phases of a chained section, `plans` one
    for each (`Lanes.phases`), or None where no two of them are one.  Nothing
    but the phase that computes it writes the output that the next one
    reads."""
    walks = [_walk(section, phase, plan)
             for phase, plan in zip(section.phases(), plans)]
    writers = Counter(id(step.dest) for step in section.steps)

    def goes_on(n):
        return (None not in walks[n - 1:n + 1]
                and writers[id(walks[n - 1].output)] == 1
                and _goes_on(*walks[n - 1:n + 1]))
    runs, first = [], 0
    for n in range(1, len(walks) + 1):
        if n == len(walks) or not goes_on(n):
            runs.append((n - first, -first))
            first = n
    count, first = max(runs, default=(0, 0))
    if count < 2:
        return None
    run = walks[-first:-first + count]
    ends = [max(walk.at) + 1 for walk in run]
    at = run[0].at
    parts = []
    for end in sorted(set(ends)):
        low = parts[-1].high if parts else 0
        parts.append(Part(low, end, sum(each >= end for each in ends), tuple(
            sorted({i for k in range(low, end) if k in at
                    for _, i, _ in at[k][0]}))))
    rows = tuple(k for k in at if k < ends[1])
    held, begun = 0, set()
    for k in at:
        begun.update(i for _, i, _ in at[k][0])
        held = max(held, len(begun) + sum(row >= k for row in rows))
    return Series(-first, tuple(parts), rows, held, run[0].operand)

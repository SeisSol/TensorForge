# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The order the phases of a section run in, where some elements leave out
outputs.

Such a section has a phase for each output, in the order the caller's list has
them: SeisSol's predictor of order 6 with all that a cell hands to its faces
has 59.  What a phase computes and no memory holds lies in registers until the
last phase that reads it (`slots.slot_carry`): the traces of the four faces of
the time integral, 21 rows each, over all other outputs, where the
displacements that read them came last.  So a phase runs as soon as what it
reads is there (`in_order`), and those under one condition one behind the
other, for which a warp asks once.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Sequence, Set, Tuple

from tensorforge.plan.element_group.model import GroupSection, Step, condition


def in_order(section: GroupSection) -> Tuple[Step, ...]:
    """The steps of `section`, some of them under conditions, by its phases
    in the order they are to run.

    Of the phases that wait for no other the next is one under the condition
    that the one before ends with; of several, that which reads what was
    computed last; of those, the first of the caller's list."""
    phases = section.phases()
    steps = [(*phase.main, *phase.scales) for phase in phases]
    ahead = _ahead(steps)
    reads = [{id(t) for s in mine for t in s.reads()} for mine in steps]
    writes = [{id(s.dest) for s in mine} for mine in steps]
    place: Dict[int, int] = {}
    order: List[int] = []
    left = list(range(len(steps)))
    if not phases[0].main:
        # Copies of what no step writes (`GroupSection.phases`).
        order.append(left.pop(0))
        place[0] = 0
    while left:
        last = _asks(steps[order[-1]][-1]) if order else None

        def rank(n):
            latest = max((place[m] for m in ahead[n]
                          if writes[m] & reads[n]), default=-1)
            return _asks(steps[n][0]) != last, -latest, n
        best = min((n for n in left if ahead[n] <= place.keys()), key=rank)
        place[best] = len(order)
        order.append(best)
        left.remove(best)
    return tuple(step for n in order for step in steps[n])


def _asks(step: Step) -> FrozenSet:
    return condition(step.when)


def _ahead(steps: Sequence[Tuple[Step, ...]]) -> List[Set[int]]:
    """By phase, those ahead of it in the list that it has to stay behind: that
    write what it reads or writes, or read what it writes."""
    out: List[Set[int]] = []
    reads: List[Set[int]] = []
    writes: List[Set[int]] = []
    for mine in steps:
        taken = {id(t) for s in mine for t in s.reads()}
        given = {id(s.dest) for s in mine}
        out.append({m for m in range(len(reads))
                    if writes[m] & (taken | given) or reads[m] & given})
        reads.append(taken)
        writes.append(given)
    return out


def under_conditions(section: GroupSection) -> Set[int]:
    """The `id`s of the tensors that an element reaches by a pointer of its
    own and that no step without a condition reads or writes: their pointers
    are read where a condition holds, not for every element of the batch."""
    always, some = set(), set()
    for step in section.steps:
        for tensor in (*step.reads(), step.dest):
            (some if step.when else always).add(id(tensor))
    pointed = {id(t) for step in section.steps
               for t in (*step.reads(), step.dest)
               if not t.is_tmp and t.addressing is not None
               and t.addressing.kind.by_pointer()}
    return (some - always) & pointed

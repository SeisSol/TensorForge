# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a section does for each member of a family under a condition of its
own -- what a cell hands to each of its four faces -- in phases that differ in
the member alone: written once (`written_once`), for the first.

SeisSol's predictor with all that a cell hands to its faces has 59 phases at
order 6, 52 of them for one face or another.  One behind the other they are
17,200 instructions, of which the cache of an SM holds 8,192: a warp that ran
those of some faces waited in 28 % of its samples for the next instruction,
and in 1 % where the kernel had one face alone (RTX 3080, 65,536 cells).  In a
loop over the members that an element takes part in they are there once, 7,280
instructions in all, and the elements of a warp go through different members at
the same time: 25 instead of 44 ns a cell where most hand on something, 23 the
same kernel written by hand (RTX A5000), and no slower at order 4, where the
cache holds both.

Two phases differ in the member alone (`_like`) where they are the same steps
with the same numbers, but for

* the condition, each its own;
* tensors of the member's own, laid out alike: where its results go, or an
  operand that it alone has.  The loop chooses their pointers;
* the rows that its operators read of a tensor all members read: a face's
  trace is taken from other modes of the cell than the next one's, by the same
  numbers.  The loop chooses among the values of the rows, or where it reads
  them (`slots._take_turns`)."""

from __future__ import annotations

import copy
import dataclasses
from collections import Counter
from typing import (Dict, Iterator, List, NamedTuple, Optional, Sequence, Set,
                    Tuple)

from tensorforge.common.matrix.keys import operand_key
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan.element_group.model import (
    Alike, Flag, GroupSection, Kind, Product, Step, _covers, _range, _union,
    condition, operator_nonzeros, unstored)
from tensorforge.plan.element_group.reading import (
    LOWERING, _cut, _section, known_number)

#: The members a number of 32 bits has a bit for, its sign left out.
MEMBERS = 31


class Unit(NamedTuple):
    """What a section does under one condition, each step so that it reads
    nothing but what the elements or the unit have (`_alone`)."""

    when: Tuple[Flag, ...]
    #: The numbers in the section's list of the steps that it stands for.
    at: Tuple[int, ...]
    steps: Tuple[Step, ...]
    #: By step, the tensors of the elements that it reads and writes, each
    #: with the number of the step that did so in the section's list.
    reads: Tuple[Tuple[Tuple[object, int], ...], ...]
    writes: Tuple[Tuple[object, int], ...]


class Family(NamedTuple):
    """Units that are alike but for the member (`_like`)."""

    units: Tuple[Unit, ...]
    #: As `Alike.own` and `Alike.rows`.
    own: Dict[int, Tuple[object, ...]]
    rows: Dict[int, Dict[int, Tuple[int, ...]]]

    def of(self, members: Sequence[int]) -> 'Family':
        """The family of those `members` alone, a number each."""
        first = members[0]
        own = {id(each[first]): tuple(each[m] for m in members)
               for each in self.own.values()}
        return Family(tuple(self.units[m] for m in members), own, {
            t: {rows[first]: tuple(rows[m] for m in members)
                for rows in mine.values()} for t, mine in self.rows.items()})

    def once(self, first: int = 0, end: int = 0) -> Alike:
        """The first member's steps, from `first` up to `end`, for all."""
        return Alike(first, end, tuple(unit.when for unit in self.units),
                     self.own, self.rows)


def written_once(section: GroupSection, context) -> Iterator[GroupSection]:
    """`section` in the ways that the slot form tries, one after the other:
    with the phases of its families there for the first member of each
    (`GroupSection.alike`), then without those whose members read the most of
    what they share, and so on, and last as it is.  That alone without
    `Options.slot_alike`, and where there is no family."""
    taken: List[List[Family]] = []
    once = None
    if (context.get_user_options().slot_alike and section.flags
            and not (section.by_rows or section.alike)):
        for families in _clusters(section):
            found = _reduced(section, [*taken, families])
            if found is not None:
                taken.append(families)
                once = found
    while taken:
        if once is not None:
            yield once
        read = [max(sum(map(len, family.rows.values()))
                    for family in families) for families in taken]
        del taken[read.index(max(read))]
        once = _reduced(section, taken) if taken else None
    yield section


# -- what is alike ------------------------------------------------------------


def _clusters(section: GroupSection) -> List[List[Family]]:
    """The section's families, those together that write one member's tensors:
    a cell's traces handed to a face, and those added to it."""
    clusters: List[List[Family]] = []
    for family in _told_apart(_families(section)):
        mine = {id(t) for members in family.own.values() for t in members}
        joined = [family]
        apart = []
        for cluster in clusters:
            if any(id(t) in mine for each in cluster
                   for members in each.own.values() for t in members):
                joined = cluster + joined
            else:
                apart.append(cluster)
        clusters = apart + [joined]
    return [cluster for cluster in clusters if _of_one_mind(cluster)]


def _told_apart(families: Sequence[Family]) -> List[Family]:
    """`families` with each in as many as others tell its members apart into.
    A face's trace goes to the neighbor and into a buffer by the same steps,
    eight units for four faces; and those that add to the four buffers say
    which four of them are one family."""
    roles: Dict[int, Set[Tuple[int, int]]] = {}
    for n, family in enumerate(families):
        for role, members in family.own.items():
            for tensor in members:
                roles.setdefault(id(tensor), set()).add((n, role))
    out = []
    for n, family in enumerate(families):
        parts: Dict[Tuple, List[int]] = {}
        for m in range(len(family.units)):
            parts.setdefault(tuple(
                frozenset(each for each in roles[id(members[m])]
                          if each[0] != n)
                for members in family.own.values()), []).append(m)
        out += [part for part in map(family.of, parts.values())
                if len(part.units) > 1]
    return out


def _of_one_mind(families: Sequence[Family]) -> bool:
    """Whether a tensor of a member's own stands for the same members' in each
    of `families`.  Then what the first member's phases have to do with one
    another, in the section that has them alone, holds for every member's: who
    reads what another family wrote."""
    whose: Dict[int, Tuple[int, ...]] = {}
    for family in families:
        for members in family.own.values():
            ids = tuple(map(id, members))
            if any(whose.setdefault(t, ids) != ids for t in ids):
                return False
    return True


def _families(section: GroupSection) -> List[Family]:
    """The units of `section` that are alike, two or more of them each."""
    found: List[List[Tuple[Unit, tuple]]] = []
    for unit in _units(section):
        for members in found:
            like = (_like(members[0][0], unit)
                    if len(members) < MEMBERS else None)
            if like is None or any(
                    like[0].keys() != own.keys() or like[1].keys()
                    != rows.keys() for _, (own, rows) in members[1:]):
                continue
            members.append((unit, like))
            break
        else:
            found.append([(unit, ({}, {}))])
    families = []
    for members in found:
        if len(members) < 2:
            continue
        others = [like for _, like in members[1:]]
        families.append(Family(
            tuple(unit for unit, _ in members),
            {t: (first, *(like[0][t][1] for like in others))
             for t, (first, _) in others[0][0].items()},
            {t: {row: (row, *(like[1][t][row] for like in others))
                 for row in rows}
             for t, rows in others[0][1].items()}))
    return families


def _units(section: GroupSection) -> List[Unit]:
    """What `section` does under each condition, in the order of their first
    steps, but for what is not on its own (`_alone`)."""
    under: Dict[object, List[int]] = {}
    for n, step in enumerate(section.steps):
        if step.when:
            under.setdefault(condition(step.when), []).append(n)
    orders = _at_hand(section)
    units = [_alone(section, numbers, orders) for numbers in under.values()]
    return [unit for unit in units if unit is not None]


def _at_hand(section: GroupSection) -> Dict[int, Tuple[int, Product]]:
    """The orders that nothing stores and that one operator takes out of a
    tensor of the elements for every one of them -- the trace of a face that
    several outputs are made of --, by the `id`, the step's number and its
    product.  What a unit reads of one it can compute."""
    writers = Counter(id(step.dest) for step in section.steps)
    out = {}
    for n, step in enumerate(section.steps):
        p = step.products[0]
        if (unstored(step.dest) and writers[id(step.dest)] == 1
                and len(step.products) == 1 and p.kind is Kind.OPERATOR
                and not (p.add or p.when or p.shift) and p.scalar is None
                and not p.second.tensor.is_tmp and not any(
                    any(sub.offset) for sub in (p.first, p.second, p.dest))):
            out[id(step.dest)] = n, p
    return out


def _alone(section: GroupSection, numbers: Sequence[int],
           orders: Dict[int, Tuple[int, Product]]) -> Optional[Unit]:
    """The steps `numbers` of `section`, those under one condition, as a unit:
    what they read of an order that others read as well (`orders`) computed
    where they read it.  A copy of one is the operator's product itself.  None
    where they read an intermediate that they have not computed, or part of an
    order that is more than was computed."""
    steps: List[Step] = []
    reads, writes = [], []
    mine: Set[int] = set()
    for n in numbers:
        step = section.steps[n]
        products, taken = [], []
        local: Dict[int, list] = {}
        for p in step.products:
            read = p.second if p.kind is Kind.OPERATOR else p.first
            if p.kind is Kind.MIXING:
                taken.append((p.second.tensor, n))
            if id(read.tensor) not in orders:
                if not read.tensor.is_tmp:
                    taken.append((read.tensor, n))
                elif id(read.tensor) not in mine:
                    return None
                products.append(p)
                continue
            then, source = orders[id(read.tensor)]
            rows, cols = _range(read, 0), _range(read, 1)
            if any(read.offset) or not (_covers(source.rows, rows)
                                        and _covers(source.cols, cols)):
                return None
            taken.append((source.second.tensor, then))
            if p.kind is Kind.SCALE:
                products.append(Product(
                    p.descr, Kind.OPERATOR, _cut(source.first, 0, rows),
                    _cut(source.second, 1, cols), p.dest, p.add, p.second,
                    p.when, p.shift))
                continue
            local.setdefault(id(read.tensor), [source]).append(cols)
            here = SubTensor(_of_the_unit(read.tensor), read.bbox,
                             read.offset, read.sliced)
            products.append(dataclasses.replace(p, **{
                'second' if p.kind is Kind.OPERATOR else 'first': here}))
        for source, *spans in local.values():
            cols = _union(spans)
            dest = SubTensor(
                _of_the_unit(source.dest.tensor), source.dest.bbox,
                source.dest.offset, source.dest.sliced)
            steps.append(Step((dataclasses.replace(
                source, second=_cut(source.second, 1, cols),
                dest=_cut(dest, 1, cols), when=step.when),),
                LOWERING[Kind.OPERATOR]))
            reads.append(())
            writes.append((steps[-1].dest, n))
        steps.append(Step(tuple(products), LOWERING[products[0].kind]))
        mine.add(id(step.dest))
        reads.append(tuple(taken))
        writes.append((step.dest, n))
    return Unit(section.steps[numbers[0]].when, tuple(numbers), tuple(steps),
                tuple(reads), tuple(writes))


def _of_the_unit(order):
    """The intermediate that a unit computes for what it reads of `order`: one
    for all classifications of a description, as `model._stand_in`."""
    if 'within' not in vars(order):
        here = copy.copy(order)
        here.is_tmp, here.unstored = True, False
        order.within = here
    return order.within


def _like(first: Unit, other: Unit) -> Optional[Tuple[
        Dict[int, Tuple[object, object]], Dict[int, Dict[int, int]]]]:
    """How `other` differs from `first` where that is the member alone: the
    tensors that stand for its own ones, by the `id`, each with the other's,
    and the rows for those that it reads of the tensors both read.  None where
    more is different."""
    if len(first.steps) != len(other.steps) or any(
            a.kind is not b.kind or len(a.products) != len(b.products)
            for a, b in zip(first.steps, other.steps)):
        return None
    pairs: Dict[int, Tuple[object, object]] = {}
    back: Dict[int, int] = {}

    def same(a, b, axes=(0, 1)) -> bool:
        s, t = a.tensor, b.tensor
        return (pairs.setdefault(id(s), (s, t))[1] is t
                and back.setdefault(id(t), id(s)) == id(s)
                and all(_range(a, n) == _range(b, n) for n in axes)
                and tuple(a.offset) == tuple(b.offset)
                and a.sliced == b.sliced)

    #: By tensor what each of its rows is multiplied by, (number of the
    #: product, row of the result, number), and the rows that have to be the
    #: same ones: those that are mixed or copied.
    taken: Tuple[Dict, Dict] = {}, {}
    fixed: Dict[int, Set[int]] = {}
    products = [(p, q) for a, b in zip(first.steps, other.steps)
                for p, q in zip(a.products, b.products)]
    for p, q in products:
        if (p.add, p.shift) != (q.add, q.shift) or (
                _factor(p.scalar) != _factor(q.scalar)
                or not same(p.dest, q.dest)
                or p.dest.tensor is q.dest.tensor
                and not p.dest.tensor.is_tmp):
            return None
        if p.kind is Kind.OPERATOR:
            if (not same(p.second, q.second, axes=(1,))
                    or not (p.first.tensor.has_values()
                            and q.first.tensor.has_values())):
                return None
            continue
        if (not same(p.first, q.first)
                or p.kind is Kind.SCALE
                and _factor(p.second) != _factor(q.second)
                or p.kind is Kind.MIXING and not same(p.second, q.second)):
            return None
        fixed.setdefault(id(p.first.tensor), set()).update(
            range(*_range(p.first, 0)))
    for s, t in pairs.values():
        if s is not t and (_layout(s) != _layout(t) or unstored(s)):
            return None
    for n, (p, q) in enumerate(products):
        if p.kind is not Kind.OPERATOR:
            continue
        for each, into in zip((p, q), taken):
            rows = into.setdefault(id(p.second.tensor), {})
            for i, entries in operator_nonzeros(each).items():
                for k, value in entries:
                    rows.setdefault(k, []).append((n, i, value))
    rows: Dict[int, Dict[int, int]] = {}
    for tensor, mine in taken[0].items():
        s, t = pairs[tensor]
        moved = s is t and not s.is_tmp
        held = fixed.get(tensor, ())

        def listed(by_row):
            return sorted((sorted(uses), k if k in held or not moved else -1,
                           k) for k, uses in by_row.items())
        a, b = listed(mine), listed(taken[1][tensor])
        if [each[:2] for each in a] != [each[:2] for each in b]:
            return None
        if moved:
            rows[tensor] = {x[2]: y[2] for x, y in zip(a, b)}
    for tensor, mine in fixed.items():
        s, t = pairs[tensor]
        if s is t and not s.is_tmp:
            rows.setdefault(tensor, {}).update((i, i) for i in mine)
    return {key: (s, t) for key, (s, t) in pairs.items()
            if s is not t and not s.is_tmp}, rows


def _factor(view):
    """What tells one factor from another: its number, where the description
    has that, else which it is."""
    if view is None:
        return None
    if view.tensor.has_values():
        return known_number(view)
    return id(view.tensor), tuple(view.offset)


def _layout(tensor) -> Tuple:
    """All that the code for one tensor takes from what is known of it."""
    return (operand_key(tensor), tensor.direction, tensor.start_alignment,
            tensor.padded, tensor.optional, tensor.is_tmp, unstored(tensor),
            getattr(tensor, 'assigned', False), tensor.selection is None
            or id(tensor.selection))


# -- the section without what is there again ----------------------------------


def _reduced(section: GroupSection, clusters: Sequence[Sequence[Family]]
             ) -> Optional[GroupSection]:
    """`section` with the steps of each family of `clusters` there for its
    first member, at the place of the last one's last: None where an element
    would find another value than in `section` then, where the phases of a
    family are not one behind the other, or where another step touches a tensor
    of a member's own."""
    families = [family for cluster in clusters for family in cluster]
    whose = {n: family for family in families for unit in family.units
             for n in unit.at}
    last = {id(family): max(n for unit in family.units for n in unit.at)
            for family in families}
    #: Each step that is left with the number it has in the section's list,
    #: None for those of a family.
    left: List[Tuple[Step, Optional[int]]] = []
    for n, step in enumerate(section.steps):
        family = whose.get(n)
        if family is None:
            left.append((step, n))
        elif n == last[id(family)]:
            left += [(each, None) for each in family.units[0].steps]
    # What the units compute for themselves nobody else may read any more.
    orders = _at_hand(section)
    while True:
        read = {id(t) for step, _ in left for t in step.reads()}
        kept = [(step, n) for step, n in left
                if id(step.dest) not in orders or id(step.dest) in read]
        if len(kept) == len(left):
            break
        left = kept
    owned = {id(t) for family in families for members in family.own.values()
             for t in members}
    if any(id(t) in owned for step, n in left if n is not None
           for t in (step.dest, *step.reads())):
        return None
    once = _in_order(_section(tuple(step for step, _ in left),
                              section.dtype))
    if once is None:
        return None
    place = {id(step): n for n, step in enumerate(once.steps)}
    alike = []
    for family in families:
        mine = [place[id(step)] for step in family.units[0].steps]
        first, end = min(mine), max(mine) + 1
        inside = {id(step) for step in once.steps[first:end]}
        if end - first != len(mine) or any(
                len({id(step) in inside for step in (
                    *phase.main, *phase.scales)}) > 1
                for phase in once.phases()):
            return None
        alike.append(family.once(first, end))
    if not _same_values(section, families, left, place):
        return None
    return dataclasses.replace(once, alike=tuple(
        sorted(alike, key=lambda each: each.first)))


def _in_order(section: GroupSection) -> Optional[GroupSection]:
    """`section` with its steps in the order its phases run them, or None where
    they would run in another one then."""
    def run(of):
        return tuple(step for phase in of.phases()
                     for step in (*phase.main, *phase.scales))
    steps = run(section)
    out = _section(steps, section.dtype)
    return out if list(map(id, run(out))) == list(map(id, steps)) else None


def _same_values(section: GroupSection, families: Sequence[Family],
                 left: Sequence[Tuple[Step, Optional[int]]],
                 place: Dict[int, int]) -> bool:
    """Whether each step reads in the reduced section what it does in
    `section`: of two that touch one tensor of the elements, one of them to
    write it, the same comes first.  `left`: the steps that no family has, with
    their numbers in `section`; `place`: the numbers in the reduced one.  An
    element goes through a family's members in an order of its own: no two of
    them may write one tensor."""
    #: By tensor the times it is touched: before, after, and whether it is
    #: written.
    touched: Dict[int, List[Tuple[int, tuple, bool]]] = {}

    def note(tensor, before, after, written):
        if not tensor.is_tmp:
            touched.setdefault(id(tensor), []).append((before, after, written))
    for step, n in left:
        if n is None:
            continue
        now = place[id(step)], 0
        for tensor in step.reads():
            note(tensor, n, now, False)
        note(step.dest, n, now, True)
    for family in families:
        numbers = [place[id(step)] for step in family.units[0].steps]
        for unit in family.units:
            for number, reads, (dest, n) in zip(numbers, unit.reads,
                                                unit.writes):
                now = min(numbers), number
                for tensor, then in reads:
                    note(tensor, then, now, False)
                note(dest, n, now, True)
    for times in touched.values():
        for a, (before, after, written) in enumerate(times):
            for before_, after_, written_ in times[:a]:
                if (written or written_) and before != before_ and (
                        (before < before_) != (after < after_)
                        or after == after_):
                    return False
    return True

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The phases that a section has once for all members of a family
(`element_group.Alike`): each element of the warp goes through them for one
member it takes part in after the other, whichever another element is at.

Which one a lane is at is a number of its own with one bit of the members'
set (`_Turns.at`).  By it the lane chooses what the member has for itself: of
the rows that it read ahead of the loop those that the member's operators
take, or which rows it reads (`element_group.SlotPass.sought`), and among the
pointers of the family's tensors the member's (`ptr_manip.GetChosenPtr`)."""

from __future__ import annotations

import functools
from typing import Dict, Tuple, Union

from tensorforge.backend.pir.core import BOOL, INDEX
from tensorforge.common.basic_types import Datatype

#: What a member takes of several things: the number of one, or a question --
#: a set of members, a bit each -- with what those take that are in it and
#: what the others do.
Choice = Union[int, Tuple[int, 'Choice', 'Choice']]


@functools.lru_cache(maxsize=None)
def choice(things: Tuple[int, ...]) -> Choice:
    """How to choose by the member, where member `m` takes `things[m]`: with a
    question less than there are things.  The questions are the same for many
    choices: first whether a digit of the member's number is set, then whether
    one of two is, last whether it is one of those that take one thing."""
    members = range(len(things))
    digits = [sum(1 << m for m in members if m >> n & 1)
              for n in range((len(things) - 1).bit_length())]
    asked = digits + [a ^ b for n, a in enumerate(digits)
                      for b in digits[:n]]

    def among(those):
        sets: Dict[int, int] = {}
        for m in those:
            sets[things[m]] = sets.get(things[m], 0) | 1 << m
        if len(sets) == 1:
            return things[those[0]]
        question = next(
            ask for ask in (*asked, *sets.values())
            if len({mine & ask == mine for mine in sets.values()}) == 2
            and all(mine & ask in (0, mine) for mine in sets.values()))
        return (question, among([m for m in those if question >> m & 1]),
                among([m for m in those if not question >> m & 1]))
    return among(tuple(members))


class _Turns:
    """The members of `alike` that the elements of a warp are at; `tensors`
    those that the section's steps read, `sought` the `id`s of those whose
    rows a lane reads for the member at hand."""

    def __init__(self, builder, alike, tensors, sought=frozenset()):
        self.builder = builder
        self.alike = alike
        self.tensors = {id(tensor): tensor for tensor in tensors}
        self.sought = sought
        #: By member the bit that stands for it in the sets.
        self.bits = list(range(len(alike.whens)))
        #: The values of the rows that some member reads of the tensors that
        #: all do, by the tensor's `id` and the row; and those that the one at
        #: hand does of those `sought`, by the first member's row.
        self.held: Dict[tuple, object] = {}
        self.found: Dict[tuple, object] = {}
        #: The bit of the member that the lane's element is at, zero where it
        #: has been through all of its own; and eight times its number.
        self.at = self.place = None

    def wanted(self, trip):
        """The members that the lane's element takes part in, a bit each."""
        b = self.builder
        flags = [when[0] for when in self.alike.whens]
        first, bits = flags[0], [flag.bit for flag in flags]
        if (first.view.tensor.datatype is Datatype.I32
                and all(len(when) == 1 and flag.bit is not None
                        and not flag.negated
                        and flag.view.tensor is first.view.tensor
                        and flag.view.offset == first.view.offset
                        for when, flag in zip(self.alike.whens, flags))
                and max(bits) < 31):
            # Bits of one number: they stay where they are.
            self.bits = bits
            out = b.op('bitand', INDEX, trip.flag(first),
                       self.set(range(len(bits))), hint='left')
            return out if trip.mask is None else b.op(
                'select', INDEX, trip.mask, out, 0, hint='left')
        out = None
        for bit, when in zip(self.bits, self.alike.whens):
            mine = b.op('select', INDEX, trip.asked(when), 1 << bit, 0,
                        hint='left')
            out = mine if out is None else b.op('bitor', INDEX, out, mine,
                                                hint='left')
        return out

    def read(self, trip) -> None:
        """Every row that some member reads, ahead of the loop, but for those
        `sought`: a member that an element is at behind another then finds it
        whatever has been written into the warp's shared memory since."""
        trip.cols, trip.slot = [trip.column], 0
        for t in self.alike.rows:
            if t in self.sought:
                continue
            rows = sorted(self.alike.united(t))
            trip.tiles, trip.reading = {}, set(rows)
            for row in rows:
                self.held[t, row] = trip.own(self.tensors[t], row,
                                             trip.column)
        trip.tiles, trip.reading, trip.covers = {}, None, {}

    def begin(self, left) -> None:
        """The first of the members that the lane's element has `left`."""
        b = self.builder
        self.at = b.op('bitand', INDEX, left, b.op('neg', INDEX, left),
                       hint='at')

    def has(self, tensor) -> bool:
        return id(tensor) in self.alike.rows

    def take(self, trip, tensor, row):
        """What stands for `row` of the lane's column of `tensor`, one that
        all members read, for the member that its element is at."""
        rows = self.alike.rows[id(tensor)][row]
        if id(tensor) not in self.sought:
            return self.chosen(rows, trip.fp, lambda of: self.held[
                id(tensor), of])
        key = id(tensor), row
        if key not in self.found:
            self.found[key] = trip.read(
                tensor, self.number(rows), trip.narrowed(tensor, trip.column))
        return self.found[key]

    def chosen(self, things, type_, value):
        """The `value` of the one of `things`, by member, that belongs to the
        one at hand: a select for each question (`choice`)."""
        def among(of):
            if not isinstance(of, tuple):
                return value(of)
            question, yes, no = of
            return self.builder.op('select', type_, self.is_one_of(question),
                                   among(yes), among(no), hint='e')
        return among(choice(tuple(things)))

    def number(self, numbers):
        """The one of `numbers`, by member, that belongs to the one at hand:
        out of one word where that has room for them all, a byte each."""
        b = self.builder
        if len(set(numbers)) == 1:
            return numbers[0]
        if len(numbers) > 4 or max(numbers) > 255:
            return self.chosen(numbers, INDEX, lambda n: n)
        if self.place is None:
            self.place = self.chosen(range(0, 8 * len(numbers), 8), INDEX,
                                     lambda n: n)
        word = sum(n << 8 * m for m, n in enumerate(numbers))
        return b.op('bitand', INDEX, b.op(
            'shr', INDEX, word - (word >> 31 << 32), self.place, hint='r'),
            255, hint='r')

    def set(self, members) -> int:
        """`members`, a number each, as a set."""
        return sum(1 << self.bits[m] for m in members)

    def is_one_of(self, members: int):
        """Whether the member at hand is one of `members`, a bit each."""
        b = self.builder
        those = self.set(m for m in range(len(self.bits)) if members >> m & 1)
        return b.op('ne', BOOL, b.op('bitand', INDEX, self.at, those,
                                     hint='s'), 0, hint='s')

    def spelled(self, texts) -> Tuple[str, tuple]:
        """The one of `texts`, by member, that belongs to the one at hand, as
        an expression with places for the values it takes, and those."""
        args = []

        def chosen(of):
            if not isinstance(of, tuple):
                return texts[of]
            question, yes, no = of
            args.append(self.is_one_of(question))
            place = f'{{{len(args) - 1}}}'
            return f'({place} ? {chosen(yes)} : {chosen(no)})'
        return chosen(choice(tuple(range(len(texts))))), tuple(args)

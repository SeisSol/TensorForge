# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: what a nest written out asks for again, written again.

A reduction written out reads the same cell of an operand once for every
output, and it reads and writes the same cell of its image once for every
step.  Each time the symbol works out the same answer -- how the image lies on
the lanes, how the operand is packed and permuted, the address -- and hands
the builder the same statements, but for the numbers of their results.

`Repeats` keeps the statements the first of these times added and writes
copies of them from then on, without asking the symbol.  The body is the same
either way, every statement in its place and every value under its number, so
nothing behind the builder can tell.  What goes is the work of arriving at it.

Building the same thing once more adds what the first time added, less the
arithmetic the builder shares (`IRBuilder._shared`) -- the lane's index, a
column's address -- for as long as

* it finds that arithmetic: the scope the first time ran in is open, and no
  loop has been opened since, whose body would have to be told of it
  (`IRBuilder._carry`);
* nothing it goes by has changed: no value was written in place, no part of
  the body was taken back, and nothing outside the body was noted
  (`IRBuilder._epoch`).

Where that no longer holds, the next time is a first one again.  And what was
added is kept only where a copy of it says the same: accesses and arithmetic,
over its own values and over those that are the same each time
(`Repeats._keep`).  Where the first time adds something else, like the choice
among a stack's pointers, which is declared once and kept by the operand
(`Symbol.stacked_binding`), the second is looked at; what neither tells is
built every time.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional

from .core import Op, Stmt, Value

#: Arithmetic the builder shares: a second one over the same operands is the
#: first (`IRBuilder.op`, `IRBuilder.call`).
_SHARED = Op.ARITH | {Op.CALL}

#: What a copy may be made of: accesses and arithmetic, which say all they do
#: in their operands and attributes.  A declaration, a guard or a loop, or a
#: statement of raw text, is a new one every time it is built.
_COPIED = _SHARED | {Op.LOAD, Op.STORE, Op.RAWEXPR, Op.PACK, Op.EXTRACT}

#: The place among a copy's values of the one it is given.
_GIVEN = -1


class _Made:
    """One thing asked for: where and when it was built, and what a copy of
    it is written from."""

    __slots__ = ('scope', 'epoch', 'tries', 'steps', 'result', 'place',
                 'given')

    def __init__(self, scope, epoch: int):
        self.scope = scope
        self.epoch = epoch
        #: How often it was built to learn what a copy of it is.
        self.tries = 0
        #: Its statements, once that is known (`Repeats._keep`).
        self.steps = None
        #: What it gives: its value at `place`, or `result`, which is the same
        #: each time.
        self.result: Optional[Value] = None
        self.place: Optional[int] = None
        #: What is said of the value it is given, besides its number.
        self.given = None


def _said(value: Value):
    """What a build may go by in a value it is given: all but its number."""
    return value.type, value.uniformity, value.layout, value.quals


def _named(x) -> Iterator[Value]:
    """The values an attribute names."""
    if isinstance(x, Value):
        yield x
    elif isinstance(x, tuple):
        for y in x:
            yield from _named(y)


class Repeats:
    """What one nest asks `writer` for again and again (the module says how).

    ``again(key, build)`` is what ``build()`` gives, its statements added to
    the body.  ``key`` names it among everything asked of this object, and
    has to tell apart whatever the build goes by that the builder does not
    see: the operand, its indices, how wide the body is.  None names nothing,
    and is built every time.  ``given`` is the one value the build reads that
    is another each time -- what a store writes.
    """

    def __init__(self, writer):
        self._writer = writer
        self._made: Dict[Any, _Made] = {}

    def __call__(self, key, build: Callable[[], Optional[Value]],
                 given: Optional[Value] = None) -> Optional[Value]:
        if key is None:
            return build()
        writer = self._writer
        made = self._made.get(key)
        if made is None or not self._stands(made):
            made = self._made[key] = _Made(writer._stack[-1], writer._epoch)
        if made.steps is None:
            return (self._keep(made, build, given) if made.tries < 2
                    else build())
        if given is not None and _said(given) != made.given:
            return build()
        values: List[Value] = []
        for (op, targets, args, own, predicate, pure, movable, effect,
             accesses, text, attrs) in made.steps:
            if own:
                args = list(args)
                for at, place in own:
                    args[at] = given if place == _GIVEN else values[place]
                args = tuple(args)
            target = tuple([writer.value(*said) for said in targets])
            values += target
            writer.emit(Stmt(op, target, args, (), predicate, pure, movable,
                             effect, accesses, text, attrs))
        return made.result if made.place is None else values[made.place]

    def _stands(self, made: _Made) -> bool:
        """Whether building it here finds what there was when `made` was."""
        writer = self._writer
        if made.epoch != writer._epoch:
            return False
        for scope in reversed(writer._stack):
            if scope is made.scope:
                return True
            if scope.loop:
                return False
        return False

    def _keep(self, made: _Made, build, given: Optional[Value]):
        """What `build()` gives, and what it added kept in `made` where a copy
        of it is what the next time would add."""
        writer = self._writer
        made.tries += 1
        scope = made.scope = writer._stack[-1]
        start, last = len(scope.body), writer.last_number()
        tags = writer._next_transfer
        out = build()
        added = scope.body[start:]
        if (writer._next_transfer != tags
                or [t.id for s in added for t in s.target]
                != list(range(last + 1, writer.last_number() + 1))):
            # It opened a transfer, which is another one each time, or took a
            # number that no statement of it shows.
            return out
        shared = set()
        for value, at in reversed(scope.avail.values()):
            if at <= start:
                break
            shared.add(value.id)
        # The shared arithmetic of this time, which the next one finds.
        found = set()
        # What came behind the value it is given may have been computed from
        # that, and is another one each time as well.
        newest = last if given is None else given.id - 1

        def same(x) -> bool:
            """Whether `x` is the same each time."""
            return (not isinstance(x, Value) or x.id <= newest
                    or x.id in found)

        # Where a copy has the others: their places among its values.
        places = {} if given is None else {given.id: _GIVEN}
        names = [] if given is None else [str(given)]
        kept, count = [], 0
        for s in added:
            if (len(s.target) == 1 and s.target[0].id in shared
                    and all([same(x) for x in s.args])):
                found.add(s.target[0].id)
                continue
            for t in s.target:
                places[t.id] = count
                names.append(str(t))
                count += 1
            kept.append(s)
        if out is not None and not isinstance(out, Value):
            return out
        place = None if same(out) else places.get(out.id, _GIVEN)
        if place == _GIVEN:
            return out
        steps = []
        for s in kept:
            own = tuple([(at, places[x.id]) for at, x in enumerate(s.args)
                         if isinstance(x, Value) and x.id in places])
            if (s.op not in _COPIED or not same(s.predicate)
                    or not all([same(x) or x.id in places for x in s.args])
                    or not all([same(a.base) for a in s.accesses])
                    or not all([same(x) for _, v in s.attrs
                                for x in _named(v)])
                    or any([name == 'extern' for name, _ in s.attrs])
                    or (s.text is not None
                        and any([name in s.text for name in names]))):
                return out
            if (s.op in _SHARED and s.pure and not s.accesses
                    and not {at for _, at in own} - {_GIVEN, place}):
                # Whoever asks holds all it reads, and may compute the same:
                # one of the two does, and the other finds it.
                return out
            steps.append((s.op, tuple([(t.type, t.hint, t.uniformity,
                                        t.layout, t.quals)
                                       for t in s.target]),
                          s.args, own, s.predicate, s.pure, s.movable,
                          s.effect, s.accesses, s.text, s.attrs))
        made.steps = tuple(steps)
        made.result, made.place = (out if place is None else None), place
        made.given = None if given is None else _said(given)
        return out

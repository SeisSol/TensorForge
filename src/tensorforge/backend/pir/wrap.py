# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""Pseudo-IR: the transfer for the next element, issued across the back edge.

The batch loop computes one element per iteration, and each iteration starts
by fetching its operands: the load waits at the first statement that reads
them, with nothing of the iteration left to overlap it with.  What could
overlap it is the previous iteration.  So this pass moves a transfer one
element ahead: iteration ``k`` issues the transfer for element ``k + 1`` once
it is done with the buffer, and the first element's transfer is peeled ahead
of the loop::

    before:   for k { [ l1 c1 l2 c2 ] }
    after:    l1(first)  for k { [ c1 l2 c2 ]  l1(k + 1) }

Where the moved transfer goes is decided by dependence and not by a count of
slots: at the tail of the body, after the per-element flag guard.  Behind
everything that reads its buffer, so one buffer is enough; and outside the
guard, so a masked element still fetches its successor -- element ``k`` being
masked says nothing about ``k + 1``, and a fetch under ``k``'s mask would leave
``k + 1`` without its operands.

*Which transfers* is ``distance``, the number of loads a transfer is moved
ahead by.  In the loop unrolled once, the ``j``-th transfer of an iteration
moves up past ``distance`` loads, and that runs off the top of the body into
the previous iteration exactly when ``j < distance``.  So the first
``distance`` transfers of the body wrap, in body order, and the rest stay --
counted per pipeline, as `move` counts them (`transfers.PIPELINES`): with a
pipeline for every memory path the first transfer into shared memory and
the first into registers both wrap at distance 1.

*A buffer may ask for its own* (`IRBuilder.alloc`'s `ahead`, `_asked`):
the distance its transfer is counted against, in place of ``distance`` --
0 keeps it in its trip, and one past its place in its pipeline takes it
whatever the pass's -- and its stages, one or two, in place of ``stages``.
So a section that knows which of its buffers have room for a second stage
says so on them, and the pass's settings hold for every other.

*An accumulated output* asks for its read (`WRAP_OUTPUT`,
`Options.wrap_outputs`): the register image of `Q` in `Q += ...`, which the
multiplication loads behind its product, a few statements ahead of the add.
In its own element nothing of the element is left to overlap that round
trip, and a body with few warps an SM waits it out; a trip ahead it has the
whole next element.  The request is a distance no pipeline reaches, so the
read goes ahead wherever it stands -- in a batch loop, not in one whose trips
are counted, and where the pass's own distance takes it anyway, as the
pass's.  `always` takes it wherever the pass can move it; `auto` only where
it is exposed -- the element's last transfer -- and where its image, held
across the back edge through the body's peak, is paid for (`price`, the
caller's: on NVIDIA a body already at the lowest occupancy step that stays
within the register file).  The image then holds the next element's output
from the tail to the add, which is what the price is about.

*What a transfer is* is read off the accesses (`transfers`): statements of
the per-element body that read global memory and write one register array or
one shared window, and nothing else -- with the comments and the `mark
defines` that lead them.

*What may move.*  The transfer for ``k + 1`` comes from its place in
iteration ``k + 1``, so it crosses what stands ahead of it there, and then
everything of iteration ``k`` behind the buffer's last access -- which is
nothing it could conflict with, by construction.  So the questions are about
the stretch ahead of it in its own iteration:

* nothing there touches its buffer, or says nothing about what it touches;
* nothing there writes the memory it reads -- the element it fetches for
  ``k + 1`` is written in ``k + 1`` by that store, after the fetch would have
  read it.  Where the source does not depend on the element at all, any store
  to it in the body counts, since then every iteration reads the same data;
* for a shared buffer, no barrier there: it orders what other threads did to
  shared memory, and the buffer is shared;
* the buffer is written by this transfer alone, so that it holds one element
  for the whole iteration;
* and what the transfer reads can be computed for another element: the
  statements of the loop it depends on -- the pointer binding, the arithmetic
  -- are cloned with the next element's index for the tail and the first
  element's for the peel, so they have to be free of effects.

*What the moved transfer needs* besides its place:

* a register buffer declared outside the loop, since a declaration in the
  body is a fresh object every iteration;
* a shared buffer's copies retired where they are read: the loop carries the
  completion tokens across its back edge -- the peel's start it, the tail's
  are yielded -- and the wait at the consumer names the carried ones.  A
  masked element skips that wait and drains on its own path instead, or the
  tail would fill the buffer with an older copy still on its way into it; and
  the last iteration's copy, issued for an element nobody reads, is drained
  after the loop, since the memory it lands in may be the next section's;
* where the address is a pointer of the element's own, read out of an array,
  the transfer follows it only for an element the caller did not mask:
  under that element's flag, the next element's at the tail and the first's
  in the peel.  The array entry itself is read unconditionally, at a clamped
  index that is in range;
* and where the loop has a mask, the flags ride the loop.  Read at the head,
  an element's flag is a load its guard waits on at once, and where the
  counter retires loads in order that wait is for every transfer the previous
  tail issued as well.  So the flag words of this element and the next come
  in with the iteration, and the one two ahead is read at its head -- a load
  with a whole iteration to arrive.  The word and not the condition: a
  comparison right behind the load is a use right behind it.

Where an address reads the launch's index list, the element's entry of it
rides the loop as well (`carry_element_index`, `_Rewrite._carry`).  The loop
reads it once, at the top of the element (`BatchLoop._bind_entries`), and
the copies for the next element read the next one's at the head -- which is
the next iteration's own.  So that read comes in with the next iteration in
place of the one at its top, the peel's for the first element starts the
loop, and the element's addresses wait for their pointers alone, not for the
entry ahead of them.  Where that pays: carried, the entry holds a register
from the top of the body to its first reader, and where that stretch reaches
the body's pressure peak -- the element's output, read behind the products --
it stays read at the top of the element instead (`entries`).

*A second stage*, where `stages` asks for one, takes the tail out of the
picture for a shared transfer whose copies the hardware carries out on its
own.  At the tail the copy for ``k + 1`` has little ahead of its wait: what
stands at the head of ``k + 1`` in front of the first read.  With the buffer
twice over it goes to the head of ``k`` instead, into the stage ``k`` does not
read, and has the whole iteration::

    l1(first -> 0)  for k { l1(k + 1 -> 1 - s) [ c1(s) l2 c2 ]  s = 1 - s }

The stage ``s`` is a value the loop carries, not one computed from the
element: one thread's elements are a stride apart, and a stage taken from the
element would not alternate where two divides the stride.  The buffer becomes
three windows of one identity -- the peel's, into the first stage, and in the
loop the one the iteration reads and the one it fills -- whose offsets the
allocator completes with the stage.  The waits go ahead of the element guard:
behind a copy issued at the head, a masked element could not drain without
retiring that copy as well, and the two paths would leave different copies in
flight.  A copy written as loads and stores stalls on its loads where it is
issued, at the head as at the tail, and keeps one stage; so does a buffer used
outside the loop, whose windows could not follow the stage there.

At the head the copy follows the next element's pointer right away, and where
that is an element's own, read out of an array, the read is what the copy
waits for.  So such a pointer is a stage of its own (`pointer_stage`): read
an iteration earlier still, with the element after next, and carried into
the iteration whose copy follows it; the peel reads the first two elements'.

*Issued early* (`early`), a transfer goes right behind the last access to its
buffer in the iteration instead of to the tail.  At the tail it has the head
of the next iteration ahead of its wait and nothing else -- in a merged run,
whose trip reads the member it selects at once, a dozen statements.  Behind
the last access it has the rest of the iteration as well, and the allocator
keeps the buffer apart from what that stretch holds: a buffer of its own buys
the stretch.  No earlier than `cover` ahead of the first read, which is what a
load's latency needs.  In a counted loop, and in a batch loop without an
element guard, every moved transfer goes there.  In a guarded batch loop a
transfer into registers goes behind the last access inside the guard, and a
masked element, which reads nothing, issues it in the guard's other arm; a
copy into shared memory keeps the tail, since a copy issued in one arm only
would leave the two paths with different counts of groups in flight.  The
second stage below is its way to the head.

*A loop over groups of rows* -- the batch loop a group drives in lockstep,
for a wave-wide instruction in the body -- binds each row's element from the
group's index: the row where it has one, the group's own element where the
mask holds it back.  Its transfers go one group ahead, from what they read
computed again for the group's index one stride on, held at the last group,
and in the peel for the first group, which the loop names (`first`): the
row's element with it, as the body binds it.  The element one stride on is
not the one: for a row the mask holds back on one trip and not the next it
is another row's.  The mask is in that binding and not in a guard, so what
is about the guard does not arise.

*The queried loop* of launch control (`BatchLoop._queried_loop`) knows the
element after this one as the queue answers it, read at the top of the
iteration, and names it: a batch loop whose successor is no stride on
(`ElementLoop.strided`).  A transfer into registers goes ahead for it as in a
batch loop.  What needs the element after next stays as it was: the flags do
not ride the loop, and no pointer is staged.  A copy into shared memory stays
in its iteration, since its completion would have to be carried across the
back edge, and the queried loop carries its element alone.

*A loop whose trips are counted* (`ahead.counted`) is a loop of the same kind,
its trips standing in for the elements.  A merged run's (`VariantLoop`) is the
case in point: its counter selects a member of each varying operand per trip,
so the transfer through the selection is a different one every trip -- what
every trip shares has left the loop by the time this pass runs (`move`).  Such
a loop's transfers go one trip ahead the same way, from what they read
computed again for the next trip and, in the peel, for the first; the next
trip is the counter one step on, held at the last trip as a batch loop holds
its successor at the last element.  It has no element guard and no flags, so
what is about those does not arise.  These loops first, wherever they stand
and the innermost first: what one leaves ahead of itself is a transfer of the
body around it, for the loop around that to move in turn.  A transfer's own
loops -- the hops of a loader -- are the transfer and no loop to move anything
in.

Barriers and the buffer's place are not this pass's: the barrier placement
fences the tail's write against the reads before it and the reads at the head
of the next iteration against it (`barriers`), and the allocator keeps a
buffer in flight across the back edge live there (`allocate`).  The windows
of a buffer with two stages are one buffer to both: what the head of ``k``
fills is what ``k - 1`` read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .ahead import Clone, ElementLoop, Refusal, behind_defs, counted
from .asyncmem import strip_commits
from .core import (BOOL, INDEX, Effect, MemSpace, Op, Region, Stmt, TokenType,
                   Value, replace, retires, walk_stmts)
from .entries import Pressure, cheap_to_hold, is_entry
from .passes import substitute
from .transfers import (Transfer, executed, memory_path, neutral, opaque,
                        same, transfers, writes)

def wrap_loads(body: Tuple[Stmt, ...], scratch: Callable[[], object], *,
               distance: int = 1, stages: int = 1,
               report: Optional[List[str]] = None,
               pipeline=memory_path, early: bool = False,
               cover: int = 0,
               explicit_simd: bool = False,
               pointer_stage: bool = False,
               carry: str = 'always',
               outputs: str = 'never',
               price: Optional[Callable[[Tuple[Stmt, ...], int],
                                        Optional[str]]] = None
               ) -> Tuple[Stmt, ...]:
    """`body` with the first `distance` transfers of each batch loop issued
    one element ahead, and of each loop whose trips are counted one trip
    ahead.

    `scratch` makes a builder for the statements this adds -- the clones,
    the flag reads, the carried values -- whose values are new in `body`
    (`IRBuilder.scratch`).  `stages` is how many copies of a shared buffer a
    moved transfer may have: two moves it to the head of the body.  `report`
    collects one line per transfer: `+` and the buffer where it moved, `-`
    and the reason where it did not.  `pipeline` keys a transfer to its
    pipeline, of which the first `distance` transfers each wrap.
    `explicit_simd` is whether the body is lowered as an explicit vector,
    whose loads a uniform predicate cannot hold back (`_Rewrite._guarded`).
    `pointer_stage` carries the next element's own pointers into the
    iteration for a transfer at the head (`_Rewrite._staged`).  `carry` says
    where the loop carries the next element's entry of the index list into
    the next iteration (`_Rewrite._carry`): `always` wherever the body still
    reads it, `auto` where holding it keeps clear of the body's pressure
    peak (`entries`).  `outputs` is what becomes of the read of an
    accumulated output that asks to go ahead (`WRAP_OUTPUT`): `never` leaves
    it to the pass's distance, `always` takes it, `auto` takes it where it
    is the element's last transfer and `price`, given the loop's body and the
    image's bytes a lane, names no reason against it (`_Loop._output`).

    A batch loop is a `for` that names its successor index and its first
    element (`next`, `first`); a loop over groups of rows names its first
    group, and the element each row is on (`element`); the `while` of launch
    control names the element the queue answers next.  A traversal that
    names no first element has no peel, and is left alone.
    """
    if distance < 1:
        raise ValueError(f'move distance must be >= 1, got {distance}')
    if stages not in (1, 2):
        raise ValueError(f'a moved transfer has one stage or two, not {stages}')
    given = body
    # A commit records where a group closed in the schedule it was placed
    # for; the scheduler places them again behind this pass.
    body = strip_commits(body)
    allocs = {s.target[0].id: s for s in walk_stmts(body)
              if s.op is Op.ALLOC and s.target}
    # The counted loops first, wherever they stand: what one leaves ahead of
    # itself is then a transfer of the body around it like any other.
    copied: List[Stmt] = []
    done: set = set()
    body, rewritten = _runs(body, allocs, scratch, distance, stages, report,
                            copied, pipeline, early, cover, done)
    out: List[Stmt] = []
    removed: set = set()
    for s in body:
        # A counted loop names its next trip once it is wrapped, and is not
        # a batch loop for that (`_runs`).
        if (s.op not in (Op.FOR, Op.WHILE) or s.attr('next') is None
                or s.attr('first') is None or id(s) in done):
            out.append(s)
            continue
        try:
            around = tuple(x for x in body if x is not s)
            rewrite = _Loop(s, allocs, scratch, report, stages, around,
                            early=early, cover=cover,
                            explicit_simd=explicit_simd,
                            pointer_stage=pointer_stage,
                            carry=carry, outputs=outputs,
                            price=price).wrap(distance, pipeline)
            before, loop, after = rewrite.run()
        except Refusal as why:
            if report is not None:
                report.append(f'- loop: {why}')
            out.append(s)
            continue
        out.extend(before)
        out.append(loop)
        out.extend(after)
        copied.extend(d for p in rewrite.plans for d in p.deps)
        removed |= rewrite.removed
        rewritten = True
    if not rewritten:
        return given
    if removed:
        # The declarations of buffers given a second stage, which the loop
        # now declares itself.
        out = [x for x in out if id(x) not in removed]
    return _drop_unread(tuple(out), copied)


def _trips(loop: Stmt, scratch) -> Stmt:
    """A counted loop as `_Loop` takes a batch loop: with the trip after the
    body's -- the counter one step on, held at the last trip there, as a
    batch loop holds its successor at the last element -- computed at the
    head of the body, and the first trip, its lower bound."""
    lo, hi, step = loop.loop_bounds
    region = loop.regions[0]
    counter = region.args[0]
    b = scratch()
    ahead = b.op('add', counter.type, counter, step, hint='tripAhead')
    inside = b.op('lt', BOOL, ahead, hi, hint='tripIn')
    following = b.op('select', counter.type, inside, ahead, counter,
                     hint='trip')
    return replace(loop, regions=(replace(region, body=tuple(b.finish())
                                          + region.body),)
                   + tuple(loop.regions[1:]),
                   attrs=loop.attrs + (('next', following), ('first', lo)))


def _runs(body: Tuple[Stmt, ...], allocs, scratch, distance: int, stages: int,
          report: Optional[List[str]], copied: List[Stmt],
          pipeline=memory_path, early: bool = False, cover: int = 0,
          done: Optional[set] = None):
    """`(body, rewritten)`: `body` with each loop in it whose trips are
    counted issuing its first transfers one trip ahead, wherever it stands,
    the innermost first.  `done` collects the loops this rewrote.

    A batch loop's transfer for the next element, for the next trip: what
    the transfer reads -- in a merged run the member its counter selects, a
    different one every trip -- is fetched for the trip after once this trip
    is done with its buffer, and the first trip's ahead of the loop, from
    what it reads computed again for those trips (`Clone`).  What every trip
    shares has left the loop by now (`move`), so the first transfers of the
    body are ones that differ.  The rest is `_Loop`'s, which asks the same
    questions of such a loop as of a batch loop and finds no element guard
    and no flags to answer them with.

    A loop with no transfer in its body is passed over without a word,
    unless it is a merged run's, the loop written to stage operands in.
    """
    out: List[Stmt] = []
    rewritten = False
    removed: set = set()
    pieces = None
    for s in body:
        if not s.regions:
            out.append(s)
            continue
        if counted(s):
            if pieces is None:
                pieces = {id(x) for t in transfers(body) for x in t.stmts}
            if id(s) in pieces:
                # A transfer's own loop: the hops of a loader, which are the
                # transfer and hold nothing to move.
                out.append(s)
                continue
        # What stands around the loop is the body without the loop as the
        # body holds it, which an inner loop rewritten makes a statement other
        # than `s` -- taken below, where a loop is rewritten: a body of
        # thousands of statements and hundreds of loops would copy itself
        # once per loop.
        held = s
        regions = []
        for r in s.regions:
            inner, changed = _runs(r.body, allocs, scratch, distance, stages,
                                   report, copied, pipeline, early, cover,
                                   done)
            regions.append(replace(r, body=inner) if changed else r)
            rewritten = rewritten or changed
        if any(n is not r for n, r in zip(regions, s.regions)):
            s = replace(s, regions=tuple(regions))
        kind = 'run' if s.attr('rolled') else 'counted loop'
        if counted(s) and (kind == 'run' or transfers(s.regions[0].body)):
            around = tuple(x for x in body if x is not held)
            try:
                rewrite = _Loop(_trips(s, scratch), allocs, scratch, report,
                                stages, around, kind=kind, early=early,
                                cover=cover).wrap(distance, pipeline)
                before, loop, after = rewrite.run()
            except Refusal as why:
                if report is not None:
                    report.append(f'- {kind}: {why}')
            else:
                out.extend(before)
                out.append(loop)
                out.extend(after)
                if done is not None:
                    done.add(id(loop))
                copied.extend(d for p in rewrite.plans for d in p.deps)
                removed |= rewrite.removed
                rewritten = True
                continue
        out.append(s)
    if removed:
        # The declarations of buffers given a second stage, which the loop
        # now declares itself.
        out = [x for x in out if id(x) not in removed]
    return (tuple(out), True) if rewritten else (body, False)


def _touches(s: Stmt, buf: Value) -> bool:
    return any(same(a.base, buf) for x in walk_stmts((s,)) for a in x.accesses)


def _last_access(stmts: Sequence[Stmt], buf: Value) -> Optional[int]:
    """The last of `stmts` that accesses `buf`, or None."""
    return max((i for i, x in enumerate(stmts) if _touches(x, buf)),
               default=None)


def _first_access(stmts: Sequence[Stmt], buf: Value) -> Optional[int]:
    """The first of `stmts` that accesses `buf`, or None."""
    return next((i for i, x in enumerate(stmts) if _touches(x, buf)), None)


def _drop_unread(body: Tuple[Stmt, ...],
                 copied: Sequence[Stmt]) -> Tuple[Stmt, ...]:
    """`body` without the bindings of `copied` nothing names any more.

    A binding declares a name and so escapes: what reads it may be text, or
    an access that names the operand rather than the value, and neither is a
    use the graph sees.  So it goes only where none of the three reads it --
    no operand, no text but comments, no operand named like it.  Where the moved transfers
    were its only readers, it would otherwise be a declaration of a pointer
    nothing follows.  A binding of `copied` that stays reads like any other
    statement: what it reads stays with it.
    """
    from .build import _names_in
    names = {id(s): str(s.attr('extern')) for s in copied
             if s.attr('extern') and len(s.target) == 1}
    if not names:
        return body
    by_value = {s.target[0].id: id(s) for s in copied if id(s) in names}
    read = set()
    #: The bindings each binding of `copied` reads: one stays where a binding
    #: that stays reads it -- a pointer cast from the table a merged run
    #: selects its member with, and the cast read by a transfer that did not
    #: move.
    among: Dict[int, set] = {sid: set() for sid in names}
    for x in walk_stmts(body):
        if len(read) == len(names):
            return body
        hits = {by_value[v.id] for v in x.operands() if v.id in by_value}
        # A comment names what it describes, and reads nothing.
        texts = ([x.text] if x.text and not x.text.lstrip().startswith('//')
                 else [])
        for a in x.args:
            if isinstance(a, str):
                texts.append(a)
            elif not isinstance(a, Value):
                texts.append(str(getattr(a, 'name', '')))
        texts = [t for t in texts + [v for _, v in x.attrs
                                     if isinstance(v, str)] if t]
        binds = id(x) in names
        for sid, name in names.items() if texts else ():
            if (sid not in hits and sid != id(x)
                    and (binds or sid not in read)
                    and any(_names_in(t, name) for t in texts)):
                hits.add(sid)
        if binds:
            among[id(x)] |= hits - {id(x)}
        else:
            read |= hits
    pending = list(read)
    while pending:
        for sid in among[pending.pop()] - read:
            read.add(sid)
            pending.append(sid)
    gone = set(names) - read
    if not gone:
        return body
    return _without(body, gone)


def _without(body: Tuple[Stmt, ...], gone: set) -> Tuple[Stmt, ...]:
    """`body` without the statements whose ids are in `gone`, wherever they
    stand."""
    out = []
    for s in body:
        if id(s) in gone:
            continue
        if s.regions:
            s = replace(s, regions=tuple(replace(r, body=_without(r.body, gone))
                                         for r in s.regions))
        out.append(s)
    return tuple(out)


def _unseen(stmts: Sequence[Stmt], copy: Clone) -> List[Stmt]:
    """`stmts` without those `copy` has copied already: what two bindings
    read alike, copied once."""
    return [x for x in stmts
            if not (x.target and all(v.id in copy.mapping for v in x.target))]


def _name(v: Value, alloc: Optional[Stmt]) -> str:
    extern = alloc.attr('extern') if alloc is not None else None
    return str(extern or v.hint or v)


def _asked(alloc: Optional[Stmt]) -> Optional[Tuple[int, int]]:
    """What a buffer asks of the transfer into it (`IRBuilder.alloc`'s
    `ahead`): `(stages, distance)`, in place of the pass's own, or None
    where it asks nothing."""
    return None if alloc is None else alloc.attr('ahead')


#: What the register image of an accumulated output asks of its read
#: (`Options.wrap_outputs`, `MultilinearBuilder._output_ahead`): one stage,
#: and a distance no pipeline reaches, so that the read goes one element
#: ahead wherever it stands -- the loop deciding by `outputs` (`_Loop.wrap`).
WRAP_OUTPUT = (1, 1 << 16)


def _line(p) -> str:
    """The report's line for a transfer that moves."""
    name = _name(p.transfer.dest, p.alloc)
    if not p.transfer.shared:
        return f'+ {name} [reg]'
    if p.rotate:
        return f'+ {name} [shr, 2 stages]'
    if p.single:
        return f'+ {name} [shr] one stage: {p.single}'
    return f'+ {name} [shr]'


# --------------------------------------------------------------------------- #
# One loop
# --------------------------------------------------------------------------- #

@dataclass
class _Plan:
    """A transfer the loop moves, and what moving it takes."""
    transfer: Transfer
    alloc: Stmt
    #: Whether the allocation stands in the loop and leaves it.
    alloc_moves: bool
    #: The wait that retires its copies, where it has any.
    wait: Optional[Stmt]
    #: The statements of the loop it reads, to compute again for another
    #: element, in the order they run.
    deps: List[Stmt]
    #: Whether it follows a pointer of the element's own.
    owns_pointer: bool
    #: Whether its buffer gets a second stage and the transfer goes to the
    #: head of the body.
    rotate: bool = False
    #: Why it keeps one stage where two were asked for.
    single: Optional[str] = None
    #: The statements of a counted loop's body that write what it reads: the
    #: transfer for the next trip goes behind every one of them
    #: (`_Rewrite._behind_writers`).  Empty in a batch loop.
    writers: Tuple[Stmt, ...] = ()
    #: The transfer for the next element or trip, as the rewrite places it.
    tail: List[Stmt] = field(default_factory=list)


class _Loop(ElementLoop):
    """A batch loop taken apart, and the transfers it issues one element
    ahead."""

    def __init__(self, loop: Stmt, allocs: Dict[int, Stmt], scratch, report,
                 stages: int = 1, around: Sequence[Stmt] = (),
                 kind: Optional[str] = None, early: bool = False,
                 cover: int = 0, explicit_simd: bool = False,
                 pointer_stage: bool = False, carry: str = 'always',
                 outputs: str = 'never', price=None):
        super().__init__(loop, scratch, report, around)
        self.allocs = allocs
        self.stages = stages
        #: What becomes of an accumulated output's read that asks to go
        #: ahead (`WRAP_OUTPUT`): `never`, `auto` or `always`
        #: (`Options.wrap_outputs`), and what prices it under `auto` --
        #: given the body and the image's bytes a lane, the reason against
        #: holding it across the back edge, or None (`_output`).
        self.outputs = outputs
        self.price = price
        #: Whether the body is lowered as an explicit vector.
        self.explicit_simd = explicit_simd
        #: Whether the next element's own pointers ride the loop, for a
        #: transfer at the head (`_Rewrite._staged`).
        self.pointer_stage = pointer_stage
        #: Where an element's entry of the index list is carried into the
        #: next iteration (`_Rewrite._carry`): `always`, or by the rule
        #: (`auto`).
        self.carry = carry
        #: Whether a transfer for the next element goes right behind the last
        #: access to its buffer rather than to the tail (`_Rewrite._early`).
        self.early = early
        #: The most cover such a transfer is issued with, 0 for any.
        self.cover = cover
        #: What loop this is, where it is not a batch loop -- a merged run's,
        #: or another counted loop: what it issues ahead is for the next
        #: trip, and the report says where.
        self.kind = kind
        #: The statements that compute the index the tail's clones are
        #: given, at the head of the body, where the loop does not name it.
        self.next_stmts: List[Stmt] = []
        if loop.attr('element') is not None:
            # A loop over groups of rows binds each row's element from the
            # group's index: the row where it has one, the group's own
            # element where the mask holds it back.  The clones are for the
            # next group and the first, and compute the row's element from
            # the group's index the way the body does -- the element one
            # stride on is another row's for a row held back this trip and
            # not the next.  The mask is in that binding, so there is no
            # flag of the loop's to read.
            self.element = self.k
            self.flag_word = None
            self.next_stmts, self.next = self.successor(self.k, 'groupNext')

    # -- planning ---------------------------------------------------------- #

    def wrap(self, distance: int, pipeline=memory_path):
        found = transfers(self.scope)
        if not found:
            raise Refusal('no transfer in the body')
        # The first `distance` of each pipeline: the ones whose move runs
        # across the back edge in the loop unrolled once -- each at its
        # buffer's own distance where the buffer asks for one (`_asked`).
        picked, count = [], {}
        # The accumulated outputs' reads taken by their request alone, which
        # `_output` decides on: not in a loop whose trips are counted, whose
        # trips are no elements, not under `never`, and not where the pass's
        # own distance takes them anyway.
        outputs = set()
        for t in found:
            key = pipeline(t)
            asked = _asked(self.allocs.get(t.dest.id))
            if asked == WRAP_OUTPUT:
                if (self.kind is not None or self.outputs == 'never'
                        or count.get(key, 0) < distance):
                    asked = None
                else:
                    outputs.add(id(t))
            if count.get(key, 0) < (distance if asked is None else asked[1]):
                picked.append(t)
            count[key] = count.get(key, 0) + 1
        plans: List[_Plan] = []
        where = f' in a {self.kind}' if self.kind else ''
        for t in picked:
            alloc = self.allocs.get(t.dest.id)
            try:
                plan = self._plan(t, alloc)
                if id(t) in outputs:
                    # Asked of a read the pass can move, and only of one.
                    self._output(t, found)
                plans.append(plan)
            except Refusal as why:
                if self.report is not None:
                    self.report.append(f'- {_name(t.dest, alloc)}{where}: '
                                       f'{why}')
        if not plans:
            raise Refusal('nothing to move')
        if self.report is not None:
            self.report.extend(_line(p) + where for p in plans)
        return _Rewrite(self, plans)

    def _output(self, t: Transfer, found: Sequence[Transfer]) -> None:
        """Refuses an accumulated output's read its request alone takes
        ahead where `auto` does not: one the element reads anything behind,
        which overlaps its round trip with that, and one whose image the
        caller's price does not pay for -- held from the tail through the
        next element's peak to its add.  `always` takes every one."""
        if self.outputs != 'auto':
            return
        if t is not found[-1]:
            raise Refusal('the element reads more behind it, which overlaps '
                          'its round trip')
        if self.price is None:
            raise Refusal('nothing prices its image here')
        kind = t.dest.type
        image = kind.elem.size() * prod(kind.shape)
        why = self.price(tuple(self.region.body), image)
        if why:
            raise Refusal(why)

    def _plan(self, t: Transfer, alloc: Optional[Stmt]) -> _Plan:
        d = t.dest
        if alloc is None:
            raise Refusal('the buffer is not allocated in this body')
        inside = any(s is alloc for s in walk_stmts(self.region.body))
        if inside and not any(s is alloc for _, s in self.top()):
            raise Refusal('the buffer is allocated inside a construct of the '
                          'body, so its declaration cannot leave the loop')
        if t.shared:
            identity = alloc.attr('identity')
            if alloc.attr('stages') or (identity is not None and any(
                    s is not alloc and s.attr('identity') is identity
                    for s in self.allocs.values())):
                raise Refusal('the buffer has several windows')
        elif alloc.attr('init') not in (None, '', '{}'):
            raise Refusal('the buffer is declared with an initializer, which '
                          'a declaration ahead of the loop would apply once')
        # A copy under a predicate of its own -- a ragged hop's lanes -- is
        # taken with it: the predicate is an operand, computed again for the
        # element the copy is for, and held together with the element's own
        # guard where there is one (`_Rewrite._guarded`).

        mine = {id(x) for x in walk_stmts(tuple(t.stmts))}
        tokens = t.tokens()
        if tokens and not self.strided:
            raise Refusal('its copies are retired across the back edge '
                          'through what the loop carries, and a queried loop '
                          'carries its element alone')
        wait = None
        if tokens:
            ids = {v.id for v in tokens}
            waits = [w for w in walk_stmts(self.region.body)
                     if retires(w) and any(isinstance(a, Value)
                                                and a.id in ids for a in w.args)]
            named = ({a.id for a in waits[0].args if isinstance(a, Value)}
                     if len(waits) == 1 else set())
            if (len(waits) != 1 or not ids <= named
                    or not any(w is waits[0] for w in self.scope)):
                raise Refusal(f'{len(tokens)} copies retired by {len(waits)} '
                              f'waits; a transfer is what one wait retires')
            wait = waits[0]

        for x in walk_stmts(self.region.body):
            if id(x) in mine or x is wait or x.op in (Op.MARK, Op.ALLOC):
                continue
            if any(writes(a) and same(a.base, d) for a in x.accesses):
                raise Refusal('the buffer is written by more than this '
                              'transfer, so it does not hold one element for '
                              'the whole iteration')

        deps, owns = self.dependencies(t)
        reads = [a.base for x in walk_stmts(tuple(t.pieces))
                 for a in x.accesses if a.space is MemSpace.GLOBAL]
        varies = any(self.names_index(s) for s in deps) or any(
            self.names_index(x) for x in walk_stmts(tuple(t.pieces)))

        for x in walk_stmts(tuple(self.ahead_of(t.stmts[0]))):
            for a in x.accesses:
                if opaque(a):
                    raise Refusal('ahead of the transfer stands a statement '
                                  'that does not say what it touches')
                if same(a.base, d):
                    raise Refusal('ahead of the transfer stands an access to '
                                  'its buffer, so it cannot leave its own '
                                  'iteration')
                if writes(a) and any(same(a.base, r) for r in reads):
                    raise Refusal('ahead of the transfer stands a write of '
                                  'what it reads, which it would read before '
                                  'the write')
            if t.shared and (x.op is Op.BARRIER or x.effect & Effect.BARRIER):
                raise Refusal('ahead of the transfer stands a barrier, which '
                              'orders the shared memory it writes')
        if not varies:
            for x in walk_stmts(self.region.body):
                if id(x) in mine:
                    continue
                if any(writes(a) and any(same(a.base, r) for r in reads)
                       for a in x.accesses):
                    raise Refusal('the body writes what the transfer reads, '
                                  'which is the same for every element')
        # The trips of a counted loop are no elements: what one trip writes,
        # the next may read -- a chain's level, which the hole the next trip
        # reads selects (`pir.AliasClass`).  So the transfer for the next
        # trip waits for every write of what it reads in this one.  Between
        # elements there is no such write: an element's data is its own.
        writers: Tuple[Stmt, ...] = ()
        if self.kind is not None:
            writers = tuple(
                x for x in walk_stmts(self.region.body) if id(x) not in mine
                and any(writes(a) and any(same(a.base, r) for r in reads)
                        for a in x.accesses))
        single = None
        asked = _asked(alloc)
        stages = self.stages if asked is None else asked[0]
        if t.shared and stages > 1:
            single = ('the trip writes what the transfer reads for the next '
                      'one, so it cannot go to the head' if writers
                      else self._single_stage(t, alloc, inside, tokens))
        return _Plan(t, alloc, inside, wait, deps, owns,
                     rotate=t.shared and stages > 1 and single is None,
                     single=single, writers=writers)

    def _single_stage(self, t: Transfer, alloc: Stmt, inside: bool,
                      tokens: Sequence[Value]) -> Optional[str]:
        """Why `t` keeps one stage where two were asked for, or None.

        Its windows follow the stage the loop carries, so they are declared
        in the loop: the buffer has to be one the loop can take the
        declaration of -- declared at the top of it, or ahead of it in the
        same body and used nowhere else.
        """
        if not tokens:
            return ('its copies are loads and stores, which stall where they '
                    'are issued')
        if any(x.op is Op.COPY_ASYNC and x.counter == 'bulk'
               for x in walk_stmts(tuple(t.pieces))):
            # A second stage would put the next copy in flight on the barrier
            # the copy before it has not completed yet, and a phase counts
            # the bytes of both.
            return 'its copy is a bulk copy, one in flight on its barrier'
        if not inside and not any(s is alloc for s in self.around):
            return 'the buffer is declared where the loop cannot declare it'
        from .build import _names_in
        d = t.dest
        extern = alloc.attr('extern')
        for x in walk_stmts(tuple(s for s in self.around if s is not alloc)):
            if (any(v.id == d.id for v in x.operands())
                    or any(same(a.base, d) for a in x.accesses)):
                return 'the buffer is used outside the loop'
            text = x.text or ''
            if extern and not text.lstrip().startswith('//') and _names_in(
                    text, str(extern)):
                return 'the buffer is named outside the loop'
        return None

# --------------------------------------------------------------------------- #
# Rewriting
# --------------------------------------------------------------------------- #

@dataclass
class _Staged:
    """The element pointers a loop carries (`_Rewrite._staged`): the
    bindings, what the loop starts with, the values the iteration holds and
    what it reads for the iteration after it -- one of each per binding."""
    bindings: List[Stmt]
    inits: List[Value] = field(default_factory=list)
    held: List[Value] = field(default_factory=list)
    fetched: List[Value] = field(default_factory=list)


def _closure(s: Stmt, deps: Sequence[Stmt]) -> List[Stmt]:
    """`s` and what of `deps` it reads, transitively, in the order of
    `deps`, which is the order they run in."""
    at = next(i for i, d in enumerate(deps) if d is s)
    wanted = {v.id for v in s.operands()}
    out = [s]
    for d in reversed(deps[:at]):
        if any(v.id in wanted for v in d.target):
            out.insert(0, d)
            wanted |= {v.id for v in d.operands()}
    return out


@dataclass
class _Retired:
    """A wait of the loop, and what of the transfers it retires the loop
    carries: several may share one."""
    wait: Stmt
    #: A copy's token, by the id of the one the loop had -> the one a trip
    #: comes in with, and the one the last trip leaves.
    held: Dict[int, Value] = field(default_factory=dict)
    left: Dict[int, Value] = field(default_factory=dict)
    #: The buffers with a stage for each of two trips, and the window of each
    #: that the transfer ahead of the loop fills.
    windows: List[Tuple[Value, Value]] = field(default_factory=list)

    def inside(self) -> Stmt:
        """The wait in the loop, for what the trip came in with."""
        return replace(self.wait, args=tuple(
            self.held.get(a.id, a) if isinstance(a, Value) else a
            for a in self.wait.args))

    def behind(self) -> Stmt:
        """The wait behind the loop, for what the last trip leaves in flight:
        what the loop carries and nothing else, since a trip has waited for
        the copies that it made for itself.  Behind the loop a buffer with
        two stages is the window that was filled ahead of it: the one the
        loop read is a window of the loop.  With the wait's attributes: a
        bulk copy's is the wait on its barrier, which it names."""
        accesses = self.wait.accesses
        for buffer, window in self.windows:
            accesses = tuple(replace(a, base=window)
                             if same(a.base, buffer) else a for a in accesses)
        return Stmt(op=self.wait.op, args=tuple(
            self.left[a.id] if isinstance(a, Value) and a.id in self.left
            else a for a in self.wait.args
            if not (isinstance(a, Value) and isinstance(a.type, TokenType)
                    and a.id not in self.left)),
            pure=False, movable=True, effect=self.wait.effect,
            accesses=accesses, attrs=self.wait.attrs)


class _Rewrite:
    """A loop with its plans carried out: `(before, loop, after)`."""

    def __init__(self, loop: _Loop, plans: List[_Plan]):
        self.l = loop
        self.plans = plans
        self.b = loop.scratch()
        #: Statements ahead of the loop that go: the declarations of the
        #: buffers the loop declares itself, in their stages.
        self.removed: set = set()

    def _fresh(self, v: Value) -> Value:
        return self.b.value(v.type, hint=v.hint, uniform=v.uniformity,
                            layout=v.layout, quals=v.quals)

    # -- making statements ------------------------------------------------- #

    def _guarded(self, stmts: List[Stmt], cond: Value) -> List[Stmt]:
        """`stmts`, done only where `cond` holds.

        A copy takes it as its predicate rather than sitting in a block: a
        copy in a block is issued on one path only, as far as the count of
        groups in flight can tell, and the loop carrying its token would lose
        the steady state its waits are counted against.  The predicate is a
        branch per copy all the same, so a pointer is still not followed
        where it may not be.  A copy under a predicate of its own takes both,
        their conjunction computed right ahead of it, where its own is
        defined.

        A transfer into registers takes it into the predicate of each of its
        loads (`_predicated`): a masked element loads zeros it never reads,
        and the transfer is one stretch without a branch, which the compiler
        may schedule into what stands around it.  Not under the explicit
        vector, whose loads fill a vector that a uniform predicate does not
        mask.  Everything else goes into one block.
        """
        if not any(x.op is Op.COPY_ASYNC for x in walk_stmts(tuple(stmts))):
            predicated = (None if self.l.explicit_simd
                          else self._predicated(stmts, cond))
            if predicated is not None:
                return predicated
            b = self.l.scratch()
            with b.if_(cond):
                for s in stmts:
                    b.emit(s)
            return list(b.finish())

        def predicate(s: Stmt) -> List[Stmt]:
            if s.op is Op.COPY_ASYNC:
                if s.predicate is None:
                    return [replace(s, predicate=cond)]
                b = self.l.scratch()
                both = b.op('and', BOOL, cond, s.predicate, hint='g')
                return list(b.finish()) + [replace(s, predicate=both)]
            if s.regions:
                return [replace(s, regions=tuple(
                    replace(r, body=tuple(x for y in r.body
                                          for x in predicate(y)))
                    for r in s.regions))]
            return [s]
        return [x for s in stmts for x in predicate(s)]

    def _predicated(self, stmts: List[Stmt],
                    cond: Value) -> Optional[List[Stmt]]:
        """`stmts` with `cond` in the predicate of every load from global
        memory, ahead of the predicate it has -- or None where they are not a
        transfer into registers that can take it: one that writes anything
        else, reads global memory other than by a load, or loads under a
        predicate it computes itself, which `cond` could not be put ahead of.
        """
        every = list(walk_stmts(tuple(stmts)))
        own = {v.id for x in every for v in x.target}
        for x in every:
            for a in x.accesses:
                if writes(a) and a.space is not MemSpace.REGISTER:
                    return None
                if (a.space is MemSpace.GLOBAL and not writes(a)
                        and x.op is not Op.LOAD):
                    return None
            if (x.op is Op.LOAD and isinstance(x.predicate, Value)
                    and x.predicate.id in own):
                return None
        b = self.l.scratch()
        both: Dict[int, Value] = {}

        def under(held: Optional[Value]) -> Value:
            if held is None:
                return cond
            if held.id not in both:
                both[held.id] = b.op('and', BOOL, cond, held, hint='g')
            return both[held.id]

        def predicate(s: Stmt) -> Stmt:
            if s.op is Op.LOAD and any(a.space is MemSpace.GLOBAL
                                       for a in s.accesses):
                return replace(s, predicate=under(s.predicate))
            if s.regions:
                return replace(s, regions=tuple(
                    replace(r, body=tuple(predicate(x) for x in r.body))
                    for r in s.regions))
            return s
        out = [predicate(s) for s in stmts]
        return list(b.finish()) + out

    def _windows(self, p: _Plan, stage: Value, following: Value,
                 peel_copy: Clone, tail_copy: Clone
                 ) -> Tuple[Stmt, Stmt, Stmt]:
        """The windows of a buffer given a second stage: the peel's, into
        the stage the first iteration reads; and in the loop the one the
        iteration reads, which keeps the buffer's value, and the one it fills
        for the next element.  One buffer to whoever asks of its identity.
        """
        alloc = p.alloc
        dest = p.transfer.dest
        identity = alloc.attr('identity')
        if identity is None:
            identity = object()
        extern = alloc.attr('extern')

        def window(target, args, name):
            # The windows are the stages a request asked for: none of them
            # asks again.
            attrs = [(k, v) for k, v in alloc.attrs
                     if k not in ('identity', 'stages', 'extern', 'ahead')]
            attrs += [('identity', identity), ('stages', 2)]
            if name is not None:
                attrs.append(('extern', name))
            return replace(alloc, target=(target,), args=args,
                           attrs=tuple(attrs))

        peel_v, fill_v = self._fresh(dest), self._fresh(dest)
        peel_name = fill_name = None
        if extern:
            peel_name = peel_copy.rename(str(extern))
            fill_name = tail_copy.rename(str(extern))
        peel_copy.given(dest, peel_v)
        tail_copy.given(dest, fill_v)
        return (window(peel_v, (), peel_name),
                window(dest, (stage,), extern),
                window(fill_v, (following,), fill_name))

    # -- the loop ---------------------------------------------------------- #

    def run(self):
        l = self.l
        carry = (l.flag_word is not None and l.guard_at is not None
                 and l.strided)
        before: List[Stmt] = [p.alloc for p in self.plans
                              if p.alloc_moves and not p.rotate]

        # The flag words the loop starts with: the first element's, which
        # the peel's pointers are followed under, and its successor's.  They
        # are the carried values `own` and `nxt` in the body.
        own = nxt = first_word = None
        if carry:
            stmts, first_word = self.l.word(l.first, 'flagWordFirst')
            before += stmts
            stmts, second = self.l.successor(l.first, 'flagSecond')
            before += stmts
            stmts, second_word = self.l.word(second, 'flagWordSecond')
            before += stmts
            alike = min(first_word.uniformity, second_word.uniformity)
            own = self.b.value(first_word.type, hint='flagWord',
                               layout=first_word.layout, uniform=alike)
            nxt = self.b.value(second_word.type, hint='flagWordNext',
                               layout=second_word.layout, uniform=alike)

        # The conditions a pointer of the element's own is followed under.
        peel_flag = tail_flag = None
        tail_flag_stmts: List[Stmt] = []
        if l.flag_word is not None and any(p.owns_pointer for p in self.plans):
            if first_word is None:
                stmts, first_word = self.l.word(l.first, 'flagWordFirst')
                before += stmts
            stmts, peel_flag = self.l.flag(first_word, 'allowed_peel')
            before += stmts
            if nxt is not None:
                tail_flag_stmts, tail_flag = self.l.flag(nxt, 'allowed_next')
            else:
                stmts, word = self.l.word(l.next, 'flagWordNext')
                flag_stmts, tail_flag = self.l.flag(word, 'allowed_next')
                tail_flag_stmts = stmts + flag_stmts

        taken: set = set()
        peel_copy = Clone(self._fresh, 'peel', taken)
        peel_copy.given(l.k, l.first)
        tail_copy = Clone(self._fresh, 'wrap', taken)
        tail_copy.given(l.k, l.next)

        # The stage the iteration reads, carried from 0, and the one it
        # fills; the windows into them at the top of the body, ahead of
        # everything that names the buffer.
        stage = following = zero = None
        top: List[Stmt] = []
        if any(p.rotate for p in self.plans):
            b = l.scratch()
            zero = b.const(0, INDEX)
            before += list(b.finish())
            stage = self.b.value(INDEX, hint='stage', uniform=l.k.uniformity)
            b = l.scratch()
            following = b.op('bitxor', INDEX, stage, 1, hint='stageNext')
            top += list(b.finish())
            fills: List[Stmt] = []
            for p in self.plans:
                if not p.rotate:
                    continue
                peel_win, read_win, fill_win = self._windows(
                    p, stage, following, peel_copy, tail_copy)
                before.append(peel_win)
                top.append(read_win)
                fills.append(fill_win)
                if not p.alloc_moves:
                    self.removed.add(id(p.alloc))
            top += fills
        # A pointer of the next element's own is followed under its flag,
        # which a transfer at the head reads there.
        flag_at_head = tail_flag is not None and any(
            p.rotate and p.owns_pointer for p in self.plans)
        done_peel: set = set()
        done_tail: set = set()
        heads: List[Stmt] = list(l.next_stmts)
        staged = self._staged(taken, tail_copy, before, heads)
        done_tail.update(id(s) for s in staged.bindings)
        tails_reg: List[Stmt] = []
        tails_shared: List[Stmt] = []
        # Issued early: in a body without an element guard anywhere behind
        # the buffer's last access; in a guarded body a transfer into
        # registers, inside the guard and, for a masked element, in its
        # other arm (`_early`).
        early_rest: List[Tuple[_Plan, List[Stmt]]] = []
        early_guard: List[Tuple[_Plan, List[Stmt], List[Stmt]]] = []
        #: By a wait's `id`, in the order of the first transfer of each.
        retired: Dict[int, _Retired] = {}
        inits: List[Value] = []
        carried: List[Value] = []
        yields: List[Value] = []
        results: List[Value] = []
        for p in self.plans:
            # The dependencies, once each: two transfers out of one pointer
            # share its copies.
            new = [s for s in p.deps if id(s) not in done_peel]
            before += peel_copy.stmts(new, named=True)
            done_peel.update(id(s) for s in new)
            new = [s for s in p.deps if id(s) not in done_tail]
            heads += tail_copy.stmts(new, named=True)
            done_tail.update(id(s) for s in new)

            masked = None
            if (l.early and not p.rotate and l.guard_at is not None
                    and not p.transfer.shared):
                # A second copy for the masked arm, with the same
                # dependencies and values of its own.
                other = Clone(self._fresh, 'wrap', taken)
                other.mapping = dict(tail_copy.mapping)
                other.spell = dict(tail_copy.spell)
                masked = other.stmts(p.transfer.stmts)
            peel = peel_copy.stmts(p.transfer.stmts)
            tail = tail_copy.stmts(p.transfer.stmts)
            if p.rotate:
                # The buffer is one, and the stage it reads is still wanted
                # when the other is filled: no point of the loop holds
                # nothing of it.
                tail = [x for x in tail if not (
                    x.op is Op.MARK and x.attr('mark') == 'defines')]
            if p.owns_pointer and peel_flag is not None:
                peel = self._guarded(peel, peel_flag)
                tail = self._guarded(tail, tail_flag)
                if masked is not None:
                    masked = self._guarded(masked, tail_flag)
            p.tail = tail
            before += peel
            if p.rotate:
                if flag_at_head and tail_flag_stmts:
                    heads += tail_flag_stmts
                    tail_flag_stmts = []
                heads += tail
            elif l.early and l.guard_at is None:
                early_rest.append((p, tail))
            elif masked is not None:
                early_guard.append((p, tail, masked))
            else:
                (tails_shared if p.transfer.shared else tails_reg).extend(tail)
            if p.wait is None:
                continue

            # The tokens: the peel's are the first iteration's, the tail's
            # the next one's, and the wait names the iteration's own.
            originals = p.transfer.tokens()
            peel_tokens = [t for x in walk_stmts(tuple(peel))
                           if x.op is Op.COPY_ASYNC for t in x.target]
            tail_tokens = [t for x in walk_stmts(tuple(tail))
                           if x.op is Op.COPY_ASYNC for t in x.target]
            if not (len(originals) == len(peel_tokens) == len(tail_tokens)):
                raise Refusal('the peel and the tail issue different copies')
            args = [self._fresh(t) for t in originals]
            ends = [self._fresh(t) for t in originals]
            wait = retired.setdefault(id(p.wait), _Retired(p.wait))
            wait.held.update((t.id, a) for t, a in zip(originals, args))
            wait.left.update((t.id, e) for t, e in zip(originals, ends))
            if p.rotate:
                wait.windows.append((p.transfer.dest,
                                     peel_copy.mapping[p.transfer.dest.id]))
            inits += peel_tokens
            carried += args
            yields += tail_tokens
            results += ends

        waits = {key: r.inside() for key, r in retired.items()}
        after = [r.behind() for r in retired.values()]
        if carry:
            inits += [first_word, second_word]
            carried += [own, nxt]
            results += [self._fresh(own), self._fresh(nxt)]
        if stage is not None:
            inits.append(zero)
            carried.append(stage)
            results.append(self._fresh(stage))
        inits += staged.inits
        carried += staged.held
        results += [self._fresh(v) for v in staged.held]
        # The element's entries of the index list the copies read
        # (`BatchLoop._bind_entries`), each with its copy for the first
        # element and for the next: what the loop may carry (`_carry`).
        entries: List[Tuple[Stmt, Optional[Value], Optional[Value]]] = []
        for p in self.plans:
            for s in p.deps:
                if is_entry(s) and all(s is not e for e, _, _ in entries):
                    old = s.target[0]
                    entries.append((s, peel_copy.mapping.get(old.id),
                                    tail_copy.mapping.get(old.id)))
        loop = self._body(heads, tails_reg, tails_shared, tail_flag_stmts,
                          waits, carry, own, nxt, yields, carried, inits,
                          results, top, following, early_rest,
                          early_guard, staged.fetched, entries)
        return before, loop, after

    def _staged(self, taken: set, tail_copy: Clone, before: List[Stmt],
                heads: List[Stmt]) -> '_Staged':
        """The pointers of the elements' own that a transfer at the head
        follows, a stage of their own (`pointer_stage`): the next element's
        is carried into the iteration, read a whole iteration ahead with the
        element after it, and the peel reads the first two elements'.

        At the head the copy for the next element follows its pointer right
        away, and the read of the pointer array would be what the copy waits
        for.  Behind the head -- at the tail, behind a buffer's last access
        -- the read at the head has the body ahead of the transfer as cover,
        and a stage would only hold a register.

        Adds to `before` what the loop starts with and to `heads` what each
        iteration reads for the iteration after it, and has `tail_copy` read
        the carried pointer where it would have read the binding again.
        """
        l = self.l
        bindings: List[Stmt] = []
        if l.pointer_stage and l.strided:
            for p in self.plans:
                if p.rotate and p.owns_pointer:
                    bindings += [s for s in p.deps
                                 if s.attr('element_pointer')
                                 and all(s is not x for x in bindings)]
        out = _Staged(bindings)
        if not bindings:
            return out
        stmts, second = l.successor(l.first, 'ptrSecond')
        before += stmts
        stmts, ahead = l.successor(l.next, 'ptrAhead')
        heads += stmts
        second_copy = Clone(self._fresh, 'second', taken)
        second_copy.given(l.k, second)
        ahead_copy = Clone(self._fresh, 'ahead', taken)
        ahead_copy.given(l.k, ahead)
        for s in bindings:
            owner = next(p for p in self.plans
                         if any(s is d for d in p.deps))
            reads = _closure(s, owner.deps)
            # What two of them read alike -- an element's entry of the index
            # list (`BatchLoop._bind_entries`) -- is read once.
            starts = second_copy.stmts(_unseen(reads, second_copy),
                                       named=True)
            fetch = ahead_copy.stmts(_unseen(reads, ahead_copy), named=True)
            before += starts
            heads += fetch
            old = s.target[0]
            held = self._fresh(old)
            tail_copy.given(old, held)
            if s.attr('extern'):
                tail_copy.spell[str(s.attr('extern'))] = str(held)
            out.inits.append(starts[-1].target[0])
            out.held.append(held)
            out.fetched.append(fetch[-1].target[0])
        return out

    def _spot(self, stmts: List[Stmt], last: int, beyond: int) -> int:
        """Where in `stmts` a transfer for the next element goes: behind
        `last`, the last statement it may not precede, and as late as the
        cover still reaches the most it is issued with (`cover`) -- what
        stands behind it in `stmts` and `beyond`, the stretch of the next
        iteration ahead of the buffer's first access."""
        at = last + 1
        if self.l.cover <= 0:
            return at
        units = [executed((x,)) for x in stmts]
        behind = 0
        for i in range(len(stmts), at, -1):
            if behind + beyond >= self.l.cover:
                return i
            behind += units[i - 1]
        return at

    def _behind_writers(self, rest: List[Stmt]) -> None:
        """Each transfer for the next trip behind the last statement of the
        trip that writes what it reads (`_Plan.writers`), wherever its spot
        was chosen: right behind its buffer's last access, ahead of the
        barrier that closes the trip, or at the tail.  Moved as the block it
        was placed as, which keeps its own order and its place relative to
        the barrier where the writer stands ahead of it."""
        for p in self.plans:
            if not p.writers or not p.tail:
                continue
            ids = {id(w) for w in p.writers}
            last = max((i for i, x in enumerate(rest)
                        if any(id(y) in ids for y in walk_stmts((x,)))),
                       default=None)
            placed = [i for i, x in enumerate(rest)
                      if any(x is s for s in p.tail)]
            if last is None or not placed or placed[0] > last:
                continue
            block = [rest[i] for i in placed]
            for i in reversed(placed):
                del rest[i]
            last -= sum(1 for i in placed if i < last)
            rest[last + 1:last + 1] = block

    def _carry(self, body: List[Stmt], entries, inits: List[Value],
               carried: List[Value], results: List[Value]):
        """`(body, yields)`: `body` with the element's entries of the index
        list the loop carries read from what it carries, and what it yields
        for them; `inits`, `carried` and `results` take theirs.

        The head reads the next element's entry for the copies of the
        bindings there (`entries`, the copy for the next element), and that
        element is the next iteration's own wherever there is a next
        iteration: the successor the loop names is its induction one stride
        on, held at the last element only where no iteration follows.  So
        the loop carries that read into the next iteration in place of the
        one at the top of the element, and the peel's read of the first
        element's starts it -- the first element is the first iteration's
        wherever the loop runs at all.  The element's addresses then wait
        for their pointers, and not for the entry ahead of those.

        Only in a batch loop whose elements are a stride apart -- the
        `while` of a queried loop carries its element alone, as its copies'
        tokens find (`_Loop._plan`) -- and not in a loop whose trips are
        counted, which has no element.  A loop over groups of rows is one:
        the copy for the next group computes each row's element from the
        group's index as the body does (`element`), so it reads the entry
        the next trip reads.  And only where the body keeps something that
        reads the entry: where every address that did was for a transfer
        that moved, what reads it goes (`_drop_unread`), and a carried entry
        would hold a register for nothing.

        Under `auto`, only where holding the entry from the top of the body
        to its first reader keeps clear of the body's pressure peak
        (`entries.cheap_to_hold`).  Where the reader is the element's
        output, behind the products, the entry stays read at the top of the
        element, where the addresses through the list always stood -- for
        SeisSol's `localFlux[0]` at order 6 on sm_90, the machine code of an
        entry read in each address (`entries`).

        A copy for the next element that nothing reads -- its pointers
        carried into the iteration instead (`_staged`), and the entry not
        -- goes.
        """
        if not entries:
            return body, []
        l = self.l
        plain = l.strided and l.kind is None
        kept = (_drop_unread(tuple(body),
                             [d for p in self.plans for d in p.deps])
                if plain else ())
        alive = {id(x) for x in walk_stmts(kept)}
        mapping: Dict[int, Value] = {}
        gone: set = set()
        yields: List[Value] = []
        pressure = None
        for s, first, ahead in entries:
            if (not plain or id(s) not in alive or first is None
                    or ahead is None):
                continue
            if l.carry == 'auto':
                if pressure is None:
                    # Of the body as it stands without the carry: the entry
                    # is read where it was, and what reads it is what stays.
                    pressure = Pressure(kept, l.explicit_simd)
                if not cheap_to_hold(kept, s, pressure=pressure):
                    continue
            held = self._fresh(s.target[0])
            mapping[s.target[0].id] = held
            gone.add(id(s))
            inits.append(first)
            carried.append(held)
            results.append(self._fresh(held))
            yields.append(ahead)
        if mapping:
            # Behind this, the readers of a carried entry are statements of
            # their own, which `_drop_unread` would not know for the copies
            # they are: what the moved transfers alone read goes here.
            body = list(kept)
        read = {v.id for x in walk_stmts(tuple(body)) for v in x.operands()}
        read |= {v.id for v in yields}
        for _, _, ahead in entries:
            if ahead is not None and ahead.id not in read:
                gone |= {id(x) for x in body
                         if any(v.id == ahead.id for v in x.target)}
        if not gone:
            return body, yields
        out = _without(tuple(body), gone)
        if mapping:
            out = substitute(out, mapping)
        return list(out), yields

    def _body(self, heads, tails_reg, tails_shared, tail_flag_stmts, waits,
              carry, own, nxt, yields, carried, inits, results, top,
              following, early_rest=(), early_guard=(),
              fetched=(), entries=()) -> Stmt:
        l = self.l
        region = l.region
        moved = {id(s) for p in self.plans for s in p.transfer.stmts}
        moved |= {id(p.alloc) for p in self.plans if p.alloc_moves}
        # Behind a copy issued at the head, the masked path cannot drain: it
        # would retire the copy just issued as well, and the two paths would
        # hand the next iteration different copies in flight, which a count
        # of groups cannot follow.  So the waits go ahead of the guard, where
        # both paths pass them -- an iteration after a copy at the head was
        # issued, which is all the cover there is to have.
        lift = l.guard_at is not None and any(p.rotate for p in self.plans)
        lifted: List[Stmt] = []
        if lift:
            scope = list(l.scope)
            for p in self.plans:
                if p.wait is None:
                    continue
                # With the comment that says what it waits for.
                at = next(i for i, x in enumerate(scope) if x is p.wait)
                lead = at
                while (lead > 0 and neutral(scope[lead - 1])
                       and id(scope[lead - 1]) not in moved):
                    lead -= 1
                lifted += scope[lead:at] + [waits[id(p.wait)]]
                moved.update(id(x) for x in scope[lead:at + 1])

        def keep(stmts):
            return [waits.get(id(s), s) for s in stmts if id(s) not in moved]

        body = list(region.body)
        terminator = region.terminator
        if terminator is not None:
            body.pop()

        # The head: the next element's dependencies -- its pointer, before
        # the whole body that hides its latency -- and the flag word two
        # elements ahead.
        flag_ahead: List[Stmt] = []
        word_ahead = None
        if carry:
            stmts, ahead = self.l.successor(l.next, 'flagAhead')
            word_stmts, word_ahead = self.l.word(ahead, 'flagWordAhead')
            flag_ahead = stmts + word_stmts

        if l.guard_at is None:
            new = keep(body)
            at = behind_defs(new, heads + flag_ahead)
            new[at:at] = heads + flag_ahead
            rest = new
        else:
            guard = body[l.guard_at]
            pre = keep(body[:l.guard_at])
            cond = guard.cond
            if carry:
                # The guard reads the word the iteration came in with.  The
                # read of the element's flag it replaces goes, unless
                # something else reads it.
                stmts, allowed = self.l.flag(own, 'allowed')
                users = [x for x in walk_stmts(tuple(body)) if x is not guard
                         and any(v.id == cond.id for v in x.operands())]
                if not users:
                    pre = [s for s in pre
                           if not any(v.id == cond.id for v in s.target)]
                pre += stmts
                cond = allowed
            at = behind_defs(pre, heads + flag_ahead)
            pre[at:at] = heads + flag_ahead
            pre += lifted
            then = keep(guard.regions[0].body)
            later = body[l.guard_at + 1:]
            masked_arm: List[Stmt] = []
            for p, tail, masked in early_guard:
                dest = p.transfer.dest
                last = _last_access(then, dest)
                if last is None or _last_access(later, dest) is not None:
                    # Read behind the guard as well: the tail is the first
                    # place the buffer is done with.
                    tails_reg.extend(tail)
                    continue
                if tail_flag_stmts:
                    # The next element's flag, ahead of both arms.
                    pre += tail_flag_stmts
                    tail_flag_stmts = []
                first = _first_access(then, dest)
                beyond = (executed(keep(later)) + executed(pre)
                          + executed(then[:first]))
                at = self._spot(then, last, beyond)
                then[at:at] = tail
                masked_arm += masked
            regions = [replace(guard.regions[0], body=tuple(then))]
            rest_else = list(guard.regions[1].body if len(guard.regions) > 1
                             else ())
            if waits and not lift:
                # A masked element skips the waits at its consumers, and what
                # they would have retired is still in flight into the buffer
                # the tail fills again -- and the copies of one thread to
                # one place land in no promised order, so the older one could
                # land last.  So it is retired on that path as well: a drain,
                # since a completion token is consumed once.
                drain = waits[next(iter(waits))]
                drain = Stmt(op=Op.WAIT, pure=False, movable=False,
                             effect=drain.effect)
                rest_else.append(drain)
            if masked_arm:
                # A masked element is done with the buffer at once: its
                # successor's transfer goes out in the other arm.
                rest_else += masked_arm
            if (waits and not lift) or masked_arm:
                regions.append(Region(args=(), body=tuple(rest_else)))
            guard = replace(guard, args=(cond,) + tuple(guard.args[1:]),
                            regions=tuple(regions))
            rest = keep(body[l.guard_at + 1:])
            new = pre + [guard]

        # The tail: register transfers ahead of the barrier that closes the
        # iteration, shared ones behind it, where it fences this iteration's
        # reads against the write.
        closing = max((i for i, s in enumerate(rest) if s.op is Op.BARRIER),
                      default=None)
        for p, tail in early_rest:
            # Right behind the last access to the buffer, behind the next
            # element's dependencies at the head.  A copy into shared memory
            # where a barrier closes the iteration stays behind it.
            dest = p.transfer.dest
            last = _last_access(rest, dest)
            if last is None or (p.transfer.shared and closing is not None):
                (tails_shared if p.transfer.shared else tails_reg).extend(tail)
                continue
            floor = max((i for i, x in enumerate(rest)
                         if any(x is h for h in heads)), default=-1)
            first = _first_access(rest, dest)
            at = self._spot(rest, max(last, floor),
                            executed(rest[:first]) if first is not None
                            else 0)
            rest[at:at] = tail
            if closing is not None and at <= closing:
                closing += len(tail)
        if closing is None:
            rest += tail_flag_stmts + tails_reg + tails_shared
        else:
            rest[closing + 1:closing + 1] = tails_shared
            rest[closing:closing] = tail_flag_stmts + tails_reg
        if l.kind is not None:
            self._behind_writers(rest)
        if l.guard_at is not None:
            new += rest
        new = top + new
        new, entry_yields = self._carry(new, entries, inits, carried,
                                        results)

        yielded = list(terminator.args if terminator is not None else ())
        yielded += yields
        if carry:
            yielded += [nxt, word_ahead]
        if following is not None:
            yielded.append(following)
        yielded += fetched
        yielded += entry_yields
        if yielded:
            new.append(replace(terminator, args=tuple(yielded))
                       if terminator is not None
                       else Stmt(op=Op.YIELD, args=tuple(yielded), pure=False,
                                 movable=False))
        return replace(
            l.loop,
            target=l.loop.target + tuple(results),
            args=l.loop.args + tuple(inits),
            regions=(Region(args=region.args + tuple(carried),
                            body=tuple(new)),))

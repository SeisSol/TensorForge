# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""Pseudo-IR: the verifier and the passes.

All passes are pure functions ``body -> body``.  Nothing mutates in place, so
dumping between passes is a one-liner and a bad pass can never corrupt the
input it was handed.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import (Any, Dict, FrozenSet, Iterator, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from tensorforge.common.basic_types import Datatype

from .schedule import can_reorder
from .core import (RELAXED, Access, BufferType, Effect, IRError, MemSpace, Op,
                   Operand, Region, RegisterLayout, ScalarType, Stmt,
                   TokenType, Value, accesses_conflict, base_elem,
                   collect_accesses, collect_effect, deep_uses, def_use,
                   join_layout, replace, value_operands, walk_stmts,
                   written_in_place, Uniformity, Participants)
from .asyncmem import check_commits, check_tokens
from .block_reads import is_comment
from . import engines
from . import roles as role_split
from . import rings as ring_acts
from .buffers import verify_buffer
from .tensors import verify_tensor
from .transfers import tagged


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #

_INTEGER_ONLY = frozenset({'bitand', 'bitor', 'bitxor', 'shl', 'shr', 'rem',
                          'popcount'})
_FLOAT_TYPES = frozenset({Datatype.F16, Datatype.F32, Datatype.F64})


def verify(body: Tuple[Stmt, ...], strict: bool = True,
           lanes: Optional[int] = None) -> List[str]:
    """Structural, SSA, uniformity and buffer-bounds checks.

    Returns a list of diagnostics.  With ``strict`` it raises on the first
    batch instead, which is what ``gen_ir`` should do in debug builds.
    Raw statements (``raw*``) are checked more loosely on purpose --- they are
    opaque by construction, and a hard error there would reject every body
    that uses one.  ``lanes`` is how many lanes a multiplication has, where
    the caller knows: a single one has none to differ from.
    """
    diag: List[str] = []

    try:
        defs, uses = def_use(body)  # single-assignment / single-binding
        diag.extend(check_tokens(body, defs, uses))
        diag.extend(check_commits(body))
    except IRError as e:
        diag.append(str(e))

    _check_scope(body, set(), diag, reachable_at=Uniformity.GRID, lanes=lanes)
    diag.extend(_check_agreement(body))
    diag.extend(_check_dangling_names(body))
    diag.extend(_check_buffer_bounds(body))

    if diag and strict:
        raise IRError('pseudo-IR verification failed:\n  ' + '\n  '.join(diag))
    return diag


def _check_buffer_bounds(body: Tuple[Stmt, ...]) -> List[str]:
    """Every access lands inside the buffer it names.

    A register array is a fixed number of registers, and an index one past
    either end is a neighboring register or a spill slot -- a value that is
    wrong without being absent, so it survives every check that asks whether
    something was computed.  A host interpreter does not see it either: it
    keeps registers in a dict, serves index -1, and answers.

    Only what the IR can resolve is checked.  The index of an access built
    through `Symbol.build_address` is an expression tree over loop counters
    with stated bounds, which is enough to bound it; an index that arrives as
    raw text is opaque and passes silently.  Which accesses those are depends
    on how the body was built, so this reports what it can prove wrong rather
    than claiming coverage it does not have.
    """
    sizes: Dict[int, int] = {}
    named: Dict[str, int] = {}
    counters: Dict[int, Tuple[int, int]] = {}
    defs: Dict[int, Stmt] = {}

    for s in walk_stmts(body):
        for t in s.target:
            defs[t.id] = s
        if s.op == Op.ALLOC and isinstance(getattr(s.target[0], 'type', None),
                                           BufferType):
            buffer = s.target[0].type
            if buffer.space == MemSpace.REGISTER and buffer.shape:
                count = 1
                for extent in buffer.shape:
                    count *= extent
                array = s.target[0]
                sizes[array.id] = count
                # A name is a debug fragment several arrays can share -- the
                # image every lane keeps of its own part of a buffer is an
                # `own`, one per buffer (`pir.carry.keep_own`).  Through a
                # name, only an index past the largest of them is wrong
                # whichever is meant.
                named[array.hint] = max(named.get(array.hint, 0), count)
        if s.op == Op.FOR and s.regions and len(s.args) >= 3:
            start, stop, step = s.args[0], s.args[1], s.args[2]
            if all(isinstance(a, int) for a in (start, stop, step)) and step > 0:
                for counter in s.regions[0].args:
                    counters[counter.id] = (start, stop - 1)

    def bounds(x: Operand, depth: int = 0) -> Optional[Tuple[int, int]]:
        if isinstance(x, int):
            return (x, x)
        if not isinstance(x, Value) or depth > 24:
            return None
        if x.id in counters:
            return counters[x.id]
        s = defs.get(x.id)
        if s is None:
            return None
        if s.op == Op.CONST and s.args and isinstance(s.args[0], int):
            return (s.args[0], s.args[0])
        if s.op not in ('add', 'sub', 'mul') or len(s.args) != 2:
            return None
        left, right = bounds(s.args[0], depth + 1), bounds(s.args[1], depth + 1)
        if left is None or right is None:
            return None
        if s.op == 'add':
            return (left[0] + right[0], left[1] + right[1])
        if s.op == 'sub':
            return (left[0] - right[1], left[1] - right[0])
        corners = [a * b for a in left for b in right]
        return (min(corners), max(corners))

    diag: List[str] = []
    for s in walk_stmts(body):
        if s.op == Op.LOAD:
            base, index = (s.args + (None, None))[0], (s.args + (None, None))[1]
        elif s.op == Op.STORE:
            base, index = (s.args + (None,) * 3)[0], (s.args + (None,) * 3)[2]
        else:
            continue
        # A buffer reaches an access either as the `alloc` result itself,
        # which is the array, or as the symbol it was declared for, which
        # spells it by name.
        if isinstance(base, Value):
            name, size = str(base), sizes.get(base.id)
        else:
            name = getattr(base, 'name', None)
            size = named.get(name)
        if size is None or index is None:
            continue
        span = bounds(index)
        if span is None:
            continue
        low, high = span
        if low < 0 or high >= size:
            diag.append(f'{s.op}: {name} holds {size} elements and is '
                        f'addressed at {low}..{high}')
    return diag


_NAMED = re.compile(r'\bv(\d+)_\w*\b')


def check_barrier_budget(body: Tuple[Stmt, ...], mults_per_block: int,
                         separable: Optional[int]) -> List[str]:
    """Whether the block tells its multiplications apart at the barriers of
    a finished body.

    Where the target meets one multiplication on a rendezvous of its own --
    a named barrier on CUDA, numbered by the multiplication, a barrier
    object on gfx12.5, one a multiplication of the block -- a block holds
    as many multiplications as it has rendezvous (`separable`,
    `Target.separable_mults`, None for no limit), and one more waits at a
    barrier that does not exist.  The thread-block policy sizes the block to
    that count from a prediction, whether the section will hold a barrier at
    all; this weighs the count against the objects the body's barriers take
    (`engines.object_demand`).
    """
    if separable is None or mults_per_block <= separable:
        return []
    if engines.object_demand(body, mults_per_block) > separable:
        return [f'a barrier of one multiplication in a block of '
                f'{mults_per_block} multiplications, where the target '
                f'meets {separable} apart (`Target.separable_mults`): '
                f'the multiplications past them wait at a barrier that '
                f'does not exist']
    return []


def _check_dangling_names(body: Tuple[Stmt, ...]) -> List[str]:
    """Raw text must not name a value that no statement defines.

    A value's *name* is often interpolated into text the IR cannot rewrite.
    `escapes` protects such a value from being folded, eliminated or inlined
    --- but a pass that forgets the marker leaves the text pointing at
    nothing, and the result is generated source that does not compile.  Cheap
    to check, and it catches the whole class at once.
    """
    defined = set()
    for s in walk_stmts(body):
        for t in s.target:
            defined.add(t.id)
        for r in s.regions:
            for a in r.args:
                defined.add(a.id)
    seen, diag = set(), []
    for s in walk_stmts(body):
        if not s.text:
            continue
        for m in _NAMED.finditer(s.text):
            ident = int(m.group(1))
            if ident not in defined and m.group(0) not in seen:
                seen.add(m.group(0))
                diag.append(f'{s.op}: raw text names {m.group(0)}, which no '
                            f'statement defines')
    return diag


def _typeof(x: Operand):
    return x.type if isinstance(x, Value) else None


def _holds(result, type_) -> bool:
    """Whether a result of type `result` takes a value of `type_` as it is:
    its own type, or for a number a truth value, which the assignment that
    hands it over makes 0 or 1."""
    if type_ is None or type_ == result:
        return True
    return (all(isinstance(t, ScalarType) and t.length is None
                for t in (result, type_)) and type_.base == Datatype.BOOL)


def _same_types(a: Sequence[Operand], b: Sequence[Value]) -> bool:
    return len(a) == len(b) and all(_holds(y.type, _typeof(x))
                                    for x, y in zip(a, b))


def _brought_together(s: Stmt) -> bool:
    """Whether the lanes hold the same in what `s` makes, though its
    uniformity does not say so.

    What one lane hands to all of them -- a relayout, a text that reads other
    lanes -- has the uniformity its operand had: a caller may narrow that and
    never widen it (`build._stated`).  And so does what is computed from such
    values alone.  Where the claim is wrong it is wrong at the first of them,
    which is reported."""
    if s.op == Op.RELAYOUT or s.attr('crosslane') or s.attr('alike'):
        return True
    own = [v for v in s.operands() if v.uniformity <= Uniformity.LANE]
    return bool(own) and all(v.layout is not None
                             and not v.layout.is_distributed for v in own)


def _agreed(x: Operand) -> Uniformity:
    """How far the threads agree on `x` by all that is said of it: a value
    whose layout has every lane hold the same is one that the multiplication
    agrees on, whatever its uniformity claims (`_brought_together`)."""
    if not isinstance(x, Value):
        return Uniformity.GRID
    if x.layout is not None and not x.layout.is_distributed:
        return max(x.uniformity, Uniformity.MULT)
    return x.uniformity


def _made_of(s: Stmt) -> Iterator[Tuple[str, Value, Tuple[Operand, ...]]]:
    """The numbers and addresses that `s` makes, by the name of their part in
    it, each with all that it is made of.  None that one lane hands to the
    others or that a lane reads out of registers of its own.  A lane that a
    predicate holds off has nothing, and is not asked, unless the statement
    says what it has (`other`, `unstored`)."""
    made: List[Tuple[str, Value, Tuple[Operand, ...]]] = []
    if s.op == Op.IF and len(s.regions) == 2:
        for t, a, b in zip(s.target, *(r.yielded for r in s.regions)):
            made.append(('result', t,
                         (a,) if a is b else (s.args[0], a, b)))
    elif s.op == Op.FOR:
        counter, *carried = s.regions[0].args
        lo, hi, step = s.args[:3]
        ends = tuple(zip(s.loop_inits, s.regions[0].yielded))
        made.append(('counter', counter, (lo, step)))
        made += [('carried value', v, at) for v, at in zip(carried, ends)]
        made += [('result', t, at + (lo, hi, step))
                 for t, at in zip(s.target, ends)]
    elif s.op == Op.WHILE:
        made.append(('counter', s.induction,
                     (s.loop_init, *s.regions[0].yielded)))
    elif not s.regions and not (
            s.op in (Op.RELAYOUT, Op.ALLOC) or s.attr('alike')
            or _broadcasts(s) or _of_the_lane(s)):
        beside = ((s.predicate, s.attr('other'))
                  if s.attr('other') is not None or s.attr('unstored') else ())
        made += [('value', t, (*s.args, *beside)) for t in s.target]
    for part, v, of in made:
        if isinstance(v.type, (ScalarType, BufferType)):
            yield part, v, of


def _broadcasts(s: Stmt) -> bool:
    """Whether `s` reads one lane's element of a value spread over the lanes
    into one that every lane holds (`IRBuilder.lane_broadcast`)."""
    return (s.op == Op.EXTRACT and isinstance(s.args[0], Value)
            and s.args[0].distributed and s.target[0].layout is not None
            and not s.target[0].distributed)


def _of_the_lane(s: Stmt) -> bool:
    """Whether `s` reads registers: every lane has an array of its own, and
    an index that all of them agree on says nothing of what stands there."""
    return s.op == Op.LOAD and any(a.space is MemSpace.REGISTER
                                   for a in s.accesses)


def _check_agreement(body: Tuple[Stmt, ...]) -> List[str]:
    """No value is said to be the same for more threads than what it is made
    of (`Value.uniformity`).

    How far a region is entered by all is read off its condition
    (`_entry_uniformity`), and with it which barriers may stand in it: a flag
    that differs between the elements of a block and claims the whole launch
    lets a barrier of the block through, which some of its threads never
    reach.

    A value that is written in place (`IRBuilder.declare`) is made of all
    that is written to it, by the threads that come there."""
    diag = []
    declared: Dict[int, Uniformity] = {}

    def ask(s: Stmt, part: str, v: Value, held: Uniformity) -> None:
        if v.uniformity > held:
            diag.append(f'{s.op}: {part} {v!r} is said to be the same '
                        f'{v.uniformity.name.lower()}-wide, and what it '
                        f'is made of is so {held.name.lower()}-wide')

    def walk(stmts: Tuple[Stmt, ...], reached: Uniformity) -> None:
        for s in stmts:
            for part, v, of in _made_of(s):
                ask(s, part, v, min(map(_agreed, of), default=Uniformity.GRID))
            if s.op == Op.DECLARE:
                declared.update((t.id, reached) for t in s.target)
            for v in written_in_place(s):
                of = () if s.attr('alike') else s.args
                held = min((_agreed(x) for x in (*of, s.predicate)
                            if x is not v), default=Uniformity.GRID)
                if reached < declared.get(v.id, Uniformity.GRID):
                    held = min(held, reached)
                ask(s, 'declared value', v, held)
            if s.regions:
                inside = min(reached, _entry_uniformity(s))
                for r in s.regions:
                    walk(r.body, inside)

    walk(body, Uniformity.GRID)
    return diag


def _less(v: Value, of: Tuple[Operand, ...]
          ) -> Optional[Tuple[Uniformity, Optional[RegisterLayout]]]:
    """What may be said of `v`, which is made of `of`, where more is said of
    it: how far the threads agree on it, and how it is spread."""
    held = min(map(_agreed, of), default=Uniformity.GRID)
    if v.uniformity <= held:
        return None
    if (held <= Uniformity.LANE and v.layout is not None
            and not v.layout.is_distributed):
        return held, join_layout(of)
    return held, v.layout


def settle(loop: Stmt) -> None:
    """Say of what `loop` carries, and of all that is made of it, how far the
    threads agree on it: in place, for the builder that is about to close the
    loop.

    That takes what a trip hands to the next, which the body has to be built
    for.  Until then a carried value is taken to be what it starts at
    (`IRBuilder.for_`), and a sum that starts at a number would be one number
    for the whole launch, with whatever the body computes from it."""
    changed: Set[int] = set()
    moved = True
    while moved:
        moved = False
        for s in walk_stmts((loop,)):
            if s is not loop and changed.isdisjoint(deep_uses(s)):
                continue
            for _, v, of in _made_of(s):
                less = _less(v, of)
                if less is None or v is loop.induction:
                    continue
                object.__setattr__(v, 'uniformity', less[0])
                object.__setattr__(v, 'layout', less[1])
                changed.add(v.id)
                moved = True


def lower_claims(body: Tuple[Stmt, ...], told: Mapping[int, Value],
                 changed: FrozenSet[int] = frozenset()) -> Tuple[Stmt, ...]:
    """`body` with the values of `told`, each by the id it has in `body` as
    well, and with nothing that is made of them, or of the values that
    `changed` names, said to be the same for more threads than they are.

    For a pass that has a statement read another value than it did, one that
    the lanes agree less far on (`forward`).  What is made of it was said to
    be as alike as what stood there before."""
    now = dict(told)
    moved = set(changed) | now.keys()

    def named(x: Operand) -> Operand:
        return now.get(x.id, x) if isinstance(x, Value) else x

    again = True
    while again:
        again = False
        for s in walk_stmts(body):
            if moved.isdisjoint(deep_uses(s)):
                continue
            for _, v, of in _made_of(s):
                v = named(v)
                less = _less(v, tuple(map(named, of)))
                if less is not None:
                    now[v.id] = replace(v, uniformity=less[0],
                                        layout=less[1])
                    moved.add(v.id)
                    again = True

    def renamed(stmts: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        out = []
        for s in stmts:
            if not (now.keys().isdisjoint(deep_uses(s))
                    and now.keys().isdisjoint([t.id for t in s.target])):
                s = replace(
                    s, target=tuple(map(named, s.target)),
                    args=tuple(map(named, s.args)),
                    predicate=named(s.predicate),
                    regions=tuple(replace(r, args=tuple(map(named, r.args)),
                                          body=renamed(r.body))
                                  for r in s.regions))
            out.append(s)
        return tuple(out)

    return renamed(body) if now else body


def _risen(s: Stmt) -> set:
    """The copies' tokens that rise out of `s`'s regions into the scope
    around it.  Tokens rise out of the regions that issued them
    (`asyncmem.place_commits`): a hop loop issues a copy every trip and a
    lane-predicated hop under its guard, and the wait that retires them
    stands behind the region, where the commit closes their group.  A token
    a loop carries across its back edge is consumed by its yield inside;
    waited for behind the loop as well, it would be consumed twice, which
    `check_tokens` reports.  A `load.async` token does not rise: it is the
    value its wait produces."""
    return {t.id for r in s.regions for x in walk_stmts(r.body)
            if x.op == Op.COPY_ASYNC for t in x.target}


def _check_scope(body: Tuple[Stmt, ...], live: set, diag: List[str],
                 reachable_at: Uniformity, in_while: bool = False,
                 role_level: Optional[Uniformity] = None,
                 role: Optional[Any] = None,
                 lanes: Optional[int] = None) -> set:
    """``live`` is the set of value ids visible from enclosing scopes; the
    answer is the set at the end of this one.

    ``in_while`` says whether this body is a queried loop's region, which is
    the only place an ``Op.EXIT`` may sit.  ``role_level`` is how uniformly
    the innermost role of a block in roles enters this body, and ``role``
    which role that is (`pir.roles`): None in a link's second region that
    goes on to the next link, which is no role of its own.  ``lanes`` is how
    many lanes a multiplication has (`verify`).
    """
    live = set(live)

    for i, s in enumerate(body):
        # -- operand dominance ------------------------------------------- #
        for v in s.operands():
            if v.id not in live:
                diag.append(f'{s.op}: operand {v!r} used before definition')

        # -- a wide access carries the alignment it needs -------------------- #
        #
        # `*(T4*)&buf[i]` is undefined unless that address is 16-byte aligned,
        # and nothing in the IR can decide whether it is: the index is an
        # expression, frequently a string, and the base's guarantee lives on
        # the frontend's tensor rather than on the buffer value.  So the claim
        # travels with the access and is checked for *sufficiency* here.
        #
        # Missing is the case worth catching.  A width chosen without anyone
        # asking about alignment has no symptom until a tensor happens not to
        # be padded.
        if s.op in (Op.LOAD, Op.STORE):
            carrier = s.target[:1] if s.op == Op.LOAD else s.args[1:2]
            # What a lane moves is the statement's `width`, and it has to be
            # what the value's type says: the emitter spells the access from
            # the type and the engines read the width, and a pass that changed
            # one and not the other would have them disagree unseen.
            moved = s.attr('width')
            if moved is not None and carrier:
                said = engines.width_of(getattr(carrier[0], 'type', None),
                                        s.args[0] if s.args else None)
                if said is not None and said != moved:
                    diag.append(f'{s.op}: moves {moved} bytes a lane by its '
                                f'width and {said} by its type')
            wide = [t for t in carrier
                    if isinstance(getattr(t, 'type', None), ScalarType)
                    and t.type.length is not None]
            if wide:
                need = (moved if moved is not None
                        else wide[0].type.length * wide[0].type.base.size())
                claim = s.attr('align')
                if s.attr('engine') is not None:
                    # A message, which no cast spells: what it asks of its
                    # address is its engine's to say
                    # (`engines.transfer_engine_refusal`).
                    pass
                elif claim == RELAXED:
                    # Spelled with an element-aligned type, so there is no
                    # alignment to prove: the compiler splits the access
                    # rather than emitting one the hardware needs aligned.
                    # The register side takes this route because a private
                    # address cannot be made contiguous at all.
                    pass
                elif claim is None:
                    diag.append(
                        f'{s.op}: {wide[0].type} access carries no alignment '
                        f'claim; a {need}-byte reinterpret cast needs one and '
                        f'the IR cannot derive it from the address')
                elif claim < need:
                    diag.append(
                        f'{s.op}: {wide[0].type} access needs {need}-byte '
                        f'alignment but only {claim} is claimed')

            # -- ... and the element of the buffer it goes through --------- #
            #
            # The cast is spelled from the value's type, not the buffer's, so
            # a value of another element is not converted but reinterpreted:
            # `*(VectorRelaxedT<float, 2>*)&s28[i] = v` wrote 8 bytes of
            # float bits over two of SeisSol's `damageStep` booleans at a lead
            # width of two -- 1.0f is the byte 0x00 where the first one sits
            # -- and the double temporary of `toCanonical` in single precision
            # took float pairs, and its float image double pairs, past its
            # end.  Scalar accesses convert as an assignment does and are
            # left alone.
            if wide and s.args:
                elem = base_elem(s.args[0])
                if elem is not None and wide[0].type.base != elem:
                    diag.append(
                        f'{s.op}: {wide[0].type} access through a buffer of '
                        f'{elem}; a wide access reinterprets its bytes rather '
                        f'than converting them')

        # -- distribution agrees with uniformity --------------------------- #
        #
        # The other direction of the rule `Value.__post_init__` enforces.
        # There, a distributed layout narrows an over-broad uniformity, which
        # is always safe.  Here: a value the builder called lane-varying whose
        # layout says every lane holds the same thing.  That cannot be
        # narrowed away -- one of the two is simply wrong, and which one is
        # not decidable from here -- so it is reported rather than repaired.
        #
        # An untracked layout is not checked.  `None` means unknown, and
        # unknown disagrees with nothing.  Nor is what one lane handed to all
        # of them, whose uniformity is the operand's (`_brought_together`).
        for t in s.target:
            if (lanes != 1 and t.layout is not None
                    and not t.layout.is_distributed
                    and t.uniformity <= Uniformity.LANE
                    and not _brought_together(s)):
                diag.append(
                    f'{s.op}: {t!r} is lane-varying but its layout says every '
                    f'lane holds the same element; one of the two is wrong')

        # -- predicate ----------------------------------------------------- #
        if s.predicate is not None:
            t = s.predicate.type
            if not (isinstance(t, ScalarType) and t.base.name == 'BOOL'):
                diag.append(f'{s.op}: predicate {s.predicate!r} is not bool')

        # -- terminator placement ------------------------------------------ #
        if s.op == Op.YIELD and i != len(body) - 1:
            diag.append('yield must be the last statement of a region')

        # -- a barrier may not out-reach the region it sits in -------------- #
        #
        # Legal iff every thread the barrier waits for actually gets here.
        # Asking only "is this region divergent at all" would forbid a
        # multiplication-wide barrier inside a multiplication-wide loop -- a
        # rendezvous of exactly the threads that agree on the trip count, and
        # therefore fine.
        # A role's rendezvous: on its named object, every thread of the
        # role arriving -- not the setup of an object, which the block
        # does ahead of the roles, nor an mbarrier the role waits on.
        role_barrier = (s.effect & Effect.BARRIER and s.op in engines.REGISTRY
                        and s.op != Op.SYNC_INIT
                        and getattr(engines.object_of(s), 'participants',
                                    None) is Participants.ROLE
                        and engines.object_of(s).kind
                        is engines.SyncKind.NAMED)
        if role_barrier:
            # Every thread of its role arrives: legal where the role is
            # entered as a block is, inside the roles of a block alone.
            obj = engines.object_of(s)
            if role_level is None:
                diag.append(f'{s.op}: a role\'s barrier outside the roles of '
                            f'a block (`IRBuilder.roles`)')
            elif role_level < Uniformity.BLOCK:
                diag.append(
                    f'{s.op}: a role\'s barrier in a region its role only '
                    f'reaches uniformly at {role_level.name.lower()} level; '
                    f'the threads of the role that took another path never '
                    f'arrive (deadlock, not a wrong answer)')
            elif role is None:
                diag.append(f'{s.op}: a role\'s barrier in a split\'s second '
                            f'region that goes on to the next link, no '
                            f'role\'s (`pir.roles`)')
            elif (obj.ident, obj.threads) != (role.ident, role.threads):
                # The id is each thread's own role's, but the count is the
                # role's the barrier was made for: another role's threads
                # would wait for a count their role never reaches.
                diag.append(
                    f'{s.op}: a barrier of {obj.threads} threads meeting on '
                    f'{obj.ident} in the region of the role {role.name}, '
                    f'{role.threads} threads meeting on {role.ident} '
                    f'(deadlock, not a wrong answer)')
        elif s.effect & Effect.BARRIER:
            scope = engines.arrival_of(s)
            if reachable_at < scope:
                diag.append(
                    f'{s.op}: {scope.name.lower()}-wide barrier in a region '
                    f'only reached uniformly at {reachable_at.name.lower()} '
                    f'level; the threads that took another path never arrive '
                    f'(deadlock, not a wrong answer)')

        # -- a ring's acts in the roles it names ---------------------------- #
        #
        # Its producer acquires, copies into and publishes a slot, its
        # consumers take and release it (`rings.refusal`): a wait on the
        # other side waits for a phase its own role completes.
        why = ring_acts.refusal(s, None if role is None else role.name)
        if why is not None:
            diag.append(why)

        # -- a transfer goes through an engine of its op ------------------ #
        why = engines.transfer_engine_refusal(s)
        if why is not None:
            diag.append(why)
        # ... with a cache policy its engine takes
        why = engines.cache_refusal(s)
        if why is not None:
            diag.append(why)

        # -- op-specific --------------------------------------------------- #
        if s.op == Op.IF:
            if not 1 <= len(s.regions) <= 2:
                diag.append('if: expects one or two regions')
            if s.attr('roles'):
                # A split into roles holds the shape of its chain, strictly
                # (`roles.chain_refusal`): a statement a pass moved between
                # two links would run on the threads of several roles.
                why = role_split.chain_refusal(s)
                if why is not None:
                    diag.append(f'if: {why}')
            if len(s.args) != 1:
                diag.append('if: expects exactly one condition operand')
            for r in s.regions:
                if r.args:
                    diag.append('if: regions take no arguments')
                if s.target and r.terminator is None:
                    diag.append('if: region producing results must end in yield')
                elif s.target and not _same_types(r.yielded, s.target):
                    diag.append('if: yielded arity/type does not match results')
            if s.target and len(s.regions) != 2:
                diag.append('if: producing results requires an else region')

        elif s.op == Op.FOR:
            if len(s.regions) != 1:
                diag.append('for: expects exactly one region')
            elif len(s.args) < 3:
                diag.append('for: expects lo, hi, step and one init per iter_arg')
            else:
                r = s.regions[0]
                if not r.args:
                    diag.append('for: region must bind the induction variable')
                else:
                    n = len(r.args) - 1
                    if n != len(s.loop_inits):
                        diag.append('for: iter_args and inits disagree in arity')
                    if n != len(s.target):
                        diag.append('for: iter_args and results disagree in arity')
                    if n and r.terminator is None:
                        diag.append('for: loop carrying values must end in yield')
                    elif n and not _same_types(r.yielded, r.args[1:]):
                        diag.append('for: yielded types do not match iter_args')

        elif s.op == Op.WHILE:
            if len(s.regions) != 1:
                diag.append('while: expects exactly one region')
            elif len(s.regions[0].args) != 1:
                diag.append('while: the region binds the induction variable '
                            'and nothing else')
            elif len(s.args) != 1:
                diag.append('while: expects exactly one init operand')
            elif s.target:
                diag.append('while: carries its induction variable only and '
                            'produces no result')
            else:
                r = s.regions[0]
                if r.terminator is None or len(r.yielded) != 1:
                    diag.append('while: the region must end in a yield of the '
                                'next induction value')
                elif not _same_types(r.yielded, (s.induction,)):
                    diag.append('while: the yielded successor does not have '
                                'the induction variable\'s type')
                if not s.exits:
                    diag.append('while: no exit in the region, so the loop '
                                'has no trip count at all')

        elif s.op == Op.EXIT:
            if len(s.args) != 1 or s.target or s.regions:
                diag.append('exit: takes exactly one condition and nothing else')
            elif not isinstance(_typeof(s.args[0]), ScalarType):
                diag.append('exit: the condition must be a scalar')
            if s.predicate is not None:
                # A predicate becomes an enclosing guard, which would put the
                # exit one region deeper than the loop it leaves and out of
                # reach of the rule below.  A conjunction belongs in the
                # condition.
                diag.append('exit: must not be predicated; conjoin the '
                            'predicate into the condition instead')
            if not in_while:
                diag.append('exit: must sit directly in the region of a '
                            '`while`; nested, the condition it fires on is no '
                            'longer the one the loop is entered under')

        elif s.op == Op.MATH:
            if len(s.target) != 1 or not 1 <= len(s.args) <= 2:
                diag.append('math: needs one target and one or two operands')
            if s.attr('fn') is None:
                diag.append('math: no operation (`fn`)')
        elif s.op == Op.RAWEXPR:
            if len(s.target) != 1 or s.text is None:
                diag.append('rawexpr: needs exactly one target and text')
            if s.pure and (s.effect & Effect.UNKNOWN):
                diag.append('rawexpr: opaque text must not be marked pure')

        elif s.op == Op.RAWSTMT:
            if s.target or s.text is None:
                diag.append('rawstmt: needs text and no target')
            if s.attr('fmt') and '{0}' not in (s.text or ''):
                # `fmt` says the emitter fills the operands in; a text that
                # baked a value's *name* in instead survives every pass and
                # then loses its definition to inlining.
                diag.append('rawstmt: marked fmt but the text has no {0} '
                            'placeholder')

        elif s.op == Op.RAWBLOCK:
            if len(s.regions) != 1 or s.text is None:
                diag.append('rawblock: needs text and exactly one region')

        elif s.op in engines.REGISTRY:
            diag.extend(engines.verify_engine(s))

        elif s.op == Op.DECLARE:
            if len(s.target) != 1 or s.args or s.regions or s.text is not None:
                diag.append('declare: needs exactly one target and nothing else')
            if s.predicate is not None:
                # There is no initializer to turn into a select, and wrapping
                # the declaration in a guard would scope the value inside it.
                diag.append('declare: must not be predicated')
            if s.target and isinstance(s.target[0].type, BufferType):
                diag.append('declare: a buffer comes from alloc, not declare')

        elif s.op == Op.PACK:
            if len(s.target) != 1:
                diag.append('pack: produces exactly one value')
            elif isinstance(s.target[0].type, ScalarType):
                n = s.target[0].type.length
                if n is None:
                    diag.append('pack: the result must be a vector type')
                elif n != len(s.args):
                    diag.append(f'pack: {len(s.args)} parts for a {n}-vector')

        elif s.op == Op.EXTRACT:
            if len(s.target) != 1 or len(s.args) != 1:
                diag.append('extract: takes one vector and produces one value')
            elif isinstance(s.args[0], Value) and isinstance(s.args[0].type, ScalarType):
                vec, out = s.args[0], s.target[0]
                n = vec.type.length
                lane = s.attr('lane')
                if (n is None and vec.distributed and out.layout is not None
                        and not out.distributed):
                    # One lane's element of a value spread over the lanes,
                    # read into one every lane holds: under an explicit
                    # vector the lanes are the vector's elements, and this is
                    # its broadcast (`IRBuilder.lane_broadcast`).
                    n = vec.lane_span()
                if n is None:
                    diag.append('extract: the operand must be a vector')
                elif not isinstance(lane, int) or not 0 <= lane < n:
                    diag.append(f'extract: lane {lane} out of range for a '
                                f'{n}-vector')

        elif s.op == Op.ACCUM:
            if s.target or len(s.args) != 2:
                diag.append('accum: takes a target operand and a value, '
                            'and produces nothing')
            elif not isinstance(s.args[0], Value):
                diag.append('accum: the accumulated register must be a value')

        elif s.op == Op.ALLOC:
            if len(s.target) != 1 or not isinstance(s.target[0].type, BufferType):
                diag.append('alloc: must produce exactly one buffer value')

        elif s.op in (Op.LOAD, Op.STORE):
            if not s.accesses:
                diag.append(f'{s.op}: must declare at least one access')
            if s.attr('engine') == 'buffer':
                diag.extend(verify_buffer(s))

        elif s.op == Op.RESOURCE:
            diag.extend(verify_buffer(s))

        elif s.op in _INTEGER_ONLY:
            for x in list(s.args) + list(s.target):
                t = _typeof(x) if not isinstance(x, Value) else x.type
                if isinstance(t, ScalarType) and t.base in _FLOAT_TYPES:
                    diag.append(f'{s.op}: bitwise/shift operand {x!r} is '
                                f'floating point')

        elif s.op == Op.LOAD_ASYNC:
            if len(s.target) != 1 or not isinstance(s.target[0].type, TokenType):
                diag.append('load.async: must produce exactly one token')
            if not s.accesses:
                diag.append('load.async: must declare its read')
            if not (s.effect & Effect.ASYNC):
                diag.append('load.async: must carry Effect.ASYNC')

        elif s.op == Op.COPY_ASYNC:
            if len(s.target) != 1 or not isinstance(s.target[0].type, TokenType):
                diag.append('copy.async: must produce exactly one token')
            if len(s.args) < 2:
                diag.append('copy.async: needs a destination and a source')
            if len(s.accesses) < 2:
                diag.append('copy.async: must declare the read and the write')
            if not (s.effect & Effect.ASYNC):
                diag.append('copy.async: must carry Effect.ASYNC')
            if s.attr('engine') == 'tdm':
                diag.extend(verify_tensor(s))
            if s.attr('form') == 'buffer':
                diag.extend(verify_buffer(s))
            if s.attr('fill') is not None:
                why = engines.fill_refusal(s)
                if why is not None:
                    diag.append(f'copy.async: a copy that fills: {why}')

        elif s.op == Op.TENSOR_DESC:
            diag.extend(verify_tensor(s))

        elif s.op == Op.COMMIT_ASYNC:
            if s.target:
                diag.append('commit.async: closes a group and produces nothing')
            if not s.attr('tokens'):
                diag.append('commit.async: must name the tokens it closes')
            if not (s.effect & Effect.ASYNC):
                diag.append('commit.async: must carry Effect.ASYNC')

        elif s.op == Op.WAIT:
            # Several tokens are allowed, and for a macro copy they are
            # required: `schedule_async` retires the waited token and
            # everything issued before it in its class, so one wait covers a
            # transfer split into hops -- but `check_tokens` runs before the
            # schedule exists and would call the earlier hops unconsumed.
            # Naming them reconciles the two without either guessing, and the
            # emitted code is unchanged because `prior` still comes from one
            # position.
            if any(not isinstance(a.type, TokenType) for a in s.args
                   if isinstance(a, Value)):
                diag.append('wait: every operand must be a completion token')
            if s.args and not isinstance(_typeof(s.args[0]), TokenType):
                diag.append('wait: argument must be a completion token')

        # -- recurse ------------------------------------------------------- #
        if s.regions:
            inner = min(reachable_at, _entry_uniformity(s))
            roles = (role_split.roles_of(s) if s.op == Op.IF
                     and s.attr('roles') and len(s.regions) == 2 else None)
            if roles is not None:
                # Each role is entered by all of its threads where the split
                # is reached by the block's (`IRBuilder.roles`); a link
                # further in the chain, or a role that splits again, where
                # the split's first link is reached by its threads
                # (`IRBuilder.split_roles`).
                inner_role = reachable_at if role_level is None \
                    else role_level
            elif role_level is not None:
                inner_role = min(role_level, _entry_uniformity(s))
            else:
                inner_role = None
            for k, r in enumerate(s.regions):
                within = _check_scope(
                    r.body, live | {a.id for a in r.args}, diag, inner,
                    in_while=(s.op == Op.WHILE), role_level=inner_role,
                    role=roles[k] if roles is not None else role, lanes=lanes)
                if _braces(s):
                    # What stands in them stands here (`flatten_scopes`).
                    live |= within
            live.update(_risen(s))

        for t in s.target:
            live.add(t.id)
    return live


def _operand_uniformity(x) -> Uniformity:
    return x.uniformity if isinstance(x, Value) else Uniformity.GRID


def _entry_uniformity(s: Stmt) -> Uniformity:
    """Across how many threads is *entering* this statement's regions agreed?

    A level rather than a boolean "is it divergent": two levels cannot express
    a loop whose trip count is the same for every thread of one multiplication
    and different between the multiplications sharing a block -- which is what
    a batch loop is.  Such a loop is not divergent enough to forbid a
    multiplication-wide barrier, and far too divergent to allow a block-wide
    one; a boolean would have to pick one answer and be wrong for the other.
    """
    if s.op == Op.IF:
        return _operand_uniformity(s.cond)
    if s.op == Op.FOR:
        # The induction variable alongside the bounds.  A bound that is raw
        # text carries no uniformity, so the bounds alone answer `GRID`
        # for a loop over the batch, whose variable is
        # `threadIdx.y + blockDim.y * blockIdx.x` and therefore differs
        # between the rows of a block.  The induction states what the text
        # cannot.
        levels = [_operand_uniformity(b) for b in s.loop_bounds]
        if s.regions and s.regions[0].args:
            levels.append(s.induction.uniformity)
        return min(levels, default=Uniformity.GRID)
    if s.op == Op.WHILE:
        # Read off the exits, since they are what decides the trip count.  A
        # loop that leaves on a block-uniform answer is entered the same
        # number of times by every thread of the block, which is stronger than
        # anything a counted loop over the batch can claim -- and it is the
        # reason a block barrier may sit in this body and not in that one.
        return min((_operand_uniformity(e.exit_cond) for e in s.exits),
                   default=Uniformity.GRID)
    if s.regions:
        # `RAWBLOCK` and anything else carrying a region whose head this
        # function cannot read.  `GRID` is the permissive answer and it would
        # be given silently, so a construct added later would license a grid
        # barrier inside itself by saying nothing.  A raw block whose builder
        # knew the answer states it (`IRBuilder.For`, `uniform`), and one
        # without a head is a pair of braces, which whoever comes to it
        # enters.
        stated = s.attr('uniform') if s.op == Op.RAWBLOCK else None
        if isinstance(stated, Uniformity):
            return stated
        if s.op != Op.RAWBLOCK or s.text:
            return Uniformity.LANE
    return Uniformity.GRID


# --------------------------------------------------------------------------- #
# Substitution
# --------------------------------------------------------------------------- #

def _map_regions(s: Stmt, fn) -> Stmt:
    """Rebuild ``s`` with ``fn`` applied to every region body.

    Returns ``s`` itself when nothing moved.  The bodies are immutable, so an
    unchanged rebuild is a new object with the same contents and every later
    identity check has to fall back to a structural compare.  Most statements
    carry no region at all, which is the case this exists for.
    """
    if not s.regions:
        return s
    regions = []
    changed = False
    for r in s.regions:
        body = fn(r.body)
        if body is r.body:
            regions.append(r)
        else:
            regions.append(replace(r, body=body))
            changed = True
    return replace(s, regions=tuple(regions)) if changed else s


def substitute(body: Tuple[Stmt, ...], mapping: Dict[int, Value]) -> Tuple[Stmt, ...]:
    """Replace uses (not definitions) of values according to ``mapping``."""
    if not mapping:
        return body

    out: List[Stmt] = []
    changed = False
    keys, named = mapping.keys(), mapping.get
    for s in body:
        if keys.isdisjoint(s._uses or deep_uses(s)):
            # None of the values is read here, nor anywhere inside: a loop
            # of thousands is passed over whole.
            out.append(s)
            continue
        changed = True
        if s.regions:
            s = _map_regions(s, lambda b: substitute(b, mapping))
            if keys.isdisjoint([v.id for v in s.operands()]):
                # Read inside alone.
                out.append(s)
                continue
        pred = s.predicate
        out.append(replace(
            s,
            args=tuple([named(a.id, a) if isinstance(a, Value) else a
                        for a in s.args]),
            predicate=None if pred is None else named(pred.id, pred)))
    return tuple(out) if changed else body


# --------------------------------------------------------------------------- #
# Dead code elimination
# --------------------------------------------------------------------------- #

#: The operations `dce` leaves whatever reads them: control flow, and hints.
_CONTROL = frozenset({Op.YIELD, Op.EXIT, Op.WHILE})
_HINTS = frozenset({Op.PREFETCH, Op.SET_PRIORITY, Op.REGISTER_BUDGET})
#: The effects that keep a statement where it stands, as an integer: an
#: effect's `&` and `|` build an effect.
_M_FIXED = int(Effect.WRITE | Effect.ATOMIC | Effect.BARRIER | Effect.UNKNOWN)
_M_UNKNOWN = int(Effect.UNKNOWN)


def _dce_protected(s: Stmt) -> bool:
    """Whether ``s`` has to stay whatever its results are read by.

    The region case reads the body as it stands, and may: every statement this
    pass removes is one with no effect, so removing any number of them leaves
    the mask this asks about exactly as it was.
    """
    if s.op in _CONTROL or s.has_side_effects:
        # Control flow, not a value.  An `exit` produces nothing and would
        # otherwise fall to the rule below, and a `while` may not
        # terminate, so whether its body is observable says nothing about
        # whether the loop is.
        return True
    if s.op in _HINTS:
        # A hint has no result and no side effect, which is precisely the
        # shape the last rule below deletes.  Deleting it is always
        # *correct* -- and always wrong, since a statement whose entire
        # content is where it sits has nothing left once it is gone.
        return True
    if s.attr('escapes'):
        # its name is interpolated into raw text the IR cannot see
        return True
    if s.text is not None:
        # A raw statement is output by construction -- a Comment has no
        # target, no region and no effect, and dropping it would silently
        # change the generated source.
        return True
    if s.regions and int(collect_effect(s.regions[0].body)) & _M_FIXED:
        return True
    # A region with no target is the shape of a scope: there is no result to
    # find unread, so nothing below applies to it.
    return bool(s.regions) and not s.target


def dce(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """Drop pure statements whose results nobody reads.

    A worklist rather than repeated sweeps: dropping a statement is the only
    thing that can make another one dead, and it can only do so to the
    statements that produced what it read.  So the reads are counted once and
    then decremented, and a producer is reconsidered exactly when its last
    reader goes -- instead of re-deriving every def-use edge in the body to
    find out whether the previous pass over it changed anything.
    """
    #: How often each value is read.
    counts: Dict[int, int] = {}
    producer: Dict[int, Stmt] = {}
    work = walk_stmts(body)
    for s in work:
        for x in s.target:
            producer[x.id] = s
        for v in s._operands or s.operands():
            counts[v.id] = counts.get(v.id, 0) + 1

    def read(s: Stmt) -> bool:
        for x in s.target:
            if counts.get(x.id):
                return True
        return not s.target and bool(s.regions)

    dead: Set[int] = set()
    while work:
        s = work.pop()
        if read(s) or id(s) in dead or _dce_protected(s):
            continue
        # Everything the statement read loses a reader -- including the reads
        # inside a region that goes with it.  What is inside goes with it, and
        # loses its reads once: a statement in there that died on its own
        # before has counted them off already, and one that would die on its
        # own after -- the load whose only reader was the region's `yield` --
        # must not count them off again.  Counted twice, a value it shares
        # with a statement elsewhere, as the lane index `cse` merges across
        # the branches of predicated loads, loses that statement's read too,
        # and its producer goes while that statement still reads it.
        for inner in walk_stmts((s,)):
            if inner is not s and id(inner) in dead:
                continue
            dead.add(id(inner))
            for v in inner.operands():
                left = counts.get(v.id, 1) - 1
                counts[v.id] = left
                if left == 0:
                    owner = producer.get(v.id)
                    if owner is not None and id(owner) not in dead:
                        work.append(owner)
    return _strip(body, dead) if dead else body


def _strip(body: Tuple[Stmt, ...], dead: Set[int]) -> Tuple[Stmt, ...]:
    out: List[Stmt] = []
    kept = True
    for s in body:
        if id(s) in dead:
            kept = False
            continue
        t = _map_regions(s, lambda __b: _strip(__b, dead))
        kept = kept and t is s
        out.append(t)
    return body if kept else tuple(out)


# --------------------------------------------------------------------------- #
# Declarations nothing reads
# --------------------------------------------------------------------------- #

#: The operations that write the declaration of their one result and nothing
#: else: arithmetic and what is spelled like it, and the descriptors, which
#: read no memory.  Not a call, whose answer may be more than its arguments'.
_NAMING = Op.ARITH | {Op.MATH, Op.PACK, Op.EXTRACT, Op.SLICE, Op.RESOURCE,
                      Op.MATRIX_DESC, Op.TENSOR_DESC}
#: The attributes that hold a value for the passes alone and that no emitter
#: writes: the index of a loop one trip ahead and that of its first trip
#: (`wrap`), and the buffer a window is one of the windows of (`allocate`).
_UNWRITTEN = frozenset(('next', 'first', 'identity'))
#: What says how much, how wide or which way, and names nothing.
_NAMELESS = (int, float, type(None), Enum)
_WORD = re.compile(r'[A-Za-z_]\w*')


def _only_declares(s: Stmt) -> bool:
    """Whether all `s` does is to give one name a value or a place: an
    allocation, a pure operation, or a binding whose text reads memory at
    most.  Not a load, which counts where a body pins or fences its loads,
    and nothing that reads other lanes: all of them run it, or none does."""
    if len(s.target) != 1 or s.regions or s.predicate is not None:
        return False
    if s.op == Op.ALLOC or s.op == Op.DECLARE:
        return True
    return ((s.op in _NAMING
             or s.op == Op.RAWEXPR and s.attr('decl') is not None)
            and not s.has_side_effects and not s.attr('crosslane'))


def _spelled(x: Any):
    """The names and the raw text in `x`, and the values it holds."""
    if isinstance(x, (str, Value)):
        yield x
    elif isinstance(x, (tuple, list)):
        for part in x:
            if not isinstance(part, _NAMELESS):
                yield from _spelled(part)
    elif isinstance(getattr(x, 'name', None), str):
        yield x.name


def _beside_operands(s: Stmt):
    """What `s` may name beside the values it takes: its raw text, what its
    attributes hold, and an operand that is no value -- the macro layer's
    `Symbol`, or a name as it stands."""
    if s.text:
        yield s.text
    for x in s.args:
        if not isinstance(x, Value):
            yield from _spelled(x)
    for key, x in s.attrs:
        if not isinstance(x, _NAMELESS) and key not in _UNWRITTEN:
            yield from _spelled(x)


def unread(body: Tuple[Stmt, ...],
           addresses: Optional[Mapping[int, Tuple[Tuple[Operand, ...], ...]]]
           = None) -> Tuple[FrozenSet[int], FrozenSet[str]]:
    """The statements of `body`, by their `id`, that declare a name nothing
    in it reads -- what a compiler warns of (`-Wunused-variable`) -- and the
    names the others spell that it does not declare itself.

    For a body that is a scope of its own, where a name it declares is read
    or nowhere, and for its emitter, behind the last pass and behind what the
    emitter itself makes of the body: a load that became a part of a block
    read (`block_reads`) leaves the index it had.  `dce` leaves the others.  A
    declaration that raw text may name (`escapes`) stays for it whether any
    text does or not: the element after this one, which the loop names for a
    pass (`next`), the binding of an operand every access of which went to a
    staged copy, a register buffer whose loads and stores `forward` took
    away, and the window of shared memory nothing is staged in.

    A name is read where a statement that is written takes its value as an
    operand, holds it in an attribute, or spells it -- in raw text that is no
    comment, or as the macro layer's `Symbol` -- within the region that
    declares it: the arms of a condition may each have an array of the same
    name.  An array something writes is read by that.

    ``addresses``: the accesses, by their `id`, that spell the addends of
    their index and not the index (`Emitter._plan_addresses`).
    """
    #: The declarations nothing has read so far, by their value, each with
    #: the regions around it; so are the statements that are written.
    left: Dict[int, Tuple[Stmt, Tuple[int, ...]]] = {}
    by_name: Dict[str, List[Tuple[int, Tuple[int, ...]]]] = {}
    work: List[Tuple[Stmt, Tuple[int, ...]]] = []

    def enter(stmts: Tuple[Stmt, ...], around: Tuple[int, ...]) -> None:
        for s in stmts:
            if _only_declares(s):
                v = s.target[0]
                left[v.id] = s, around
                if s.op == Op.ALLOC or s.attr('escapes'):
                    by_name.setdefault(s.attr('extern') or str(v), []).append(
                        (v.id, around))
            elif s.op != Op.MARK and not (s.op == Op.RAWSTMT
                                          and (not s.text or is_comment(s))):
                work.append((s, around))
            for r in s.regions:
                enter(r.body, around + (id(r),))

    def read(value: int) -> None:
        found = left.pop(value, None)
        if found is not None:
            work.append(found)

    enter(body, ())
    texts: Set[Tuple[str, Tuple[int, ...]]] = set()
    outside: Set[str] = set()
    while work:
        s, around = work.pop()
        parts = addresses.get(id(s)) if addresses else None
        for v in (s._operands or s.operands() if parts is None else
                  value_operands((*s.args[:-1], s.predicate, *parts[0],
                                  *parts[1]))):
            read(v.id)
        for x in _beside_operands(s):
            if isinstance(x, Value):
                read(x.id)
            elif (x, around) not in texts:
                texts.add((x, around))
                for word in _WORD.findall(x):
                    seen = [value for value, there in by_name.get(word, ())
                            if around[:len(there)] == there]
                    for value in seen:
                        read(value)
                    if not seen:
                        outside.add(word)
    return frozenset(id(s) for s, _ in left.values()), frozenset(outside)


# --------------------------------------------------------------------------- #
# Common subexpression elimination
# --------------------------------------------------------------------------- #

#: Attributes that are no part of a statement's identity (`_cse_key`).
_NO_KEY = frozenset(('transfer', 'unstored', 'asked_by') + engines.DERIVED)


def _cse_key(s: Stmt, with_predicate: bool = True):
    def k(x: Operand):
        return ('v', x.id) if isinstance(x, Value) else ('c', type(x).__name__, x)
    # The result layout is part of the key, not a detail of the operands: two
    # statements can agree on op, text and arguments and still land their
    # results in different lanes -- a broadcast is exactly that.  Merging them
    # would silently drop the relayout.  Untracked (`None`) only ever matches
    # untracked.
    #
    # The result *type* is there for the same reason, and `Op.CONST` is why: a
    # constant carries its value in `attrs` and takes no arguments, so without
    # the type `const(0, INDEX)` and `const(0, float)` would have identical
    # keys and be merged.  Whichever survived would decide the spelling for
    # both, and `Datatype.literal` spells them differently -- a float
    # accumulator seeded from an integer zero would come out as `0_i32`.  For
    # an operator whose neutral element is 0 that still computes the right
    # answer; the same merge on an infinity would not.
    #
    # The transfer a statement was written for is not: the lane index every
    # transfer computes is the same value in each of them.  Nor is a read's
    # `unstored`, which says what the lanes its predicate holds off mean and
    # nothing about the value where it holds: two reads of one place under
    # one predicate are one read, and whether a read under another predicate
    # may stand in is `_may_stand_in`'s question.  Nor which operation asked
    # for a load: where that is to keep two apart, it is said as `operation`
    # (`IRBuilder.begin_operation`).  Nor what an access's
    # other facts decide (`engines.DERIVED`): its width is its value's type,
    # which is in the key, and a pass that drops it from a statement it
    # rebuilds makes no other access of it.
    own = s._cse
    if own is None:
        # What of the key is the statement's and so fixed, kept on it: a
        # sweep to the fixed point keys every statement once a sweep.  The
        # result's layout is read anew -- a builder may still set it.
        attrs = tuple(a for a in s.attrs
                      if a[0] not in _NO_KEY)
        own = (s.op, tuple(k(a) for a in s.args), s.text, attrs)
        object.__setattr__(s, '_cse', own)
    return own + (tuple((t.layout, t.type) for t in s.target),) + (
        (None if s.predicate is None else s.predicate.id,)
        if with_predicate else ())


def cse(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """Hash-cons pure, region-free statements, to a fixed point.

    Only expressions from *enclosing* scopes are reused, so dominance holds by
    construction --- no dominator tree needed with structured control flow.

    One sweep merges one level of a dependence chain, because `_cse_key` names
    a statement's operands by value id: two statements computing the same
    thing have the same key only once the operands they read have themselves
    been merged.  ``threadIdx.x % 32`` spelled out n times is n distinct keys
    until the n reads of ``threadIdx.x`` under them collapse into one, and n
    distinct keys again one level up.  Sweeping until nothing merges is what
    turns a repeated expression into the one statement it is.

    What that is worth is mostly in the pass after this one: `load_cse` keys a
    load on its index *value*, so a load whose address is still a distinct
    statement is still a distinct load, however many times the same address is
    computed.  On the corpus's 56x56 operators this is the difference between
    one read of a batch-constant operand per element and one per use.

    The loop terminates because a sweep that maps anything deletes at least
    one statement, and a body is finite.

    A value written in place (`IRBuilder.assign`, `accumulate`, a call or
    an asm statement writing it) keeps its id across the write, so the key
    of a statement reading it carries its writes so far along the walk
    (`_cse_body`): a read behind a write is not the read ahead of it, and a
    loop's body reads what the loop writes as written.  A result the
    builder's writers write in place is never merged itself: a writer pins
    its producer (`IRBuilder.pin`, `escapes`), which takes it out of this
    pass.
    """
    while True:
        body, mapping = _cse_body(body, {}, {})
        if not mapping:
            return body
        body = substitute(body, mapping)


def _written(accesses: Sequence[Access]) -> List[int]:
    """The values `accesses` write in place, by id: a write of a register
    whose base is a value (`IRBuilder._wrote` counts the same).  Raw text
    says what it writes as an access of no base in `MemSpace.UNKNOWN`, which
    names no value: it stays outside the guard."""
    return [a.base.id for a in accesses
            if a.space is MemSpace.REGISTER and a.writes
            and isinstance(a.base, Value)]


def _repeats(s: Stmt) -> bool:
    """Whether `s` may run what its regions hold more than once: a counted
    or queried loop, or a raw block whose head iterates (`allocate._loops`
    asks the same)."""
    if s.op in (Op.FOR, Op.WHILE):
        return True
    return s.op == Op.RAWBLOCK and re.match(
        r'(?:#pragma[^\n]*\n\s*)?(?:for|while)\b',
        (s.text or '').lstrip()) is not None


def _lane_formed(loop: Stmt, values: Sequence[Value]) -> bool:
    """Whether `loop` forms `values` itself, on every trip: it spells the
    lane as a value of its own (`for_(lane_anchor=True)`,
    `Options.sycl_lane_anchor`), and what the lanes do not agree on is made
    from the lane.

    The IR does not say so by itself.  The lane is spelled in the emitter, in
    what stands in the loop by then, and until then it is one value ahead of
    the loop and in it.  A pass that has the loop read a value from ahead of
    it leaves the emitter nothing to spell, and the value is held through
    every trip -- which the anchor is there to prevent."""
    return bool(loop.attr('lane_anchor')) and any(
        v.uniformity <= Uniformity.LANE for v in values)


def _bump(versions: Dict[int, int], written: Sequence[int]) -> None:
    for vid in written:
        versions[vid] = versions.get(vid, 0) + 1


def _cse_body(body: Tuple[Stmt, ...],
              available: Dict[Any, Tuple[int, Tuple[Value, ...]]],
              versions: Dict[int, int], depth: int = 0,
              forming: Tuple[int, Optional[Stmt]] = (0, None)):
    """One sweep of `cse` over `body`, `available` what the scopes around it
    computed, `versions` the writes so far of each value written in place
    (`_written`).  A statement's key carries the writes so far of the
    operands it reads that are written, and nothing for the others -- the
    key of a statement over values never written is what it always was.

    `available` is one table for all the scopes, a result in it with how many
    of them stand around its own (`depth`), and a scope takes out of it at its
    end what it put there: a table a scope is a copy of all there is ahead of
    it, and a body of thousands of loops has as many scopes.

    A statement counts its own writes behind it; one with regions every
    write in them.  A loop's body counts the writes anywhere in it ahead of
    its first statement as well, since it runs again behind them: a result
    from ahead of the loop is then not taken for a read of what the loop
    writes, a write behind the read included.  A branch's body does not --
    a write behind a read in it cannot reach the read.

    A loop that forms what the lane decides itself (`_lane_formed`) takes
    none of it from ahead of it: `forming` is the innermost one around `body`,
    behind the depth its own body is at.

    A body in which nothing is computed twice comes back itself."""
    versions = dict(versions)
    mapping: Dict[int, Value] = {}
    out: List[Stmt] = []
    changed = False
    added: List[Tuple[Any, Optional[Tuple[int, Tuple[Value, ...]]]]] = []
    ahead, loop = forming

    for s in body:
        if s.regions:
            written = _written(collect_accesses((s,)))
            inside = versions
            if written and _repeats(s):
                inside = dict(versions)
                _bump(inside, written)
            within = (depth + 1, s) if s.attr('lane_anchor') else forming
            t = _map_regions(s, lambda b: substitute(
                *_cse_body(b, available, inside, depth + 1, within)))
            changed = changed or t is not s
            out.append(t)
            _bump(versions, written)
            continue

        if (s.pure and not s.has_side_effects and s.target
                and s.effect == Effect.NONE and not s.attr('escapes')):
            stamp = (tuple((v.id, versions[v.id]) for v in s.operands()
                           if v.id in versions) if versions else ())
            key = _cse_key(s) + (stamp,)
            known = available.get(key)
            if known is not None:
                at, prev = known
                if (len(prev) == len(s.target)
                        and (at >= ahead or not _lane_formed(loop, prev))):
                    for old, new in zip(s.target, prev):
                        mapping[old.id] = new
                    changed = True
                    continue
            added.append((key, known))
            available[key] = depth, s.target

        out.append(s)
        if s.accesses:
            _bump(versions, _written(s.accesses))

    for key, known in reversed(added):
        if known is None:
            del available[key]
        else:
            available[key] = known
    return tuple(out) if changed else body, mapping


# --------------------------------------------------------------------------- #
# Redundant load elimination
# --------------------------------------------------------------------------- #

def load_cse(body: Tuple[Stmt, ...],
             handed_on: Optional[List[Stmt]] = None) -> Tuple[Stmt, ...]:
    """Reuse a load whose location provably has not been written since.

    `cse` hash-conses only statements with `Effect.NONE`, and rightly so: two
    pure operations on the same operands give the same result *by definition*,
    no analysis needed.  A load is not like that --- reading ``r0[3]`` twice
    yields the same value only if nothing wrote ``r0`` in between --- so it
    needs an availability analysis, which is what this pass adds.

    Without it, every `Access` the builder declares would be inert: the model
    is there, but the gate in `cse` rejects anything with a memory effect
    before alias information is ever consulted, so declaring an access more
    precisely would change nothing.  This is the pass that consumes the model.

    Availability is killed by any conflicting write (`accesses_conflict`) and,
    for everything that is not thread-private, additionally by a barrier or an
    async wait: those publish *other* threads' writes, which a per-thread
    access model cannot see.  Loads whose name escapes into raw text are left
    alone --- deleting them would leave the text referring to a variable that
    is no longer declared.

    ``handed_on`` takes the loads that found at their location what a load of
    another operation had left available there (`asked_by`), whether that one
    stood in for them or gave way to them.  Where there is none, a body whose
    operations are kept apart (`IRBuilder.begin_operation`) comes to what this
    one comes to: every load that finds anything finds a load of its own
    operation, and finds the same one there.
    """
    body, mapping = _load_cse_body(body, _Avail(), handed_on)
    return substitute(body, mapping) if mapping else body


def _reusable_load(s: Stmt) -> bool:
    """A pure read with a fully declared location, and nothing else."""
    return (bool(s.target) and not s.regions and not s.attr('escapes')
            and s.effect == Effect.READ and bool(s.accesses)
            and all(a.kind == Effect.READ and a.space is not MemSpace.UNKNOWN
                    for a in s.accesses))


def _load_key(s: Stmt):
    """`_cse_key` plus the buffer identity the text may not distinguish.

    Without the predicate, which travels beside the entry instead: two reads
    of one location are the same read whether or not a guard was pushed onto
    them, and whether the earlier one may stand in for the later is a question
    about the two predicates rather than about the location.  See
    `_may_stand_in`.
    """
    key = _cse_key(s, with_predicate=False)
    if (s.op == Op.LOAD and len(s.args) == 2 and len(s.accesses) == 1
            and s.accesses[0].space is MemSpace.REGISTER
            and s.accesses[0].base is not None):
        # A register by its buffer, however the first argument spells it:
        # the builder's reads name the symbol, a read the forwarding builds
        # names the value that declares it (`forward._Forward._register`).
        # At one index both are `name[index]` (`Emitter.address`); at more,
        # the symbol's view and the buffer's shape may linearize them
        # differently, and the spelling stays part of the key.
        op, args = key[0], key[1]
        key = (op, (('buf', id(s.accesses[0].base)),) + args[1:]) + key[2:]
    return (key,
            tuple((a.space, None if a.base is None else id(a.base))
                  for a in s.accesses))


def _predicate_of(s: Stmt):
    return None if s.predicate is None else s.predicate.id


def _may_stand_in(stored, s: Stmt) -> bool:
    """May a value loaded under `stored` be used where `s` reads?

    Identical predicates, or none on the earlier read.  A read that already
    happened unconditionally has the location's value on every lane, which is
    at least as defined as what a predicated one produces: `if_convert` leaves
    a guarded store guarded, so the value a masked-out lane holds never
    reaches memory and only has to exist.  And the address is legal, since the
    earlier read formed it.

    Not the other way round.  A value loaded under `p` is the else-value where
    `p` does not hold, so an unpredicated read of the same location -- or one
    under a predicate `p` does not cover -- would take that else-value on
    lanes that are asking for the real one.

    The exception is a predicate that changes the shape of what it declares.
    Where the mask is lane-varying and the value is not, the mask is what
    spreads the value over the lanes, so the read under it is wider than its
    own layout records and an unpredicated read is not the same declaration.

    And a read whose zero on the masked-out lanes counts (`unstored`,
    `Symbol._valid_access`).  For rows a packed buffer does not store
    (`Symbol._packed_index`) it is the operand's number, the lanes' results
    are stored, and the place they address is the slot of another column --
    the one an unguarded read of that column made.  Taken for an empty column
    of SeisSol's `kDivMT`, whose reads address the slots of the full column
    after it, it added that column's numbers into the time derivative on PVC
    once `skip_known_zeros` was off -- which otherwise leaves such a step out
    before anything is read.

    Past the rows of a product nothing holds the lanes' results off where
    every factor is zero there (`MultilinearInstruction._beside`).  AMD's
    exchange chain reads a column of `A` for `Y = A Z` on every lane, and
    `X += A Z[0:1]` behind it, one step in the loop nest, holds the read of
    that column to its ten rows: with the earlier value it added what is
    stored behind the column to rows 10 and 11 of `X`.
    """
    pred = _predicate_of(s)
    if stored == pred:
        return True
    if stored is not None or s.attr('unstored'):
        return False
    return not _predicate_widens(s)


def _predicate_widens(s: Stmt) -> bool:
    """Does folding `s`'s predicate distribute a value that was replicated?"""
    pred = s.predicate
    if not isinstance(pred, Value) or pred.layout is None or not pred.distributed:
        return False
    return any(t.layout is None or not t.distributed for t in s.target)


_EMPTY: frozenset = frozenset()
_M_SYNC = int(Effect.BARRIER | Effect.ASYNC)
_M_CLOBBER = int(Effect.WRITE | Effect.ATOMIC | Effect.UNKNOWN)


class _Avail:
    """Availability map for `load_cse`, indexed by what a write can kill.

    A plain dict would re-test every live entry against every access of
    every statement, so one kill would cost O(|available|) and a body
    O(n^2) --- on a fully unrolled 56x56x56 GEMM that is ~14k statements
    against ~2.3k live loads, i.e. millions of `accesses_conflict` calls.

    `may_alias` only ever says yes within one address space, and within a
    space only for the same base or an unknown one, so the entries a write can
    reach are known from `(space, base)` alone.  Indexing on that pair turns
    the scan into a couple of set lookups and makes the pass linear in
    practice.  The kill set is exactly the one the scan would produce --- this
    is a faster spelling of the same predicate, not a weaker one.
    """

    __slots__ = ('entries', '_by_space', '_by_base', '_nonregister')

    def __init__(self, other: Optional['_Avail'] = None):
        if other is None:
            self.entries: Dict[Any, Any] = {}
            self._by_space: Dict[Any, set] = {}
            self._by_base: Dict[Any, set] = {}
            self._nonregister: set = set()
        else:
            self.entries = dict(other.entries)
            self._by_space = {k: set(v) for k, v in other._by_space.items()}
            self._by_base = {k: set(v) for k, v in other._by_base.items()}
            self._nonregister = set(other._nonregister)

    def get(self, key):
        return self.entries.get(key)

    def add(self, key, target, accesses: Tuple[Access, ...],
            predicate=None, asked_by=None) -> None:
        # The index is only equivalent to the scan because of what
        # `_reusable_load` admits: a stored access is a pure read with a known
        # space.  Relaxing that gate without revisiting `kill` would make this
        # silently unsound rather than merely imprecise, so pin it here.
        assert all(a.kind == Effect.READ and a.space is not MemSpace.UNKNOWN
                   for a in accesses), \
            'availability entry outside what _reusable_load admits'
        if key in self.entries:
            self._unindex(key)
        self.entries[key] = (target, accesses, predicate, asked_by)
        for a in accesses:
            self._by_space.setdefault(a.space, set()).add(key)
            self._by_base.setdefault(
                (a.space, None if a.base is None else id(a.base)),
                set()).add(key)
            if a.space is not MemSpace.REGISTER:
                self._nonregister.add(key)

    def _unindex(self, key) -> None:
        accesses = self.entries[key][1]
        for a in accesses:
            bucket = self._by_space.get(a.space)
            if bucket is not None:
                bucket.discard(key)
            bucket = self._by_base.get(
                (a.space, None if a.base is None else id(a.base)))
            if bucket is not None:
                bucket.discard(key)
        self._nonregister.discard(key)

    def _drop(self, keys) -> None:
        for key in keys:
            if key in self.entries:
                self._unindex(key)
                del self.entries[key]

    def clear(self) -> None:
        self.entries.clear()
        self._by_space.clear()
        self._by_base.clear()
        self._nonregister.clear()

    def kill(self, accesses: Tuple[Access, ...], effect: Effect) -> None:
        eff = int(effect)
        if eff & _M_SYNC:
            # only thread-private state survives a barrier or a wait
            self._drop(list(self._nonregister))
        if not accesses:
            # an undeclared side effect has to be assumed to hit everything
            if eff & _M_CLOBBER:
                self.clear()
            return
        if not self.entries:
            return
        victims = set()
        for w in accesses:
            if not w.writes:
                continue
            if w.space is MemSpace.UNKNOWN:
                self.clear()
                return
            # a stored entry never has UNKNOWN space and never writes, so
            # `accesses_conflict(w, a)` reduces to "same space, and one of the
            # two bases is unknown or they are the same base".
            if w.base is None:
                victims.update(self._by_space.get(w.space, _EMPTY))
            else:
                victims.update(self._by_base.get((w.space, None), _EMPTY))
                victims.update(
                    self._by_base.get((w.space, id(w.base)), _EMPTY))
        if victims:
            self._drop(victims)


def _load_cse_body(body: Tuple[Stmt, ...], available: '_Avail',
                   handed_on: Optional[List[Stmt]] = None):
    available = _Avail(available)
    mapping: Dict[int, Value] = {}
    out: List[Stmt] = []
    changed = False

    for s in body:
        if s.regions:
            # A loop body runs again, so its own writes have to kill *before*
            # the descent as well as after it; doing both with one kill keeps
            # the fixed point trivial.
            available.kill(collect_accesses((s,)), collect_effect((s,)))
            t = _map_regions(s, lambda b: substitute(
                *_load_cse_body(b, available, handed_on)))
            changed = changed or t is not s
            out.append(t)
            continue

        if _reusable_load(s):
            key = _load_key(s)
            prev = available.get(key)
            asked_by = s.attr('asked_by')
            if (handed_on is not None and prev is not None
                    and prev[3] != asked_by):
                handed_on.append(s)
            if (prev is not None and len(prev[0]) == len(s.target)
                    and _may_stand_in(prev[2], s)):
                for old, new in zip(s.target, prev[0]):
                    mapping[old.id] = new
                changed = True
                continue
            # An entry this one may not stand in for is replaced by it, so a
            # read that is available under fewer conditions gives way to one
            # available under more.
            available.add(key, s.target, s.accesses, _predicate_of(s),
                          asked_by)
            out.append(s)
            continue

        available.kill(s.accesses, s.effect)
        out.append(s)

    return tuple(out) if changed else body, mapping


# --------------------------------------------------------------------------- #
# Constant folding and algebraic identities
# --------------------------------------------------------------------------- #

# Arithmetic that can be evaluated when every operand is a known constant.
# Deliberately a table rather than `eval`: an op name pir does not know stays
# untouched, which is what keeps the op set extensible.
FOLDABLE: Dict[str, Any] = {
    'neg': lambda a: -a,
    'abs': lambda a: abs(a),
    'popcount': lambda a: int(a).bit_count(),
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'max': lambda a, b: max(a, b),
    'min': lambda a, b: min(a, b),
    'eq': lambda a, b: a == b,
    'ne': lambda a, b: a != b,
    'lt': lambda a, b: a < b,
    'le': lambda a, b: a <= b,
    'gt': lambda a, b: a > b,
    'ge': lambda a, b: a >= b,
    'and': lambda a, b: a and b,
    'or': lambda a, b: a or b,
}


def _fold_div(a, b):
    if b == 0:
        raise ZeroDivisionError
    return a / b


def _fold_rem(a, b):
    if b == 0:
        raise ZeroDivisionError
    return a % b


FOLDABLE['div'] = _fold_div
FOLDABLE['rem'] = _fold_rem


def fold(body: Tuple[Stmt, ...], vector: bool = False) -> Tuple[Stmt, ...]:
    """Evaluate constant expressions and apply algebraic identities.

    Two jobs in one walk, because each exposes the other: folding
    ``mul(c1, c2)`` produces a constant that may then make ``add(x, 0)`` an
    identity, and applying an identity may hand a constant to a foldable op.

    The identities -- a multiplication by one is its other operand, and so on
    -- belong here rather than in the frontend's expression tree: the caller
    writes what it means, and the IR simplifies.

    A **pre-zeroed register buffer** takes part in the same walk, and that is
    what makes the identities bite on a reduction.  An accumulator is
    allocated with ``init='{}'`` and then folded into one term at a time, so
    the first fold reads a slot nothing has written -- it is the zero the
    allocation put there, the addition is an identity, and the load behind it
    is dead.  One SeisSol kernel wrote 36 of those per lane and per element
    (`derivativeTaylorExpansion`, a quarter of its arithmetic); over the case
    corpus the pass removes 3.1 % of the emitted arithmetic and 2.1 % of the
    code, in 77 of 81 cases, and adds nothing anywhere.

    **`nvcc` did not remove them.**  Measured with `ncu` on sm_120 before and
    after, floating-point operations executed per element:
    `derivativeTaylorExpansion` 1575 -> 1260 (-20 %), `derivative` 79308 ->
    74133, `volume` 31238 -> 29510, `neighboringFlux[0]` 20724 -> 19800,
    `localFluxAll` 90576 -> 89424.  The accumulator is a local array the
    compiler would have to prove nothing else writes before it may believe
    the zeros; it did not, and every one of those additions reached the
    machine.

    Conservative by construction: only ``pure`` region-free single-target
    statements are touched, division by a constant zero is left alone rather
    than folded into a trap, and an op name absent from ``FOLDABLE`` with no
    matching identity passes through untouched.  The zero tracking is the
    same: registers only -- a shared buffer is zeroed by one lane and written
    by the others -- constant indices only, nothing carried into a region,
    and any write this walk cannot place forgets the whole buffer.

    With ``vector`` a value is as wide as its lanes: the body is lowered as
    an explicit vector.  A vector of zeros plus one number is a vector then,
    which a store writes to every lane's element, and the number would be
    written to one: an identity that ends in fewer lanes stays.  And an
    access moves the elements of all lanes, from its index on: a vector read
    at the first of them still holds what was stored at another.
    """
    body, mapping = _fold_body(body, {}, vector)
    return substitute(body, mapping) if mapping else body


#: The datatypes whose zero is a floating-point literal.  A constant folded
#: out of a `float` buffer has to render as `0.0f` and not as `0`, or the
#: expression it lands in changes type.
_FLOATS = frozenset({Datatype.F16, Datatype.BF16, Datatype.F32, Datatype.F64,
                     Datatype.F128, Datatype.TF32})


def _zero_like(type_):
    """Zero in the type's own flavor, or `None` where this cannot write one.

    The flavor matters because the constant lands in arithmetic that is
    typed: a `float` buffer's zero has to render as `0.0f` and not as `0`.

    A *vector* value is refused rather than given a scalar zero.  One zero
    where a lane-wide one belongs is not a narrower constant, it is a
    missing splat -- `a * b + 0.0` over a four-wide value is an expression
    the reference evaluator rejects outright and a target may or may not
    broadcast.  Splatting it here would mean inventing the width's spelling
    in a pass that has no target, so the fold simply does not apply.
    """
    if getattr(type_, 'length', None) is not None:
        return None
    return 0.0 if getattr(type_, 'base', None) in _FLOATS else 0


def _as_number(x: Operand, consts: Dict[int, Any]):
    """The constant behind an operand, or ``None`` if it is not known."""
    if isinstance(x, Value):
        return consts.get(x.id)
    if isinstance(x, (int, float, bool)):
        return x
    return None


def _is(n, *values) -> bool:
    return n is not None and not isinstance(n, bool) and any(n == v for v in values)


def _identity(s: Stmt, nums: List[Any]) -> Optional[int]:
    """Index of the operand this statement is equal to, if any.

    Returns ``0``/``1`` to mean "the result is just that operand".
    """
    op = s.op
    a, b = (nums + [None, None])[:2]
    if len(s.args) != 2:
        return None
    if op == 'add':
        if _is(a, 0):
            return 1
        if _is(b, 0):
            return 0
    elif op == 'sub':
        if _is(b, 0):
            return 0
    elif op == 'mul':
        if _is(a, 1):
            return 1
        if _is(b, 1):
            return 0
    elif op == 'div':
        if _is(b, 1):
            return 0
    elif op in ('and', 'min'):
        # x and x == x; only safe when both operands are the same value
        if (isinstance(s.args[0], Value) and isinstance(s.args[1], Value)
                and s.args[0].id == s.args[1].id):
            return 0
    elif op in ('or', 'max'):
        if (isinstance(s.args[0], Value) and isinstance(s.args[1], Value)
                and s.args[0].id == s.args[1].id):
            return 0
    return None


def _resolve(mapping: Dict[int, Value], v: Operand) -> Operand:
    """Follow a chain of forwardings to its end.

    Identities compose: ``mul(x, 1)`` forwards to ``x`` and a following
    ``add(that, 0)`` forwards to the *mul's* target, which no longer exists.
    ``substitute`` rewrites each use once, so the mapping has to be transitive
    before it is handed over -- otherwise the second forwarding lands on a
    deleted value and the IR fails to verify with "used before definition".
    """
    seen = set()
    while isinstance(v, Value) and v.id in mapping and v.id not in seen:
        seen.add(v.id)
        v = mapping[v.id]
    return v


def _zero_init_alloc(s: Stmt) -> Optional[int]:
    """The id of a register buffer this statement allocates pre-zeroed.

    `None` for everything else, and that includes a zeroed buffer in any
    other space: a shared one is zeroed by one lane and written by the
    others, so what this body has not stored into it says nothing about
    what is in it.
    """
    if s.op != Op.ALLOC or not s.target or s.attr('init') != '{}':
        return None
    type_ = s.target[0].type
    if getattr(type_, 'space', None) is not MemSpace.REGISTER:
        return None
    return s.target[0].id


def _const_index(args, consts) -> Optional[Tuple]:
    """The index tuple as numbers, or `None` where any of it is not known."""
    out = []
    for a in args:
        n = _as_number(a, consts)
        if n is None or isinstance(n, bool) or int(n) != n:
            return None
        out.append(int(n))
    return tuple(out)


def _moved(where: Optional[Tuple], value: Operand,
           vector: bool) -> Optional[Set[Tuple]]:
    """The elements an access at `where` moves `value` to or from, or `None`
    where that is not known: as many from there on as the value is wide, times
    its lanes where they are one vector (`fold`)."""
    if where is None:
        return None
    count = getattr(getattr(value, 'type', None), 'length', None) or 1
    if vector and isinstance(value, Value):
        if value.layout is None:
            return None
        count *= value.lane_span()
    return {where[:-1] + (where[-1] + n,) for n in range(count)}


def _sole_base(s: Stmt, kind: Effect) -> Optional[int]:
    """The register buffer this statement touches, if it touches exactly one.

    Read off the access and not off `args[0]`: an access to a symbol names
    the symbol there, while the access carries the `alias_root` the
    allocation defined -- which is the identity the two sides have to agree
    on, and the reason `load_cse` reads it there too.
    """
    if len(s.accesses) != 1:
        return None
    a = s.accesses[0]
    if a.kind is not kind or a.space is not MemSpace.REGISTER:
        return None
    return getattr(a.base, 'id', None)


def _poison(untouched: Dict[int, Set[Tuple]], accesses) -> None:
    """Forget what a write may have changed.

    `Access.base is None` means "somewhere in this space", which is every
    buffer in it -- so a write like that forgets all of them.  Deliberately
    blunt: the pass turns a read into a zero, and a read turned into the
    wrong zero is a kernel that is quietly wrong.
    """
    for a in accesses:
        if a.kind is Effect.READ or a.space is not MemSpace.REGISTER:
            continue
        if a.base is None:
            untouched.clear()
            return
        untouched.pop(getattr(a.base, 'id', None), None)


def _fold_body(body: Tuple[Stmt, ...], consts: Dict[int, Any], vector: bool):
    # a copy: constants defined in an enclosing scope are visible here, but
    # ones defined here must not leak out to a sibling region
    consts = dict(consts)
    mapping: Dict[int, Value] = {}
    out: List[Stmt] = []
    #: Register buffers allocated pre-zeroed in *this* body, each with the
    #: slots stored into so far.  A slot not in the set still holds the zero
    #: the allocation put there, so a load of it is a constant -- which is
    #: what turns the first `acc = acc + x` of a reduction into `acc = x`.
    #:
    #: Not carried into a region: a loop body would read on its second trip
    #: what it stored on its first, and the walk here sees the body once.
    untouched: Dict[int, Set[Tuple]] = {}
    changed = False

    for s in body:
        if s.regions:
            t = _map_regions(s, lambda b: substitute(
                *_fold_body(b, consts, vector)))
            changed = changed or t is not s
            _poison(untouched, collect_accesses((t,)))
            out.append(t)
            continue

        if s.op == Op.CONST and s.target:
            consts[s.target[0].id] = s.attr('value')
            out.append(s)
            continue

        allocated = _zero_init_alloc(s)
        if allocated is not None:
            untouched[allocated] = set()
            out.append(s)
            continue

        if s.op == Op.STORE and len(s.args) >= 2 and untouched:
            base = _sole_base(s, Effect.WRITE)
            if base in untouched:
                moved = _moved(_const_index(s.args[2:], consts), s.args[1],
                               vector)
                if moved is None or s.predicate is not None:
                    untouched.pop(base)
                else:
                    untouched[base] |= moved
                out.append(s)
                continue

        if (s.op == Op.LOAD and s.target and s.args and untouched
                and s.predicate is None):
            base = _sole_base(s, Effect.READ)
            moved = (_moved(_const_index(s.args[1:], consts), s.target[0],
                            vector) if base in untouched else None)
            zero = (_zero_like(s.target[0].type)
                    if moved is not None and not moved & untouched[base]
                    else None)
            if zero is not None:
                # Still holding the zero the allocation wrote.  Replaced
                # rather than forwarded, so that `dce` takes the load away
                # and the identity below takes the addition with it.
                consts[s.target[0].id] = zero
                out.append(replace(s, op=Op.CONST, args=(), accesses=(),
                                   effect=Effect.NONE, pure=True,
                                   attrs=(('value', zero),)))
                changed = True
                continue

        _poison(untouched, s.accesses)

        foldable = (s.pure and not s.has_side_effects
                    and len(s.target) == 1 and s.effect == Effect.NONE
                    and s.predicate is None
                    # an escaping value is named from raw text, so folding it
                    # away would leave that text referring to nothing
                    and not s.attr('escapes'))
        if not foldable:
            out.append(s)
            continue

        nums = [_as_number(a, consts) for a in s.args]

        # 1. every operand known -> evaluate
        fn = FOLDABLE.get(s.op)
        if fn is not None and s.args and all(n is not None for n in nums):
            try:
                value = fn(*nums)
            except (ZeroDivisionError, ValueError, OverflowError):
                out.append(s)
                continue
            target = s.target[0]
            consts[target.id] = value
            out.append(replace(s, op=Op.CONST, args=(),
                               attrs=(('value', value),)))
            changed = True
            continue

        # 2. algebraic identity -> drop and forward the surviving operand
        keep = _identity(s, nums)
        if (keep is not None and isinstance(s.args[keep], Value)
                and not (vector and s.target[0].distributed
                         and not s.args[keep].distributed)):
            mapping[s.target[0].id] = _resolve(mapping, s.args[keep])
            changed = True
            continue

        out.append(s)

    return tuple(out) if changed else body, mapping


# --------------------------------------------------------------------------- #
# Loop-invariant code motion
# --------------------------------------------------------------------------- #

def licm(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """Hoist loop-invariant statements out of ``for`` loops, innermost first,
    and out of the loops that each lane leaves for itself (`Stmt.each_lane`).
    One that the lanes leave together goes from element to element, and what
    its body reads belongs to the trip.

    A value the loop writes in place (`_written`) is not invariant, though
    no statement of the loop defines it: a read of it stays in the loop, and
    so does a statement whose result the loop writes.  Nor is what a loop
    forms from the lane on every trip (`_lane_formed`)."""
    out: List[Stmt] = []
    changed = False
    for s in body:
        t = _map_regions(s, licm)
        if t.op == Op.FOR or t.each_lane():
            hoisted, rest = _split_invariant(t)
            if hoisted:
                out.extend(hoisted)
                t = replace(t, regions=(replace(t.regions[0], body=rest),))
        changed = changed or t is not s
        out.append(t)
    return tuple(out) if changed else body


def _loop_runs_at_least_once(s: Stmt) -> bool:
    if s.op == Op.WHILE:
        return True                     # up to where it is left
    lo, hi, _ = s.loop_bounds
    return isinstance(lo, int) and isinstance(hi, int) and lo < hi


def _split_invariant(loop: Stmt) -> Tuple[List[Stmt], Tuple[Stmt, ...]]:
    region = loop.regions[0]
    inner = region.body
    bound = {a.id for a in region.args}

    # everything the loop body may write to
    body_writes = tuple(a for a in collect_accesses(inner) if a.writes)
    body_effect = int(collect_effect(inner))
    # The values the body writes in place: defined by no statement in it,
    # and still different from one trip to the next.
    written = set(_written(body_writes))

    hoisted: List[Stmt] = []
    kept: List[Stmt] = []
    defined_inside = set(bound) | written
    left = False

    for s in inner:
        left = left or s.op == Op.EXIT
        invariant = (s.movable and s.target and not s.regions
                     and not int(s.effect) & _M_FIXED
                     and s.op != Op.YIELD
                     and defined_inside.isdisjoint(
                         [v.id for v in s.operands()]))
        if invariant and any(t.id in written for t in s.target):
            # Its result is written in place behind it in the loop: computed
            # once ahead, every trip after the first would start from the
            # last trip's write.
            invariant = False
        if invariant and _lane_formed(loop, s.target):
            invariant = False

        if invariant and s.accesses:
            # a read may only leave the loop if nothing in it writes the same
            # base *and* the loop is known to get to it at least once
            # (otherwise we would introduce a load that never happened
            # before).
            if left or not _loop_runs_at_least_once(loop):
                invariant = False
            elif body_effect & _M_UNKNOWN:
                invariant = False
            elif loop.attr('rolled'):
                # A merged run's loop keeps its reads.  It is rolled so that
                # the code is one trip long, and a read taken ahead of it is
                # a register held across every trip -- and what a trip shares
                # with the others is most of what it reads: every element of
                # an operand staged in shared memory, read where the products
                # need it, would be held at once.  What leaves such a loop is
                # the staging, a transfer at a time (`move`).
                invariant = False
            else:
                for a in s.accesses:
                    if any(accesses_conflict(a, w) for w in body_writes):
                        invariant = False
                        break

        if invariant:
            hoisted.append(s)
        else:
            kept.append(s)
            for t in s.target:
                defined_inside.add(t.id)

    return hoisted, tuple(kept)


# --------------------------------------------------------------------------- #
# Cross-lane reads out of lane guards
# --------------------------------------------------------------------------- #

def converge_crosslane(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """Take every cross-lane read out of a guard that splits the lanes.

    A broadcast reads another lane's register, so it is defined only where
    that lane executes it too.  Under `if (lead < 6)` the lanes from six on do
    not, and what the read returns there is the target's business: DPP with
    `bound_ctrl` gives zero on AMD, so `slice_offset_a` at lead width two on
    gfx1150 would lose `B`'s rows 12 to 15 -- the lanes that hold them are
    the ones the guard turns off.  `__shfl_sync` inside the same branch names
    lanes that do not execute it, which CUDA leaves undefined.

    So a statement marked `crosslane` leaves each guard whose condition varies
    between lanes, together with what it reads, where what it reads can be
    computed on every lane: pure arithmetic, and loads from a thread's own
    registers that nothing earlier in the guard writes.  A read of memory
    stays, since the guard may be what keeps it in bounds -- and so does the
    broadcast that needs it.  Inner guards first, so a read taken out of one
    lands in the next and leaves that one too.  And a read of a value
    something earlier in the guard writes in place (`_written`) stays: ahead
    of the guard it would read the value as it was before the write.
    """
    out: List[Stmt] = []
    for s in body:
        s = _map_regions(s, converge_crosslane)
        if s.op == Op.IF and _operand_uniformity(s.cond) == Uniformity.LANE:
            lifted, s = _lift_crosslane(s)
            out.extend(lifted)
        out.append(s)
    return tuple(out)


def _lift_crosslane(guard: Stmt) -> Tuple[List[Stmt], Stmt]:
    lifted: List[Stmt] = []
    regions = []
    for r in guard.regions:
        taken, rest = _crosslane_chain(r)
        lifted.extend(taken)
        regions.append(replace(r, body=rest) if taken else r)
    if not lifted:
        return [], guard
    return lifted, replace(guard, regions=tuple(regions))


def _crosslane_chain(region: Region) -> Tuple[List[Stmt], Tuple[Stmt, ...]]:
    """The cross-lane reads of `region` that may run ahead of it, with the
    statements they read, in their order -- and what stays behind."""
    body = region.body
    inside = {a.id for a in region.args}
    for s in body:
        inside.update(t.id for t in s.target)
    free: Set[int] = set()           # statements that could run on every lane
    defined_free: Set[int] = set()   # the values those define
    writes: List[Access] = []
    written: Set[int] = set()        # values written in place so far
    opaque = False
    for i, s in enumerate(body):
        own_register_read = (
            s.op == Op.LOAD and s.accesses and not opaque
            and not (s.effect & (Effect.WRITE | Effect.ATOMIC | Effect.BARRIER
                                 | Effect.UNKNOWN))
            and all(a.space is MemSpace.REGISTER and not a.writes
                    for a in s.accesses)
            and not any(accesses_conflict(a, w)
                        for a in s.accesses for w in writes))
        if (not s.regions and s.predicate is None
                and (s.attr('crosslane') or own_register_read
                     or (s.pure and s.effect == Effect.NONE
                         and not s.accesses))
                and all(v.id not in inside or v.id in defined_free
                        for v in s.operands())
                and not any(v.id in written for v in s.operands())):
            free.add(i)
            defined_free.update(t.id for t in s.target)
        writes.extend(a for a in s.accesses if a.writes)
        written.update(_written(collect_accesses((s,))))
        opaque = opaque or bool(s.effect & Effect.UNKNOWN)

    producer = {t.id: i for i, s in enumerate(body) for t in s.target}
    need: Set[int] = set()
    todo = [i for i in free if body[i].attr('crosslane')]
    while todo:
        i = todo.pop()
        if i in need:
            continue
        need.add(i)
        todo.extend(producer[v.id] for v in body[i].operands()
                    if v.id in producer)
    if not need:
        return [], body
    return ([body[i] for i in sorted(need)],
            tuple(s for i, s in enumerate(body) if i not in need))


# --------------------------------------------------------------------------- #
# Register pressure
# --------------------------------------------------------------------------- #

def _index(body: Tuple[Stmt, ...], start: int = 0):
    """Number every statement in pre-order and record each one's span.

    A statement that owns regions spans everything inside it, which is what
    makes a value used inside a loop live for the whole loop rather than only
    up to the one textual use.
    """
    order: List[Stmt] = []
    span: Dict[int, Tuple[int, int]] = {}

    def walk_(stmts):
        for st in stmts:
            i = len(order)
            order.append(st)
            for r in st.regions:
                walk_(r.body)
            span[i] = (i, len(order) - 1)

    walk_(body)
    return order, span


def pressure(body: Tuple[Stmt, ...], in_bytes: bool = False,
             explicit_simd: bool = True,
             profile: Optional[List[Tuple[Stmt, int]]] = None,
             by_file: Optional[List[int]] = None,
             wave_uniform: Uniformity = Uniformity.MULT,
             folded_crosslane: bool = False) -> int:
    """Peak simultaneously live SSA values, or the bytes they occupy.

    `in_bytes` is what a caller comparing against a register budget has to
    ask.  A count treats `simd<float, 16>` and `float` as one apiece, and it
    cannot see register arrays at all -- which is the larger blind spot: the
    SSA values of `lead_window_spans_two_blocks` peak at 540 bytes while its
    `float r0[4992]` is 19 KB.

    Register arrays are counted as the slots they become once the compiler has
    unrolled the loops over them: each slot from its first access to its last
    (`_register_slot_events`) -- under SPMD.  Under an explicit vector they
    are whole for the whole body; see the note at the sweep.  A floor --
    every array whole for the whole body -- would make the figure useless as
    a spill predictor: `local_flux`'s four faces each keep an intermediate
    that is dead before the next face starts, and the floor adds all of them
    up, for a kernel that fits in 255 registers without a spill, while
    `chain_three`, which really does hold 518 floats at once, comes out lower.

    `explicit_simd` says whose registers are being counted, and the byte form
    is wrong on the wrong setting rather than merely imprecise.  See
    `register_bytes`.

    The bound every scheduling decision needs: hoisting a load away from its
    use, unrolling further, or deepening a software pipeline all buy latency
    with live values, and on CDNA the occupancy cliff arrives well before the
    latency win does.

    Loop-carried values are handled by extending a value's live range to the
    end of the outermost region that contains a use but not its definition ---
    a value read inside a loop is live across every iteration, not just at the
    one statement that mentions it.

    `by_file` asks for the same figure split by which register file holds it,
    and is filled as `[lane-varying peak, wave-uniform peak]` -- an out
    parameter like `profile`, so that one walk answers both.  A value the
    whole wave agrees on (`wave_uniform` and above) is a scalar register on
    AMD, where SGPRs are a file of their own and the scalar unit a pipe of its
    own: SeisSol's damage step at order 4 fills both on gfx1150 -- 107 SGPRs
    with 117 of them spilled beside 256 VGPRs -- which one figure compared
    against `max_reg_per_thread` cannot show.  The threshold is the caller's
    because it is a fact about the geometry: a multiplication narrower than a
    wave holds several per wave, so mult-uniform is then *not* wave-uniform
    (`Participants.WAVE.arrival`).  The two peaks are taken at their own
    program points and do not add up to the total.

    Register arrays count as lane-varying whatever their uniformity: they are
    the distributed image of a tensor, one slot per lane.

    `folded_crosslane` leaves out what the target spells as an operand rather
    than as a value.  A broadcast of one lane's element is a *region* on Intel
    -- `r20.3<0;1,0>` -- so it occupies no register of its own, and the ISA
    says so: the order-6 derivative's simd32 build has 8033 scalar regions
    and not one message that is not a spill.  Counted as values they are 1944
    of the 3400 bytes a lane, 57 % of a figure that is compared against a
    register file.  Where the exchange is an instruction instead (`__shfl_sync`
    writes a register) the default stands.
    """
    values = _value_index(body) if in_bytes else {}
    weight = ((lambda vid: register_bytes(values[vid], explicit_simd)
               if vid in values else 0)
              if in_bytes else (lambda vid: 1))
    order, span = _index(body)
    pos: Dict[int, int] = {}          # statement identity -> index
    for i, st in enumerate(order):
        pos[id(st)] = i

    define: Dict[int, int] = {}
    last: Dict[int, int] = {}
    owner: Dict[int, int] = {}        # value id -> index of its defining stmt

    for i, st in enumerate(order):
        for r in st.regions:
            for a in r.args:          # induction variable, iter_args
                define[a.id] = i
                owner[a.id] = i
                last[a.id] = span[i][1]
        for t in st.target:
            define[t.id] = i
            owner[t.id] = i
            last.setdefault(t.id, i)

    # extend each use to the end of the outermost region enclosing the use but
    # not the definition
    enclosing: Dict[int, List[int]] = {}
    def collect(stmts, chain):
        for st in stmts:
            i = pos[id(st)]
            enclosing[i] = chain
            for r in st.regions:
                collect(r.body, chain + [i])
    collect(body, [])

    def reach(d: int, i: int) -> int:
        """How far a use at `i` keeps something defined at `d` alive: to the
        end of every region around the use that began after the definition."""
        end = i
        for anc in enclosing.get(i, []):
            if anc >= d and not (span[anc][0] <= d <= span[anc][1]):
                end = max(end, span[anc][1])
            elif span[anc][0] > d:
                end = max(end, span[anc][1])
        return end

    for i, st in enumerate(order):
        for v in st.operands():
            d = define.get(v.id)
            if d is None:
                continue
            last[v.id] = max(last.get(v.id, d), reach(d, i))

    # An address offset is not a register.  `lane + 2800` feeds a load, and
    # the compiler puts the 2800 in the instruction's immediate (`LDG
    # [R+0xaf0]`, and the offset field on AMD) and keeps only `lane`.  Counted
    # as a value each, the offsets of the merged `local_flux` -- hoisted out
    # of the loop over the faces by `licm`, so all of them live across it --
    # would make up nearly all of its peak, for a kernel ptxas fits in 255
    # registers without a spill.  So an integer `add`/`sub` of a value and a
    # constant weighs nothing, and the value it offsets stays live as long as
    # the offset is used, since that is where the register actually is.
    #
    # Scaled the same way: the interleaved operand reads `(lane + 64) * 4 +
    # 3584`, which is `lane * 4` in one register and 3840 in the immediate.  So
    # an integer is taken as `root * scale + offset`, every distinct `root *
    # scale` other than the root itself is one register, and the rest are
    # immediates (`_affine_costs`).  Without the scale, the prepared merged
    # `local_flux` would still read far above ptxas's 255 registers, and every
    # lead width of two -- whose rows are `lane * 2 + c` -- would read several
    # times high.
    root, carrier = _affine_costs(order)
    for vid, keep in root.items():
        if vid in last:
            last[keep] = max(last.get(keep, define.get(keep, 0)), last[vid])

    # A sweep over interval ends rather than a sum per statement: the slots
    # below add thousands of intervals to a body of tens of thousands of
    # statements, and the product would be the cost.  Ends sort before starts
    # at the same point, so two ranges that only touch are not both counted.
    v_none = Value(id=-1, type=ScalarType(Datatype.I32))
    # What the target reads as an operand modifier holds no register of its
    # own; its source does, and that one is counted as usual.
    folded = {t.id for st in order if folded_crosslane and st.pure
              and st.attr('crosslane') for t in st.target}
    events: List[Tuple[int, int]] = []
    split: Tuple[List[Tuple[int, int]], List[Tuple[int, int]]] = ([], [])
    for vid, d in define.items():
        if isinstance(values.get(vid, v_none).type, BufferType):
            continue
        if vid in root and vid not in carrier:
            continue
        if vid in folded:
            continue
        w = weight(vid)
        if w:
            span_events = [(d, w), (last.get(vid, d) + 1, -w)]
            events += span_events
            if by_file is not None:
                uniform = values.get(vid, v_none).uniformity >= wave_uniform
                split[int(uniform)].extend(span_events)
    slots: List[Tuple[int, int]] = []
    if in_bytes and not explicit_simd:
        slots = _register_slot_events(order, span, enclosing, values, reach)
    elif in_bytes:
        # Under an explicit vector the array stays whole for the whole body.
        # Not because slots cannot be freed there but because nobody has
        # checked that IGC frees them: `local_flux` spills heavily on PVC even
        # at 256 GRF, and the slot count says it fits in 128.  Until that is
        # understood the warning counts the whole array.
        floor = sum(register_bytes(v, explicit_simd) for v in values.values()
                    if isinstance(v.type, BufferType))
        slots = [(0, floor), (len(order), -floor)] if floor else []
    events += slots
    if by_file is not None:
        split[0].extend(slots)
    events.sort()
    if profile is not None:
        # The same sweep, sampled at every statement: what is live across
        # statement `i` is every interval that began at or before it and has
        # not ended, which is the prefix sum of the events up to `i`.
        delta = [0] * (len(order) + 1)
        for p, w in events:
            delta[min(p, len(order))] += w
        live = 0
        for st, d in zip(order, delta):
            live += d
            profile.append((st, live))
    def sweep(items: List[Tuple[int, int]]) -> int:
        live = high = 0
        for _, w in sorted(items):
            live += w
            high = max(high, live)
        return high

    if by_file is not None:
        by_file[:] = [sweep(split[0]), sweep(split[1])]
    return sweep(events)


def pressure_profile(body: Tuple[Stmt, ...], in_bytes: bool = True,
                     explicit_simd: bool = True) -> List[Tuple[Stmt, int]]:
    """`pressure` at every statement rather than at its worst one.

    Pre-order, as `pressure` numbers the statements, each with the values --
    or the bytes -- live across it.  The peak of it is `pressure`'s answer;
    where the figure rises and falls is the question a per-section register
    budget asks (`setmaxnreg` on NVIDIA, dynamic VGPRs on gfx12): which part of
    a body needs the registers, and which parts could give them back.
    """
    profile: List[Tuple[Stmt, int]] = []
    pressure(body, in_bytes=in_bytes, explicit_simd=explicit_simd,
             profile=profile)
    return profile


def _is_integer(t) -> bool:
    return (isinstance(t, ScalarType) and not t.is_vector
            and (t.base.name.startswith(('I', 'U')) or t.base is Datatype.SIZE))


def _affine_costs(order):
    """Integer values that are affine in another value, and who pays for them.

    Every integer is read as `root * scale + offset` where its definition
    allows -- a constant, a sum or difference with a constant or with another
    affine value of the same root, a product with a constant -- and as itself
    (`scale` 1, offset 0) otherwise.  The offset goes to the instruction's
    immediate; `root * scale` is a register, the root's own where the scale is
    one, and one shared register per distinct scale otherwise, held by the
    first value of that scale.

    Returns `(keep, carriers)`: `keep` maps each affine value to the value
    whose register it lives in, which has to stay live for as long as it is
    used -- itself for a constant, which then holds nothing; `carriers` are
    the values that hold a scaled root, the only ones of them that are
    counted.
    """
    form: Dict[int, Tuple[Optional[int], int, int]] = {}
    for st in order:
        if st.op == Op.CONST and st.target:
            c = st.attr('value')
            if isinstance(c, int) and not isinstance(c, bool):
                form[st.target[0].id] = (None, 0, c)

    def of(x):
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            return (None, 0, x)
        if isinstance(x, Value):
            return form.get(x.id, (x.id, 1, 0))
        return None

    keep: Dict[int, int] = {}
    carriers: set = set()
    scaled: Dict[Tuple[int, int], int] = {}
    for st in order:
        if st.op not in ('add', 'sub', 'mul') or len(st.target) != 1:
            continue
        t = st.target[0]
        if not _is_integer(t.type) or len(st.args) != 2:
            continue
        a, b = of(st.args[0]), of(st.args[1])
        if a is None or b is None:
            continue
        if st.op == 'mul':
            if a[0] is None and a[1] == 0:
                a, b = b, a
            if not (b[0] is None and b[1] == 0):
                continue
            f = (a[0], a[1] * b[2], a[2] * b[2])
        else:
            sign = 1 if st.op == 'add' else -1
            if a[0] is not None and b[0] is not None and a[0] != b[0]:
                continue
            f = (a[0] if a[0] is not None else b[0],
                 a[1] + sign * b[1], a[2] + sign * b[2])
        form[t.id] = f
        base, scale, _ = f
        if base is None or scale == 0:
            keep[t.id] = t.id           # a constant: nothing to hold
            carriers.discard(t.id)
            continue
        if scale == 1:
            keep[t.id] = base
            continue
        holder = scaled.setdefault((base, scale), t.id)
        keep[t.id] = holder
        if holder == t.id:
            carriers.add(t.id)
    return keep, carriers


def _flat_slot(index, shape) -> Optional[int]:
    """The slot a constant index names, leading dimension first as
    `Emitter.address` spells it; None where any part of it is not constant."""
    if any(c is None for c in index):
        return None
    if not index:
        return 0
    if len(index) == 1:
        return index[0]
    if len(index) != len(shape):
        return None
    flat = index[-1]
    for k in reversed(range(len(index) - 1)):
        flat = index[k] + shape[k] * flat
    return flat


#: The words of raw text.  An array's name is an identifier, so a text names
#: it where it is one of the text's words -- where `\b<name>\b` finds it.  A
#: body has more arrays than `re` keeps patterns compiled, and a pattern of
#: each name would be compiled again for every text that is searched with it.
_WORDS = re.compile(r'\w+')


def _register_slot_events(order, span, enclosing, values, reach):
    """Register arrays as the registers they become: one interval per slot.

    Every loop that indexes a register array is unrolled -- by the generator,
    or by `#pragma unroll` in the compiler -- because an array indexed at
    runtime goes to local memory.  Once it is, each slot is a scalar of its
    own with its own live range, and that range is what occupies a register,
    not the array's declaration.

    A slot is live from its first access to its last, extended out of any loop
    it is used in but was not first touched in, as a value is.  What cannot be
    resolved is counted conservatively, so the figure only narrows where the
    access says which slot it is:

    * a runtime index touches every slot, for the whole innermost loop around
      it -- which slot a given iteration takes is not known here;
    * the array as an operand of anything but a plain load or store, or named
      in raw text, is live whole for the whole body.
    """
    arrays = {vid: v for vid, v in values.items()
              if isinstance(v.type, BufferType)
              and v.type.space is MemSpace.REGISTER}
    if not arrays:
        return []
    consts = {st.target[0].id: st.attr('value')
              for st in order if st.op == Op.CONST and st.target}
    names = {st.target[0].id: st.attr('extern') for st in order
             if st.op == Op.ALLOC and st.target
             and st.target[0].id in arrays and st.attr('extern')}
    # Most accesses do not name the buffer value: the macro layer loads and
    # stores through its `Symbol`, and the allocation carries that symbol's
    # name as `extern`.  Both spellings are the same array.
    by_name = {name: vid for vid, name in names.items()}

    def array_of(base):
        if isinstance(base, Value):
            return base.id if base.id in arrays else None
        if str(getattr(base, 'stype', '')).endswith('Register'):
            return by_name.get(getattr(base, 'name', None))
        return None

    def const(x):
        if isinstance(x, Value):
            x = consts.get(x.id)
        return x if isinstance(x, int) and not isinstance(x, bool) else None

    def is_loop(k):
        st = order[k]
        if any(r.args for r in st.regions):
            return True
        return (st.op == Op.RAWBLOCK and st.text is not None
                and re.search(r'\b(?:for|while)\s*\(', st.text) is not None)

    end = len(order) - 1
    touches: Dict[Tuple[int, int], List[int]] = {}
    whole: Dict[int, List[int]] = {}
    for i, st in enumerate(order):
        if st.op == Op.ALLOC:
            continue
        if st.op in Op.RAW and st.text:
            # Comments name arrays all the time (`// r1 = +(r0 * s0)`) and
            # touch none of them.
            code = re.sub(r'//[^\n]*|/\*.*?\*/', '', st.text, flags=re.S)
            words = set(_WORDS.findall(code))
            for vid, name in names.items():
                if name in words:
                    whole.setdefault(vid, []).extend((0, end))
        base = st.args[0] if st.args else None
        vid = (array_of(base) if st.op in (Op.LOAD, Op.STORE) else None)
        if vid is not None:
            t = arrays[vid].type
            index = st.args[1:] if st.op == Op.LOAD else st.args[2:]
            carried = st.target[0] if st.op == Op.LOAD else st.args[1]
            width = getattr(getattr(carried, 'type', None), 'length',
                            None) or 1
            flat = _flat_slot([const(x) for x in index], t.shape)
            if flat is not None and t.swizzle is None:
                for c in range(width):
                    touches.setdefault((vid, flat + c), []).append(i)
            else:
                loops = [k for k in enclosing.get(i, []) if is_loop(k)]
                whole.setdefault(vid, []).extend(
                    span[loops[-1]] if loops else (i, i))
        for a in st.operands():
            if a.id in arrays and not (vid == a.id and base is a):
                whole.setdefault(a.id, []).extend((0, end))

    for vid, at in whole.items():
        for slot in range(arrays[vid].type.volume):
            touches.setdefault((vid, slot), []).extend(at)

    events: List[Tuple[int, int]] = []
    for (vid, _), at in touches.items():
        size = arrays[vid].type.elem.size()
        first = min(at)
        last = max(reach(first, i) for i in at)
        events += [(first, size), (last + 1, -size)]
    return events


def _value_index(body: Tuple[Stmt, ...]) -> Dict[int, Value]:
    """Every value the body defines, by id -- targets and region arguments."""
    out: Dict[int, Value] = {}
    for st in walk_stmts(body):
        for r in st.regions:
            for a in r.args:
                out[a.id] = a
        for t in st.target:
            out[t.id] = t
    return out


def register_bytes(v: Value, explicit_simd: bool = True) -> int:
    """How much register file one live value occupies.

    Not the same question as "how many values are live", and the difference is
    the whole reason this exists.  Under SPMD a value is one register per
    thread and counting values is counting registers; under an explicit vector
    the same value is `lanes * slots` elements in *this* work-item's registers,
    so a count understates it by the wave width -- sixteen-fold on PVC, and in
    the direction that matters.

    Both axes multiply.  `ScalarType.length` is the slot axis (how many
    consecutive elements one lane holds) and the layout is the lane axis; they
    are kept apart everywhere else for good reasons and they are still
    different things here, they just both make the register bigger.

    An untracked layout counts as one lane.  That is a floor and not an
    estimate: it is what SPMD would need, so the number never *over*states,
    and a caller comparing against a budget stays on the safe side of a value
    it cannot size.

    `explicit_simd` is which of the two is being asked, and it has to be
    asked. Under SPMD the lane axis is *threads*, so multiplying by it gives
    the wave's total register file rather than one lane's, and the two halves
    of the sum end up in different units -- a register array is per lane on
    that path and a scalar would be per wave.

    That is not academic. Doubling the lane count halves every array, and
    under the wave-total reading it also doubles what each live value costs --
    so that term scales as `lanes * count(lanes)`: flat where the count halves
    with the lanes, doubled where it does not. The only movement left is the
    array's, and the array is the smaller term. Over the cases where the lane
    ceiling binds on gfx90a the median ratio at 64 lanes against 32 is 1.03
    for the wave total and 0.57 per lane -- and 0.57 is what the register
    slots do, which is what the figure is meant to track. A search minimizing
    the wave total would keep 32 lanes precisely where 64 is what relieves the
    pressure.
    """
    t = v.type
    if isinstance(t, BufferType):
        # A register-space allocation *is* register file, and on the explicitly
        # vectorized path it is the biggest thing in it by a wide margin: the
        # SSA values of `lead_window_spans_two_blocks` peak at 540 bytes while
        # its `float r0[4992]` is 19 KB.  Counting only the values would have
        # reported that kernel as comfortable.
        #
        # Its whole volume: what the array occupies with every slot live.
        # `pressure` does not charge that for the whole body -- it counts the
        # slots live at each point, `_register_slot_events` -- but a caller
        # asking what one array costs gets all of it.  Every other space is
        # memory and costs no registers.
        return (t.volume * t.elem.size()
                if t.space is MemSpace.REGISTER else 0)
    if not isinstance(t, ScalarType):
        return 0                      # tokens name an event, not storage
    lanes = 1
    if explicit_simd and v.layout is not None:
        for axis in v.layout.axes:
            lanes *= axis.block
    return lanes * (t.length or 1) * t.base.size()


# --------------------------------------------------------------------------- #
# Scope flattening
# --------------------------------------------------------------------------- #

#: A raw statement that introduces a C++ name.  What may follow the name is
#: the whole question: `=` for an initializer, `;` for a bare declaration, `[`
#: for an array --- and also `{` for brace initialization and `,` for a second
#: declarator.  10% of the declarations the corpus emits take one of those two
#: forms, and a declaration this misses is invisible to `flatten_scopes`, which
#: would then splice away braces that are the only thing keeping two
#: declarations of one name apart.
#:
#: Over-matching here costs a pair of braces that could have been removed.
#: Under-matching costs a kernel that does not compile, so the character class
#: errs wide.
_CDECL = re.compile(r'\b(?:const\s+)?(?:float|double|int32_t|int|auto|bool|'
                    r'__float128|unsigned|char|short|long|\w+_t)\s+(\w+)\s*[=;\[{,]')


def _declares(body: Tuple[Stmt, ...]) -> bool:
    """Does any *direct* statement declare a C++ name in raw text?

    Structured values do not count: their names come from the shared
    allocator and are unique across the whole generated file.

    Nor does a *block head*.  A `rawblock`'s text is `for (int32_t i = 0; ...)`
    or `if (...)`, and a name introduced there is scoped to the block it opens
    -- it cannot collide with anything in the enclosing scope, which is the
    only thing this predicate exists to prevent.  Reading the head as a
    declaration would keep an anonymous scope alive around every unrolled hop
    loop, whose `i` is never visible outside it.
    """
    for s in body:
        if s.regions:
            continue
        if s.text and _CDECL.search(s.text):
            return True
    return False


def _braces(s: Stmt) -> bool:
    """Whether `s` is a pair of braces that nothing needs: no head, nothing
    said of it but the transfer it was written in, and no name declared in it
    that the scope around it could have as well (`_declares`)."""
    return (s.op == Op.RAWBLOCK and not s.text and not s.target
            and all(k == 'transfer' for k, _ in s.attrs)
            and len(s.regions) == 1 and not s.regions[0].args
            and not _declares(s.regions[0].body))


def flatten_scopes(body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
    """Splice away anonymous `{ }` regions that cannot cause a redeclaration.

    Such a region keeps `value` or `data0` from one instruction from colliding
    with the next.  Where the names come from the shared allocator the braces
    are pure noise --- and expensive noise: an opaque block head makes the
    async scheduler give up its state, and nothing can be reordered across
    one.

    Conservative on purpose: a region that declares a name in raw text keeps
    its braces.  One a transfer was written in hands its tag to what it held
    (`IRBuilder.transfer`).
    """
    out: List[Stmt] = []
    for s in body:
        s = _map_regions(s, lambda __b: flatten_scopes(__b))
        if _braces(s):
            tag = s.attr('transfer')
            out.extend(s.regions[0].body if tag is None
                       else (tagged(x, tag) for x in s.regions[0].body))
            continue
        out.append(s)
    return tuple(out)


# --------------------------------------------------------------------------- #
# If-conversion
# --------------------------------------------------------------------------- #

def _crosslane_sources(body: Tuple[Stmt, ...]) -> Set[int]:
    """Ids of the values a cross-lane statement of `body` reads, directly or
    through pure arithmetic."""
    defs = {t.id: st for st in body for t in st.target}
    seen: Set[int] = set()
    work = [v.id for st in body if st.attr('crosslane')
            for v in st.operands()]
    while work:
        vid = work.pop()
        if vid in seen:
            continue
        seen.add(vid)
        st = defs.get(vid)
        if (st is not None and st.pure and not st.accesses
                and not st.has_side_effects):
            work.extend(v.id for v in st.operands())
    return seen


def _own_register_read(s: Stmt) -> bool:
    """A load of the lane's own registers and nothing else."""
    return (s.op == Op.LOAD and bool(s.accesses)
            and all(a.space is MemSpace.REGISTER for a in s.accesses))


def _convertible(s: Stmt) -> bool:
    """A guard whose body may carry the predicate statement by statement."""
    if s.op != Op.IF or s.target or len(s.regions) != 1:
        return False
    if not isinstance(s.cond, Value):
        return False
    for inner in s.regions[0].body:
        if inner.regions or inner.predicate is not None:
            return False
        # A barrier must not be predicated at all, and an async operation's
        # completion counter would no longer match.
        if inner.effect & (Effect.BARRIER | Effect.ASYNC):
            return False
        # Somebody's function takes nobody knows how long, and of numbers that
        # are no cell's it may never have been thought: the lanes without a
        # cell pass it over.
        if inner.op == Op.FUNCTION:
            return False
        # Raw text that declares a C++ name must keep the shared brace: giving
        # it its own `if` would scope the declaration inside it.
        if inner.text and _CDECL.search(inner.text):
            return False
    return True


def _sinkable_loop(s: Stmt) -> Optional[Stmt]:
    """`if (m) { for (...) { ... } }`, where `m` may move inside the loop.

    A mask is not control flow.  Moving a guard into a loop leaves the trip
    count alone and suppresses only what the body *writes*, which is the same
    program -- so the shape `_convertible` refuses (a region inside the guard)
    is convertible after all, one level down.

    Three preconditions, and each is a case where it would not be:

    * The loop carries no values.  A masked-out lane's accumulator would have
      to keep its previous value across the back edge, which is a `merge` and
      not a predicate; predicating the update alone would leave the
      accumulator undefined for that lane.
    * The bounds are lane-uniform.  Sinking says the trip count is the same
      whether or not the guard holds; a bound derived from the mask makes that
      false.
    * Only the loop is in the guard.  With a second statement beside it the
      predicate would have to be applied twice over, in two different ways.

    Returns the loop, or None.
    """
    if s.op != Op.IF or s.target or len(s.regions) != 1:
        return None
    if not isinstance(s.cond, Value):
        return None
    inner = s.regions[0].body
    if len(inner) != 1 or inner[0].op != Op.FOR:
        return None
    loop = inner[0]
    if loop.target or len(loop.regions) != 1:
        return None
    for b in loop.loop_bounds:
        if isinstance(b, Value) and b.layout is not None and b.distributed:
            return None
    if loop.regions[0].args and len(loop.regions[0].args) > 1:
        # induction variable only; anything more is an iteration argument
        return None
    return loop


def if_convert(body: Tuple[Stmt, ...],
               sink_into_loops: bool = False) -> Tuple[Stmt, ...]:
    """Push a guard's condition onto its statements and dissolve the region.

    One rule for everything inside: reads become selects and are free to move,
    pure arithmetic needs no predicate at all, and anything with a side effect
    keeps a real branch.  The guarded store therefore stays conditional --- and
    because it does, the value a masked-out lane loads never reaches memory,
    so the `other` value only has to be defined, not neutral.

    Not in the default pipeline: it trades one shared brace for one per
    side-effecting statement, which is only worth it once something actually
    uses the freedom it buys.

    ``sink_into_loops`` additionally moves a guard *through* a loop; see
    :func:`_sinkable_loop`.  Off by default because for a real branch it is a
    pessimization -- the loop runs its full trip count instead of being
    skipped.  Where the guard is a lane mask there is no branch to skip with,
    so it is the only lowering rather than a trade.
    """
    out: List[Stmt] = []
    for s in body:
        s = replace(s, regions=tuple(
            replace(r, body=if_convert(r.body, sink_into_loops))
            for r in s.regions))
        if sink_into_loops:
            loop = _sinkable_loop(s)
            if loop is not None:
                region = loop.regions[0]
                # The same transformation, one level down: wrap the loop's
                # body in the guard that was outside the loop and convert
                # that.  Reusing the machinery rather than repeating it is
                # what keeps the two from growing different rules about what
                # may be predicated.
                guarded = Stmt(op=Op.IF, args=(s.cond,),
                               regions=(Region(body=region.body),))
                inner = if_convert((guarded,), sink_into_loops)
                out.append(replace(loop, regions=(replace(region, body=inner),)))
                continue
        if _convertible(s):
            cond = s.cond
            shared = _crosslane_sources(s.regions[0].body)
            for inner in s.regions[0].body:
                # Pure arithmetic needs no predicate: computing it for a
                # masked-out lane is harmless, and predicating it anyway
                # produces a nested select per operation.
                if inner.pure and not inner.has_side_effects and not inner.accesses:
                    out.append(inner)
                elif _own_register_read(inner) and any(
                        t.id in shared for t in inner.target):
                    # Read for another lane (`crosslane`): that lane needs
                    # the value, not the zero a masked-out lane would load,
                    # and a lane's own registers are in bounds on every lane.
                    out.append(inner)
                else:
                    out.append(replace(inner, predicate=cond))
            continue
        out.append(s)
    return tuple(out)


# --------------------------------------------------------------------------- #
# Load clustering
# --------------------------------------------------------------------------- #

def _reads_only(s: Stmt) -> bool:
    return bool(s.effect & Effect.READ) and not (
        s.effect & (Effect.WRITE | Effect.ATOMIC | Effect.BARRIER | Effect.UNKNOWN))


def _can_swap(earlier: Stmt, later: Stmt) -> bool:
    """May `later` move in front of `earlier`?

    `schedule.can_reorder` answers the same question, and two spellings of it
    grow apart: a copy here that tests `later.movable` but not
    `earlier.movable`, and `earlier`'s effect but not `later`'s, would license
    a swap that drags a pinned statement *down* past a movable one --
    licensed by the predicate rather than by the caller.

    A name of its own because `cluster_loads` reads better for it, and
    because a later caller may want a directional variant; if one does, it
    should say so here rather than by omitting a check.
    """
    return can_reorder(earlier, later)


def cluster_loads(body: Tuple[Stmt, ...], max_pressure: int = 32,
                  window: int = 64) -> Tuple[Stmt, ...]:
    """Move memory reads earlier, bounded by register pressure.

    The generated bodies put every load immediately in front of its use, so the
    memory pipeline never sees more than one or two requests in flight.  This
    hoists independent reads together, which is the source-level version of the
    prefetch idiom --- and a pass that has to be *stopped* by something,
    because every position gained costs a live value.

    Not in the default pipeline: whether it pays depends on what the vendor
    compiler already does with the same block, and that needs measurement on
    hardware rather than an argument.
    """
    out: List[Stmt] = [replace(s, regions=tuple(
        replace(r, body=cluster_loads(r.body, max_pressure, window))
        for r in s.regions)) for s in body]
    original = list(out)
    moved: List[Tuple[int, int]] = []

    for i in range(len(out)):
        s = out[i]
        if not _reads_only(s) or s.regions:
            continue
        j = i
        while j > 0 and i - j < window and _can_swap(out[j - 1], s):
            j -= 1
        if j == i:
            continue
        moved.append((j, i))
        out = out[:j] + [s] + out[j:i] + out[i + 1:]

    # Pressure is checked once for the whole region rather than per hoist:
    # `pressure` is a full sweep, and calling it inside the loop would make the
    # pass quadratic on bodies with thousands of statements.  If the region
    # ends up over budget the hoists are undone wholesale, which is coarse but
    # keeps the pass linear in practice.
    if moved and pressure(tuple(out)) > max_pressure:
        return tuple(original)
    return tuple(out)

# SPDX-FileCopyrightText: 2015 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""Pseudo-IR: the builder.

``IRBuilder`` is deliberately call-compatible with ``backend.writer.Writer``
for the subset that instruction code actually uses (``__call__``, ``varalloc``,
``If``, ``For``, ``Block``, ``Scope``, ``Comment``, ``Pragma``).  Call sites
written against the writer work as they are and produce opaque ``raw*``
nodes; the structured constructors (``for_``, ``if_``, ``load``, ``store``,
``alloc``, ``op``) produce nodes the passes can optimize.  How much of a body
is structured is measurable: count the ``raw*`` nodes.

The builder knows nothing about C++ syntax.  Rendering lives in ``pir.emit``.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from numbers import Integral
from typing import (Any, Dict, List, Mapping, NamedTuple, Optional,
                    Sequence, Tuple, Union)

from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import GenerationError

from tensorforge.common.basic_types import GeneralLexicon
from .core import (BOOL, INDEX, RELAXED, SCALAR_LAYOUT, Access, BufferType,
                   CellLanes, Participants, Effect, IRError, LaneAxis,
                   MemSpace, Op, Operand, Region, RegisterLayout, ScalarType,
                   Stmt, TokenType, Value, XorSwizzle, dump, walk_stmts,
                   join_layout, lanes_agree, base_elem, base_space,
                   Uniformity, SIZE, StackedAddress, collect_accesses)
from . import engines
from .repeats import Repeats
from .roles import Role, RoleSplit, SplitHandle, split_into
from .transfers import tagged


def barrier_stmt(participants: Union[str, Participants], wave: int,
                 threads: Optional[int] = None) -> Stmt:
    """The statement `IRBuilder.barrier` emits, for a pass that inserts one
    into a body it did not build: every participant arrives at the object
    the participant set and the geometry give (`engines.sync_object`) and
    waits there."""
    obj = engines.sync_object(_as_participants(participants), wave,
                              None if threads is None else int(threads))
    return engines.barrier(obj)


def access_of(symbol: Any, kind: Effect) -> Access:
    """Build an :class:`Access` from a ``backend.symbol.Symbol``."""
    space = MemSpace.from_symbol_type(getattr(symbol, 'stype', None))
    return Access(kind=kind, space=space, base=symbol)


#: The stages a buffer may ask the transfer into it for (`IRBuilder.alloc`'s
#: `ahead`): the ones `pir.wrap` builds -- one, or a second for a shared
#: buffer.  A ring of more is not built.
AHEAD_STAGES = (1, 2)


def _ahead(ahead, space: MemSpace) -> Tuple[int, int]:
    """A buffer's request of the transfer into it, checked: `(stages,
    distance)`, the stages one or two -- a second for a buffer in shared
    memory alone, whose copies the hardware carries out while the trip runs
    -- and the distance a count of transfers, 0 or more."""
    try:
        stages, distance = ahead
    except (TypeError, ValueError):
        raise IRError(f'a request of {ahead!r} for the transfer into a '
                      f'buffer: (stages, distance)')
    if stages not in AHEAD_STAGES:
        raise IRError(f'{stages!r} stages asked for a buffer; a transfer '
                      f'is issued into one stage or two '
                      f'({AHEAD_STAGES}): a ring of more is not built')
    if stages > 1 and space != MemSpace.SHARED:
        raise IRError(f'a second stage asked for a buffer in {space.name.lower()}'
                      f'; it is for a shared buffer\'s copies')
    if not isinstance(distance, int) or isinstance(distance, bool) \
            or distance < 0:
        raise IRError(f'a distance of {distance!r} asked for a buffer: a '
                      f'count of transfers, 0 or more')
    return int(stages), int(distance)


def _unroll_pragma(unroll) -> str:
    """`#pragma unroll` for `True`, `#pragma unroll N` for a count, nothing else.

    `True` is also an `int`, so it is asked first: a loop that says "unroll"
    means the bare pragma, and a count means a rolled loop that keeps a few
    iterations per trip, which is what the compiler otherwise cannot be told
    once the bare pragma has fully unrolled it.
    """
    if unroll is True:
        return '#pragma unroll\n'
    if isinstance(unroll, int) and not isinstance(unroll, bool) and unroll > 0:
        return f'#pragma unroll {unroll}\n'
    return ''


#: The head of a raw block that iterates, as `For` and `While` write it --
#: `for` or `while`, behind the line `_unroll_pragma` may put ahead of it --
#: and as the passes read one (`allocate._loops`, `passes._repeats`).
_LOOP_HEAD = re.compile(r'(?:#pragma[^\n]*\n\s*)?(?:for|while)\b')


def _cons_key(name: str, type_, args: Tuple[Operand, ...], extra=None):
    """A name for the value ``name(args)`` produces, or None if it has none.

    An operand that is a `Value` is named by its id; a literal is named by its
    type and its `repr`, so that `0.0` and `-0.0` -- equal, differently spelled
    -- stay apart.  Anything that will not hash has no name and is not shared.
    A value written in place keeps its id across the write, so the builder
    adds its writes so far where it looks the key up (`IRBuilder._versioned`).
    """
    parts = []
    for a in args:
        if isinstance(a, Value):
            parts.append(a.id)
        else:
            parts.append((type(a).__name__, repr(a)))
    try:
        key = (name, type_, tuple(parts), extra)
        hash(key)
    except TypeError:
        return None
    return key


class _Scope:
    """One entry of the builder's block stack."""

    __slots__ = ('body', 'args', 'kind', 'avail', 'loop', 'carried', 'late',
                 'waiting')

    def __init__(self, args: Tuple[Value, ...] = (), kind: str = 'root',
                 loop: bool = False):
        self.body: List[Stmt] = []
        self.args = args
        self.kind = kind
        #: Pure results this scope has already computed, keyed by
        #: `_cons_key`, with the body index they were emitted at so that a
        #: discarded speculation can drop them again.
        self.avail: Dict[Any, Tuple[Value, int]] = {}
        #: Whether this is the body of a loop, which runs again behind its own
        #: statements: a `for_`, a `while_`, or a raw block whose head
        #: iterates (`For`, `While`; `_LOOP_HEAD`).
        self.loop = loop
        #: The reads in this loop's body of results shared from ahead of it
        #: (`IRBuilder._carry`): `(number, value id, its writes then, key,
        #: result)` for the key's operands and the result, which `pop` holds
        #: the loop to not have written behind the read.
        self.carried: List[Tuple[int, int, int, Any, Value]] = []
        #: The buffers bound here because something here asked for them
        #: (`IRBuilder.bind_late`), with the body index of each.
        self.late: Dict[str, Tuple[Value, int]] = {}
        #: What joins the body here once all of it is built, with the part it
        #: waits for (`IRBuilder.waits`).
        self.waiting: Dict[Any, str] = {}


_BARRIER_ALIASES = {'wave': Participants.WAVE, 'warp': Participants.WAVE,
                    'simd': Participants.WAVE, 'mult': Participants.MULT,
                    'multgroup': Participants.MULTGROUP,
                    'group': Participants.MULTGROUP,
                    'block': Participants.BLOCK, 'grid': Participants.GRID}


def _as_participants(x) -> Participants:
    """A participant set, from the enum or from one of its spellings.

    ``'wave'``, ``'warp'`` and ``'simd'`` all name the hardware wave, which is
    what a caller staging an mma fragment means: the fragment's distribution is
    a property of the warp and not of whatever the multiplication happens to
    be.  ``'group'`` names the multiplications that share one, which is a
    different thing and the reason the two cannot be spelled alike.
    """
    if isinstance(x, Participants):
        return x
    try:
        return _BARRIER_ALIASES[str(x).lower()]
    except KeyError:
        raise IRError(f'unknown barrier participant set {x!r}; '
                      f'expected one of {sorted(_BARRIER_ALIASES)}')


def _as_uniformity(x) -> Uniformity:
    if isinstance(x, Uniformity):
        return x
    return Uniformity.GRID if x else Uniformity.LANE


def _join(operands) -> Uniformity:
    """A result is only as uniform as its least uniform operand."""
    levels = [a.uniformity for a in operands if isinstance(a, Value)]
    return min(levels) if levels else Uniformity.GRID


def _joined_layout(args: Sequence[Operand],
                   uniform: Uniformity) -> Optional[RegisterLayout]:
    """The layout of what `args` make elementwise (`join_layout`).  Unknown
    where every lane holds the same of them and the caller says that what
    comes of them differs between the lanes (`uniform`): there is something in
    the text that none of the operands shows."""
    layout = join_layout(args)
    if (layout is not None and not layout.is_distributed
            and uniform <= Uniformity.LANE < _join(args)):
        return None
    return layout


def _own(layout: Optional[RegisterLayout]) -> Uniformity:
    """How far the threads agree on what stands in registers of each lane's
    own, of which no more is known than its `layout`."""
    return (Uniformity.MULT if layout is not None
            and not layout.is_distributed else Uniformity.LANE)


def _stated(uniform, joined: Uniformity, what: str) -> Uniformity:
    """A caller's answer, allowed to narrow the join and never to widen it.

    The join is the right answer wherever the operands carry the fact, which
    is everywhere arithmetic reaches: a sum is as uniform as its terms.  A
    primitive whose result is not a function of its operands' distribution is
    the exception, and a value every thread of a block reads out of shared
    memory behind a barrier is one -- it agrees across the block for a reason
    no operand of the call states.

    Narrowing only, so the override cannot be used to license a barrier: it
    can make the verifier refuse where the join would have allowed, and never
    the other way round.
    """
    if uniform is None:
        return joined
    level = _as_uniformity(uniform)
    if level > joined:
        raise IRError(
            f'{what}: stated uniformity {level.name.lower()} is wider than '
            f'{joined.name.lower()}, which is what the operands support; an '
            f'override may narrow the join, never widen it')
    return level


#: An identifier the builder might have emitted.  Values are named `v{id}` or
#: `v{id}_{hint}`, so this over-matches on purpose and the lookup decides.
_IDENT = re.compile(r'\bv\d+\w*\b')

#: What an operation computes with, as opposed to where it finds it: the
#: loads `begin_operation` keeps to the operation that wrote them.
_NUMBERS = frozenset({Datatype.F16, Datatype.BF16, Datatype.F32, Datatype.F64,
                      Datatype.F128})


def _names_in(code: str, name: str) -> bool:
    """Whether `name` appears in `code` as an identifier, not as a substring.

    `v1` must not match `v13`, or the check fires on statements that have
    nothing to do with the buffer and callers learn to pass the argument that
    turns it off.
    """
    return (name in code
            and re.search(rf'\b{re.escape(name)}\b', code) is not None)


class Ring(NamedTuple):
    """A ring of mbarrier pairs a body set up (`IRBuilder.mbarrier_ring`):
    the object its statements name, `slots` slots, each full barrier
    counting `full` arrivals a phase and each empty one `empty` -- as its
    description says, who fills and who drains it (`spec`,
    `engines.RingSpec`).

    A producer waits on a slot's empty side for its round (`ring_acquire`),
    copies into the slot (`copy_bulk`, `copy_tma` with a `RingSlot`) and
    announces the slot's bytes on its full side (`ring_publish`); its
    consumers wait on the full side (`ring_take`) and arrive at the empty
    one once done (`ring_release`).  Every role counts its rounds of the
    ring from its trips (`ring_round`).
    """
    name: str
    object: Value
    slots: int
    full: int
    empty: int

    @property
    def spec(self) -> Optional['engines.RingSpec']:
        """The ring's description (`engines.RingSpec`)."""
        return engines.ring_spec(self.object)

    @property
    def hold(self) -> int:
        """How many of their groups the consumers hold a slot for
        (`engines.RingSpec.hold`): they give the slot of a group back
        behind the work of `hold` groups, its own the first."""
        spec = self.spec
        return 1 if spec is None else spec.hold


class RingSlot(NamedTuple):
    """The slot of a ring a copy completes on (`IRBuilder.copy_bulk`,
    `copy_tma`): an operand, the trip's (`IRBuilder.ring_round`)."""
    ring: Ring
    slot: Operand


class IRBuilder:
    #: Monotonic, never reused.  `id()` is not an identity for this purpose:
    #: a builder that has been finished and collected frees its address, and
    #: the next builder can be handed the same one.  Anything keyed on `id()`
    #: then treats two different bodies as the same body -- which is exactly
    #: the mistake `Symbol.pir_buffer` is there to prevent, so it must not be
    #: the mechanism that makes it.
    _next_uid = 0
    #: Monotonic as well: a transfer's tag names it in a body, and the bodies a
    #: pass splices together come from several builders (`scratch`).
    _next_transfer = 0

    def __init__(self, fptype: Datatype = Datatype.F32, context: Any = None,
                 alloc: Any = None, arena: Optional[str] = None):
        IRBuilder._next_uid += 1
        self.uid = IRBuilder._next_uid
        #: The buffer each operand is reached through *in this body*, by the
        #: name it is declared under.  Here and not on the `Symbol`, which
        #: is the whole point: an operand has several symbols -- a view, a
        #: slice, the binding itself -- and a lookup kept on one of them is
        #: found by that one alone.  The name is what the generated code
        #: already uses as the identity of a buffer, so two symbols sharing
        #: it are the same storage by construction.
        #:
        #: The builder needs no place in the key because it *is* the key: a
        #: value belongs to one body's SSA graph, and a body that did not
        #: declare it simply has no entry.  That was what the owner token
        #: checked, and a dict per builder checks it by existing.
        self._bound: Dict[Any, Any] = {}
        #: What binds a name where something first asks for it (`bind_late`).
        self._late: Dict[Any, Any] = {}
        #: value id -> the buffer its accesses belong to (see `decl_expr`)
        self._view_root = {}
        # -1 so the first value is v0, matching writer.VarAlloc: a mechanism
        # swap should not show up as a diff in generated source.
        #
        # `alloc` is a shared name allocator (a `writer.VarAlloc`).  Value names
        # have to be unique across the whole generated file, not just within
        # one instruction body -- two bodies emitting into the same C++ scope
        # would otherwise both start at v0.  That uniqueness is file-scoped
        # state, and it lives on the Writer.
        self._alloc = alloc
        # The arena a shared buffer of this body goes into when it names
        # none: the multiplication's, which the allocator lays out once the
        # body is in its final order (`allocate`).  `None` means the body has
        # no arena, and a shared alloc from it is a defect -- see `alloc`.
        self._arena = arena
        # The shared buffers this body allocated in its own arena, for
        # `_check_declared_accesses`.
        self._shared_buffers: List[Value] = []
        # Every value this body has named, keyed by the identifier it emits
        # as.  A raw statement that narrows its accesses is checked against
        # this, so the lookup has to be by name rather than a scan over all
        # values -- there are thousands of both.
        self._by_name: Dict[str, Value] = {}
        #: What the loops built so far count, by the id of their induction,
        #: where that is known: which entries an access in their bodies is at.
        self.counted: Dict[int, range] = {}
        self._counter = -1
        #: The objects' numbers (`next_object_index`), apart from the values'.
        self._objects = 0
        self._stack: List[_Scope] = [_Scope(kind='root')]
        #: How often each value written in place has been written so far, by
        #: its id (`_wrote`): what a key reads the value at (`_versioned`).
        #: A value never written has no entry.
        self._version: Dict[int, int] = {}
        #: The number of the latest read a loop's body recorded (`_carry`).
        self._carry_seq = 0
        #: Moves on wherever building the same thing once more may add other
        #: statements than the last time, though all it found is in reach: a
        #: value written in place (`_wrote`) and arithmetic over one
        #: (`_versioned`), another operation (`begin_operation`), a part of
        #: the body taken back (`_rollback`), something noted outside it
        #: (`on_rollback`).
        self._epoch = 0
        self._fptype = fptype
        self.context = context
        # token id -> the accesses its copy performs, so that `wait` can carry
        # the same ones without the caller having to repeat them.
        self._token_accesses: Dict[int, Tuple[Access, ...]] = {}
        # token id -> types of the values its `wait` releases (empty for a
        # copy, one entry per loaded value for `load.async`)
        self._token_results: Dict[int, Tuple[Any, ...]] = {}
        self._token_uniform: Dict[int, bool] = {}
        #: Undo callbacks for state written outside the body; see
        #: `on_rollback`.
        self._undo: List[Any] = []
        #: Whether a `transfer` is being built.
        self._in_transfer = False
        #: token id -> the mbarrier the bulk copy that issued it completes on
        #: (`copy_bulk`), which its wait waits on
        self._token_bulk: Dict[int, Value] = {}
        #: token id -> the engine the copy that issued it goes through
        #: (`copy_async`), whose counter its wait may be written on
        self._token_engine: Dict[int, str] = {}
        #: descriptor id -> the shared buffer it was made over (`matrix_desc`),
        #: whose read a matrix op through it declares
        self._desc_buffers: Dict[int, Any] = {}
        #: What goes ahead of everything else in the body (`bulk_channel`).
        self._prologue: List[Stmt] = []
        #: window name -> the mbarrier its bulk copies complete on in this
        #: body, spelled as the window's cursor
        self._bulk_cursors: Dict[str, Value] = {}
        #: The roles the statements being built are in, innermost last
        #: (`roles`): whose barrier `Participants.ROLE` names.
        self._roles: List[Role] = []
        #: The operation of a shared body being built, where its operands are
        #: to be taken over only within it (`begin_operation`); None otherwise.
        self._operation: Optional[int] = None
        #: How many operations have joined this body (`begin_operation`).
        self._joined = 0
        #: The named barriers the roles and rings of this body took on PVC
        #: under ESIMD (`_named_take`), counted from id 1 on: the kernel's
        #: count, which `finish` sets up at its head.
        self._named = 0
        #: The barrier id text of the split whose objects this body set up
        #: on gfx1250 (`split_roles`): a wave joins one, so a body sets up
        #: one split's.
        self._role_objects: Optional[str] = None

    def begin_operation(self, force: bool = False) -> None:
        """An operation joins this body: from here on, until the next one
        does, what it loads from memory is its own.

        Only while the context asks for it (`reread_per_operation`, set by a
        build that did not fit its registers), or the caller does (`force`:
        a lowering whose parts read the same memory and hold nothing of it
        in between -- the multi-element lanes form's walks).  A load of a
        number from memory then carries the operation it was written for,
        which is part of what `load_cse` keys it on -- so a later operation
        reading the same location reads it again instead of keeping the
        first one's value live through everything in between.  Addresses,
        indices and pointers are exempt: they are what every operation of
        the body shares, and cheap to hold.  What the context asked for the
        compiler behind is held to as well (`Emitter._keep_reread`)."""
        if force or getattr(self.context, 'reread_per_operation', False):
            self._operation = (self._operation or 0) + 1

        # Kept apart or not, a load says which operation asked for it
        # (`asked_by`).
        self._joined += 1
        self._epoch += 1

    # -- values ------------------------------------------------------------ #

    def value(self, type_, hint: str = '',
              uniform: Union[bool, Uniformity] = Uniformity.GRID,
              layout: Optional[RegisterLayout] = None,
              quals: Tuple = ()) -> Value:
        """``uniform`` accepts a bool for compatibility: True -> GRID,
        False -> LANE.  New code should pass a :class:`Uniformity`.

        ``layout`` is how the value is spread over the lanes, when the caller
        knows.  Left ``None`` it stays untracked."""
        if self._alloc is not None:
            ident = self._alloc.next_index()
        else:
            self._counter += 1
            ident = self._counter
        v = Value(id=ident, type=type_, uniformity=_as_uniformity(uniform),
                  hint=hint, layout=layout, quals=tuple(quals))
        self._by_name[str(v)] = v
        return v

    def next_index(self) -> int:
        """The next value number of this body, so that a builder numbering
        from it (`scratch`) hands out numbers this body has not."""
        if self._alloc is not None:
            return self._alloc.next_index()
        self._counter += 1
        return self._counter

    def new_object(self, type_: 'engines.SyncObjectType',
                   hint: str = '') -> Value:
        """A `Value` for an object this body creates -- an mbarrier, set up
        by its `SYNC_INIT` -- numbered in the objects' own space.

        Apart from the values' numbers because an object is spelled by the
        name its setup binds (`SYNC_INIT`'s `extern`) and never by its
        number: drawn from the values' counter, the number would move the
        name of every value numbered after it, and the source with them."""
        return Value(id=self.next_object_index(), type=type_, hint=hint)

    def next_object_index(self) -> int:
        """The next object number of this body: negative, counting down from
        -1, so that no object shares a number with a value (which count up
        from 0).  Shared through the allocator as the values' numbers are, so
        that the bodies of one kernel hand out distinct ones."""
        shared = getattr(self._alloc, 'next_object_index', None)
        if shared is not None:
            return shared()
        self._objects -= 1
        return self._objects

    def last_number(self) -> int:
        """The last number a value got, in this body or in one that numbers
        with it."""
        return (self._counter if self._alloc is None
                else self._alloc.last_number())

    def repeats(self) -> Repeats:
        """What a nest written out into this body asks for again and again
        (`repeats.Repeats`)."""
        return Repeats(self)

    def scratch(self) -> 'IRBuilder':
        """A builder for statements a pass splices into this body once it is
        built.  Its values are numbered from this body's, so they are new in
        it, and it builds against the same context."""
        out = IRBuilder(fptype=self._fptype, context=self.context, alloc=self,
                        arena=self._arena)
        # What it splices lands in this body, so this body's buffers are its
        # buffers -- shared, not copied, since a binding made in either is
        # reachable from both once the two are one statement list.
        out._bound, out._late = self._bound, self._late
        return out

    def bind_buffer(self, name, value) -> None:
        """`name` is reached through `value` in this body (`Symbol`)."""
        if name is not None:
            self._bound[name] = value

    def bind_late(self, name, make) -> None:
        """`name` is reached through a value that `make`, handed the builder,
        binds (`bind_buffer`) where something first asks for it: one for a
        region and those in it."""
        self._late[name] = make

    def bound_buffer(self, name):
        """The value `name` is reached through here, or `None`."""
        if name is None or name not in self._late:
            return self._bound.get(name)
        for scope in reversed(self._stack):
            if name in scope.late:
                return scope.late[name][0]
        scope, at = self._stack[-1], len(self._stack[-1].body)
        self._late[name](self)
        value = self._bound.pop(name)
        scope.late[name] = value, at
        return value

    def varalloc(self, prefix: str = 'v') -> Value:
        """Drop-in for ``Writer.varalloc``.

        Returns a ``Value`` whose ``__str__`` is a valid C++ identifier, so
        f-strings of the text-based Writer interface that interpolate the
        result produce valid C++.  The type defaults to the kernel's floating
        point type rather than a hard-coded F32 --- SeisSol builds both fp32
        and fp64.
        """
        v = self.value(ScalarType(self._fptype),
                       hint='' if prefix == 'v' else prefix)
        # A name reservation, not a value the IR defines anywhere.  Bodies
        # written against the text-based Writer interface redeclare one of
        # these per scope --- `float v35[4][2]{};` inside each iteration ---
        # which is ordinary C++ and not SSA at all.
        # `_check_declared_accesses` must not ask a raw statement to claim
        # such a name as a use or a definition: there is no defining statement
        # for `dce` to remove, so the argument the check rests on does not
        # apply, and demanding a claim here would only teach callers to drop
        # the `accesses` argument that turns the check on.
        self._by_name.pop(str(v), None)
        return v

    def index(self, hint: str = '',
              uniform: Union[bool, Uniformity] = Uniformity.GRID,
              layout: Optional[RegisterLayout] = None,
              type_=None) -> Value:
        """An integer, replicated across the wave unless said otherwise.

        A loop counter and an address are the same in every lane: the loop is
        entered the same number of times and the subscript is computed from
        the same operands.  `None` here would say *unknown*, which is a weaker
        claim than the truth and one an explicitly vectorized emitter cannot
        act on -- it has to decide between `int` and `simd<int, N>` at the
        declaration, and unknown is not one of the two.

        A genuinely lane-varying index does exist (a gather's address vector),
        and it will have to pass its layout in rather than inherit this
        default.  Stated as a default rather than a hard rule for that reason.
        """
        return self.value(INDEX if type_ is None else type_, hint=hint,
                          uniform=uniform,
                          layout=SCALAR_LAYOUT if layout is None else layout)

    # -- emission core ----------------------------------------------------- #

    def emit(self, stmt: Stmt) -> Stmt:
        self._stack[-1].body.append(stmt)
        self._wrote(stmt)
        return stmt

    def _wrote(self, stmt: Stmt) -> None:
        """Count the writes in place `stmt` declares: an access that writes
        a register whose base is a value -- `assign`, `accumulate`,
        `call_stmt`'s `writes`, `asm_stmt`'s outputs, a matrix op or a
        relayout in place, a register fence or wait, a store into a register
        array.  And those of the statements in its regions: built here, they
        were counted as they were emitted, and counted again a version only
        moves on.

        Raw text says what it writes as an access of no base in
        `MemSpace.UNKNOWN`, which names no value: what it writes in place
        stays outside the guard, as the rest of what it does stays outside
        every pass's reasoning.  A raw statement is never shared itself; a
        read around one is the caller's."""
        accesses = collect_accesses((stmt,)) if stmt.regions else stmt.accesses
        for a in accesses:
            if (a.space is MemSpace.REGISTER and a.writes
                    and isinstance(a.base, Value)):
                written = self._version.get(a.base.id, 0)
                self._version[a.base.id] = written + 1
                if not written or not isinstance(a.base.type, BufferType):
                    # Arithmetic over the value is another one from here on.
                    # An image is loaded from and stored to, which is shared
                    # nowhere, and a nest stores into its own at every step:
                    # from its first write on, what is computed from its
                    # pointer says so itself (`_versioned`).
                    self._epoch += 1

    # -- sharing of pure results ------------------------------------------- #
    #
    # A value written in place -- `declare`, then `assign`, `accumulate`, a
    # call or an asm statement writing it -- keeps its id across the write,
    # so a key by ids alone takes a read behind the write for the read ahead
    # of it.  Three guards keep the sharing to what is the same value: the
    # key names a written value with its writes so far (`_versioned`), so a
    # read behind a write is another read; a shared result written in place
    # since is not found (`_shared`); and a read shared from ahead of a loop
    # whose body writes an operand behind the read -- which no key ahead of
    # the write can see -- is refused where the loop closes (`_carry`,
    # `pop`).  `passes.cse` and `passes.licm` hold their keys and hoists to
    # the same writes.

    def _shared(self, key) -> Optional[Value]:
        """The value some enclosing scope already computed for ``key``.

        Structured control flow makes dominance a question about the scope
        stack and nothing else: every statement of an enclosing scope that is
        already in its body runs before this one, and so does every earlier
        statement of this scope.  A sibling region is not on the stack, so it
        cannot be reached from here.

        Not a result written in place since it was shared: what it holds is
        no longer what ``key`` computes.  A result found ahead of a loop
        that is open here is recorded in that loop (`_carry`).
        """
        if key is None:
            return None
        key = self._versioned(key)
        stack = self._stack
        for i in range(len(stack) - 1, -1, -1):
            hit = stack[i].avail.get(key)
            if hit is not None:
                if hit[0].id in self._version:
                    return None
                self._carry(key, hit[0], i)
                return hit[0]
        return None

    def _share(self, key, value: Value) -> None:
        if key is None:
            return
        scope = self._stack[-1]
        scope.avail.setdefault(self._versioned(key), (value, len(scope.body)))

    def _versioned(self, key):
        """`key` (`_cons_key`) with each value written in place named by its
        id and its writes so far (`_wrote`): a read behind a write is another
        read than the one ahead of it.  A key over values never written is
        the key itself, so every share there was before stays."""
        if key is None or not self._version:
            return key
        version = self._version
        parts = key[2]
        if (version.keys().isdisjoint(parts)
                or not any(isinstance(p, int) and p in version
                           for p in parts)):
            return key
        # Behind the next write it is another read, also of an image, whose
        # writes alone say nothing (`_wrote`).
        self._epoch += 1
        return (key[0], key[1],
                tuple((p, version[p]) if isinstance(p, int) and p in version
                      else p for p in parts), key[3])

    def _carry(self, key, value: Value, found: int) -> None:
        """A read of `value`, the result `key` names, found in the scope at
        stack index `found`, recorded in every loop opened since: the key's
        operands and the result, each with its writes so far.

        A loop's body runs again behind its own statements, so a result
        shared from ahead of the loop is read on every trip -- and where the
        body writes an operand behind the read, every trip after the first
        reads the first trip's operands.  The key cannot see that write, which
        comes later; the loop's close can (`pop`)."""
        stack = self._stack
        loops = [s for s in stack[found + 1:] if s.loop]
        if not loops:
            return
        ids = [p if isinstance(p, int) else p[0] for p in key[2]
               if isinstance(p, int) or isinstance(p[0], int)]
        ids.append(value.id)
        for scope in loops:
            for vid in ids:
                self._carry_seq += 1
                scope.carried.append((self._carry_seq, vid,
                                      self._version.get(vid, 0), key, value))

    def _emit_op(self, op: str, results, args=(), **kw) -> Stmt:
        args = tuple(args)
        results = tuple(results)
        return self.emit(Stmt(op=op, target=results, args=args, **kw))

    # -- structured constructors ------------------------------------------- #

    def const(self, value, type_=None) -> Value:
        """A literal.  Replicated by definition -- there is no lane in which
        it is a different number, so this is the one distribution that needs
        no derivation and can never be wrong."""
        type_ = type_ or ScalarType(self._fptype)
        key = _cons_key(Op.CONST, type_, (), extra=(type(value).__name__,
                                                    repr(value)))
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(type_, hint='c', layout=SCALAR_LAYOUT)
        self._emit_op(Op.CONST, (v,), (), attrs=(('value', value),))
        self._share(key, v)
        return v

    def op(self, name: str, type_, *args: Operand,
           hint: str = '', pure: bool = True, escapes: bool = False,
           attrs: Tuple = ()) -> Value:
        """A generic pure operation (``add``, ``mul``, ``fma``, ``select``...).

        Uniformity is propagated: the result is uniform iff every value operand
        is.  That is what lets the verifier reject a barrier under a
        thread-divergent guard.

        The name has to be one `Op.ARITH` lists.  This constructor supplies
        purity, movability and an empty access set without being asked, and
        those are answers about scalar arithmetic; for anything else they are
        a guess, and the guess is the permissive one.

        `attrs` are facts about the result that a later pass reads and the
        arithmetic does not say -- that it is a row's place in a group of
        rows, say (`BatchLoop._gen_grouped_ir`).  A result with them is
        shared only with one that has the same.
        """
        if name not in Op.ARITH:
            raise IRError(
                f'{name!r} is not scalar arithmetic. Use `call` for a function, '
                f'`load`/`store` for memory, or add the name to `Op.ARITH` and '
                f'give the emitter a spelling for it.')
        uniform = _join(args)
        # The same operands in the same order give the same answer, so a
        # result this scope can already reach is the result.  Uniformity and
        # layout are both joins over the operands, so the sharing cannot
        # disagree with them; `escapes` is the name being read from raw text
        # the IR cannot see, and `pure=False` is the caller saying the answer
        # is not a function of the arguments.
        key = (_cons_key(name, type_, args, extra=tuple(attrs) or None)
               if pure and not escapes else None)
        shared = self._shared(key)
        if shared is not None:
            return shared
        # Same shape as the uniformity join, and for the same reason: an
        # elementwise result lives where its operands live.  Where no operand
        # carries a layout this is `None` in, `None` out.
        v = self.value(type_, hint=hint, uniform=uniform,
                       layout=join_layout(args))
        # `escapes`: the name is referenced from raw text, so the value must
        # neither be eliminated nor folded into its consumer.  A consumer
        # that takes the Value itself needs no such flag.
        attrs = ((('escapes', True),) if escapes else ()) + tuple(attrs)
        self._emit_op(name, (v,), args, pure=pure, attrs=attrs)
        self._share(key, v)
        return v

    def call(self, callee: str, type_, *args: Operand, hint: str = '',
             pure: bool = True, movable: bool = True,
             effect: Effect = Effect.NONE,
             accesses: Tuple[Access, ...] = (),
             layout: Optional[RegisterLayout] = None,
             keep_layout: bool = False, materialize: bool = False,
             uniform=None) -> Value:
        """A lexic primitive: ``tensorforge::broadcast<...>``, shuffles, MFMA.

        Unlike :meth:`op`, the result layout is *not* inherited by default.
        A broadcast or a shuffle exists precisely to change the distribution,
        so inheriting would be wrong more often than right; the caller says
        what comes out (``layout``), or says that this one does pass it
        through (``keep_layout``).

        ``movable=False`` is what a *cross-lane* primitive wants.  Such an
        instruction reads the registers of other lanes, so it is only well
        defined where the wave is converged; it stays a pure function of its
        operands -- CSE and inlining remain correct and are the point -- but
        it must not be hoisted out of the region it was placed in.

        ``materialize`` keeps the result in a variable of its own.  An
        accumulator chain -- each MFMA consuming the previous one -- is
        single-use at every link, so the inliner would fold the whole chain
        into one nested expression.  That is the same value, but it collapses
        a schedule that was written down deliberately and leaves the register
        pressure estimate with nothing to count.

        `uniform` is the same trade as `layout` one paragraph up, for the
        other property: a primitive whose result agrees across more threads
        than its operands do has to say so, and may only narrow the join.
        """
        uniform = _stated(uniform, _join(args), callee)
        if layout is None and keep_layout:
            layout = _joined_layout(args, uniform)
        # Shareable on the same terms as `op`, with two properties `op`
        # derives and this one is told: the stated `layout` and the stated
        # `uniform` both go in the key, since two calls that agree on callee
        # and arguments and disagree on either are two different results.
        # `materialize` is a request for a variable of its own and is taken at
        # its word; an access set or an effect means the answer depends on
        # something the key does not name.
        key = (_cons_key(Op.CALL, type_, args,
                         extra=(callee, layout, uniform))
               if pure and effect == Effect.NONE and not accesses
               and not materialize else None)
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(type_, hint=hint, uniform=uniform, layout=layout)
        attrs = (('callee', callee),)
        if materialize:
            attrs += (('no_inline', True),)
        self._emit_op(Op.CALL, (v,), args, pure=pure, movable=movable,
                      effect=effect, accesses=accesses, attrs=attrs)
        self._share(key, v)
        return v

    def declare(self, type_=None, *, hint: str = '', init: str = '{}',
                uniform: Union[bool, Uniformity, None] = None,
                layout: Optional[RegisterLayout] = None) -> Value:
        """A definition with no computed initializer: ``Ty name{};``.

        The accumulator of a hand-written intrinsic sequence is written by
        `fmacdpp` through a reference, so it is not the result of any single
        statement and cannot be an SSA producer.  Emitted as raw text, the
        declaration would leave the value *used but never defined* ---
        invisible to the verifier, and untouchable by every pass, because
        nothing would connect the name to a statement.

        This node gives the value a definition point, so def-use analysis
        works, while the C++ text stays byte-for-byte what a raw statement
        would produce.  It is deliberately *not* in ``Op.DECLARING``: there is
        no initializer to fold a predicate into, so a predicated declaration
        is rejected rather than silently lowered to a select.

        `escapes` is set: the value is written through a reference elsewhere,
        so it must keep its own name and must not be folded into a consumer.

        What is written to it is not known here, so nothing is promised of how
        far the threads agree on it unless `uniform` says (`_own`).  A pass
        takes another lane's store of what every lane holds alike for the
        lane's own, and an accumulator is what each lane added into its own.
        """
        type_ = type_ or ScalarType(self._fptype)
        v = self.value(type_, hint=hint, layout=layout,
                       uniform=_own(layout) if uniform is None else uniform)
        self._emit_op(Op.DECLARE, (v,), (), pure=False, movable=False,
                      effect=Effect.NONE,
                      attrs=(('init', init), ('escapes', True)))
        return v

    def assign(self, target: Value, value: Operand) -> Stmt:
        """``target = value;`` where `target` was produced by `declare`.

        The one shape `declare` leaves without a verb.  A declared value is not
        an SSA producer --- it exists because something writes it through a
        reference or across a guard --- so the write has to be its own
        statement rather than raw text naming two values the IR already
        knows.

        Modeled exactly as `call_stmt`'s ``writes``: a declared register
        access keyed on the target, so two assignments to different values
        provably do not conflict, and the target pinned because a value whose
        name is assigned to must keep that name rather than be folded into its
        consumer.
        """
        self._require_addressable(target, 'assign')
        self.pin(target)
        return self._emit_op(
            Op.CALL, (), (target, value), pure=False, movable=False,
            effect=Effect.WRITE,
            accesses=(Access(Effect.WRITE, MemSpace.REGISTER, base=target),),
            attrs=(('assign', True),))

    def call_stmt(self, callee: str, *args: Operand,
                  writes: Sequence[Operand] = (),
                  effect: Optional[Effect] = None,
                  movable: bool = False,
                  accesses: Sequence[Access] = (),
                  alike: bool = False) -> Stmt:
        """A vendor intrinsic invoked for its effect, not for a result.

        ``fmacdpp16<0>(c, a, b)`` and ``transpose4x4b32(...)`` return nothing
        and write through a reference, so they cannot be modeled as pure
        SSA producers.  They can still stop being *opaque*: the arguments go
        in as values, so the def-use edges are real, and the registers written
        go in as declared :class:`Access` es keyed on the value itself.  Two
        such calls on different accumulators then provably do not conflict,
        which ``Effect.UNKNOWN`` on a raw statement can never say.

        ``writes`` names the operands mutated in place.  Their producers are
        pinned: a value whose name is handed to a reference parameter must not
        be folded into its consumer, or the assignment would land nowhere.
        ``accesses`` are what the call does to memory besides, as declared
        `Access` es: a buffer it writes through a pointer it is handed.
        ``alike`` says that the call leaves the same for every lane, however
        its arguments are spread over them (`rawexpr`): a vector of the lanes
        put into a register that the work-item has for all of them.
        """
        for w in writes:
            self._require_addressable(w, callee)
        memory = tuple(accesses)
        accesses = tuple(Access(Effect.READ | Effect.WRITE, MemSpace.REGISTER,
                                base=w) for w in writes if isinstance(w, Value))
        for w in writes:
            self.pin(w)
        if effect is None:
            effect = Effect.WRITE if accesses else Effect.NONE
            for a in memory:
                effect |= a.kind
        accesses += memory
        return self._emit_op(Op.CALL, (), tuple(args), pure=False,
                             movable=movable, effect=effect,
                             accesses=accesses,
                             attrs=(('callee', callee),)
                             + ((('alike', True),) if alike else ()))

    def relayout(self, strategy: str, params: Mapping, *args: Operand,
                 type_, hint: str = '',
                 layout: Optional[RegisterLayout] = None, uniform=None,
                 pure: bool = True, materialize: bool = False) -> Value:
        """`args` brought to another distribution over the lanes by
        `strategy` (`engines.RELAYOUT_STRATEGIES`): a value of `type_` laid
        out as `layout` -- a broadcast, a row share, a shuffle.

        What `call` made of the cross-lane call it replaces, an op of its
        own: pinned where it stands, since it reads other lanes, which are
        only defined where they are converged; a pure function of its
        operands where `pure` says so -- CSE and inlining stay correct and
        are the point -- and shared within a scope on the same terms as a
        call's result, its strategy, parameters, layout and uniformity in
        the key.  `uniform` may narrow the operands' join, never widen it;
        `materialize` keeps the result in a variable of its own."""
        uniform = _stated(uniform, _join(args), strategy)
        fields = engines.RELAYOUT_STRATEGIES[strategy].fields
        params = {k: v for k, v in dict(params).items() if k in fields}
        key = (_cons_key(Op.RELAYOUT, type_, args,
                         extra=(strategy, tuple(sorted(params.items())),
                                layout, uniform))
               if pure and not materialize else None)
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(type_, hint=hint, uniform=uniform, layout=layout)
        self.emit(engines.relayout(strategy, params, args, (v,), pure=pure,
                                   no_inline=materialize))
        self._share(key, v)
        return v

    def relayout_in_place(self, strategy: str, written: Sequence[Value],
                          args: Sequence[Operand] = (),
                          params: Optional[Mapping] = None) -> Stmt:
        """`written` filled by `strategy` from `args` -- or from `written`
        themselves, transposed in place -- through references
        (`engines.RELAYOUT_STRATEGIES`, form `in_place`): the transposes of
        registers and lanes.  As `call_stmt` wrote the call it replaces: a
        read and a write of each register written, declared, its producer
        pinned so that its name stays the one the reference binds."""
        for w in written:
            self._require_addressable(w, strategy)
        for w in written:
            self.pin(w)
        return self.emit(engines.relayout(
            strategy, params or {}, tuple(written) + tuple(args),
            written=len(written), pure=False))

    def relabel(self, registers: Sequence[Value], order: Sequence[int], *,
                layouts: Optional[Tuple] = None, hint: str = 'rl',
                layout: Optional[RegisterLayout] = None) -> Tuple[Value, ...]:
        """`registers` renamed: result `j` is register `order[j]` of them, in
        the same lanes -- no instruction (`engines.RELAYOUT_STRATEGIES`,
        `relabel`).  `layouts`, where the caller states them as bits --
        source, target, and the relabel of the target's indices -- are held
        to the order (`engines.relabel_order`): a D fragment read as the
        next product's A, its K relabeled, is the case in point."""
        order = tuple(int(i) for i in order)
        targets = tuple(self.value(registers[i].type, hint=hint,
                                   uniform=registers[i].uniformity,
                                   layout=layout)
                        for i in order)
        s = engines.relayout('relabel', {}, tuple(registers), targets,
                             order=order, layouts=layouts)
        why = engines.relayout_refusal(s)
        if why is not None:
            raise IRError(why)
        self.emit(s)
        return targets

    def split_op(self, name: str, types: Sequence, *args: Operand,
                 hints: Sequence[str] = (), attrs: Tuple = ()
                 ) -> Tuple[Value, ...]:
        """A pure operation with more than one result.

        `splitFloatTF32(uint32_t &upper, uint32_t &lower, float value)` is a
        function in every sense that matters -- the same input gives the same
        two halves -- but modeling it as a call that writes through references
        makes it side-effecting, and CSE skips it.  The corpus splits the same
        value twice in 15% of cases, with no store and no reload in between.

        The reference-out spelling is the vendor's, not the operation's, so it
        belongs in the emitter.  Here it is what it is: `n` values from one
        argument, pure, and hash-consed like any other expression.  `cse`
        handles several results -- it zips `s.target` against what it
        recorded -- so nothing there needs to know about this op.

        The callee travels as an attribute rather than as the op name, for the
        same reason `call` puts it there: an op name is a thing pir assigns a
        meaning to, and `tensorforge::splitFloatTF32` is a thing the emitter
        prints.  `_cse_key` reads `attrs`, so two different callees still hash
        apart.

        An operation that reads memory through its arguments is none of
        these: ldmatrix, which once was one, is a transfer of its own
        (`matrix_load`).
        """
        vs = tuple(self.value(t, hint=h, uniform=_join(args))
                   for t, h in zip(types, list(hints) + [''] * len(types)))
        self._emit_op(Op.SPLIT, vs, tuple(args), pure=True,
                      attrs=(('callee', name),) + tuple(attrs))
        return vs

    def function(self, name: str, args: Sequence[Operand],
                 rows: Sequence[int], types: Sequence, reads: Sequence[str],
                 hint: str = '') -> Tuple[Value, ...]:
        """The function `name`, which somebody writes, of the values `args`:
        what `reads` names of the object that it gives back, each a value of
        its type (`Op.FUNCTION`).

        Pure, like `split_op`, and as uniform as its arguments.  `rows` says
        how the arguments go in: n of them as one `tensorforge::Numbers`, or
        for a 0 one alone."""
        if sum(n or 1 for n in rows) != len(args) or len(types) != len(reads):
            raise IRError(f'{name}: {len(args)} values for arguments of '
                          f'{list(rows)}, {len(types)} types for '
                          f'{len(reads)} results')
        targets = tuple(self.value(t, hint=hint, uniform=_join(args),
                                   layout=join_layout(args)) for t in types)
        self._emit_op(Op.FUNCTION, targets, args, attrs=(
            ('callee', name), ('rows', tuple(rows)), ('reads', tuple(reads))))
        return targets

    def asm_stmt(self, template: str, operands: Sequence[Tuple[str, Operand]],
                 *, movable: bool = False) -> Stmt:
        """Inline assembly whose operands are values, not baked-in names.

        An instruction with no intrinsic has to be written as assembly.  That
        does not make it opaque.  What the statement reads and writes is
        exactly as knowable as for any other vendor primitive: the operands
        go in as values, the ones with a read-write or write-only constraint
        go in as declared register accesses, and two statements on different
        registers then provably do not conflict.  (`mma.sync`, which this
        was written for, is a matrix op now, `matrix_mac`, and written as
        such assembly by the registry: `engines.asm_text`.)

        ``operands`` is ordered, `(constraint, value)`, outputs and read-write
        operands first.  That order is not a convention, it is how the
        assembler numbers them: outputs and inputs share one sequence, `%0`
        onwards, so moving an operand renumbers everything after it.  The
        caller writes `%0`-style placeholders in ``template`` and this checks
        that the two agree --- a mismatch there reads the wrong registers and
        still compiles, which is the failure this node exists to make
        impossible.

        Not `Op.ASM`: the effects are `Op.CALL`'s effects and the only
        difference is the rendering, so a second op would be a second set of
        rules for the passes to learn.  An instruction that is more than its
        text -- a matrix instruction, whose engine, shape and collective the
        metrics and the passes read -- is an op of the engines registry
        instead.
        """
        seen_input = False
        for constraint, _ in operands:
            is_out = constraint.startswith(('=', '+'))
            if is_out and seen_input:
                raise IRError(
                    f'asm operands are numbered in one sequence, so outputs '
                    f'have to come first; {constraint!r} follows an input')
            seen_input = seen_input or not is_out

        wanted = {f'%{i}' for i in range(len(operands))}
        found = set(re.findall(r'%\d+', template))
        if found != wanted:
            raise IRError(
                f'asm template references {sorted(found)} but {len(operands)} '
                f'operands were given. Numbering is positional, so a mismatch '
                f'reads the wrong registers and still compiles.')

        writes = [v for c, v in operands if c.startswith(('=', '+'))]
        for w in writes:
            self._require_addressable(w, 'asm')
            self.pin(w)
        accesses = tuple(Access(Effect.READ | Effect.WRITE, MemSpace.REGISTER,
                                base=w) for w in writes if isinstance(w, Value))
        return self._emit_op(
            Op.CALL, (), tuple(v for _, v in operands), pure=False,
            movable=movable,
            effect=Effect.WRITE if accesses else Effect.NONE,
            accesses=accesses,
            attrs=(('asm', template),
                   ('constraints', tuple(c for c, _ in operands))))

    def matrix_mac(self, engine: str, shape: Tuple[int, int, int],
                   types: Tuple[Datatype, Datatype, Datatype, Datatype],
                   a: Sequence[Operand], b: Sequence[Operand],
                   c: Sequence[Operand], *, result=None, hint: str = 'acc',
                   layout: Optional[RegisterLayout] = None,
                   materialize: bool = True,
                   instruction: Optional[str] = None,
                   layouts: Optional[Tuple] = None,
                   term: Optional[Tuple[int, int]] = None,
                   modifiers: Tuple = (),
                   sources: Optional[Tuple] = None,
                   scalars: Sequence[Tuple[str, Operand]] = (),
                   extra: Tuple = (),
                   plan: Optional['TermPlan'] = None):
        """D = A * B + C on the matrix engine `engine`
        (`engines.MATRIX_ENGINES`): the registers of the fragments as
        values, A's, B's and C's in the order the instruction takes them,
        `shape` (m, n, k), `types` the elements of A, B, C and D.  One
        instruction of the wave together (`collective`), which no pass
        reorders: the statement is pinned.

        Two forms, as the instruction is one or the other.  In place
        (`result` None), as `mma.sync` accumulates: C's registers are read
        and written, and so declared -- a read and a write of each, in the
        register space -- and pinned, as an operand an instruction writes
        through has to be; no value is allocated, and the statement is
        returned.  With a result, as an MFMA returns D: D is a new value of
        type `result` (`hint`, `layout`, None for a layout nobody knows), as
        uniform as the fragments, and is returned; the statement is pure, as
        the function of its operands it is, and kept in a variable of its
        own (`no_inline`), as every link of an accumulator chain has to be
        (`call`'s `materialize`) -- unless `materialize` is False, which
        leaves it to be written into its one reader, as the explicit
        vector's DPAS is into the assignment to its accumulator.

        `instruction` names the instruction where the engine has several of
        one shape and types (an MFMA's builtin), `layouts` the fragment
        layouts of A, B and D where the vendor states them (`BitLayout`,
        None where not), `term` the halves of A and B a split product
        multiplies (0 the upper, 1 the lower), `modifiers` the vendor's own,
        as `(name, value)` pairs.  `plan` is the emulated product the
        statement is a term of (`terms.TermPlan`), `term` then its `(A's
        term, B's term)` -- what `term_checks.check_plans` reads the products
        of an accumulator against.

        `sources` says where A, B and C are (`engines.Source`), where an
        engine takes an operand from anywhere but registers: an operand in
        shared memory is one descriptor this body made (`matrix_desc`), and
        the statement declares the read of its buffer behind C's registers,
        since the descriptor reads nothing.  `scalars` are the operands
        behind the fragments, as `(name, operand)` pairs -- wgmma's
        `scale_d`.  An engine that completes behind the issue (wgmma) is in
        place, and its statement is asynchronous (`engines.effect_of`).
        D in tensor memory (tcgen05) is a buffer, read and written as one;
        A there is read as one.  `extra` are attributes of the engine's own
        (`a_column`, `d_column`).
        """
        found = engines.MATRIX_ENGINES.get(engine)
        if found is None:
            raise IRError(f'a matrix op on engine {engine!r}; there are '
                          f'{", ".join(sorted(engines.MATRIX_ENGINES))}')
        a, b, c = tuple(a), tuple(b), tuple(c)
        attrs = (('engine', engine), ('shape', tuple(shape)),
                 ('types', tuple(types)),
                 ('fragments', (len(a), len(b), len(c))))
        if instruction is not None:
            attrs += (('instruction', instruction),)
        if result is None:
            attrs += (('in_place', True),)
        if layouts is not None:
            attrs += (('layouts', tuple(layouts)),)
        if term is not None:
            attrs += (('term', tuple(term)),)
        if plan is not None:
            attrs += (('plan', plan),)
        if modifiers:
            attrs += (('modifiers', tuple(modifiers)),)
        if found.collective is not None:
            attrs += (('collective', found.collective),)
        if sources is not None:
            attrs += (('sources', tuple(sources)),)
        if scalars:
            attrs += (('scalars', tuple(n for n, _ in scalars)),)
        attrs += tuple(extra)
        movable = engines.movable_of(Op.MATRIX_MAC, attrs)
        effect = engines.effect_of(Op.MATRIX_MAC, attrs)
        if result is None and tuple(sources or ())[2:] == (
                engines.Source.TMEM,):
            # D in tensor memory: the buffer read and written as a whole,
            # no register named.
            accesses = tuple(Access(Effect.READ | Effect.WRITE,
                                    MemSpace.TMEM, base=w) for w in c)
            accesses += self._descriptor_reads((a, b, c), sources)
            return self._emit_op(Op.MATRIX_MAC, (), a + b + c + tuple(
                                     v for _, v in scalars), pure=False,
                                 movable=movable, effect=effect,
                                 accesses=accesses, attrs=attrs)
        if result is None:
            for w in c:
                self._require_addressable(w, 'matrix.mac')
                self.pin(w)
            accesses = tuple(Access(Effect.READ | Effect.WRITE,
                                    MemSpace.REGISTER, base=w) for w in c)
            accesses += self._descriptor_reads(
                (a, b, c), sources or (engines.Source.REGISTER,) * 3)
            return self._emit_op(Op.MATRIX_MAC, (), a + b + c + tuple(
                                     v for _, v in scalars), pure=False,
                                 movable=movable, effect=effect,
                                 accesses=accesses, attrs=attrs)
        v = self.value(result, hint=hint, uniform=_join(a + b + c),
                       layout=layout)
        self._emit_op(Op.MATRIX_MAC, (v,), a + b + c, pure=True,
                      movable=movable, effect=effect,
                      attrs=attrs + ((('no_inline', True),) if materialize
                                     else ()))
        return v

    def _descriptor_reads(self, operands, sources) -> Tuple[Access, ...]:
        """The reads of shared memory a matrix op makes through the
        descriptors among `operands` (A's, B's, C's), by `sources`: one a
        descriptor, of the buffer it was made over (`matrix_desc`)."""
        reads = ()
        for i, (frag, source) in enumerate(zip(operands, sources)):
            if source is engines.Source.TMEM and i < 2:
                # A in tensor memory, read where it is.
                reads += tuple(Access(Effect.READ, MemSpace.TMEM, v)
                               for v in frag)
                continue
            if source is not engines.Source.SHARED:
                continue
            for v in frag:
                buffer = (self._desc_buffers.get(v.id)
                          if isinstance(v, Value) else None)
                if buffer is None:
                    raise IRError(f'matrix.mac: {v!r} is no descriptor this '
                                  f'body made (`matrix_desc`)')
                reads += (Access(Effect.READ, MemSpace.SHARED, buffer),)
        return reads

    def matrix_desc(self, buffer: Value, *index: Operand,
                    desc: 'engines.MatrixDescType',
                    hint: str = 'desc') -> Value:
        """The shared-memory matrix descriptor of the operand that starts at
        element `index` of `buffer` and is laid out as `desc` states
        (`engines.MatrixDescType`): what wgmma reads A and B through.

        Pure, as a buffer resource is: it reads nothing, and the matrix op
        that goes through it declares the read (`matrix_mac`'s `sources`),
        so its buffer is remembered for that.  Kept in a variable of its
        own, which every lane of the collective holds alike: the hardware
        takes it from a uniform register.  A swizzled operand starts on its
        atom (`engines.swizzle_alignment`), which the buffer has to be
        placed on (`alloc`'s `place_align`): the descriptor states no base
        offset.  The buffer holds the descriptor's element, or for BF16
        32-bit words of two terms (the high-order tile's 6xBF16 operands),
        `index` then counting words.
        """
        if not (isinstance(buffer, Value) and isinstance(buffer.type, BufferType)
                and buffer.type.space == MemSpace.SHARED):
            raise IRError(f'a matrix descriptor of {buffer!r}, which is no '
                          f'buffer of shared memory')
        elem = getattr(buffer.type.elem, 'base', buffer.type.elem)
        words = desc.elem is Datatype.BF16 and elem.size() == 4
        if elem.size() != desc.elem.size() and not words:
            raise IRError(f'a descriptor of {desc.elem} over a buffer of '
                          f'{elem}')
        form = buffer.type.swizzle
        if form is not None and form != engines.swizzle_form(desc.swizzle,
                                                             elem):
            # A buffer TensorForge addresses through a swizzle of its own is
            # read by the engine in the descriptor's: they have to be one.
            # Without one the layout is the caller's, staged by hand.
            raise IRError(f'a matrix descriptor swizzled by {desc.swizzle} '
                          f'bytes over {buffer}, which is laid out as '
                          f'{form!r}')
        if desc.swizzle:
            align = engines.swizzle_alignment(desc.swizzle) // elem.size()
            producer = self._producer(buffer)
            placed = producer.attr('place_align') if producer else None
            if not placed or placed % align:
                raise IRError(f'a matrix descriptor swizzled by '
                              f'{desc.swizzle} bytes over {buffer}, which is '
                              f'not placed on {align} elements')
        v = self.value(desc, hint=hint, uniform=_join((buffer,) + index))
        self._emit_op(Op.MATRIX_DESC, (v,), (buffer,) + tuple(index),
                      pure=True, movable=True, effect=Effect.NONE,
                      attrs=(('no_inline', True),))
        self._desc_buffers[v.id] = self.alias_root(buffer)
        return v

    def wgmma(self, n: int, a: Sequence[Operand], b: Operand,
              d: Sequence[Value], *, scale_d: Operand = 1,
              layouts: Optional[Tuple] = None,
              term: Optional[Tuple[int, int]] = None,
              plan: Optional['TermPlan'] = None,
              element: Datatype = Datatype.TF32) -> Stmt:
        """One `wgmma.mma_async` of m64nNk8, TF32 into FP32, or of m64nNk16
        over BF16 (`element`; `engines.wgmma_refusal`): `d`, the N / 2
        accumulator registers a lane holds, written in place; `a` one
        descriptor (`matrix_desc`) or four TF32 registers; `b` one
        descriptor.  `scale_d` 0 writes D = A * B, 1 adds to D.  Issued, not
        complete: a `commit_group` closes it into a group and a
        `matrix_wait` retires it, and the registers are the warpgroup's to
        touch only behind that wait.  What the lowering would refuse is
        refused here (`engines.wgmma_refusal`): D's registers are the lanes'
        own, declared so.  `term` and `plan` as `matrix_mac` takes them: the
        product of an emulated one it is."""
        a = tuple(a)
        shared_a = len(a) == 1 and isinstance(a[0], Value) and isinstance(
            a[0].type, engines.MatrixDescType)
        sources = (engines.Source.SHARED if shared_a
                   else engines.Source.REGISTER,
                   engines.Source.SHARED, engines.Source.REGISTER)
        s = self.matrix_mac(
            'wgmma', (64, int(n), engines.ASYNC_K.get(element, 8)),
            engines.async_types(element),
            a, (b,), d, layouts=layouts, sources=sources,
            scalars=(('scale_d', scale_d),), term=term, plan=plan)
        why = engines.wgmma_refusal(s)
        if why is not None:
            raise IRError(why)
        return s

    def tcgen05(self, n: Operand, a: Operand, b: Operand, d: Value, *,
                issue: Value, enable_input_d: Operand = 1,
                a_column: Operand = 0, d_column: Operand = 0,
                term: Optional[Tuple[int, int]] = None,
                plan: Optional['TermPlan'] = None,
                widths: Sequence[int] = (),
                element: Datatype = Datatype.TF32) -> Stmt:
        """One `tcgen05.mma` of m128nNk8, TF32 into FP32, or of m128nNk16
        over BF16 (`element`; `engines.tcgen05_refusal`): D the columns
        `d_column` on of the tensor memory buffer `d`; `a` a descriptor of
        tcgen05's format (`matrix_desc`) or a tensor memory buffer, its
        columns `a_column` on; `b` a descriptor.  Issued by the one thread
        `issue` picks, which commits it too (`commit_group`);
        `enable_input_d` 0 writes D = A * B, 1 adds to D.  Complete once the
        mbarrier it is committed to has moved on (`matrix_wait`).  `term`
        and `plan` as `matrix_mac` takes them.

        N and the columns may be values: the instruction takes its
        descriptor and both addresses in registers.  A value of N is one of
        `widths`, the statement's shape the widest of them; a value of a
        column the operand it is, the columns it reaches the oracle's to
        check where the product runs (`engines.tcgen05_refusal`)."""
        tmem_a = isinstance(a, Value) and isinstance(a.type, BufferType) \
            and a.type.space == MemSpace.TMEM
        sources = (engines.Source.TMEM if tmem_a else engines.Source.SHARED,
                   engines.Source.SHARED, engines.Source.TMEM)
        scalars = [('enable_input_d', enable_input_d), ('issue', issue)]
        widest = n
        if isinstance(n, Value):
            if not widths:
                raise IRError('a tcgen05.mma whose N is a value names the '
                              'widths it takes')
            widest = max(int(w) for w in widths)
            scalars.append(('n', n))
        extra = ()
        if tmem_a:
            if isinstance(a_column, Value):
                scalars.append(('a_column', a_column))
                a_column = 0
            extra += (('a_column', int(a_column)),)
        if isinstance(d_column, Value):
            scalars.append(('d_column', d_column))
            d_column = 0
        extra += (('d_column', int(d_column)),)
        if isinstance(n, Value):
            extra += (('widths', tuple(sorted({int(w) for w in widths}))),)
        s = self.matrix_mac(
            'tcgen05', (128, int(widest), engines.ASYNC_K.get(element, 8)),
            engines.async_types(element),
            (a,), (b,), (d,), sources=sources, scalars=tuple(scalars),
            extra=extra, term=term, plan=plan)
        why = engines.tcgen05_refusal(s)
        if why is not None:
            raise IRError(why)
        return s

    def tmem_alloc(self, columns: int, hint: str = 'tmem',
                   arena: Optional[str] = None) -> Value:
        """`columns` columns of tensor memory for the block, 128 lanes of
        them (`engines.tmem_alloc`): a buffer in `MemSpace.TMEM` held as its
        address, through a shared slot of this body's.  A barrier of the
        block: every thread reaches it.

        The slot is in `arena`, or in the multiplication's arena where it
        names none.  The block's first warp writes it and every thread reads
        it, so it is the block's one: where the block holds several
        multiplications, each with its own window of their arena, `arena`
        is the block's.

        Where the context names a target, no more columns than a block of
        it allocates (`Target.tmem_columns`); without one, the powers of
        two up to 512 `engines.tmem_alloc` holds every body to."""
        target = getattr(self.context, 'target', None)
        reach = getattr(target, 'tmem_columns', None)
        reach = reach() if callable(reach) else None
        if reach is not None and columns > reach:
            raise IRError(f'{columns} columns of tensor memory on '
                          f'{target.hw.model}, whose blocks allocate at most '
                          f'{reach} (`Target.tmem_columns`)')
        slot = self.alloc(Datatype.I32, (1,), MemSpace.SHARED,
                          hint=f'{hint}Slot', arena=arena)
        tmem = self.value(BufferType(Datatype.F32,
                                     (engines.TMEM_LANES, int(columns)),
                                     MemSpace.TMEM), hint=hint,
                          uniform=slot.uniformity)
        self.emit(engines.tmem_alloc(tmem, slot, columns))
        return tmem

    def tmem_dealloc(self, tmem: Value) -> Stmt:
        """Free the columns of `tmem` (`engines.tmem_dealloc`)."""
        return self.emit(engines.tmem_dealloc(tmem))

    def tmem_ld(self, tmem: Value, column: Operand, count: int,
                hint: str = 'tm') -> List[Value]:
        """A warp's load of `count` columns of its quarter of `tmem`'s
        lanes from `column` on (`engines.tmem_ld`) -- a number, or a value
        the address takes in its register: each thread its lane's, values
        of its own."""
        targets = [self.value(ScalarType(Datatype.F32), hint=hint,
                              uniform=Uniformity.LANE) for _ in range(count)]
        self.emit(engines.tmem_ld(tmem, column, targets))
        return targets

    def tmem_st(self, tmem: Value, column: Operand,
                values: Sequence[Operand]) -> Stmt:
        """A warp's store of `values` to its quarter of `tmem`'s lanes, one
        column each from `column` on (`engines.tmem_st`): a number, or a
        value the address takes in its register."""
        return self.emit(engines.tmem_st(tmem, column, values))

    def _matrix_rows(self, base: Any, index: Operand,
                     origins: Optional[Sequence[Tuple[int, int]]]):
        """The lane's row of a matrix transfer, in `base` as it is
        addressed, and the layout `origins` gives the fragments: a row is 16
        bytes that move as one, permuted as one where the buffer is
        swizzled (`_check_width`); a placement that is no layout of bits is
        refused rather than carried untracked."""
        elem = base_elem(base) or self._fptype
        self._check_width(base, engines.MATRIX_ROW_BYTES // elem.size())
        layout = None
        if origins is not None:
            layout = engines.matrix_transfer_bits(origins)
            if layout is None:
                raise IRError(f'matrices at {tuple(origins)!r}: no layout of '
                              f'bits places them (`engines.'
                              f'matrix_transfer_bits`)')
        return self._swizzled(base, index), layout

    def matrix_load(self, base: Any, index: Operand, *, count: int = 4,
                    type_=None, origins: Optional[Sequence] = None,
                    hint: str = 'frag') -> Tuple[Value, ...]:
        """`count` 8x8 matrices from the shared buffer `base` into registers
        of the warp, by ldmatrix (`engines.matrix_load`): lane `l` names row
        `l % 8` of matrix `l / 8` at `base + index`, and holds in register
        `i` the word `l % 4` of row `l / 4` of matrix `i` -- an element of
        32 bits, of `type_` (the buffer's where None).  `origins`, the
        element of the tile the caller reads that each matrix starts at,
        gives the op its fragment layout (`engines.matrix_transfer_bits`).

        A read of the buffer, declared, and pinned where it stands, as the
        warp's collective: every pass orders it against the buffer's writes
        as it orders a load, and the registers are the lanes' own."""
        if type_ is None:
            type_ = ScalarType(base_elem(base) or self._fptype)
        index, layout = self._matrix_rows(base, index, origins)
        registers = tuple(self.value(type_, hint=hint,
                                     uniform=Uniformity.LANE)
                          for _ in range(count))
        access = Access(Effect.READ, self._space_of(base),
                        self.alias_root(base))
        self._emit_transfer(engines.matrix_load(
            base, index, registers, access=access, layout=layout))
        return registers

    def _emit_transfer(self, s: Stmt) -> Stmt:
        """`s`, a matrix transfer, refused here where the instruction is not
        what it states (`engines.matrix_transfer_refusal`)."""
        why = engines.matrix_transfer_refusal(s)
        if why is not None:
            raise IRError(why)
        return self.emit(s)

    def matrix_store(self, base: Any, index: Operand,
                     registers: Sequence[Value], *,
                     origins: Optional[Sequence] = None) -> Stmt:
        """`registers` into `len(registers)` 8x8 matrices of the shared
        buffer `base`, by stmatrix (`engines.matrix_store`): ldmatrix the
        other way round -- lane `l` names row `l % 8` of matrix `l / 8` at
        `base + index`, and its register `i` is the word `l % 4` of row
        `l / 4` of matrix `i`.  A write of the buffer, declared and pinned."""
        index, layout = self._matrix_rows(base, index, origins)
        access = Access(Effect.WRITE, self._space_of(base),
                        self.alias_root(base))
        return self._emit_transfer(engines.matrix_store(
            base, index, registers, access=access, layout=layout))

    def commit_group(self, engine: str, object: Optional[Value] = None,
                     issue: Optional[Value] = None,
                     slot: Optional[Operand] = None,
                     side: str = 'empty') -> Stmt:
        """Close what `engine` issued since its last commit into one group
        (`engines.commit_group`): onto the mbarrier `object` for tcgen05,
        what the thread `issue` picks issued -- or onto a side of the slot
        `slot` of the ring `object` (`mbarrier_ring`): the empty side,
        whose producer waits there for the products to have read the slot,
        or the full side, whose consumers wait there for what the products
        wrote into it."""
        if slot is not None:
            if not isinstance(object, Ring):
                raise IRError(f'a commit onto slot {slot!r} of {object!r}, '
                              f'which is no ring')
            object = object.object
        return self.emit(engines.commit_group(engine, object, issue, slot,
                                              side))

    def matrix_wait(self, engine: str, count: int = 0,
                    registers: Sequence[Value] = (),
                    reads: Sequence[Value] = (),
                    object: Optional[Value] = None,
                    tmem: Sequence[Value] = ()) -> Stmt:
        """Wait until at most `count` groups of `engine` are in flight
        (`engines.matrix_wait`): `registers` are valid behind it, and the
        buffers of the descriptors `reads` may be written again.

        tcgen05's products complete on the mbarrier `object` they were
        committed to: the wait for its phase (`engines.wait_phase`), which
        makes valid what they wrote in `tmem` -- declared read and written
        -- and declares their operands read, the descriptors' buffers and
        a tensor memory A among `tmem`."""
        buffers = []
        for v in reads:
            buffer = self._desc_buffers.get(v.id) if isinstance(v, Value) \
                else None
            if buffer is None:
                raise IRError(f'a wait for {v!r}, which is no descriptor '
                              f'this body made')
            if all(buffer is not x for x in buffers):
                buffers.append(buffer)
        if engines.COMMIT_ENGINES.get(engine) is engines.Completion.BARRIER:
            if object is None or count:
                raise IRError(f'{engine}\'s products are waited for on the '
                              f'mbarrier they were committed to, all of them')
            accesses = (tuple(Access(Effect.READ | Effect.WRITE,
                                     MemSpace.TMEM, v) for v in tmem)
                        + tuple(Access(Effect.READ, MemSpace.SHARED, x)
                                for x in buffers))
            return self.emit(engines.wait_phase(object, (), accesses))
        return self.emit(engines.matrix_wait(engine, count, registers,
                                             buffers))

    def _require_addressable(self, value: Operand, callee: str) -> None:
        """A written argument has to be something that has an address.

        The C++ these calls reach takes its outputs by non-const reference, so
        a literal in a written position is ill-formed --- and nothing in this
        repository compiles, so it would surface as a build failure at a user
        site rather than here -- a padded MFMA tail block handing `0.0f` to
        `transpose4x4b32`'s third and fourth parameters, which are `T &`, for
        one.

        Cheap to check and worth checking eagerly rather than in `verify`,
        which only runs under `TF_IR_DEBUG`.
        """
        if not isinstance(value, Value):
            raise IRError(
                f'{callee}: {value!r} is written but is not a value; a '
                f'reference parameter needs something with an address')
        producer = self._producer(value)
        if producer is not None and producer.op == Op.CONST:
            raise IRError(
                f'{callee}: {value!r} is written but is a constant, which '
                f'renders as a literal; a reference parameter cannot bind it')

    def _producer(self, value: Value) -> Optional[Stmt]:
        for scope in reversed(self._stack):
            for st in reversed(scope.body):
                if st.target and st.target[0] is value:
                    return st
        return None

    def pin(self, value: Operand) -> Operand:
        """Mark `value`'s producer as escaping.

        For values whose name is interpolated into raw text after the fact, so
        the caller does not have to know at construction time whether the
        result will escape.  Searches the innermost scope backwards first: the
        producer is almost always the statement just emitted.
        """
        if not isinstance(value, Value):
            return value
        for scope in reversed(self._stack):
            for i in range(len(scope.body) - 1, -1, -1):
                st = scope.body[i]
                if st.target and st.target[0] is value:
                    scope.body[i] = st.with_attr('escapes', True)
                    return value
        return value

    def thread_id(self, axis: str = 'x', raw: bool = False) -> Value:
        """The thread index along `axis`.

        `x` is the lane, the narrowest thing there is.  `y` and `z` are not:
        a multiplication is laid out along `x`, and the multiplications
        sharing a block are stacked along `y`, so `threadIdx.y` is the
        multiplication's own index -- the same for every thread working on
        one, different between them, which is what `MULT` says.

        Answering `LANE` for all three would be safe and would cost the whole
        difference between the two: a guard derived from `threadIdx.y` would
        forbid even a wave-wide barrier under it, and
        `batchId0 < numElements0` is exactly such a guard.
        """
        level = Uniformity.LANE if axis == 'x' else Uniformity.MULT
        # Same key shape as `call`, so that the two cannot both hold a
        # `thread_idx_x` under different names.
        # `raw` asks for the *hardware* axis.  Where a multiplication spans
        # waves the lane is derived from the two (`Generator._lane_mapping`)
        # and several threads of a block share one lane number, so a
        # block-wide index -- which has to be unique over the block -- is
        # the only caller that wants this one.
        callee = f'{"raw_" if raw else ""}thread_idx_{axis}'
        key = _cons_key(Op.CALL, INDEX, (), extra=(callee, None, level))
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(INDEX, hint=f'{"raw" if raw else ""}tid{axis}',
                       uniform=level)
        self._emit_op(Op.CALL, (v,), (), attrs=(('callee', callee),))
        self._share(key, v)
        return v

    def lane_index(self, block: int, stride: int = 1,
                   hint: str = 'lead') -> Value:
        """*Which* element of a distributed dimension a lane holds.

        The third of the three questions SPMD answers with one register, and
        the only one whose answer is not a scalar in both models.
        :meth:`thread_id` asks which thread; :meth:`lane_offset` asks where a
        lane's share starts in the address; this asks which index the lane is
        *at*, which is what a bounds guard compares against.

        SPMD: ``(tid / stride) % block``, one integer per thread.

        Explicitly vectorized: ``0, 1, ... block-1`` as a vector, because the
        work-item holds every element of the dimension and "which index am I
        at" has ``block`` answers at once.  A guard over it is therefore a
        mask, not a branch -- which is a statement about the *whole* enclosing
        region, so `Op.IF` on a value from here has to be if-converted before
        it can be emitted.  The ESIMD emitter refuses it otherwise rather than
        lowering a vector into a branch condition.
        """
        if not self._explicit_simd():
            lane = self.op('div', INDEX, self.thread_id('x'), stride,
                           hint='lane')
            return self.op('rem', INDEX, lane, block, hint=hint)
        # `simd<int, block>(0, 1)`: the ESIMD constructor for a linear
        # progression.  Emitted through `rawexpr` rather than a new op, since
        # what makes it a lane index is the layout, not the spelling -- and
        # said in an attribute, for a pass that evaluates it lane by lane
        # (`shards._Indices`), which reads no text.
        #
        # One vector for all that ask in reach, as the lane number is one
        # value elsewhere (`op`): what is compared with it is shared then,
        # too -- a diagonal's weight is a chain of comparisons, the same for
        # every column of the other operand.
        key = _cons_key('lanes', INDEX, (int(block), int(stride)))
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.rawexpr(
            f'{self._simd_spelling(block)}(0, 1)',
            type_=INDEX, hint=hint, pure=True, movable=True,
            layout=RegisterLayout((LaneAxis(block, stride),)),
            attrs=(('lanes', block),))
        self._share(key, v)
        return v

    def _simd_spelling(self, block: int) -> str:
        lex = self.context.target.lexic
        return lex.get_simd(INDEX.base.ctype(), block)

    def lane_broadcast(self, vec: Value, lane: int, block: int,
                       hint: str = 'bc', whole: bool = False) -> Value:
        """The value `vec` holds at `lane`, replicated across the wave.

        The fourth question in the family with :meth:`thread_id`,
        :meth:`lane_offset` and :meth:`lane_index`, and the one where the two
        models differ most in *cost* rather than only in spelling.

        SPMD has to move the value: lane `l`'s register is not readable from
        lane `l'`, so this is a cross-lane instruction -- `__shfl`, a DPP
        broadcast, `group_broadcast`.  It is why `amd/relayout.py` exists.

        Explicitly vectorized, the whole vector is in this work-item's own
        registers and `v[lane]` is an ordinary element read.  The broadcast
        costs nothing, which is what makes a register-only matmul preferable
        to staging operands through shared memory here where it is not on
        AMD.  A value that is the same on every lane is no vector there but
        one number, with no element to read: it is the answer itself.

        The result is *replicated* in both models -- one value, the same in
        every lane -- which is why this is not `extract`: that one indexes the
        slot axis (`ScalarType.length`) and keeps the lane distribution.

        With `whole`, the run of `block` lanes is every lane of the
        multiplication, and the value is the same across it whatever `vec`
        is on each: a uniformity wider than the operand's, which the
        primitive states, as `all_reduce` does.
        """
        if (self._explicit_simd() and vec.layout is not None
                and not vec.distributed):
            return vec
        out = self.value(vec.type, hint=hint, uniform=Uniformity.MULT,
                         layout=SCALAR_LAYOUT)
        if self._explicit_simd():
            self._emit_op(Op.EXTRACT, (out,), (vec,), pure=True,
                          attrs=(('lane', lane),))
            return out
        lex = self.context.target.lexic
        text = lex.broadcast('{0}', lane, block)
        if whole:
            v = self.value(vec.type, hint=hint,
                           uniform=max(Uniformity.MULT, _join((vec,))),
                           layout=SCALAR_LAYOUT)
            self._emit_op(Op.RAWEXPR, (v,), (vec,), pure=True, movable=False,
                          effect=Effect.NONE, text=text,
                          attrs=(('crosslane', True), ('alike', True)))
            return v
        return self.rawexpr(text, vec, type_=vec.type, hint=hint,
                            pure=True, movable=False, layout=SCALAR_LAYOUT,
                            crosslane=True)

    def lane_spread(self, value: Value, block: int, stride: int = 1,
                    hint: str = 'each') -> Value:
        """`value`, the same on every lane, as what each of `block` lanes
        holds of a distributed dimension: for one who stores it there.

        The way back from :meth:`lane_broadcast`.  SPMD has nothing to do for
        it: a thread has its own copy, and stores it at its own address.
        Explicitly vectorized, one store writes for all lanes, from the first
        one's address on and as many elements as the value has, and a value
        that is the same on every lane has one.
        """
        if not self._explicit_simd() or block == 1 or value.distributed:
            return value
        layout = RegisterLayout((LaneAxis(block, stride),))
        made = self._producer(value)
        if made is not None and made.op == Op.CONST:
            return self.splat(made.attr('value'), value.type, layout, hint)
        if value.type.length is not None or value.type == BOOL:
            raise IRError(f'{value!r}: no text for a vector of {block} lanes '
                          f'that hold it each')
        simd = self.context.target.lexic.get_simd(value.type.base.ctype(),
                                                  block)
        return self.rawexpr(f'{simd}({{0}})', value, type_=value.type,
                            hint=hint, pure=True, movable=True, layout=layout)

    def all_reduce(self, text: str, value: Value, *, type_=None,
                   hint: str = 'red') -> Value:
        """`text`, a fold of `value` over every lane of the multiplication
        that hands each of them the result (`Lexic.reduction`): the same on
        every lane, whatever `value` is on each.

        Its uniformity is wider than its operand's join (`rawexpr`'s
        ``alike``): what differs between the lanes is what is folded, and the
        fold does not.  A fold over a run that leaves lanes of the
        multiplication out -- the first stage of one wider than a wave, or
        the lanes that hold data alone -- is not this, nor is an explicitly
        vectorized one, whose fold is an operation on the vector, kept in its
        type; those are a `rawexpr` without it.
        """
        return self.rawexpr(text, value, type_=type_, hint=hint, pure=True,
                            alike=True,
                            uniform=max(Uniformity.MULT, _join((value,))))

    def lane_offset(self, block: int, stride: int = 1,
                    hint: str = 'lane') -> Operand:
        """The address contribution of one lane within a distributed dimension.

        Not the same question as :meth:`thread_id`, even though SPMD answers
        both with the same register.  ``thread_id`` asks *which thread am I*;
        this asks *where does my share of this dimension start*.  They coincide
        only because SPMD spreads the dimension across the threads -- so one
        call could answer both, and separating them is what lets a second
        model answer them differently.

        SPMD: ``(tid / stride) % block``, the lane's element of the dimension.

        Explicitly vectorized: ``0``.  The dimension *is* the vector, the
        work-item holds all of it, and its base offset in the register is
        zero.  The lane term then folds out of the address by the ordinary
        identity rules -- ``add(0, x) -> x`` -- rather than by a second code
        path that has to stay in step with the first.

        ``block == 1`` is not distributed at all, so there is no contribution
        to make in either model.
        """
        if block <= 1:
            return 0
        if self._explicit_simd():
            return 0
        lane = self.op('div', INDEX, self.thread_id('x'), stride, hint=hint)
        return self.op('rem', INDEX, lane, block, hint=hint)

    def _explicit_simd(self) -> bool:
        """Whether the lowering puts the lane in the type rather than the address."""
        try:
            return bool(self.context.target.explicit_simd)
        except AttributeError:
            return False

    def extern_value(self, name: str, type_=None,
                     uniform: Union[bool, Uniformity] = Uniformity.GRID,
                     layout: Optional[RegisterLayout] = None,
                     hint: str = None) -> Value:
        """A value standing for a name bound outside this body.

        The seam between the two layers, and the only thing it does is let the
        micro IR *name* something the macro layer owns.  There is no statement
        to make: the emitter binds the value to `name` and writes nothing, so
        the generated text is the same as with the name spelled inline, and
        the IR has an operand where the text has a substring.

        What that buys is one thing and it is not small.  A name baked into a
        raw expression has no uniformity, no type and no def-use edge, so every
        pass that reads those has to guess from the other operands -- a
        comparison against `numElements0` would come out only as uniform as
        the index it is compared to, and `substitute` would find nothing to
        rewrite in an address that mentions an element.  Stated once here, it
        is stated for every use.

        What it does *not* buy is an edge to a definition, because there is no
        definition in this body to have an edge to.  A value with no arguments
        looks loop-invariant to `licm`, and that is true of a kernel parameter
        and false of a loop's own binding -- so this is for the things the
        macro layer binds *around* a body, and a loop's index inside one comes
        from the loop.  `BatchLoop.indices_in` is that distinction made
        operational.

        Deduplicated per body: two callers asking for the same name get the
        same value, so the IR sees one thing where the text has one name.
        """
        hint = name if hint is None else hint
        type_ = SIZE if type_ is None else type_
        uni = _as_uniformity(uniform)
        if layout is None and uni > Uniformity.LANE:
            layout = SCALAR_LAYOUT
        key = _cons_key(Op.CALL, type_, (), extra=(f'extern_{name}', layout, uni))
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(type_, hint=hint, uniform=uni, layout=layout)
        self._emit_op(Op.CALL, (v,), (), attrs=(('callee', f'extern_{name}'),))
        self._share(key, v)
        return v

    def batch_id(self, lookahead: int = 0) -> Value:
        """The element this multiplication is working on.

        ``MULT``-uniform, not block-uniform: the macro layer emits
        ``batchId0 = threadIdx.y + blockDim.y * blockIdx.x``, so every thread of
        one multiplication agrees and the multiplications packed into a block do
        not.  Declaring it block-uniform would let ``licm`` hoist an address
        computed from it out of a per-multiplication scope.

        ``lookahead`` names the index the loop binds that many iterations ahead,
        which is what a peeled or advanced transfer consumes.

        `SIZE`, as the loop's own index is: an index compared against
        `numElements` and multiplied into an address, and the same quantity
        whether a body reads it from the loop or through this seam.
        """
        # MULT-uniform is a statement about the lanes: every thread of one
        # multiplication has the same batch id, which is exactly replication.
        return self.extern_value(
            f'{GeneralLexicon.BATCH_ID_NAME}{lookahead}', SIZE,
            uniform=Uniformity.MULT, hint=f'batch{lookahead}')

    def alloc(self, elem: Datatype, shape: Sequence[int], space: MemSpace,
              hint: str = 'buf', extern: str = None,
              init: str = '', arena: str = None, offset=None,
              align: Optional[int] = None,
              quals: Tuple = (),
              swizzle: Optional[XorSwizzle] = None,
              identity: Any = None, stages: int = 1,
              stage: Optional[Operand] = None,
              place_align: Optional[int] = None,
              lifetime: Optional[str] = None,
              permutable: Optional[int] = None,
              own: bool = False,
              ahead: Optional[Tuple[int, int]] = None,
              handed: bool = False) -> Value:
        """Request a buffer *symbolically*.

        No offset and no address: for registers the compiler assigns those,
        and for :attr:`MemSpace.SHARED` the allocator does, behind every pass
        that moves an access (`allocate`) -- `offset` stays None until then.
        This is the bridge between the layers: the micro-IR sees the tile as
        a value and can reason about aliasing on it, and a buffer's place is
        decided where its lifetime is known.

        A shared buffer goes into `arena`, or into the multiplication's arena
        where it names none.  `stages` copies of it are reserved, of which
        this window addresses the one `stage` selects -- an operand, so that
        the stage can be a value the loop carries; the first where there is
        none.  `place_align` is what its start has to be a multiple of, in
        elements, beyond what every buffer of its arena starts on.
        `identity` is the buffer a window is one of the windows of, which is
        what tells two windows of one rotating buffer apart from two buffers.
        `lifetime` `'body'` keeps the buffer occupied everywhere in the body,
        whatever its accesses say (`bulk_channel`).  `permutable` is the
        granule a permutation of this window would have to keep whole, where
        one may be applied at all -- what `banks.propose` decides from, once
        the body exists.  `own`: every lane reads only what it wrote itself
        there, which together with the `'body'` lifetime owes no barrier
        (`barriers.own_buffers`).  `handed`: the window is a ring's slot
        (`mbarrier_ring`), which the ring's barriers hand from one role to
        the other -- no barrier placement stands in for them
        (`barriers.handed_buffers`).

        `ahead` is the buffer's own request of the transfer into it, `(stages,
        distance)`, which `pir.wrap` honors in place of the pass's: the
        transfer is issued a trip ahead where fewer than `distance` transfers
        of its pipeline precede it in the body -- 0 keeps it in its trip --
        into `stages` copies of the buffer, two putting it at the head of the
        trip ahead (`wrap.wrap_loads`).  None leaves both to the pass's
        settings (`move_distance`, `enable_multibuffer`).
        """
        # A block's threads agree on where its own arena is; the others are
        # a multiplication's each.
        level = Uniformity.GRID
        if space == MemSpace.SHARED:
            level = (Uniformity.BLOCK
                     if arena == GeneralLexicon.TOTAL_SHR_MEM
                     else Uniformity.MULT)
        v = self.value(BufferType(elem, tuple(shape), space, swizzle),
                       hint=hint, quals=quals, uniform=level)
        attrs: Tuple = ()
        if space == MemSpace.SHARED:
            if arena is None:
                arena = self._arena
                self._shared_buffers.append(v)
            if arena is None:
                raise GenerationError(
                    f'shared alloc of {v.type} in a body with no arena: only '
                    f'a section body has one, and its allocator places the '
                    f'buffer')
            attrs = (('arena', arena), ('offset', offset))
            if stages > 1:
                attrs = attrs + (('stages', stages),)
            if place_align:
                attrs = attrs + (('place_align', place_align),)
            if lifetime is not None:
                attrs = attrs + (('lifetime', lifetime),)
            if own:
                attrs = attrs + (('own', True),)
            if handed:
                attrs = attrs + (('handed', True),)
        elif arena is not None:
            attrs = (('arena', arena), ('offset', offset))
        if extern is not None:
            # A name the macro layer owns and other instructions spell out as
            # text.  With one PIR body per loop body, 89.8% of buffers have
            # their definition and all their uses inside one body and need no
            # name at all once the consumers take the value
            # (tools/buffer_spans.py).  What needs one is the shared arena and
            # the tiles of the two cases that have two batch loops -- things
            # that genuinely outlive a body.
            #
            # `escapes` is not decoration here.  A structured allocation is
            # also deletable, and where the reads that justify it are raw text
            # the IR cannot see, DCE would remove the declaration and leave
            # the uses referring to a name that does not exist -- a corpus
            # which renders and does not compile, which the snapshot harness
            # cannot catch.
            attrs = attrs + (('extern', extern), ('escapes', True))
        if init:
            attrs = attrs + (('init', init),)
        if align is not None:
            # Declared, not hoped for.  A plain `float r[8]` is 4-byte aligned
            # by every rule that applies to it; that compilers usually give it
            # more is not something a reinterpret cast may rely on.  This is
            # the other half of `Symbol.linear_align_bytes`, which reports the
            # same number back to whoever picks a width.
            attrs = attrs + (('align', align),)
        if identity is not None:
            # The buffer this window is one of the windows of.  A rotating
            # buffer has two, one for the stage its consumers read and one for
            # the stage its transfer fills; a pass asking whether a read sees
            # a write asks it of the buffer, not of the window
            # (`barriers.place_barriers`).
            attrs = attrs + (('identity', identity),)
        if permutable is not None:
            attrs = attrs + (('permutable', permutable),)
        if ahead is not None:
            attrs = attrs + (('ahead', _ahead(ahead, space)),)
        args = (stage,) if stage is not None and stages > 1 else ()
        self._emit_op(Op.ALLOC, (v,), args, pure=False, movable=False,
                      attrs=attrs)
        return v

    def mark(self, kind: str, *buffers: Value) -> Stmt:
        """A statement that emits nothing and says `kind` about `buffers`.

        Ordered against their accesses by declaring a write of each, so that it
        stays between the accesses it describes, and against nothing else.
        """
        return self._emit_op(Op.MARK, (), tuple(buffers), pure=False,
                             movable=True, effect=Effect.WRITE,
                             accesses=tuple(Access(Effect.WRITE, b.type.space, b)
                                            for b in buffers),
                             attrs=(('mark', kind),))

    def promise_zero(self, base: Any, *indices: Operand,
                     predicate: Optional[Value] = None) -> Stmt:
        """A statement that emits nothing and says that the element of
        `base` at `indices` holds a zero -- in the lanes where `predicate`
        holds, or in every lane.

        What a producer knows of a register image and no pass could find out:
        the lanes past the rows it computed hold what its contraction left
        there, a sum of products with a zero factor
        (`MultilinearBuilder._promised_zeros`).  A load of the element there
        reads that zero (`flow.Flow` takes the promise for a store of it), so
        a load the forward pass takes from the image does not have to tell
        those lanes apart (`pir.forward`).  The zero is there because the
        contraction's operands read zeros in those lanes, and the promise
        reads what the contraction stored: nothing may put another number
        into them as long as it stands (`demand.Demand`).  Ordered against
        the buffer's accesses by declaring a write of it, and against nothing
        else."""
        base, indices = self._unstacked(base, indices)
        space = (base.type.space if isinstance(base, Value)
                 and isinstance(base.type, BufferType)
                 else MemSpace.from_symbol_type(getattr(base, 'stype', None)))
        indices = tuple(self._swizzled(base, i) for i in indices)
        return self._emit_op(Op.MARK, (), (base, 0.0) + indices,
                             predicate=predicate, pure=False, movable=True,
                             effect=Effect.WRITE,
                             accesses=(Access(Effect.WRITE, space,
                                              self.alias_root(base)),),
                             attrs=(('mark', 'zeros'),))

    def _shifted(self, indices: Tuple[Operand, ...],
                 shift: Optional[Operand]) -> Tuple[Operand, ...]:
        """`shift` added to the last index *after* the swizzle.

        For a copy of a tile at a distance known only at run time -- the same
        tile in another multiplication's region, which has the same layout.
        The swizzle permutes the tile's own index; applied to the shifted one
        it would permute by the distance as well, unless that is a multiple of
        its period, and the copy would be read in another order than it was
        written in.
        """
        if shift is None:
            return indices
        *head, last = indices
        return tuple(head) + (self.op('add', INDEX, last, shift, hint='at'),)

    def swizzle_of(self, base: Any) -> Optional[XorSwizzle]:
        """Public `_swizzle_of`, for a caller declaring a second name for a
        buffer: the permutation belongs to the storage, so a window onto it
        has to be given the same one or the two address different cells."""
        return self._swizzle_of(base)

    def _swizzle_of(self, base: Any) -> Optional[XorSwizzle]:
        """This buffer's permutation, whichever way the access names it.

        A `Symbol` base resolves to its buffer the same way the rest of the
        access path does.  Reading `.type` off the base alone would miss
        every macro-level window -- `Symbol.load` passes the symbol, not the
        value -- so a swizzle set at the alloc would be accepted and then
        applied to nothing.
        """
        buf = base.pir_buffer(self) if hasattr(base, 'pir_buffer') else base
        t = getattr(buf if buf is not None else base, 'type', None)
        return getattr(t, 'swizzle', None)

    def _check_width(self, base: Any, length: Optional[int]) -> None:
        """A wide access to a permuted buffer, refused.

        The permutation is applied to the *index*, and an access of several
        adjacent elements uses its index once: the address names the first
        element and the hardware moves the next `length - 1` from beside it.
        A vector load is one such access and a bulk copy is another -- the
        `elems` of a `copy_async` are as adjacent as a vector's components,
        and the permutation cannot tell them apart.  So the elements after the
        first bypass the permutation entirely -- and `i ^ ((i / w) % w)` does
        not map runs onto runs.  A pair at an even `i` lands on `{i^s, i^s^1}`,
        which is the same pair permuted only when `s` is even; where `s` is
        odd the two elements come back swapped, and the address itself is odd,
        which on NVIDIA is a misaligned-address fault rather than wrong data.

        Read that way at `k_width` 2, a 9x20 staging buffer of SeisSol's
        damage step would be `*(VectorT<float,2>*)&s0[21]`, where 21 is the
        permuted image of 20, and the kernel would fault -- with the three
        conditions `MultilinearInstruction._pack_is_aligned` proves (strides,
        start offset, base alignment) all true, because every one of them is
        about the tensor's layout and the permutation is not in it.

        Raised here rather than checked at the call site, for the reason
        `_swizzled` exists at all: the swizzle is meant to be invisible to
        everything outside this class, so a caller cannot be asked to know
        about it -- but it can be told that the access it asked for is not
        available.  A caller that has an alternative asks first
        (`Symbol.swizzled`); one that has none gets an error instead of a
        kernel that is quietly wrong.

        The way out is the swizzle's `granule`: permuting units of `g`
        elements keeps each unit contiguous and `g`-aligned, so an access of at
        most `g` elements lies inside one granule and is permuted as a whole.
        Accepted here on that arithmetic alone -- that the *address* is granule
        aligned is the caller's proof, carried in `align` like every other wide
        access, since the index is an expression this cannot evaluate.
        """
        if not length or length < 2:
            return
        swz = self._swizzle_of(base)
        if swz is None or swz.admits(length):
            return
        raise IRError(
            f'{base}: a {length}-element access to a buffer permuted by '
            f'{swz} -- the permutation applies to the first element only, so '
            f'the rest of the vector would read the wrong elements (and, at '
            f'an odd image, a misaligned address). Ask `Symbol.swizzled` and '
            f'read the elements one by one, or drop the swizzle.')

    def _swizzled(self, base: Any, index: Operand) -> Operand:
        """The index a swizzled buffer is actually addressed by.

        Applied here, in the one place every read and write of a buffer passes
        through, rather than at the call sites.  A permutation that only some
        accesses apply is worse than none: the store and the load would
        disagree about where an element lives, and the kernel would be quietly
        wrong instead of merely slow.  Nothing outside this method knows the
        buffer is swizzled, which is the property that makes it safe to turn
        on for a tile that already works.
        """
        swz = self._swizzle_of(base)
        if swz is None:
            return index
        if isinstance(index, int):
            return swz.apply(index)
        # `i ^ ((i / width) % width)`, as IR ops -- the emitter sees arithmetic
        # it can fold when the index is constant, not a string it cannot read.
        # A shift and a mask, not a divide and a modulo: the width is a power
        # of two, and this way the emitted address needs no strength reduction
        # to be what one would have written by hand.
        #
        # With a granule the selector is taken from the granule number and put
        # back where the granule number lives, which is the same expression
        # shifted: `i ^ (((i / g / width) % width) * g)`.  The XOR still cannot
        # carry out of the granule's own bits, so the low `log2(g)` bits -- the
        # position inside the granule -- come through untouched, which is what
        # keeps a granule contiguous.
        gbits = swz.granule.bit_length() - 1
        bits = swz.span.bit_length() - 1
        row = self.op('shr', INDEX, index, gbits + bits, hint='sw')
        sel = self.op('bitand', INDEX, row, swz.width - 1, hint='sw')
        if gbits:
            sel = self.op('shl', INDEX, sel, gbits, hint='sw')
        return self.op('bitxor', INDEX, index, sel, hint='sw')

    def load(self, base: Any, *indices: Operand, type_=None, hint: str = '',
             space: Optional[MemSpace] = None, uniform: Optional[bool] = None,
             predicate: Optional[Value] = None,
             other: Optional[Operand] = None,
             layout: Optional[RegisterLayout] = None,
             align: Optional[int] = None,
             nontemporal: bool = False,
             extern: str = None,
             shift: Optional[Operand] = None,
             valid: Optional[int] = None,
             head: Optional[int] = None,
             unstored: bool = False,
             cells: Optional[CellLanes] = None,
             spacing: int = 1) -> Value:
        """``layout`` is how the loaded value ends up spread over the lanes.

        ``shift`` is added to the index after the swizzle -- see `_shifted`.

        ``nontemporal`` asks for a cache policy (`engines.requested_policy`):
        the kind `hints.cache_hint` gives, or a policy of
        `engines.CACHE_POLICIES` by name -- `evict_first`, `evict_last` --
        which the target spells where it can (`_transfer`).

        ``spacing`` is how many elements lie from one lane's element to the
        next lane's, under an explicit vector, whose address is lane 0's and
        does not say it (`Symbol._lane_spacing`).

        A load is where a distribution *enters* the IR: every later layout is
        derived from one of these or from an explicit relayout, so dropping it
        here leaves the whole chain untracked --- and the vendor emitters
        check operand layouts against what their intrinsics require.

        ``cells`` is the other end of the same access: which lane reads which
        cell of the buffer (`Access.cells`), where the caller can say.  The
        layout is of the value, and says nothing of where it was read.

        ``uniform`` is how far the threads agree on what they read, where the
        caller knows better than the address does (`_read_alike`).
        """
        base, indices = self._unstacked(base, indices)
        if len(indices) == 1:
            base = self._global_binding(base)
        if space is None:
            space = (base.type.space if isinstance(base, Value)
                     and isinstance(base.type, BufferType)
                     else MemSpace.from_symbol_type(getattr(base, 'stype', None)))
        if type_ is None:
            type_ = (ScalarType(base.type.elem)
                     if isinstance(base, Value) and isinstance(base.type, BufferType)
                     else ScalarType(self._fptype))
        self._check_width(base, getattr(type_, 'length', None))
        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),
                                shift)
        if uniform is None:
            # What the lanes have that `predicate` holds off counts only
            # where it is stated.
            beside = ((predicate, other)
                      if other is not None or unstored else ())
            uniform = self._read_alike(base, space, (*indices, *beside),
                                       layout)
        v = self.value(type_, hint=hint or 'ld', uniform=uniform, layout=layout)

        attrs = []
        if other is not None:
            attrs += [('other', other)]
        if nontemporal:
            attrs += [('nontemporal', nontemporal)]
        align = self._claim(align, type_, space)
        if align is not None:
            # Either a byte count, what the caller proved about this address,
            # or `RELAXED`, an access spelled with a type that declares an
            # element's alignment and so needs no proof.  A wide access is
            # spelled as a reinterpret cast, and the cast's legality is not
            # recoverable from the IR: the address is an expression, often a
            # string.  So it is carried rather than derived, and `verify`
            # rejects a wide access that carries nothing -- which makes
            # "nobody checked" a state the IR cannot be in, without the IR
            # having to understand the arithmetic.
            attrs += [('align', align)]
        if extern:
            # The name the macro layer already handed out.  Without it a load
            # that has to produce a particular identifier would have to be
            # text for that reason alone, which would cost every pass its view
            # of an access that is otherwise fully described.
            attrs += [('extern', extern)]
        if valid is not None:
            # Lanes that hold data, of a value that spans more: a full-lane
            # tail (`LeadLoop.full_lane`).  An attribute so that the lowering
            # decides how to hold the access to it, and so that `load_cse`
            # does not take a partial read for a whole one.
            attrs += [('valid', valid)]
        if head:
            # Lanes before a window's start (`LeadIndex.first`), the other
            # end of the same statement.
            attrs += [('head', head)]
        if unstored and predicate is not None:
            # The lanes the predicate holds off have no row of the operand,
            # and the zero they take counts (`Symbol._valid_access`):
            # `load_cse` may not let an unguarded read of the same place
            # stand in for this one.
            attrs += [('unstored', True)]
        if spacing != 1:
            if not self._explicit_simd() or space not in (MemSpace.GLOBAL,
                                                          MemSpace.SHARED):
                raise IRError(
                    f'{getattr(base, "name", base)}: the lanes {spacing} '
                    f'elements apart, which only one access of all of them '
                    f'says, and of memory: a thread\'s address has its lane in '
                    f'it, and a register image the lanes side by side')
            attrs += [('spacing', int(spacing))]
        if (self._joined and space not in (MemSpace.REGISTER, MemSpace.NONE)
                and getattr(type_, 'base', None) in _NUMBERS):
            # What the load would be kept to, were the operations kept apart:
            # no part of its key, but `load_cse` tells by it whether an
            # operation takes over what another one loaded.
            attrs += [('asked_by', self._joined)]
        if (self._operation is not None
                and space not in (MemSpace.REGISTER, MemSpace.NONE)
                and getattr(type_, 'base', None) in _NUMBERS):
            # Taken over within this operation only (`begin_operation`).
            attrs += [('operation', self._operation)]
            if getattr(self.context, 'reread_per_operation', False):
                # And read again for the registers' sake: the compiler is
                # kept from sharing it as well (`Emitter._keep_reread`).
                attrs += [('reread', True)]
        attrs = tuple(attrs) + self._transfer(type_, base, nontemporal)

        self._emit_op(Op.LOAD, (v,), (base,) + tuple(indices),
                      predicate=predicate, pure=False, movable=True,
                      effect=Effect.READ,
                      accesses=(Access(Effect.READ, space,
                                       self.alias_root(base), cells),),
                      attrs=attrs)
        return v

    def store(self, base: Any, value: Operand, *indices: Operand,
              space: Optional[MemSpace] = None,
              predicate: Optional[Value] = None,
              align: Optional[int] = None,
              atomic: bool = False,
              nontemporal: bool = False,
              shift: Optional[Operand] = None,
              valid: Optional[int] = None,
              cells: Optional[CellLanes] = None) -> Stmt:
        """``nontemporal`` is a cache hint, carried the way ``Op.LOAD`` carries
        its own: as an attribute the emitter hands to ``lexic.glb_store``.

        It has to travel with the statement rather than be baked into a string
        at the call site, because baked in it would keep global stores off
        this path -- a caller that asks the lexic for a finished statement has
        nothing structured left to emit.  ``cells`` is which lane writes which
        cell of the buffer, as `load` takes it."""
        if value is None:
            # Taken for no operand, the first index would become the value:
            # `r0[a] = a`.
            raise IRError(
                f'{getattr(base, "name", base)}: a store without a value. A '
                f'read answers None where nothing is stored, and what that '
                f'means is its reader\'s to say (`Symbol.load_or_zero`)')
        base, indices = self._unstacked(base, indices)
        apart = self._converting_store(base, value, indices, space=space,
                                       predicate=predicate, atomic=atomic,
                                       nontemporal=nontemporal, shift=shift,
                                       cells=cells)
        if apart is not None:
            return apart
        if space is None:
            space = (base.type.space if isinstance(base, Value)
                     and isinstance(base.type, BufferType)
                     else MemSpace.from_symbol_type(getattr(base, 'stype', None)))
        self._check_width(base, getattr(getattr(value, 'type', None), 'length', None))
        indices = self._shifted(tuple(self._swizzled(base, i) for i in indices),
                                shift)
        kind = Effect.ATOMIC if atomic else Effect.WRITE

        attrs = []
        if nontemporal:
            attrs += [('nontemporal', nontemporal)]
        align = self._claim(align, getattr(value, 'type', None), space)
        if align is not None:
            # See `load`: the alignment a wide access needs is proved by the
            # caller and carried, because the address is an expression the IR
            # cannot evaluate.
            attrs += [('align', align)]
        if valid is not None:
            attrs += [('valid', valid)]
        attrs = tuple(attrs) + self._transfer(
            value.type if isinstance(value, Value) else None, base,
            nontemporal)

        return self._emit_op(Op.STORE, (), (base, value) + tuple(indices),
                             predicate=predicate, pure=False, movable=True,
                             effect=kind, attrs=attrs,
                             accesses=(Access(kind, space,
                                              self.alias_root(base), cells),))

    @staticmethod
    def _claim(align, type_, space) -> Union[int, str, None]:
        """`align`, what a caller claims of an access of `type_`: where it
        claims nothing of a wide access to registers, that it asks for an
        element's alignment alone.  An array of registers has no more, and
        nobody could prove more of it."""
        if (align is None and space is MemSpace.REGISTER
                and getattr(type_, 'length', None) is not None):
            return RELAXED
        return align

    def _transfer(self, type_, base: Any, nontemporal) -> Tuple:
        """What a `load` or `store` of a value of `type_` through `base`
        moves: the bytes a lane moves (`width`), and where it asks for a
        cache hint the policy the target gives an access of that type and
        width (`cache`, `engines.cache_policy`) -- None where the target has
        no hint for it, which the emitter then spells plainly.  Without a
        target the policy is left for the emitter to resolve against the
        one it lowers for.

        Here and not in the emitter, so that what a lane moves and what the
        caches are told about it are facts of the statement, which a pass
        can read and the emitter writes as they stand."""
        out: Tuple = ()
        width = engines.width_of(type_, base)
        if width is not None:
            out += (('width', width),)
        if nontemporal:
            elem = engines.element_of(type_, base)
            cache = engines.cache_policy(
                nontemporal, getattr(self.context, 'target', None), elem,
                getattr(type_, 'length', None) or 1)
            if cache is not engines.UNRESOLVED:
                out += (('cache', cache),)
        return out

    def _converting_store(self, base: Any, value: Operand,
                          indices: Tuple[Operand, ...], **kw
                          ) -> Optional[Stmt]:
        """A wide store of a value whose element is not the buffer's, as one
        store an element, each converting as an assignment does; None where
        the store is not one.

        A wide store is a reinterpret cast spelled from the value's type, so
        another element is not converted but reinterpreted (`passes.verify`).
        It happens where a register image holds the kernel's floating-point
        type by convention and the buffer does not: the booleans a comparison
        writes.  SeisSol's `damageStep` at a lead width of two wrote
        `*(VectorRelaxedT<float, 2>*)&s28[i] = v` over two of them -- eight
        bytes of float bits, 1.0f the byte 0x00 where the first one sits --
        which `s28[i] = v[0]; s28[i + 1] = v[1];` writes as `true`.

        Only over the one linear address every wide store here has: its
        elements are the next ones, which a store of each names.  Not under
        the explicit vector, whose value is the lane axis as well -- an
        element of it is not one lane's -- and whose stores convert by their
        own spelling (`EsimdEmitter._as_buffer_elem`).
        """
        t = getattr(value, 'type', None)
        if not (isinstance(t, ScalarType) and t.length is not None):
            return None
        elem = base_elem(base)
        if elem is None or elem == t.base or len(indices) != 1:
            return None
        index = indices[0]
        if not isinstance(index, (int, Value)) or self._explicit_simd():
            return None
        # The address in its own type: a global one may be counted in
        # `size_t`, and the next element's is no narrower.
        itype = (index.type if isinstance(index, Value)
                 and isinstance(index.type, ScalarType) else INDEX)
        last = None
        for c in range(t.length):
            part = self.extract(value, c, hint='part')
            if c == 0:
                at = index
            elif isinstance(index, int):
                at = index + c
            else:
                at = self.op('add', itype, index, c, hint='part')
            last = self.store(base, part, at, **kw)
        return last

    def copy_async(self, dst: Any, src: Any, *,
                   dst_index: Sequence[Operand] = (),
                   src_index: Sequence[Operand] = (),
                   elems: int = 1,
                   zfill: int = 0,
                   dst_space: Optional[MemSpace] = None,
                   src_space: Optional[MemSpace] = None,
                   predicate: Optional[Value] = None,
                   threads: Optional[int] = None,
                   valid: Optional[Value] = None,
                   hint: str = 'cp') -> Value:
        """Issue an asynchronous copy ``src -> dst``; returns its token.

        The write to ``dst`` is not observable until the matching :meth:`wait`.
        Copy and wait carry the *same* accesses, which is what keeps any read
        of ``dst`` from being hoisted above the wait --- the reorder machinery
        needs no notion of asynchrony beyond that.

        ``elems`` is the extent one lane moves, and ``predicate`` is what makes
        the extent enough.  A macro copy is not a tile: the loader splits a
        transfer into hops of 4, 2 and 1 elements per lane and then has
        ``length % num_threads`` elements left over, which the last hop moves
        under ``linear_idx < rest``.  A shape that only admitted whole tiles
        would have to exclude that hop, and the ragged tail is not the rare
        case --- it is every transfer whose length is not a multiple of the
        block.

        Predication does not change the token, and the guard is a real branch
        rather than a select because the token has no C++ value to select on.
        What it does change is the *count*, on one of the two vendors: AMD's
        `vmcnt` is per wave and the instruction issues whenever any lane is
        active, but NVIDIA's group counter is per thread, so a lane inside the
        guard and a lane outside it do not agree on how many groups are in
        flight.  That is why the commit is not emitted here.  `place_commits`
        puts it where the wait is, so the two agree by construction and the
        copy may stay under its predicate.

        The token granularity is independent of all of this.  A wait retires
        every copy up to and including the one it names, so a wait on the last
        token of a group retires the group --- one token per macro copy falls
        out of that rather than needing a group object to express it.

        The copy names the engine the target moves it with (`engines.
        copy_engine`: `cp.async`, or AMD's LDS-DMA), the kind of completion
        its token reports, the bytes a lane moves and the cache policy that
        width gives it -- where `cp.async` moves sixteen bytes past L1.
        `threads` are the lanes of the multiplication issuing it, which an
        engine whose destination is one base a wave has to know of
        (`engines.lds_dma_refusal`).

        ``valid`` makes it a copy that fills: issued by every lane the
        predicate leaves in, it moves its bytes where `valid` holds, and
        where it does not reads nothing of its source -- whose address need
        not be one -- and writes its engine's fill into the destination
        (`engines.TransferEngine.fill`: zeros, `cp.async`'s source size of
        zero).  So the destination is written whole either way, by the one
        transfer: a tile's padding or a box past its operand's end comes out
        zero without a store of its own, and the copy is no predicated one
        to the passes, which take it a trip ahead as any other
        (`pir.wrap`).  Refused for an engine that reads every byte it moves.
        """
        dst_space = dst_space if dst_space is not None else self._space_of(dst)
        src_space = src_space if src_space is not None else self._space_of(src)
        accesses = (Access(Effect.READ, src_space, self.alias_root(src)),
                    Access(Effect.WRITE, dst_space, self.alias_root(dst)))

        # Asked and applied here, the copy is like every other access: it
        # permutes what it writes, and it is refused where it cannot.  Relying
        # on the loader to decline the swizzle wherever a bulk copy might
        # reach the window (`AbstractShrMemWrite._swizzle`) would be a decline
        # standing in for a rule -- and the check at `finish` could not catch
        # the mistake, since it reads raw text and this emits none.
        #
        # `elems` adjacent elements move as one, so the same question a vector
        # load asks -- and the same answer, which a granule of that width makes
        # yes.  The source is asked too, though nothing swizzles global memory
        # today: a path that asks only where it expects an answer misses the
        # case it does not expect.
        self._check_width(dst, elems)
        dst_index = tuple(self._swizzled(dst, i) for i in dst_index)
        src_index = tuple(self._swizzled(src, i) for i in src_index)

        # The engine the target moves it with (`engines.copy_engine`): the
        # kind of completion its token reports and the class a wait counts
        # it in follow from it, and so does the cache policy of its width.
        engine = engines.copy_engine(getattr(self.context, 'target', None))
        width = engines.width_of(None, dst)
        width = None if width is None else width * elems
        tok = self.value(TokenType(engines.completes_of(engine)), hint=hint)
        attrs = (('ndst', len(tuple(dst_index))), ('elems', elems),
                 ('engine', engine), ('completes', engines.completes_of(engine)))
        if width is not None:
            attrs += (('width', width),)
        cache = engines.copy_cache(engine, width)
        if cache is not None:
            attrs += (('cache', cache),)
        if threads is not None and engines.waited_on(engine) is not None:
            attrs += (('threads', int(threads)),)
        if zfill:
            attrs += (('zfill', zfill),)
        fills = ()
        if valid is not None:
            attrs += (('fill', engines.fill_of(engine)),)
            fills = (valid,)
        s = Stmt(op=Op.COPY_ASYNC, target=(tok,),
                 args=(dst, src) + tuple(dst_index) + tuple(src_index) + fills,
                 pure=False, movable=True, predicate=predicate,
                 effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                 accesses=accesses, attrs=attrs)
        if valid is not None:
            why = engines.fill_refusal(s)
            if why is not None:
                raise IRError(f'a copy that fills: {why}')
        self.emit(s)
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        self._token_engine[tok.id] = engine
        return tok

    def bulk_channel(self, window: str, leader: str,
                     participants: Union[str, Participants] = Participants.MULT,
                     threads: Optional[int] = None,
                     arena: Optional[str] = None) -> Optional[Value]:
        """The mbarrier the bulk copies into the window `window` names
        complete on in this body (`copy_bulk`), set up the first time it is
        asked for -- or None in a body without an arena, which has nowhere to
        keep it and no allocator to place it.

        Set up ahead of everything else in the body (`finish`): its storage,
        eight bytes in the multiplication's arena that stay occupied for the
        whole body, since the barrier is armed once and counts phases from
        then on (`alloc`, `lifetime`); the object, a `Value` of its type
        (`engines.mbarrier`), set up by `leader` for one arrival a phase
        (`SYNC_INIT`); and a barrier of `participants` behind both, so that
        no thread waits on the copy's barrier before the leader armed it.

        The object is spelled as the cursor every thread keeps
        (`tensorforge::BulkCursor`, which holds the phase bit as well), under
        the name `{window}_bulk`, and numbered in the objects' own space
        (`new_object`).

        `arena` is where the barrier goes where it is not the
        multiplication's: one every participant waits on, so for a channel
        of the block's in a block of several multiplications, each with its
        own window of their arena, the block's.
        """
        found = self._bulk_cursors.get(window)
        if found is not None:
            return found
        if self._arena is None:
            return None
        start = len(self._prologue)
        b = self.scratch()
        slots = max(1, 8 // self._fptype.size())
        barrier = b.alloc(self._fptype, (slots,), MemSpace.SHARED,
                          hint=f'{window}Barrier', extern=f'{window}_barrier',
                          place_align=slots, lifetime='body', arena=arena)
        who = _as_participants(participants)
        obj = self._bulk_cursors[window] = self.new_object(
            engines.mbarrier(who, self._wave(), threads),
            hint=f'{window}_bulk')
        b.emit(engines.sync_init_value(obj, barrier, leader=leader,
                                       extern=f'{window}_bulk'))
        # Set up ahead of the roles of a block, for one of them: the block's
        # barrier shows the arming to its threads (`roles`).
        b.barrier(Participants.BLOCK if who is Participants.ROLE
                  else participants, threads=threads)
        self._prologue += list(b.finish())

        def undo():
            # Set up by an attempt that is discarded (`speculative`): its
            # storage's number and the object's go back to be handed out
            # again (`_rollback`), so the setup goes with them -- left
            # behind, it would set up storage the next attempt numbers as
            # something else, and hand that attempt a channel it never made.
            self._bulk_cursors.pop(window, None)
            del self._prologue[start:]
        self.on_rollback(undo)
        return obj

    def mbarrier_ring(self, name: str, slots: int, *, full: int,
                      empty: int, leader: str,
                      arena: Optional[str] = None,
                      producer: Union[str, Tuple[str, ...], None] = None,
                      consumers: Sequence[str] = (), tx: int = 0,
                      scope: 'engines.SyncScope' = engines.SyncScope.BLOCK,
                      hold: int = 1) -> Optional[Ring]:
        """A ring of `slots` slots for a producer and its consumers, set up
        ahead of everything else in the body, as `bulk_channel`'s barrier is
        -- or None in a body without an arena.

        Its storage: a pair of mbarriers a slot, eight bytes each, occupied
        for the whole body (`lifetime`), in `arena` -- the block's, as both
        roles name the same barriers.  The thread `leader` picks sets each
        slot's full barrier up for `full` arrivals a phase -- the producer's,
        announcing the slot's bytes -- and its empty one for `empty`, its
        consumers' (`engines.ring_init`); a block barrier behind shows them
        to every thread.

        Its description (`engines.RingSpec`) names the roles that fill and
        drain it, `producer` and `consumers` -- none where it stays inside
        one role; `producer` a tuple of them where the ring carries two
        operands, each its role's -- the bytes a round's copies complete,
        `tx`, where they are every round's, the `scope` its statements
        order, and how many of their groups the consumers hold a slot for,
        `hold` -- where they give it back (`Ring.hold`)."""
        return self._ring(name, slots, full=full, empty=empty, leader=leader,
                          arena=arena, producer=producer, consumers=consumers,
                          tx=tx, scope=scope, kind=engines.SyncKind.MBARRIER,
                          hold=hold)

    def ring(self, name: str, slots: int, *, full: int, empty: int,
             leader: str, arena: Optional[str] = None,
             producer: Union[str, Tuple[str, ...], None] = None,
             consumers: Sequence[str] = (),
             tx: int = 0, waiters: Tuple[int, int] = (0, 0),
             scope: 'engines.SyncScope' = engines.SyncScope.BLOCK,
             hold: int = 1) -> Optional[Ring]:
        """`mbarrier_ring`'s ring as the target keeps one
        (`engines.ring_kind`), refused with the reason where it keeps none:
        mbarriers under CUDA, LDS counters on AMD (`hip.h`, `ldsRing*`),
        named barriers on PVC under ESIMD -- a pair a slot, taken from the
        kernel's (`_named_take`), which count the threads that wait on each
        side as well, `waiters`."""
        kind = engines.ring_kind(getattr(self.context, 'target', None))
        return self._ring(name, slots, full=full, empty=empty, leader=leader,
                          arena=arena, producer=producer, consumers=consumers,
                          tx=tx, scope=scope, kind=kind, waiters=waiters,
                          hold=hold)

    def _ring(self, name: str, slots: int, *, full: int, empty: int,
              leader: str, arena: Optional[str],
              producer: Union[str, Tuple[str, ...], None],
              consumers: Sequence[str], tx: int,
              scope: 'engines.SyncScope', kind: 'engines.SyncKind',
              waiters: Tuple[int, int] = (0, 0),
              hold: int = 1) -> Optional[Ring]:
        if self._arena is None:
            return None
        named = kind is engines.SyncKind.NAMED
        spec = engines.RingSpec(int(slots), int(full), int(empty),
                                producer, tuple(consumers), int(tx),
                                kind, scope, int(hold), tuple(waiters),
                                self._named_take(2 * int(slots)) if named
                                else 0)
        start = len(self._prologue)
        b = self.scratch()
        if named:
            # Its barriers are the kernel's: no storage, and nothing to set
            # up but their count (`finish`).
            obj = self.new_object(engines.mbarrier_ring(slots, spec),
                                  hint=f'{name}_ring')
            b.emit(engines.named_ring_init(obj, leader=leader,
                                           extern=f'{name}_ring'))
        else:
            per = max(1, 8 // self._fptype.size())
            storage = b.alloc(self._fptype, (2 * int(slots) * per,),
                              MemSpace.SHARED, hint=f'{name}Ring',
                              place_align=per, lifetime='body', arena=arena)
            obj = self.new_object(engines.mbarrier_ring(slots, spec),
                                  hint=f'{name}_ring')
            b.emit(engines.ring_init(obj, storage, full=full, empty=empty,
                                     leader=leader, extern=f'{name}_ring'))
        b.barrier(Participants.BLOCK)
        self._prologue += list(b.finish())

        def undo():
            # As `bulk_channel`'s: the setup goes with a discarded attempt.
            del self._prologue[start:]
        self.on_rollback(undo)
        return Ring(name, obj, int(slots), int(full), int(empty))

    def ring_round(self, ring: Ring, trip: Operand,
                   hint: str = 'r') -> Tuple[Operand, Operand]:
        """The slot of `ring` the trip `trip` (0, 1, ... in a role's own
        count) uses and the parity of its round: `trip % slots`, and
        `(trip / slots) % 2`, the phase of the slot's barriers it waits to
        complete -- the consumers' on the full side.  The producer's on the
        empty side is the other parity: its first round finds the slots
        free, the barriers' phase before their first."""
        slot = self.op('rem', INDEX, trip, ring.slots, hint=f'{hint}s')
        parity = self.op('rem', INDEX, self.op(
            'div', INDEX, trip, ring.slots, hint=f'{hint}p'), 2,
            hint=f'{hint}p')
        return slot, parity

    def ring_wait(self, ring: Ring, side: str, slot: Operand,
                  parity: Operand, *, writes: Sequence[Any] = (),
                  reads: Sequence[Any] = (),
                  form: Optional[str] = None) -> Stmt:
        """Wait for the phase of parity `parity` of the `side` barrier of
        `ring`'s slot `slot` (`engines.ring_wait`): a consumer on the full
        side, behind which the slot's buffers `writes` hold what the
        producer's copies wrote -- declared written there, so that no read
        of them moves ahead; the producer on the empty side, ahead of its
        next copies into the slot's buffers `writes`, which no write moves
        ahead of.  `reads` are buffers it orders reads of as well.  `form`
        how the thread waits where it is not `try_wait` again
        (`engines.RING_WAIT_FORMS`)."""
        accesses = (tuple(Access(Effect.WRITE, self._space_of(x),
                                 self.alias_root(x)) for x in writes)
                    + tuple(Access(Effect.READ, self._space_of(x),
                                   self.alias_root(x)) for x in reads))
        return self.emit(engines.ring_wait(ring.object, side, slot, parity,
                                           accesses, form=form))

    def ring_prime(self, ring: Ring, issue: Operand) -> Optional[Stmt]:
        """The consumers' first release of every slot of `ring`, by the
        threads `issue` picks, ahead of their first round -- where the ring
        needs one: a ring of named barriers (PVC), whose hardware has no
        phase before the first to find complete (`engines.ring_prime`).
        None, and nothing written, for a ring whose waits name a parity."""
        spec = ring.spec
        if spec is None or spec.kind is not engines.SyncKind.NAMED:
            return None
        return self.emit(engines.ring_prime(ring.object, issue))

    def ring_acquire(self, ring: Ring, slot: Operand, parity: Operand, *,
                     writes: Sequence[Any] = (),
                     reads: Sequence[Any] = (),
                     form: Optional[str] = None) -> Stmt:
        """The producer's wait for its round of `ring`'s slot `slot`, on the
        slot's empty side: for the phase of the other parity than its
        consumers' round, `parity` -- its first round finds the slots free,
        the barriers' phase before their first (`ring_round`) -- ahead of its
        next copies into the slot's buffers `writes`."""
        return self.ring_wait(ring, 'empty', slot, self.op(
            'sub', INDEX, 1, parity, hint='free'), writes=writes, reads=reads,
            form=form)

    def ring_publish(self, ring: Ring, slot: Operand, issue: Operand, *,
                     tx: int = 0, tokens: Sequence[Value] = ()) -> Stmt:
        """The producer's arrival on the full side of `ring`'s slot `slot`,
        by the thread `issue` picks: announcing the `tx` bytes of its copies
        into the slot, whose `tokens` it takes -- the consumers' wait is
        theirs (`ring_arrive`)."""
        return self.ring_arrive(ring, 'full', slot, issue, tx=tx,
                                tokens=tokens)

    def ring_take(self, ring: Ring, slot: Operand, parity: Operand, *,
                  writes: Sequence[Any] = (),
                  reads: Sequence[Any] = (),
                  form: Optional[str] = None) -> Stmt:
        """A consumer's wait for its round of `ring`'s slot `slot` on the
        slot's full side, the phase of parity `parity`: behind it the slot's
        buffers `writes` hold what the producer put there (`ring_wait`)."""
        return self.ring_wait(ring, 'full', slot, parity, writes=writes,
                              reads=reads, form=form)

    def ring_release(self, ring: Ring, slot: Operand, issue: Operand, *,
                     engine: Optional[str] = None) -> Stmt:
        """A consumer done with `ring`'s slot `slot`: its arrival on the
        slot's empty side by the thread `issue` picks -- or, where an
        asynchronous `engine`'s products read the slot, their commit onto
        that side, which they arrive at once complete (`commit_group`)."""
        if engine is not None:
            return self.commit_group(engine, object=ring, issue=issue,
                                     slot=slot)
        return self.ring_arrive(ring, 'empty', slot, issue)

    def ring_arrive(self, ring: Ring, side: str, slot: Operand,
                    issue: Operand, *, tx: int = 0,
                    tokens: Sequence[Value] = ()) -> Stmt:
        """One arrival at the `side` barrier of `ring`'s slot `slot`, by the
        thread `issue` picks (`engines.ring_arrive`): the producer's on the
        full side, announcing the `tx` bytes of its copies into the slot,
        whose `tokens` it takes -- the consumers' wait is theirs; a
        consumer's on the empty side, done with the slot."""
        for tok in tokens:
            if not (isinstance(tok, Value) and isinstance(tok.type,
                                                          TokenType)):
                raise IRError(f'a ring arrival takes the tokens of copies, '
                              f'not {tok!r}')
        return self.emit(engines.ring_arrive(ring.object, side, slot, issue,
                                             tx=tx, tokens=tokens))

    def copy_bulk(self, dst: Any, src: Any, *,
                  barrier: Union[Value, RingSlot],
                  dst_index: Sequence[Operand] = (),
                  src_index: Sequence[Operand] = (),
                  elems: int = 1,
                  predicate: Optional[Value] = None,
                  hint: str = 'bk') -> Value:
        """Issue one bulk copy of `elems` elements ``src -> dst``, completing
        on the mbarrier `barrier` (`bulk_channel`); returns its token.

        Or on a ring's slot (`RingSlot`, `mbarrier_ring`): the full barrier
        of the slot, which the producer's arrival announces the bytes on
        (`ring_arrive`, which takes the token), by the thread `predicate`
        picks; pinned in its round, as the arrival is.

        A `copy.async` like any other to every pass -- the same accesses on
        the copy and its wait, a token one wait consumes -- but of the whole
        window, by one thread, and counted in no group: its engine completes
        on the barrier (`bulk`), which `place_commits` leaves alone, and its
        wait is the wait for the barrier's phase (`wait`).  The window is
        one block of `elems` elements (`shape`).  A permuted window cannot
        take it: the copy writes the bytes in their order.
        """
        swizzle = getattr(getattr(dst, 'type', None), 'swizzle', None)
        if swizzle is not None and swizzle.width > 1:
            raise IRError(f'a bulk copy writes {dst} in order, and it is '
                          f'permuted ({swizzle})')
        ring = barrier if isinstance(barrier, RingSlot) else None
        if ring is not None and predicate is None:
            raise IRError('a copy into a ring\'s slot is one thread\'s: no '
                          'predicate picks it')
        dst_space = self._space_of(dst)
        src_space = self._space_of(src)
        accesses = (Access(Effect.READ, src_space, self.alias_root(src)),
                    Access(Effect.WRITE, dst_space, self.alias_root(dst)))
        tok = self.value(TokenType(engines.completes_of('bulk')), hint=hint)
        width = engines.width_of(None, dst)
        attrs = (('ndst', len(tuple(dst_index))), ('elems', elems),
                 ('engine', 'bulk'), ('completes', engines.completes_of('bulk')),
                 ('object', barrier if ring is None else ring.ring.object))
        if width is not None:
            attrs += (('width', width * elems),)
        attrs += (('shape', (elems,)),)
        if ring is not None:
            attrs += (('nring', 1),)
        self._emit_op(Op.COPY_ASYNC, (tok,),
                      (dst, src) + tuple(dst_index) + tuple(src_index)
                      + ((ring.slot,) if ring is not None else ()),
                      pure=False, movable=ring is None, predicate=predicate,
                      effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                      accesses=accesses, attrs=attrs)
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        if ring is None:
            self._token_bulk[tok.id] = barrier
        return tok

    def copy_tensor(self, dst: Any, src: Any, *, shape: Sequence[int],
                    pitch: int, threads: int, team: str = 'mult',
                    dst_index: Sequence[Operand] = (),
                    src_index: Sequence[Operand] = (),
                    lane: Optional[Value] = None,
                    hint: str = 'tm') -> Value:
        """Issue one copy of a tile through gfx1250's tensor data mover
        (`tdm`), ``src -> dst``; returns its token.

        The tile is `shape` -- rows, then the elements of a row -- of the
        global buffer `src` from `src_index` on, its rows `pitch` elements
        apart there, into the LDS window `dst` from `dst_index` on, row
        after row with nothing between them.  One instruction a wave, issued
        once for the `threads` lanes of `team` -- a multiplication's or the
        block's -- by the first wave of them: under the predicate `lane <
        wave` (`leader`), with `lane` their number from zero, the
        multiplication's lane where none is given (`thread_id`).

        A `copy.async` to every pass -- the accesses on the copy and its
        wait, a token one wait consumes -- counted in the issuing wave's
        `tensorcnt`, on which its wait is written (`wait`, `engines.
        wait_counter`); the barrier that shows the tile to the other waves
        is placed as for any copy (`barriers`).  The descriptor it goes
        through is made behind every pass that moves, clones or redirects
        it (`pir.tensors`).  A permuted window cannot take it: the copy
        writes the tile in order.
        """
        swizzle = getattr(getattr(dst, 'type', None), 'swizzle', None)
        if swizzle is not None and swizzle.width > 1:
            raise IRError(f'a tensor copy writes {dst} in order, and it is '
                          f'permuted ({swizzle})')
        if team not in engines.TDM_TEAMS:
            raise IRError(f'a tensor copy for the lanes of {team!r}; there '
                          f'are {", ".join(engines.TDM_TEAMS)}')
        rows, cols = (int(n) for n in shape)
        dst_space = self._space_of(dst)
        src_space = self._space_of(src)
        accesses = (Access(Effect.READ, src_space, self.alias_root(src)),
                    Access(Effect.WRITE, dst_space, self.alias_root(dst)))
        if lane is None:
            lane = self.thread_id('x')
        lead = self.op('lt', BOOL, lane, self._wave(), hint='lead')
        tok = self.value(TokenType(engines.completes_of('tdm')), hint=hint)
        attrs = (('ndst', len(tuple(dst_index))), ('elems', rows * cols),
                 ('engine', 'tdm'), ('completes', engines.completes_of('tdm')))
        width = engines.width_of(None, dst)
        if width is not None:
            attrs += (('width', width * rows * cols),)
        attrs += (('shape', (rows, cols)), ('pitch', int(pitch)),
                  ('threads', int(threads)), ('team', team),
                  ('leader', True))
        self._emit_op(Op.COPY_ASYNC, (tok,),
                      (dst, src) + tuple(dst_index) + tuple(src_index),
                      pure=False, movable=True, predicate=lead,
                      effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                      accesses=accesses, attrs=attrs)
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        self._token_engine[tok.id] = 'tdm'
        return tok

    def copy_tma(self, dst: Value, src: Any, tmap: 'engines.TensorMap',
                 coords: Sequence[Operand], *,
                 barrier: Union[Value, RingSlot],
                 dst_index: Operand = 0,
                 predicate: Optional[Value] = None,
                 hint: str = 'tma',
                 cache: Optional[str] = None) -> Value:
        """Issue one copy of a box of the tensor `tmap` describes through
        the tensor memory accelerator (`tma`), into the shared buffer `dst`
        from element `dst_index` on; returns its token.

        `src` is the global buffer the map is over -- what the copy reads, to
        every pass -- and `coords` are the box's first element in the map's
        dimensions, outermost first; a box that reaches past the tensor's
        ends is filled (`TensorMap.fill`).  The box lies in `dst` row after
        row, `TensorMap.pitch` bytes apart, permuted by the map's swizzle,
        which is `dst`'s own (`engines.swizzle_form`): so every load of the
        box addresses it as TensorForge addresses any swizzled buffer, and
        `TensorMap.shared_index` is where an element of it is.

        A bulk copy to every pass: one thread issues it -- the leader of
        `barrier`, the mbarrier of `bulk_channel` -- the bytes of the box
        announced on it, and its wait is the wait for the barrier's phase
        (`wait`).  Or into a ring's slot (`RingSlot`), as `copy_bulk` copies
        into one: the thread `predicate` picks issues it, and the producer's
        arrival on the slot's full side announces the bytes and takes the
        token (`ring_arrive`).  The buffer starts on the swizzle's period, where the
        hardware's permutation, which it takes from the shared address,
        is the buffer's; on 128 bytes without one.  A start that is a value
        is the caller's to keep on 128 bytes.  What the copy cannot do is
        refused here (`engines.tma_refusal`).

        `cache` is the cache policy the box's lines get in L2
        (`engines.CACHE_POLICIES`, `evict_first` or `evict_last`), through
        the copy's `.L2::cache_hint`; None for none -- and none for a copy
        into a ring's slot (`cuda_tma.h`'s `tmaLoadOn` takes no policy).
        """
        if not isinstance(tmap, engines.TensorMap):
            raise IRError(f'a tensor copy through {tmap!r}, which is no '
                          f'tensor map')
        if not (isinstance(dst, Value) and isinstance(dst.type, BufferType)):
            raise IRError(f'a tensor copy into {dst!r}, which is no buffer')
        elem = getattr(dst.type.elem, 'base', dst.type.elem)
        align = max(engines.TMA_SHARED_ALIGN,
                    engines.swizzle_alignment(tmap.swizzle)) // elem.size()
        producer = self._producer(dst)
        placed = producer.attr('place_align') if producer else None
        if not placed or placed % align:
            raise IRError(f'a tensor copy into {dst}, which is not placed on '
                          f'{align} elements')
        ring = barrier if isinstance(barrier, RingSlot) else None
        if ring is not None and predicate is None:
            raise IRError('a copy into a ring\'s slot is one thread\'s: no '
                          'predicate picks it')
        if ring is not None and cache is not None:
            raise IRError(f'a copy into a ring\'s slot under the cache '
                          f'policy {cache!r}: the slot\'s copy takes none')
        dst_space = self._space_of(dst)
        src_space = self._space_of(src)
        accesses = (Access(Effect.READ, src_space, self.alias_root(src)),
                    Access(Effect.WRITE, dst_space, self.alias_root(dst)))
        tok = self.value(TokenType(engines.completes_of('tma')), hint=hint)
        attrs = (('ndst', 1), ('elems', tmap.box_bytes() // elem.size()),
                 ('engine', 'tma'), ('completes', engines.completes_of('tma')),
                 ('object', barrier if ring is None else ring.ring.object),
                 ('width', tmap.box_bytes()),
                 ('shape', tuple(tmap.box)), ('map', tmap))
        if cache is not None:
            attrs += (('cache', cache),)
        if ring is not None:
            attrs += (('nring', 1),)
        s = self._emit_op(Op.COPY_ASYNC, (tok,),
                          (dst, src, dst_index) + tuple(coords)
                          + ((ring.slot,) if ring is not None else ()),
                          pure=False, movable=ring is None,
                          predicate=predicate if ring is not None else None,
                          effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                          accesses=accesses, attrs=attrs)
        why = engines.tma_refusal(s) or engines.cache_refusal(s)
        if why is not None:
            raise IRError(f'the tensor memory accelerator cannot copy into '
                          f'{dst}: {why}')
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        if ring is None:
            self._token_bulk[tok.id] = barrier
        return tok

    def reduce_tma(self, dst: Any, src: Value, tmap: 'engines.TensorMap',
                   coords: Sequence[Operand], *, issue: Value,
                   src_index: Operand = 0, hint: str = 'tr') -> Value:
        """Add the box of shared memory in `src`, from element `src_index`
        on, into the tensor `tmap` describes, from `coords` on -- outermost
        first, what lies past the tensor's ends left out -- through the
        tensor memory accelerator (`tma_reduce`); returns its token.

        `dst` is the global buffer the map is over, what the reduction
        writes to every pass.  The box lies in `src` as a copy through the
        map would leave it (`copy_tma`): rows `TensorMap.pitch` bytes
        apart, permuted by the map's swizzle, `src`'s own -- so the threads
        that write it address it as any buffer -- and the buffer is placed
        as a copy's destination is.  What the threads wrote to it they
        fence for the accelerator, which reads through another proxy
        (`FenceKind.PROXY`), ahead of the barrier that shows it to the
        thread `issue` picks, which issues the reduction and closes it into
        a bulk group of its own.  Its wait (`wait`) is that thread's wait on
        its bulk groups (`engines.wait_counter`), every thread's statement
        and a wait for nothing in the others; behind it `src` may be written
        again, and a barrier behind the wait shows that to the others.
        What the accelerator cannot do is refused here (`engines.
        tma_refusal`).
        """
        if not isinstance(tmap, engines.TensorMap):
            raise IRError(f'a tensor reduction through {tmap!r}, which is no '
                          f'tensor map')
        if not (isinstance(src, Value) and isinstance(src.type, BufferType)):
            raise IRError(f'a tensor reduction of {src!r}, which is no '
                          f'buffer')
        elem = getattr(src.type.elem, 'base', src.type.elem)
        align = max(engines.TMA_SHARED_ALIGN,
                    engines.swizzle_alignment(tmap.swizzle)) // elem.size()
        producer = self._producer(src)
        placed = producer.attr('place_align') if producer else None
        if not placed or placed % align:
            raise IRError(f'a tensor reduction of {src}, which is not placed '
                          f'on {align} elements')
        accesses = (Access(Effect.READ, self._space_of(src),
                           self.alias_root(src)),
                    Access(Effect.WRITE, self._space_of(dst),
                           self.alias_root(dst)))
        tok = self.value(TokenType(engines.completes_of('tma_reduce')),
                         hint=hint)
        attrs = (('ndst', tmap.rank),
                 ('elems', tmap.box_bytes() // elem.size()),
                 ('engine', 'tma_reduce'),
                 ('completes', engines.completes_of('tma_reduce')),
                 ('width', tmap.box_bytes()), ('shape', tuple(tmap.box)),
                 ('map', tmap), ('reduce', 'add'))
        s = self._emit_op(Op.COPY_ASYNC, (tok,),
                          (dst, src) + tuple(coords) + (src_index,),
                          pure=False, movable=True, predicate=issue,
                          effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                          accesses=accesses, attrs=attrs)
        why = engines.tma_refusal(s)
        if why is not None:
            raise IRError(f'the tensor memory accelerator cannot add the box '
                          f'of {src}: {why}')
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        self._token_engine[tok.id] = 'tma_reduce'
        return tok

    def reduce_bulk(self, dst: Any, src: Value, *, elems: int,
                    issue: Value, dst_index: Sequence[Operand] = (),
                    src_index: Sequence[Operand] = (),
                    hint: str = 'br') -> Value:
        """Add `elems` elements of the shared buffer `src`, from `src_index`
        on, into the global buffer `dst` from `dst_index` on, by the bulk
        copy engine's reduction (`bulk_reduce`); returns its token.  No tensor
        map: a run of contiguous elements, both starts on sixteen bytes and
        the run a multiple of sixteen bytes long -- the caller's to keep, the
        bytes checked here.  As `reduce_tma`'s: what the threads wrote to
        `src` they fence for the async proxy ahead of the barrier that shows
        it to the thread `issue` picks, which issues the reduction and closes
        it into a bulk group of its own; its wait (`wait`) is that thread's
        wait on its bulk groups, behind which `src` may be written again."""
        elem = getattr(getattr(src, 'type', None), 'elem', None)
        elem = getattr(elem, 'base', elem)
        if elem not in engines.BULK_REDUCE_TYPES:
            raise IRError(f'a bulk reduction of {elem}: it adds '
                          f'{", ".join(map(str, engines.BULK_REDUCE_TYPES))}')
        if (int(elems) * elem.size()) % 16:
            raise IRError(f'a bulk reduction of {elems} x {elem}, not a '
                          f'multiple of sixteen bytes')
        accesses = (Access(Effect.READ, self._space_of(src),
                           self.alias_root(src)),
                    Access(Effect.WRITE, self._space_of(dst),
                           self.alias_root(dst)))
        tok = self.value(TokenType(engines.completes_of('bulk_reduce')),
                         hint=hint)
        attrs = (('ndst', len(tuple(dst_index))), ('elems', int(elems)),
                 ('engine', 'bulk_reduce'),
                 ('completes', engines.completes_of('bulk_reduce')),
                 ('width', int(elems) * elem.size()), ('shape', (int(elems),)),
                 ('reduce', 'add'))
        self._emit_op(Op.COPY_ASYNC, (tok,),
                      (dst, src) + tuple(dst_index) + tuple(src_index),
                      pure=False, movable=True, predicate=issue,
                      effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                      accesses=accesses, attrs=attrs)
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = ()
        self._token_engine[tok.id] = 'bulk_reduce'
        return tok

    def load_async(self, base: Any, *indices: Operand, type_=None,
                   hint: str = 'ld', space: Optional[MemSpace] = None,
                   predicate: Optional[Value] = None,
                   other: Optional[Operand] = None,
                   uniform: Optional[bool] = None) -> Value:
        """Issue a global -> register load; returns its token.

        The loaded value does not exist until :meth:`wait` releases it, so the
        use-after-wait ordering is plain SSA and needs no extra rule.  On AMD
        this is an ordinary `global_load` whose `s_waitcnt` we place ourselves;
        on NVIDIA the hardware scoreboard does it, and the wait lowers to
        nothing --- the op is still worth having there because it expresses how
        far the load may be hoisted.
        """
        if space is None:
            space = self._space_of(base)
        if type_ is None:
            type_ = (ScalarType(base.type.elem)
                     if isinstance(base, Value) and isinstance(base.type, BufferType)
                     else ScalarType(self._fptype))
        if uniform is None:
            uniform = _join(indices)

        accesses = (Access(Effect.READ, space, self.alias_root(base)),)
        tok = self.value(TokenType(engines.completes_of('load')), hint=hint)
        attrs: Tuple[Tuple[str, Any], ...] = (
            ('engine', 'load'), ('completes', engines.completes_of('load')))
        width = engines.width_of(type_, base)
        if width is not None:
            attrs += (('width', width),)
        attrs += (('types', (type_,)), ('uniform', uniform), ('hint', hint))
        if other is not None:
            attrs += (('other', other),)
        self._emit_op(Op.LOAD_ASYNC, (tok,), (base,) + tuple(indices),
                      predicate=predicate, pure=False, movable=True,
                      effect=Effect.READ | Effect.ASYNC,
                      accesses=accesses, attrs=attrs)
        self._token_accesses[tok.id] = accesses
        self._token_results[tok.id] = (type_,)
        self._token_uniform[tok.id] = uniform
        return tok

    def prefetch(self, base: Any, *indices: Operand, level: str = 'l2',
                 elems: int = 1, space: Optional[MemSpace] = None,
                 predicate: Optional[Value] = None) -> Stmt:
        """Ask the cache for an address, and carry on without waiting for it.

        A hint, not a transfer.  Nothing is loaded, no value appears, and no
        `wait` ever names this --- what it buys is that the line has begun
        arriving before the load that needs it, so the *position* carries the
        whole of the meaning and the absent result carries none.

        Which is why the effects below are a plain read and nothing more.  A
        target with no data prefetch drops the statement in the emitter, so
        the body without it has to mean exactly what the body with it means;
        anything stronger than a read would be a claim the dropped version
        stops honoring.  The read is not nothing, though: it is what stops a
        pass from lifting a hint above a store to the same buffer, where it
        would be a hint for a line the store is about to dirty.

        `level` is what the caller wants, not what it gets.  Every target that
        answers here spells a data prefetch; only NVIDIA spells the level, so
        `'l1'` and `'l2'` are two instructions there and one everywhere else.
        Asking for the level the algorithm means keeps that choice in one
        place for the day a second target can honor it.

        `elems` is how far past the address the hint reaches, in elements.
        The targets whose instruction takes a count use it; the rest cover one
        line per statement, so a longer run is several statements and the
        caller that issues them is the one that knows the line width.
        """
        if space is None:
            space = self._space_of(base)
        accesses = (Access(Effect.READ, space, self.alias_root(base)),)
        return self._emit_op(Op.PREFETCH, (), (base,) + tuple(indices),
                             predicate=predicate, pure=False, movable=True,
                             effect=Effect.READ, accesses=accesses,
                             attrs=(('level', level), ('elems', int(elems))))

    def wait(self, token: Optional[Value] = None, *also: Value) -> Stmt:
        """Wait for ``token`` (or, with ``None``, drain every outstanding copy).

        Several tokens may be named, and for a macro copy they have to be.
        ``schedule_async`` retires the waited token *and everything issued
        before it in its own class* --- that is what the hardware counter does,
        and it is why one wait suffices for a transfer split into hops.  But
        `check_tokens` requires every token to be consumed exactly once, and it
        runs before the schedule exists, so it cannot see that a later wait
        already retired the earlier hops.  Naming them makes the two agree
        without either having to guess: the emitted code is unchanged, since
        ``prior`` is still derived from one position.

        This is also the whole of what a "group" needs to be.  A group object
        would carry a stage count, an acquire and a release; naming the tokens
        a wait retires carries the same information as a def-use edge, which
        every pass already understands.

        The concrete counter value (``vmcnt(N)`` / ``wait_prior(N)``) is not
        decided here --- ``schedule_async`` derives it from the outstanding set
        once the schedule is final.

        A bulk copy's tokens are retired by the wait for its barrier's phase
        (`engines.wait_phase`): the copy completes on the barrier, and every
        thread that waits on it sees the bytes.  It carries what the copy
        touches as this one would, and every pass that pairs issues with
        their waits takes it for one (`core.retires`).  So are the tokens of
        a copy whose engine TF waits for on a counter itself, AMD's LDS-DMA:
        by the counter's wait (`engines.wait_counter`), whose count
        `schedule_async` derives as it derives ``prior``.
        """
        tokens = ((token,) + also) if token is not None else ()
        if not tokens:
            accesses = (Access(Effect.READ | Effect.WRITE, MemSpace.UNKNOWN, None),)
        else:
            fallback = (Access(Effect.READ | Effect.WRITE, MemSpace.UNKNOWN, None),)
            accesses = tuple(a for t in tokens
                             for a in self._token_accesses.get(t.id, fallback))
        results: Tuple[Value, ...] = ()
        if tokens:
            # Only the named token can release values; the hops retired
            # alongside it are copies, which produce none.
            types = self._token_results.get(tokens[0].id, ())
            results = tuple(self.value(t, hint=tokens[0].hint or 'ld',
                                       uniform=self._token_uniform.get(tokens[0].id, True))
                            for t in types)
        # A bulk copy is waited for on its barrier: the wait for its phase,
        # which consumes the tokens that complete on it.
        barrier = self._token_bulk.get(tokens[0].id) if tokens else None
        if barrier is not None:
            return self.emit(engines.wait_phase(barrier, tokens, accesses))
        # A copy whose waits are written on its counter: the counter's wait,
        # which consumes the tokens as this one would.
        engine = self._token_engine.get(tokens[0].id) if tokens else None
        counter = engines.waited_on(engine)
        if counter is not None:
            return self.emit(engines.wait_counter(counter, 0, tokens,
                                                  accesses, engine=engine))
        stmt = self._emit_op(Op.WAIT, results, tokens,
                             pure=False, movable=True,
                             effect=Effect.READ | Effect.WRITE | Effect.ASYNC,
                             accesses=accesses)
        if len(results) == 1:
            return results[0]
        if results:
            return results
        return stmt

    def _space_of(self, base: Any) -> MemSpace:
        """The base's own space, or `UNKNOWN` where it has none to give.

        `Access` derives the same thing and refuses a contradiction, so this is
        the answer a caller uses when it has to name one up front -- not a
        second rule about where a buffer lives.
        """
        space = base_space(base)
        return MemSpace.UNKNOWN if space is None else space

    def barrier(self, participants: Union[str, Participants] = Participants.BLOCK,
                threads: Optional[int] = None) -> Stmt:
        """A rendezvous of the threads ``participants`` names.

        Two things travel with the statement's object (`engines.
        SyncObjectType`), and they answer different questions.
        ``participants`` says what the barrier covers in hardware, which is
        what the emitter turns into an instruction.  Its arrival level --
        derived from it -- says who therefore has to arrive, which is what
        ``verify`` weighs against the region: a barrier at level S inside a
        construct whose entry is only U-uniform deadlocks unless ``U >= S``,
        because the threads that took the other branch, or ran fewer
        iterations, never arrive.

        Derived rather than passed, so that the claim and the instruction
        cannot drift apart.  The wave is where they would: it holds several
        multiplications at one lane configuration and part of one at another,
        so what a wave barrier demands of its region is a fact about the
        geometry rather than about the request.  ``threads`` supplies the
        geometry, and is also the participant count a sub-block rendezvous
        needs -- every one of them counts, in threads, waves or sub-groups
        depending on the target, which is why the count and not a pre-divided
        number is what travels.

        Where the rendezvous is no instruction, the emitter writes the
        compiler a fence in its place (`Lexic.handoff_fence`).
        """
        if _as_participants(participants) is Participants.ROLE:
            role = self._roles[-1] if self._roles else None
            if role is None:
                raise IRError('a role\'s barrier outside the roles of a '
                              'block (`roles`)')
            return self.emit(engines.barrier(
                engines.sync_object(Participants.ROLE, self._wave(),
                                    role.threads, role.ident)))
        return self.emit(barrier_stmt(participants, self._wave(), threads))

    def roles(self, cond: Operand, first: Role, second: Role) -> '_RolesHandle':
        """The block split into two roles: the threads `cond` holds for take
        `first`, the others `second` (`with handle.then():`, `with
        handle.otherwise():`).  An `if` the passes read as one: inside each
        region its role is the block -- a barrier of `Participants.ROLE` is
        its role's, every thread of the role arriving -- and a block's
        barrier would wait for the other role, which never comes; the roles
        meet on a ring's barriers alone (`mbarrier_ring`), which no barrier
        placement stands in for (`barriers`)."""
        return _RolesHandle(self, cond, (first, second))

    def split_roles(self, split: RoleSplit) -> SplitHandle:
        """The block split into the N roles of `split` (`pir.roles`), each
        on its range of the block's warps: `with handle.role(name):` a
        role, in the split's order.  Each role's condition is made here,
        ahead of the regions -- whether the thread's warp is in the role's
        range -- and the regions go into the chain of two-region IFs that
        N roles are (`roles.chain`), emitted where the last closes; two
        roles are the statement `roles` builds.  Inside a role's region
        the role is the block, as there: its barriers are its own
        (`Participants.ROLE`), and the roles meet on rings alone."""
        split = self._split_ids(split)
        warp = self.thread_id(split.axis)
        conds = [split.member(self, role.name, warp)
                 for role in split.roles[:-1]]
        return SplitHandle(self, split, conds)

    def _split_ids(self, split: RoleSplit) -> RoleSplit:
        """`split` with the barrier ids the target's roles take, refused
        where the target runs no roles (`roles.roles_refusal`): NVIDIA's as
        the split names them; gfx1250's an index into the roles' objects
        from 0, which the kernel sets up at its head (`roles.setup`, one
        split's a body); PVC's named barriers under ESIMD, taken from the
        kernel's (`_named_take`), each role's its own constant
        (`RoleSplit.constant`): IGC 1.0.15468 takes no named barrier whose
        id is a value.  Without a target, as the split names them."""
        import dataclasses
        from .roles import roles_refusal, setup
        target = getattr(self.context, 'target', None)
        if target is None:
            return split
        why = roles_refusal(target, len(split.roles))
        if why is not None:
            raise IRError(f'no roles on {target.hw.model}: {why}')
        fam = engines.family(target)
        if fam == 'esimd':
            return dataclasses.replace(
                split, first=self._named_take(len(split.roles)),
                constant=True)
        if fam != 'hip':
            return split
        if split.first != 0:
            split = dataclasses.replace(split, first=0)
        if self._role_objects is None:
            self._role_objects = split.ident
            start = len(self._prologue)
            self._prologue.append(setup(split, self._wave()))

            def undo():
                self._role_objects = None
                del self._prologue[start:]
            self.on_rollback(undo)
        elif self._role_objects != split.ident:
            raise IRError('a second split into roles in one body on '
                          f'{target.hw.model}: a wave joins one object, and '
                          f'the body set up those of {self._role_objects}')
        return split

    def _named_take(self, count: int) -> int:
        """The first of `count` named barriers this body takes for its roles
        or a ring on PVC (`_named`), id 0 the work-group's own."""
        from .roles import ESIMD_NAMED_IDS
        first = self._named + 1
        self._named += int(count)
        if self._named >= ESIMD_NAMED_IDS:
            raise IRError(f'{self._named} named barriers taken, where a PVC '
                          f'work-group has {ESIMD_NAMED_IDS - 1} besides its '
                          f'own')
        return first

    def _wave(self) -> int:
        """The target's wave, or 1 for a body built without one."""
        target = getattr(self.context, 'target', None)
        return 1 if target is None else target.hw.vec_unit_length

    def sync_object(self, participants: Union[str, Participants],
                    threads: Optional[int] = None) -> 'engines.SyncObjectType':
        """The object a barrier of ``participants`` meets on, at this
        target's wave (`engines.sync_object`): for the split ops below."""
        return engines.sync_object(_as_participants(participants),
                                   self._wave(), threads)

    def sync_init(self, obj: 'engines.SyncObjectType', objects: int = 1,
                  count: Optional[int] = None) -> Stmt:
        """Set ``objects`` objects like ``obj`` up ahead of their first use
        (`engines.sync_init`)."""
        return self.emit(engines.sync_init(obj, objects, count))

    def arrive(self, obj: 'engines.SyncObjectType', count: int = 1,
               tx: int = 0) -> Stmt:
        """Arrive at ``obj`` without waiting (`engines.arrive`)."""
        return self.emit(engines.arrive(obj, count, tx))

    def wait_phase(self, obj: 'engines.SyncObjectType') -> Stmt:
        """Wait for the current phase of ``obj`` (`engines.wait_phase`)."""
        return self.emit(engines.wait_phase(obj))

    def fence(self, kind: Union[str, 'engines.FenceKind'], *,
              scope: Optional['engines.SyncScope'] = None,
              mask: Optional[int] = None,
              group: Optional[Tuple[int, int, int]] = None,
              wall: bool = True, engine: Optional[str] = None,
              registers: Sequence[Value] = (),
              side: Optional[str] = None,
              lanes: Optional[int] = None) -> Stmt:
        """A fence of the schedule, of memory, or of both
        (`engines.fence_stmt`).

        Where raw text stood for one -- a scheduling barrier, a sub-group
        barrier that holds the compiler, vISA's software fence -- this says
        what it is, and the target says how it is written.  A fence of the
        `registers` an asynchronous matrix `engine` reads and writes, and
        of the async proxy, are the same op (`FenceKind.REGISTERS`,
        `FenceKind.PROXY`).
        """
        for v in registers:
            self._require_addressable(v, 'fence')
        return self.emit(engines.fence_stmt(kind, scope=scope, mask=mask,
                                            group=group, wall=wall,
                                            engine=engine,
                                            registers=registers, side=side,
                                            lanes=lanes))

    def wait_counter(self, counter: str, count: int) -> Stmt:
        """Wait until at most ``count`` operations are outstanding on the
        hardware counter ``counter`` (`engines.wait_counter`)."""
        return self.emit(engines.wait_counter(counter, count))

    def set_priority(self, level: int, waves: Optional[str] = None) -> Stmt:
        """The wave's issue priority from here on, for the waves `waves`
        names (`engines.set_priority`)."""
        return self.emit(engines.set_priority(level, waves))

    def yield_(self, *values: Operand) -> Stmt:
        return self._emit_op(Op.YIELD, (), values, pure=False, movable=False)

    # -- scopes ------------------------------------------------------------ #

    def push(self, args: Tuple[Value, ...] = (), kind: str = 'region',
             loop: bool = False) -> None:
        """Open a region; `loop` where its body runs again behind its own
        statements (`_Scope.loop`)."""
        self._stack.append(_Scope(args, kind, loop))

    def pop(self, check: bool = True) -> Region:
        """Close the innermost region.  A loop's is refused where its body
        wrote a value behind a read of a result shared from ahead of the loop
        that reads it (`_carry`): every trip after the first would take the
        first trip's result.  Correct text or none -- the read cannot be
        taken back once the caller holds the value.  `check` False where an
        exception is already on its way out, which this must not replace."""
        scope = self._stack.pop()
        if not self._stack:
            raise IRError('popped the root scope')
        if check:
            self._check_whole(scope)
            for _, vid, then, key, value in scope.carried:
                if self._version.get(vid, 0) != then:
                    raise IRError(
                        f'a read of v{vid} shared from ahead of a loop '
                        f'that writes it: {value} ({key[0]}) was computed '
                        f'ahead of the loop and is read in its body, which '
                        f'writes v{vid} in place behind the read -- every '
                        f'trip after the first would read the first '
                        f'trip\'s result.  Compute it behind the write, or '
                        f'write the result in place (`accumulate`, '
                        f'`assign`)')
        return Region(args=scope.args, body=tuple(scope.body))

    def waits(self, what, part: Optional[str]) -> None:
        """`what` joins the body where its `part` is built as well, or, with
        None, has all of its parts: a branch with two arms, a block that is
        split into roles."""
        if part is None:
            self._stack[-1].waiting.pop(what, None)
        else:
            self._stack[-1].waiting[what] = part

    @staticmethod
    def _check_whole(scope: _Scope) -> None:
        for what, part in scope.waiting.items():
            raise IRError(f'{what} waits for {part}, which was not built: '
                          f'nothing of it would be in the body')

    # -- structured control flow ------------------------------------------- #

    def for_(self, lo: Operand, hi: Operand, step: Operand = 1,
             inits: Sequence[Operand] = (), types: Sequence[Any] = (),
             unroll: bool = False, hint: str = 'i', extern: str = None,
             next_index=None, peel_index=None,
             uniform=Uniformity.GRID, index_type=None,
             rolled: bool = False,
             flag_word: Optional[str] = None,
             lane_anchor: bool = False,
             carried=None) -> '_ForHandle':
        """A loop.  ``extern`` is for loops the macro layer owns.

        An inner loop is the IR's own and picks its induction variable's name.
        A loop that already exists in generated code does not -- the operand
        table's counter is spelled out by every select chain that reads it.

        Same trade as `extern` on `alloc`: the name is needed while the things
        that spell it are text.

        `index_type` is the induction's own type: `SIZE` for a loop over the
        batch, `INDEX` for a loop over a tile.  On the value and not on the
        declaration, so that everything computed from the induction is as wide
        as the thing it was computed from.

        `uniform` is how far the induction value agrees across threads.  An
        inner loop counts the same way in every lane, which is the default; a
        loop over the batch does not, because its variable is
        `threadIdx.y + blockDim.y * blockIdx.x` and the rows of a block hold
        different elements.  Entering the body is agreed no further than the
        variable that decides it, so this is what bounds the barriers legal
        inside.  The threads agree on what the loop carries as far as on
        what it starts at and on what a trip hands to the next, which is
        settled where the loop closes (`passes.settle`); `carried` narrows
        that.

        `rolled` says the loop stands for repeated code that could have been
        written out instead -- a merged run -- so a count of the code it would
        take written out (`Emitter`, `written_code`) lays its body down once
        per trip.

        `flag_word` is how the traversal reads an element's flag, as text with
        the element at `{0}`, for a loop whose elements a caller may mask.  A
        pass that issues work for another element than the body's -- the next
        one, or the first -- reads that element's flag the same way
        (`wrap.wrap_loads`, `prefetch.prefetch_hints`).

        `lane_anchor` asks the emitter to spell the lane inside the loop's
        body as a value of the loop (`Options.sycl_lane_anchor`): text only,
        so the IR reads as without it.  What the lane decides has to stand in
        the loop for that, and the passes leave it there
        (`passes._lane_formed`).
        """
        return _ForHandle(self, lo, hi, step, tuple(inits), tuple(types),
                          unroll, hint, extern, next_index, peel_index,
                          uniform, index_type, rolled, flag_word,
                          lane_anchor, carried)

    def while_(self, init: Operand, hint: str = 'i', extern: str = None,
               uniform=Uniformity.GRID, index_type=None,
               most: int = 1) -> '_WhileHandle':
        """A loop whose successor is queried, not counted.

        `for_` hands the body an induction value because it derives one from
        the bounds.  Here there are no bounds: the next index is the result of
        a statement the body itself contains, and the loop runs until an
        `exit_when` in the same region fires.  So the induction is bound up
        front as a region argument, the body computes its successor, and
        `yield_` carries that successor across the back edge -- the same shape
        an `iter_arg` has, with the loop variable in the role of the carried
        value.

        `extern`, `index_type` and `uniform` mean what they mean on `for_`.
        `most`: the times the body runs at most, where that is more than once
        and known, for the count of what the kernel computes.
        """
        return _WhileHandle(self, init, hint, extern, uniform,
                            index_type, most)

    def if_(self, cond: Operand, attrs: Tuple = ()) -> '_IfHandle':
        """Guard without results --- the common case (bounds checks)."""
        return _IfHandle(self, cond, (), attrs)

    def if_else(self, cond: Operand, types: Sequence[Any],
                layouts: Optional[Sequence[Optional[RegisterLayout]]] = None,
                attrs: Tuple = (), uniform=None) -> '_IfHandle':
        """``layouts``, one per result, is how each is spread over the lanes,
        where the caller knows: the arms produce it, and nothing downstream
        can derive it from the branch.  The threads agree on a result as far
        as they do on the condition and on what the arms yield; ``uniform``
        narrows that (`_stated`).  ``attrs`` are the statement's, as `if_`
        takes them: `lanes_active` for a guard of the lanes, `trips_active`
        for one that some of a loop's trips pass."""
        return _IfHandle(self, cond, tuple(types), attrs, layouts=layouts,
                         uniform=uniform)

    # -- transfers --------------------------------------------------------- #

    @contextmanager
    def transfer(self):
        """What is built here is one transfer: the statements it adds to the
        statement list it was opened in carry its tag (`transfers.tag`).

        The passes that issue a transfer ahead of where it was written tell
        one from the next by the tag, so that two transfers written in a row
        into one buffer stay two.  A tag and not a region: `flatten`, `cse` and
        `licm` work across the statements of a transfer as across any others
        -- a region would be a wall to each of them -- and what they keep keeps
        its tag.  Yields the tag.
        """
        if self._in_transfer:
            raise IRError('a transfer opened inside a transfer')
        IRBuilder._next_transfer += 1
        tag = IRBuilder._next_transfer
        scope = self._stack[-1]
        start = len(scope.body)
        self._in_transfer = True
        try:
            yield tag
        finally:
            self._in_transfer = False
        if self._stack[-1] is not scope:
            raise IRError('a transfer left the scope stack unbalanced')
        scope.body[start:] = [tagged(s, tag) for s in scope.body[start:]]

    # -- speculative emission ---------------------------------------------- #

    @contextmanager
    def speculative(self):
        """Try something out; keep it only if it worked.

        A caller that needs to know whether a load would succeed emits it
        here rather than into a scratch Writer, and discards it if not::

            with builder.speculative() as spec:
                ok = all(op.symbol.load(builder, ...) for op in self._ops)
                if not ok:
                    spec.discard()
        """
        scope = self._stack[-1]
        mark = len(scope.body)
        counter = self._counter
        names = getattr(self._alloc, 'counter', None)
        objects = (self._objects, getattr(self._alloc, 'objects', None))
        depth = len(self._stack)
        undo_mark = len(self._undo)
        writes = (dict(self._version), self._carry_seq)
        waiting = dict(scope.waiting)
        spec = _Speculation()
        try:
            yield spec
        except Exception:
            self._rollback(scope, mark, counter, names, depth, undo_mark,
                           objects, writes, waiting)
            raise
        if spec.discarded:
            self._rollback(scope, mark, counter, names, depth, undo_mark,
                           objects, writes, waiting)
        elif len(self._stack) != depth:
            raise IRError('speculative block left the scope stack unbalanced')

    def _rollback(self, scope, mark, counter, names, depth, undo_mark,
                  objects, writes, waiting):
        del scope.body[mark:]
        scope.waiting = waiting
        self._epoch += 1
        # Whatever the attempt shared points into the part of the body that
        # just went away, so it may not be handed to the next caller.
        scope.avail = {k: e for k, e in scope.avail.items() if e[1] < mark}
        scope.late = {k: e for k, e in scope.late.items() if e[1] < mark}
        self._counter = counter
        if names is not None:
            # a discarded probe must not burn names either
            self._alloc.counter = names
        # ... nor object numbers (`next_object_index`).
        self._objects = objects[0]
        if objects[1] is not None:
            self._alloc.objects = objects[1]
        del self._stack[depth:]
        # ... nor writes in place (`_wrote`), which would move the keys of
        # every later read of what the attempt wrote -- and with them what is
        # shared, the text, which `test_generation_is_deterministic` checks --
        # nor the reads it recorded in the loops around it (`_carry`), for a
        # loop to refuse a share the body never made.
        self._version, seq = writes
        self._carry_seq = seq
        for open_ in self._stack:
            if open_.carried:
                open_.carried = [r for r in open_.carried if r[0] <= seq]
        # State the attempt wrote *outside* the body, newest first.
        #
        # Everything above is bookkeeping this builder owns; this is not.  A
        # fill records on its symbol how the image it writes is distributed
        # (`Symbol._record_linear_layout`), and that claim is a fact about the
        # emitted body -- a discarded attempt emitted no fill, so the claim is
        # not true and must go with it.  Left behind, the second attempt would
        # see a symbol the first did not, and the same case would generate two
        # different kernels, which `test_generation_is_deterministic` checks
        # for.
        while len(self._undo) > undo_mark:
            self._undo.pop()()

    def on_rollback(self, undo) -> None:
        """Register how to undo something this emission did outside the body.

        Callers that mutate state a `_rollback` cannot reach say so here.  The
        alternative is for `speculative` to know which state exists and
        snapshot it, which would put the list of everything mutable in the one
        place that cannot see any of it.
        """
        self._undo.append(undo)
        self._epoch += 1

    # -- text-based Writer interface --------------------------------------- #

    #: What a raw statement is assumed to touch when it does not say.
    _TOUCHES_EVERYTHING = (Access(Effect.READ | Effect.WRITE,
                                  MemSpace.UNKNOWN, None),)

    def __call__(self, code: str, *args: Operand,
                 defines: Sequence[Value] = (),
                 accesses: Optional[Sequence[Access]] = None,
                 fmt: bool = False) -> Stmt:
        """Raw statement text.  Opaque, therefore impure and pinned.

        Two separable facts, which one default would answer together.
        *What it is* --- opaque text, unmovable, not a candidate for CSE ---
        stays `Effect.UNKNOWN` no matter what: nothing here can reason about
        the statement as code.  *What it touches* is a different question, and
        the conservative answer to it has a cost that shows up as soon as
        anything wants to reason about memory.

        `Access(base=None)` conflicts with everything in its space, and
        `MemSpace.UNKNOWN` conflicts with every space, so a single raw
        statement between two shared-memory accesses keeps every buffer live.
        A body that is nine tenths structured would therefore analyse exactly
        as badly as one that is all raw text.

        So a caller that knows may say.  ``accesses=()`` is the common case:
        this statement touches no memory the IR models (a `__syncwarp`, a
        register declaration).  Omitting the argument gives the conservative
        answer.

        This is a promise the text cannot be made to keep, which is why
        `_check_declared_accesses` holds it to the part that *is* checkable:
        a buffer this body allocated, named in the text, must appear in the
        declared set *and* among ``args``.

        ``args`` are the values the statement uses and ``defines`` the ones it
        introduces, both in `rawexpr`'s convention.  A raw declaration ---
        ``float v35[4][2]{};`` --- names a value without using it, and
        requiring that one as an operand would be asking for a use edge that
        runs backwards.

        ``args`` are the values the statement uses, in `rawexpr`'s convention.
        Declaring an access is not the same as declaring a use, and the
        difference is not academic: an `Access` tells the aliasing question
        which buffers a statement may touch, while the use chain is what keeps
        the buffer's definition alive.  A `float4` store that names its tile
        only inside the text has a correct access set and no use edge, so the
        `alloc` that produces the tile would be reachable by nothing and
        removed, and the kernel would refer to an undeclared pointer: clean as
        IR, and not C++ at all.

        ``fmt`` says the text carries `{0}`.. placeholders for the operands
        rather than their names.  A use edge and a spelling are separable, and
        for a statement that passes operands they have to be: text that spells
        a name the IR also holds a value for agrees with it only as long as
        nothing renames or inlines the value.  With `fmt` the emitter fills
        them in, and there is one spelling.
        """
        if accesses is None:
            accesses = self._TOUCHES_EVERYTHING
        else:
            accesses = tuple(accesses)
            self._check_declared_accesses(code, accesses, args, defines)
        return self._emit_op(Op.RAWSTMT, tuple(defines), tuple(args),
                             pure=False, movable=False,
                             effect=Effect.UNKNOWN, text=code,
                             accesses=accesses,
                             attrs=(('fmt', True),) if fmt else ())

    def _check_declared_accesses(self, code: str,
                                 accesses: Sequence[Access],
                                 args: Sequence[Operand] = (),
                                 defines: Sequence[Value] = ()) -> None:
        """Hold a narrowed access set to what the text visibly does.

        Only one direction is decidable: if a buffer allocated in this body is
        named in the statement, the statement touches it.  The converse is not
        --- a pointer can be reached through an alias this never sees --- so
        an undeclared *absence* is not an error, and nothing here tries to
        prove one.

        Catching the one direction is enough to matter.  The failure this
        prevents is a `store` whose buffer was left out of the declaration and
        so is reported dead while still being written, and that failure is
        silent: the generated code is unchanged, the allocation moves, and the
        result is a wrong kernel produced by a correct-looking pass.
        """
        covered = {a.base for a in accesses}
        conservative = (None in covered
                        or any(a.space == MemSpace.UNKNOWN for a in accesses))
        named = {id(a) for a in args} | {id(d) for d in defines}
        shared = {id(b) for b in self._shared_buffers}

        for name in set(_IDENT.findall(code)):
            v = self._by_name.get(name)
            if v is None:
                continue                # not one of ours: a kernel parameter,
                                        # a loop variable, a C++ keyword
            if id(v) not in named:
                raise IRError(
                    f'raw statement names {name} without listing it: '
                    f'{code.strip()[:70]!r}. Pass it in `args` if the '
                    f'statement uses it, or in `defines` if this is where it '
                    f'comes from. Left out of both, whatever produces {name} '
                    f'is reachable by nothing and will be removed.')
            if id(v) in shared and not conservative and v not in covered:
                raise IRError(
                    f'raw statement names {name} but does not declare an '
                    f'access to it: {code.strip()[:70]!r}. Either add the '
                    f'access or drop the `accesses` argument.')

    def math(self, fn, type_, *args: Operand, hint: str = '') -> Value:
        """`fn(args)`: one of the elementwise operations
        (`common.operation.Operation`), with one or two operands.

        Typed, where a raw expression of its spelling would be text: the
        passes see which operation it is and what it reads, and the lexic
        spells it at emission (`Lexic.get_operation`).  Shared like `op` --
        the same operation on the same operands is the same value -- and
        elementwise over its operands in uniformity and layout.
        """
        if not 1 <= len(args) <= 2:
            raise IRError(f'math {fn}: one or two operands, not {len(args)}')
        key = _cons_key(Op.MATH, type_, args, fn)
        shared = self._shared(key)
        if shared is not None:
            return shared
        v = self.value(type_, hint=hint, uniform=_join(args),
                       layout=join_layout(args))
        self._emit_op(Op.MATH, (v,), args, attrs=(('fn', fn),))
        self._share(key, v)
        return v

    def rawexpr(self, text: str, *args: Operand, type_=None, hint: str = '',
                pure: bool = False, movable: bool = False,
                layout: Optional[RegisterLayout] = None,
                crosslane: bool = False, uniform=None, alike: bool = False,
                attrs: Tuple = ()) -> Value:
        """One escape hatch with a *single* convention: ``{0}`` is ``args[0]``.

        The result is declared by the emitter; the text is an expression, never
        a full statement.

        ``crosslane`` says the text reads other lanes' registers -- a lane
        broadcast -- so it has to run where those lanes run too; the text is
        opaque, so the IR cannot find that out.  `passes.converge_crosslane`
        takes such a read out of a guard that splits the lanes.

        ``uniform`` narrows the join where the text reads something its
        operands do not carry -- a thread index spelled in it.  With no
        operands the join answers `GRID`, which is true of a kernel parameter
        and false of `threadIdx.y + blockDim.y * blockIdx.x`.

        ``alike`` says that the text makes the same for everybody, or as far
        as ``uniform``, whatever its operands are for each: a fold of what
        every lane holds, a zero that is formed after a value.

        ``attrs`` are facts about the value the text does not let a pass see
        -- that it is the lanes' own index, say (`lane_index`).
        """
        type_ = type_ or ScalarType(self._fptype)
        if alike:
            uniform = (Uniformity.GRID if uniform is None
                       else _as_uniformity(uniform))
            layout = layout or SCALAR_LAYOUT
            attrs = (('alike', True),) + tuple(attrs)
        else:
            uniform = _stated(uniform, _join(args), 'rawexpr')
        # Same join as `op()`, and for the same reason: an expression over
        # operands that are spread across the lanes produces a value spread the
        # same way.  Left off, every elementwise result would be untracked --
        # the text is opaque to the IR, but its *shape* is not, and a raw
        # expression is still elementwise over its operands.
        # An explicit `layout` overrides the join: a raw expression whose
        # *text* introduces a distribution its operands do not have -- a lane
        # index built out of nothing -- can say so, and there is no other way
        # for it to, since the IR cannot read the text.
        v = self.value(type_, hint=hint, uniform=uniform,
                       layout=(layout if layout is not None
                               else _joined_layout(args, uniform)))
        self._emit_op(Op.RAWEXPR, (v,), args, pure=pure, movable=movable,
                      effect=Effect.NONE if pure else Effect.UNKNOWN, text=text,
                      attrs=((('crosslane', True),) if crosslane else ())
                      + tuple(attrs))
        return v

    # Both movable, which is not a cosmetic question.  `schedule.touches`
    # answers `None` for a statement that refuses to move *and for every
    # region holding one*, and `can_reorder` then refuses to cross it: an
    # immovable blank line is a wall for the scheduler, and a loop body with
    # one in it is a wall whole.  The case corpus had 839 of them, 74 % of
    # everything `tools/ir_opacity.py` called blocking -- for statements
    # that emit nothing.

    def new_line(self) -> Stmt:
        # Writer.new_line() is __call__(''), which writes no line but *does*
        # flush the pending block head -- keep the side effect.
        return self._emit_op(Op.RAWSTMT, (), (), pure=False, movable=True,
                             effect=Effect.NONE, text='')

    def Emptyline(self) -> Stmt:
        return self._emit_op(Op.RAWSTMT, (), (), pure=False, movable=True,
                             effect=Effect.NONE, text='',
                             attrs=(('bare_newline', True),))

    def access_stmt(self, text: str, base: Any, kind: Effect,
                    args: Sequence[Operand] = (), movable: bool = True,
                    fmt: bool = False) -> Stmt:
        """Raw statement text whose memory effect is *known*.

        What a memory access needs is not that the text disappears -- vendor
        intrinsics and inline assembly will always want text -- but that it is
        not opaque.  `Effect.UNKNOWN` conflicts with everything and makes the
        alias model a no-op; a declared `Access(kind, space, base)` lets two
        accesses to different symbols be seen as independent.

        `args` carries the value operands the text mentions (the address, in
        practice) so the dependency is visible and a pass cannot lift the
        statement above the computation it reads.
        """
        space = self._space_of(base)
        # `fmt`: the text carries `{0}`.. placeholders that the emitter fills
        # in.  Baking a value's *name* into the text at build time would defeat
        # the emitter's decision to inline it -- the name would be gone.
        return self._emit_op(Op.RAWSTMT, (), tuple(args),
                             pure=False, movable=movable, effect=kind,
                             accesses=(Access(kind, space,
                                              self.alias_root(base)),),
                             text=text,
                             attrs=(('fmt', True),) if fmt else ())

    def touches(self, accesses: Sequence[Access],
                through: Any = None) -> Stmt:
        """A statement that emits nothing and touches `accesses`.

        For what the statements around it reach through a name the IR does
        not follow: a merged run's reads through the pointer its counter
        selects name the stand-in, so what they reach -- the members -- is
        said here, once a trip (`ptr_manip.DeclareOperandTable`).  An
        analysis keyed by buffer then sees the members where the loop uses
        them: the allocator keeps a member in shared memory live across the
        loop, and the barrier placement orders the loop after what wrote one.

        ``through`` is what the statements it speaks for name instead: the
        base their accesses are recorded against.  A pass may make one of
        them again where this statement does not stand, and is told by it
        what the copy reaches (`barriers._Runs`).

        Its effect is what it touches and nothing else, so it stops only
        what conflicts with that.  Pinned: what it says is true of where it
        stands.
        """
        accesses = tuple(accesses)
        kind = Effect.NONE
        for a in accesses:
            kind |= a.kind
        return self._emit_op(Op.RAWSTMT, (), (), pure=False, movable=False,
                             effect=kind, accesses=accesses, text='',
                             attrs=(() if through is None
                                    else (('through', through),)))

    def decl_expr(self, decl: str, text: str, type_, base: Any, *,
                  kind: Effect = Effect.READ, space: Optional[MemSpace] = None,
                  args: Sequence[Operand] = (), hint: str = 'ptr',
                  extern: str = None, alias_root: Any = None,
                  quals: Tuple = (),
                  layout: Optional[RegisterLayout] = None,
                  attrs: Tuple = (),
                  also: Sequence[Tuple[Effect, Any]] = (),
                  uniform=None) -> Value:
        """A declaration whose declarator is text too, not only its right side.

        `load_expr` renders `{ctype} {name} = {text};`, which is enough while
        the thing being declared is a scalar.  A pointer binding is not: it
        reads `const float *const __restrict__ p`, or on the AMD pointer-based
        path `auto p` with the type inside a cast on the right.  Rendering
        that from a `type_` would mean teaching the emitter a declarator
        grammar for one caller.

        So the declarator stays text and the *result* becomes a value, which
        is the half that matters: consumers can address the buffer instead of
        interpolating its name, and the def-use edge exists, so a scheduler
        knows the binding cannot sink below a read through it.

        `quals` are the promises the declarator text makes that the type does
        not carry -- `__restrict__`, in practice.  Stated as well as spelled,
        because a pass that clones this computation drops `decl` (a declarator
        with a name in it would be a redefinition) and renders the copy from
        the type instead: without them the clone is a plain pointer and the
        promise is quietly gone.

        `alias_root` is not optional bookkeeping.  `may_alias` treats two
        distinct bases as never aliasing, so a view that claimed its own
        identity would let a write through the underlying buffer reorder past
        a read through the window.  The root is what the accesses are recorded
        against, so a window is the buffer it is a window into.

        `attrs` are facts about the declaration a pass may need and the text
        does not say -- that a pointer binding reads its element's pointer
        out of an array, say (`ptr_manip.GetElementPtr`).

        The threads agree on the value as far as they do on `args`.  Where
        the text itself reads what differs between them, `uniform` says how
        far they do (`_stated`).
        """
        # `layout` where the caller knows how the value is spread over the
        # lanes.  A declaration that stays a declaration does not need one,
        # its text says it; a value the loop carries does -- the loop declares
        # its iteration arguments from type and layout, and the ESIMD lowering
        # has no type for a value without one.
        v = self.value(type_, hint=hint, quals=quals, layout=layout,
                       uniform=_stated(uniform, _join(args), hint))
        if base is None:
            # Pure text with no memory behind it: the lookahead bindings are
            # index arithmetic over the induction variable and the grid shape,
            # and they read nothing.  Declaring an access with no base would
            # say the opposite -- `base=None` conflicts with everything in its
            # space -- so a computation that may move anywhere would pin the
            # body it sits in.
            if extern is None:
                raise IRError('decl_expr needs `extern`; see below')
            # Where the caller states the text reads memory -- a flag word,
            # read out of the array the launch is handed -- that is kept
            # beside the statement, which stays pure (nothing this kernel
            # writes), for what orders the launch against the grid before it
            # (`pir.griddep`).
            stated = ((('text_reads', space),)
                      if space is not None and kind & Effect.READ else ())
            self._emit_op(Op.RAWEXPR, (v,), tuple(args), pure=True,
                          movable=True, effect=Effect.NONE, accesses=(),
                          text=text,
                          attrs=(('decl', decl), ('extern', extern),
                                 ('escapes', True)) + tuple(attrs) + stated)
            return v
        if extern is None:
            raise IRError(
                'decl_expr needs `extern`: the declarator is caller text and '
                'has to spell the same name the emitter binds, and the caller '
                'cannot know that name otherwise. Passing a declarator with a '
                'name of its own emits a definition of one variable and a use '
                'of another, which compiles only when some other statement '
                'happens to have defined the second.')
        root = base if alias_root is None else alias_root
        self._view_root[v.id] = root
        extra = tuple(attrs)
        attrs = (('decl', decl), ('escapes', True))
        if extern is not None:
            attrs = attrs + (('extern', extern),)
        # `also`: further bases the statement may reach, each with its own
        # effect.  A binding that picks its base out of a table reaches
        # whichever member the counter names, and nothing downstream can see
        # which -- declaring them here keeps them occupied for as long as the
        # binding is live, on the statement that is already there rather than
        # on an empty one beside it, which the scheduler would have to be
        # told not to move.
        accesses = (Access(kind, self._space_of(base) if space is None
                           else space, root),)
        for other_kind, other in also:
            # The base as given, not through `alias_root`: these are buffer
            # values, and both the allocator and the layout check key them
            # on the `Op.ALLOC` that made them.  Mapped to a view root they
            # would match nothing and the access would say nothing.
            accesses += (Access(other_kind, self._space_of(other), other),)
        effect = kind
        for other_kind, _ in also:
            effect |= other_kind
        self._emit_op(Op.RAWEXPR, (v,), tuple(args), pure=False, movable=True,
                      effect=effect, accesses=accesses,
                      text=text, attrs=attrs + extra)
        return v

    def _unstacked(self, base: Any, indices: Tuple[Operand, ...]):
        """An access to an element of a stacked operand, as the access through
        that element's pointer (`StackedAddress`); any other as it is."""
        if not any(isinstance(i, StackedAddress) for i in indices):
            return base, indices
        if len(indices) != 1 or not hasattr(base, 'stacked_binding'):
            raise IRError(f'{base}: an element of a stack is addressed by one '
                          f'index into its operand, not {indices}')
        at = indices[0]
        return base.stacked_binding(self, at.element), (at.address,)

    def _read_alike(self, base: Any, space: MemSpace, at: Sequence[Operand],
                    layout: Optional[RegisterLayout]) -> Uniformity:
        """How far the threads agree on what they read at `at` of `base`: as
        far as on the address, which is each element's own where the operand
        is; and of registers, which every lane has for itself, no further than
        `layout` says, whatever the address."""
        bound = base.pir_buffer(self) if hasattr(base, 'pir_buffer') else base
        level = _join((bound, *at))
        return (min(level, _own(layout)) if space is MemSpace.REGISTER
                else level)

    def _global_binding(self, base: Any) -> Any:
        """The pointer this body bound for `base`, where `base` is an operand
        in global memory and the binding is a value of this body; `base`
        otherwise.

        A read through the binding names it as an operand, so the read is a
        use of it: a pass that moves the read to another element substitutes
        the binding for the other element's, where a read naming the operand
        would keep the element it was built for.  One index only, because the
        binding is typed as a run of elements and the operand by its view: an
        address in several indices is spelled from the view.
        """
        if isinstance(base, Value) or not hasattr(base, 'pir_buffer'):
            return base
        bound = base.pir_buffer(self)
        if (isinstance(bound, Value) and isinstance(bound.type, BufferType)
                and bound.type.space is MemSpace.GLOBAL):
            return bound
        return base

    def alias_root(self, base: Any) -> Any:
        """The buffer an operand's accesses should be recorded against.

        A symbol and the value that stands for it *in this body* are one
        buffer, so they have to reach the access model as one object.
        Otherwise the structured path (`load`/`store`) would record against
        the value, the text path (`load_expr`/`access_stmt`) against the
        symbol, and since `may_alias` compares bases with `is`, a write
        through one would be invisible to a read through the other and
        `load_cse` could reuse a load across it.

        `pir_buffer` returns `None` for a value belonging to another body,
        which is the wanted answer there: in that body the symbol is the only
        identity, and every path uses it.
        """
        buf = base.pir_buffer(self) if hasattr(base, 'pir_buffer') else None
        if buf is not None:
            base = buf
        # `seen` bounds the walk: `_view_root` is built one entry at a time by
        # `decl_expr` and a cycle would be a defect, not something to hang on.
        seen = set()
        vid = getattr(base, 'id', None)
        while vid is not None and vid in self._view_root and vid not in seen:
            seen.add(vid)
            base = self._view_root[vid]
            vid = getattr(base, 'id', None)
        return base

    def load_expr(self, text: str, type_, base: Any, *,
                  kind: Effect = Effect.READ, space: Optional[MemSpace] = None,
                  args: Sequence[Operand] = (), hint: str = 'ld',
                  layout: Optional[RegisterLayout] = None) -> Value:
        """A declaration whose right-hand side is text, but whose result is a
        real SSA value.

        The access itself may stay a vendor-specific string, while everything
        that consumes it is structured.

        ``layout`` is how the loaded value ends up spread over the lanes, when
        the caller can say.  A load is where a distribution *enters* the IR:
        every later layout is derived from one of these or from an explicit
        relayout, so leaving them untracked leaves the whole chain untracked.
        """
        # Which element a lane reads stands in the text, so that nothing but
        # the layout tells.
        space = self._space_of(base) if space is None else space
        v = self.value(type_, hint=hint, layout=layout,
                       uniform=min(self._read_alike(base, space, args, layout),
                                   _own(layout)))
        self._emit_op(Op.RAWEXPR, (v,), tuple(args), pure=False, movable=True,
                      effect=kind,
                      accesses=(Access(kind, space, self.alias_root(base)),),
                      text=text)
        return v

    def pack(self, type_, *parts: Operand, hint: str = 'pk') -> Value:
        """Aggregate initialization: ``VecTy v{a, b};``.

        The vendor path builds a short vector to hand a pair of accumulators
        to one cross-lane instruction.  As raw text the elements would be
        names baked into a string; here they are operands, so the loads that
        produce them are reachable from this statement.
        """
        v = self.value(type_, hint=hint, uniform=_join(parts),
                       layout=join_layout(parts))
        self._emit_op(Op.PACK, (v,), tuple(parts), pure=True)
        return v

    def extract(self, vec: Value, lane: int, type_=None,
                hint: str = 'el', materialize: bool = False) -> Value:
        """``v[i]`` on a packed vector -- the inverse of :meth:`pack`.

        An element of the vector's own type unless `type_` says otherwise.
        The kernel's type in its place narrowed every double a kernel reading
        floats took out of a vector: the double operator of SeisSol's
        `toCanonical` in single precision went into its product as floats,
        one `float v_p = vec[0]` per element.

        `materialize` keeps the element in a variable of its own, as
        :meth:`call`'s does: read on every lane where it stands, not where
        its one consumer is -- which a select is not, spelled inline
        (`GlbToRegLoader._block_loops`)."""
        if type_ is None:
            base = getattr(getattr(vec, 'type', None), 'base', None)
            type_ = ScalarType(base if base is not None else self._fptype)
        v = self.value(type_, hint=hint, uniform=_join((vec,)),
                       layout=vec.layout)
        attrs = (('lane', lane),)
        if materialize:
            attrs += (('no_inline', True),)
        self._emit_op(Op.EXTRACT, (v,), (vec,), pure=True, attrs=attrs)
        return v

    def splat(self, value, type_, layout: Optional[RegisterLayout] = None,
              hint: str = 'splat') -> Value:
        """`value` in every element of a vector of `type_` spread over the
        lanes as `layout` says: a constant, which the emitter spells as the
        vector it is where a bare number would not do -- a `simd` under the
        explicit vector, a `VectorT` under SPMD.  Not shared like `const`,
        whose constants are the lanes' one number."""
        v = self.value(type_, hint=hint, layout=layout)
        self._emit_op(Op.CONST, (v,), (), attrs=(('value', value),))
        return v

    def slice_(self, vec: Value, offset: int, type_, layout=None,
               hint: str = 'part') -> Value:
        """The elements of `vec` from `offset` on, as many as `type_` and
        `layout` span (`Op.SLICE`)."""
        v = self.value(type_, hint=hint, uniform=_join((vec,)),
                       layout=layout)
        self._emit_op(Op.SLICE, (v,), (vec, offset), pure=True)
        return v

    def insert(self, vec: Value, part: Operand, offset: int,
               hint: str = 'with') -> Value:
        """`vec` with its elements from `offset` on replaced by `part`
        (`Op.INSERT`): a new value, as wide as `vec`."""
        v = self.value(vec.type, hint=hint, uniform=_join((vec, part)),
                       layout=vec.layout)
        self._emit_op(Op.INSERT, (v,), (vec, part, offset), pure=True)
        return v

    def accumulate(self, target: Value, value: Operand) -> Stmt:
        """``target += value;`` on a declared register.

        Structured for the same reason :meth:`call_stmt` is: an accumulator is
        mutated in place, so it is not an SSA producer, but the mutation can
        still declare *which* register it touches instead of being an opaque
        write.  `value` goes in as an operand, so the computation it comes
        from cannot be reordered past this statement.
        """
        self.pin(target)
        return self._emit_op(Op.ACCUM, (), (target, value), pure=False,
                             movable=False, effect=Effect.WRITE,
                             accesses=(Access(Effect.READ | Effect.WRITE,
                                              MemSpace.REGISTER,
                                              base=target),))

    def Comment(self, text: str) -> Stmt:
        return self._emit_op(Op.RAWSTMT, (), (), pure=False, movable=True,
                             effect=Effect.NONE, text=f'// {text}')

    def Pragma(self, name: str) -> Stmt:
        return self.__call__(f'#pragma {name}')

    def Expression(self, expression) -> Stmt:
        return self.__call__(f'{expression};')

    def Block(self, text: str = '') -> '_RawBlock':
        return _RawBlock(self, text)

    def Scope(self) -> '_RawBlock':
        return _RawBlock(self, '')

    def AnonymousScope(self) -> '_RawBlock':
        return _RawBlock(self, '')

    def If(self, expression, uniform: Optional[Uniformity] = None,
           guard: Optional[str] = None) -> '_RawBlock':
        """`if (expression)` around a region.  `guard` says what the guard is
        where a pass may want to know: `'element'` for an element's mask
        (`elementmask`), as the `if` of the batch loop says it."""
        return _RawBlock(self, f'if ({expression})', uniform=uniform,
                         guard=guard)

    def For(self, argument, unroll=False,
            uniform: Optional[Uniformity] = None,
            batch: bool = False) -> '_RawBlock':
        """A loop whose head is text.  `batch` says it is the traversal of
        the batch -- the block's group spelled as text (`BatchLoop`) -- which
        the passes that place something ahead of that loop look for
        (`shards.shard_loads`)."""
        return _RawBlock(self, f'{_unroll_pragma(unroll)}for ({argument})',
                         uniform=uniform, batch=batch)

    def While(self, argument) -> '_RawBlock':
        return _RawBlock(self, f'while ({argument})')

    # -- result ------------------------------------------------------------ #

    def finish(self) -> Tuple[Stmt, ...]:
        if len(self._stack) != 1:
            raise IRError(f'{len(self._stack) - 1} scope(s) left open')
        self._check_whole(self._stack[0])
        body = tuple(self._prologue) + tuple(self._stack[0].body)
        if self._named:
            # The named barriers the roles and rings took (PVC, ESIMD),
            # set up ahead of everything (`engines.named_barriers`).
            body = (engines.named_barriers(self._named),) + body
        self._check_swizzles_are_total(body)
        return body

    def _check_swizzles_are_total(self, body: Tuple[Stmt, ...]) -> None:
        """No access to a swizzled buffer may bypass `load` and `store`.

        Whether the buffer is `extern` is not the same question: `extern` is
        about the *name* escaping, and what matters is whether an *access*
        does.  A buffer whose name the macro layer owns is fine as long as
        every read and write of it goes through the two methods that apply the
        permutation.

        Asked here, over the finished body, because that is the first point at
        which the answer is knowable -- the buffer is allocated long before its
        accesses are emitted.  The failure it prevents is the bad kind: a
        permutation applied to some accesses and not others is a store and a
        load that disagree about where an element lives, which is a wrong
        kernel and not a slow one.
        """
        swizzled = {}
        for stmt in walk_stmts(body):
            if stmt.op != Op.ALLOC:
                continue
            for t in stmt.target:
                if getattr(t.type, 'swizzle', None) is None:
                    continue
                swizzled[str(t)] = t
                # Also the name the macro layer gave it, which is what raw
                # text spells.  Checking only the value's own identifier would
                # let an unpermuted `memcpy_async` into a swizzled window past
                # this: it writes `s0[...]`, not `v12_s0[...]`.
                #
                # Only half a guard even so, and worth saying plainly: the
                # copy is emitted by a *different* instruction's body, which
                # is what `extern` is for, so a check over one body cannot see
                # it.  The loader declines the swizzle in that case instead;
                # this catches the same mistake made locally.
                extern = stmt.attr('extern')
                if extern:
                    swizzled[str(extern)] = t
        if not swizzled:
            return
        for stmt in walk_stmts(body):
            text = stmt.text
            if not text or text.strip().startswith('//'):
                # A comment naming the buffer describes it, it does not access
                # it.
                continue
            for name, v in swizzled.items():
                if _names_in(text, name):
                    raise IRError(
                        f'{name} is swizzled but is named in raw text: '
                        f'{text.strip()[:70]!r}. The permutation is applied by '
                        f'load and store; an access that goes around them '
                        f'reads a different element than the one that wrote '
                        f'it. Convert that access, or drop the swizzle.')

    def dump(self) -> str:
        return dump(tuple(self._stack[0].body))


class _Speculation:
    def __init__(self):
        self.discarded = False

    def discard(self):
        self.discarded = True


class _RawBlock:
    """The ``Writer.Block`` equivalent: an opaque head plus a region.

    ``uniform`` is how far entering the region is agreed across threads, for
    a head the IR cannot read and the caller can: a traversal spelled as text
    says so, and a barrier inside it is then as legal as inside the same loop
    built as IR (`passes._entry_uniformity`).  Unsaid, a raw block is entered
    per lane.
    """

    def __init__(self, builder: IRBuilder, text: str, pragma: Optional[str] = None,
                 uniform: Optional[Uniformity] = None,
                 guard: Optional[str] = None, batch: bool = False):
        self.builder = builder
        self.text = text
        self.pragma = pragma
        self.uniform = uniform
        self.guard = guard
        self.batch = batch

    def __enter__(self):
        # A head that iterates makes the region a loop's body (`_Scope.loop`).
        self.builder.push(kind='rawblock', loop=_LOOP_HEAD.match(
            self.text.lstrip()) is not None)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = self.builder.pop(check=exc_type is None)
        if exc_type is not None:
            return False
        attrs = (('pragma', self.pragma),) if self.pragma else ()
        if self.uniform is not None:
            attrs = attrs + (('uniform', self.uniform),)
        if self.guard is not None:
            attrs = attrs + (('guard', self.guard),)
        if self.batch:
            attrs = attrs + (('batch', True),)
        self.builder.emit(Stmt(op=Op.RAWBLOCK, regions=(region,), text=self.text,
                               pure=False, movable=False, effect=Effect.NONE,
                               attrs=attrs))
        return False

    def __call__(self, line: str):
        return self.builder(line)


class _ForHandle:
    def __init__(self, builder, lo, hi, step, inits, types, unroll, hint,
                 extern=None, next_index=None, peel_index=None,
                 uniform=Uniformity.GRID, index_type=None, rolled=False,
                 flag_word=None, lane_anchor=False, carried=None):
        if len(inits) != len(types):
            raise IRError('for_: one result type per init value required')
        self._extern = extern
        self._rolled = rolled
        self._flag_word = flag_word
        self._lane_anchor = lane_anchor
        # What this loop calls the *next* element.  A clamped successor index
        # is a property of the traversal, which the loop knows and the IR does
        # not, so `wrap.wrap_loads` reads it here rather than deriving it.
        self._next_index = next_index
        # ... and what it calls the *first* element, for the same reason.  `lo`
        # is where the traversal starts, which is not the same as an element
        # that exists: a row whose start is past the end never enters the loop,
        # so nothing in the body notices.  A peel runs before the guard and
        # does notice.
        self._peel_index = peel_index
        # The element the body is on, where it is not the induction value: a
        # loop over groups of rows binds each row's element in its body.  Set
        # by the traversal while the body is built, as `_next_index` is.
        self._element_index = None
        self.builder = builder
        self._args = (lo, hi, step) + inits
        self._types = types
        self._unroll = unroll
        self._carried = (Uniformity.GRID if carried is None
                         else _as_uniformity(carried))
        if _as_uniformity(uniform) <= Uniformity.LANE:
            # The lanes count from starts of their own, so the induction is
            # no more known than the lane's index it starts at -- not the
            # replicated counter `index` makes of it.
            self.induction = builder.value(
                INDEX if index_type is None else index_type, hint=hint,
                uniform=uniform)
        else:
            self.induction = builder.index(hint=hint, uniform=uniform,
                                           type_=index_type)
        # A loop-carried value is distributed exactly like the init it starts
        # from -- the back edge cannot change how a value is spread across the
        # lanes, only what it holds.  Left untracked, an accumulator would be
        # a hole in the middle of an otherwise fully tracked body.
        if all(isinstance(x, Integral) for x in (lo, hi, step)):
            builder.counted[self.induction.id] = range(lo, hi, step)
        self.iter_args = tuple(
            builder.value(t, hint=f'acc{i}',
                          uniform=min(self._carried, _join((init,))),
                          layout=self._layout(init))
            for i, (t, init) in enumerate(zip(types, inits)))
        self.results: Tuple[Value, ...] = ()
        # a token carried through the loop keeps the accesses of its copy
        for arg, init in zip(self.iter_args, inits):
            if isinstance(arg.type, TokenType) and isinstance(init, Value):
                acc = builder._token_accesses.get(init.id)
                if acc is not None:
                    builder._token_accesses[arg.id] = acc
                builder._token_results[arg.id] = builder._token_results.get(init.id, ())
                builder._token_uniform[arg.id] = builder._token_uniform.get(init.id, True)

    def _layout(self, value: Operand) -> Optional[RegisterLayout]:
        """How what the loop carries is spread over the lanes, going by
        `value`: what it starts at, or what a trip yields.  Nothing is known
        where that is the same in every lane and what is carried is not."""
        layout = value.layout if isinstance(value, Value) else None
        if (layout is not None and not layout.is_distributed
                and self._carried <= Uniformity.LANE):
            return None
        return layout

    def __enter__(self) -> '_ForHandle':
        self.builder.push((self.induction,) + self.iter_args, kind='for',
                          loop=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = self.builder.pop(check=exc_type is None)
        if exc_type is not None:
            return False
        # Same argument on the way out: a result is the last value the body
        # yielded, and yielding does not redistribute.
        self.results = tuple(
            self.builder.value(t, hint=f'res{i}', uniform=self._carried,
                               layout=(self._layout(region.yielded[i])
                                       if i < len(region.yielded) else None))
            for i, t in enumerate(self._types))
        for res, y in zip(self.results, region.yielded):
            if isinstance(res.type, TokenType) and isinstance(y, Value):
                acc = self.builder._token_accesses.get(y.id)
                if acc is not None:
                    self.builder._token_accesses[res.id] = acc
                b = self.builder
                b._token_results[res.id] = b._token_results.get(y.id, ())
                b._token_uniform[res.id] = b._token_uniform.get(y.id, True)
        # A count is kept as the count; anything else truthy as `True`.
        unroll = (self._unroll if isinstance(self._unroll, int)
                  and not isinstance(self._unroll, bool) else bool(self._unroll))
        attrs = (('unroll', unroll),) if unroll else ()
        if self._extern is not None:
            attrs = attrs + (('extern', self._extern),)
        if self._next_index is not None:
            attrs = attrs + (('next', self._next_index),)
        if self._peel_index is not None:
            attrs = attrs + (('first', self._peel_index),)
        if self._element_index is not None:
            attrs = attrs + (('element', self._element_index),)
        if self._rolled:
            attrs = attrs + (('rolled', True),)
        if self._flag_word is not None:
            attrs = attrs + (('flag_word', self._flag_word),)
        if self._lane_anchor:
            attrs = attrs + (('lane_anchor', True),)
        loop = Stmt(op=Op.FOR, target=self.results, args=self._args,
                    regions=(region,), pure=False, movable=False, attrs=attrs)
        if self.results:
            from .passes import settle
            settle(loop)
        self.builder.emit(loop)
        return False

    def yield_(self, *values: Operand):
        """Yield the loop-carried values, and settle their distribution.

        An `iter_arg` takes its layout from the `init` it starts at, which is
        right whenever the init has one.  A reduction's does not: it starts at
        the operator's neutral element, a bare literal, and the accumulator
        only becomes lane-distributed once the body combines it with something
        that is.

        So the arg adopts the yielded value's layout when it has none of its
        own.  The two are the same distribution by construction -- an
        `iter_arg` and what is yielded back into it are one value seen at the
        two ends of the back edge, and a loop whose carried value changed
        distribution between them would not be expressible at all.  Not that
        of a value that is the same in every lane where the init is not.

        Patched rather than passed in, because the yield is the first moment
        it is known: the body has to be built to find out what the
        accumulation produces, and the arg is what the body was built against.
        """
        for arg, val in zip(self.iter_args, values):
            layout = self._layout(val)
            if arg.layout is None and layout is not None and (
                    layout.is_distributed or lanes_agree(arg)):
                object.__setattr__(arg, 'layout', layout)
                if val.uniformity < arg.uniformity:
                    object.__setattr__(arg, 'uniformity', val.uniformity)
        return self.builder.yield_(*values)

    @property
    def result(self) -> Value:
        return self.results[0]


class _WhileHandle:
    """The queried loop.  Its induction is bound to a value the body produces.

    That is the whole difference from :class:`_ForHandle`, and it is why the
    handle exists rather than a flag on the other one: a counted loop's
    successor is arithmetic the builder can write down at construction time,
    and this one's is a statement that has not been emitted yet when the
    region opens.  Everything else -- the region argument, the assignment at
    the back edge, the `extern` name the macro layer owns -- is the same
    machinery an `iter_arg` already uses.
    """

    def __init__(self, builder, init, hint, extern=None,
                 uniform=Uniformity.GRID, index_type=None, most=1):
        self.builder = builder
        self._init = init
        self._extern = extern
        self._most = most
        # A loop that each lane leaves for itself leaves it with a number of
        # its own.
        self.induction = builder.value(
            INDEX if index_type is None else index_type, hint=hint,
            uniform=uniform,
            layout=None if uniform is Uniformity.LANE else SCALAR_LAYOUT)
        # What a pass that issues work for the next element reads off the
        # loop, as off `_ForHandle`: the element after this one, set by the
        # traversal where its body knows it (`next`); the first element,
        # bound ahead of the loop (`first`); how an element's flag is read
        # (`flag_word`).
        self._next_index = None
        self._peel_index = None
        self._flag_word = None

    def __enter__(self) -> '_WhileHandle':
        self.builder.push((self.induction,), kind='while', loop=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = self.builder.pop(check=exc_type is None)
        if exc_type is not None:
            return False
        attrs = ()
        if self._extern is not None:
            attrs = attrs + (('extern', self._extern),)
        if self._most > 1:
            attrs = attrs + (('most', self._most),)
        if self._next_index is not None:
            attrs = attrs + (('next', self._next_index),)
        if self._peel_index is not None:
            attrs = attrs + (('first', self._peel_index),)
        if self._flag_word is not None:
            attrs = attrs + (('flag_word', self._flag_word),)
        self.builder.emit(Stmt(op=Op.WHILE, args=(self._init,),
                               regions=(region,), pure=False, movable=False,
                               attrs=attrs))
        return False

    def exit_when(self, cond: Operand) -> Stmt:
        """Leave the loop where `cond` holds.

        A statement rather than a property of the loop, because that is what
        it is: it sits at the point in the body where the answer is known, and
        the code before it has already run when it fires.  How far the loop's
        trip count agrees across threads is read off these conditions, so a
        loop that leaves on a lane-varying answer says so by construction.
        """
        return self.builder.emit(Stmt(op=Op.EXIT, args=(cond,), pure=False,
                                      movable=False))

    def yield_(self, value: Operand):
        """Carry `value` across the back edge as the next induction value."""
        return self.builder.yield_(value)


class _RolesHandle:
    """The two regions of `IRBuilder.roles`, each with its role current."""

    def __init__(self, builder, cond, roles):
        self.builder = builder
        self.cond = cond
        self.roles = tuple(roles)
        self._regions: List[Optional[Region]] = [None, None]

    def __str__(self) -> str:
        return split_into(self.roles)

    @contextmanager
    def _region(self, i):
        self.builder.push(kind='if')
        self.builder._roles.append(self.roles[i])
        try:
            yield self
        finally:
            self.builder._roles.pop()
        self._regions[i] = self.builder.pop()

    @contextmanager
    def then(self):
        with self._region(0):
            yield self
        self.builder.waits(self, f'the role {self.roles[1].name}')

    @contextmanager
    def otherwise(self):
        if self._regions[0] is None:
            raise IRError(f'{self}: the second one built ahead of the first')
        with self._region(1):
            yield self
        self.builder.waits(self, None)
        self.builder.emit(Stmt(op=Op.IF, args=(self.cond,),
                               regions=tuple(self._regions),
                               pure=False, movable=False,
                               attrs=(('roles', self.roles),)))


class _IfHandle:
    def __init__(self, builder, cond, types, attrs=(), layouts=None,
                 uniform=None):
        self.builder = builder
        self.cond = cond
        self._types = types
        self._attrs = tuple(attrs)
        self._uniform = uniform
        self._layouts = tuple(layouts) if layouts is not None else None
        self._then: Optional[Region] = None
        self._else: Optional[Region] = None
        self.results: Tuple[Value, ...] = ()

    def __str__(self) -> str:
        return f'a branch on {self.cond!r}'

    # `with builder.if_(cond):` -- guard, no results
    def __enter__(self) -> '_IfHandle':
        if self._types:
            raise IRError('if_else: use .then()/.otherwise(), not `with`')
        self.builder.push(kind='if')
        return self

    def __exit__(self, exc_type, exc, tb):
        region = self.builder.pop(check=exc_type is None)
        if exc_type is not None:
            return False
        self.builder.emit(Stmt(op=Op.IF, args=(self.cond,), regions=(region,),
                               pure=False, movable=False, attrs=self._attrs))
        return False

    @contextmanager
    def then(self):
        self.builder.push(kind='if')
        yield self
        self._then = self.builder.pop()
        self.builder.waits(self, 'its second arm')

    @contextmanager
    def otherwise(self):
        if self._then is None:
            raise IRError(f'{self}: the second arm built ahead of the first')
        self.builder.push(kind='if')
        yield self
        self._else = self.builder.pop()
        self.builder.waits(self, None)
        self._finish()

    def yield_(self, *values: Operand):
        return self.builder.yield_(*values)

    def _agreed(self, i: int) -> Uniformity:
        """How far the threads agree on result `i`."""
        return _stated(self._uniform,
                       _join([self.cond] + [r.yielded[i]
                                            for r in (self._then, self._else)
                                            if i < len(r.yielded)]),
                       f'result {i} of a branch')

    def _finish(self):
        self.results = tuple(
            self.builder.value(t, hint=f'sel{i}', uniform=self._agreed(i),
                               layout=(self._layouts[i] if self._layouts
                                       else None))
            for i, t in enumerate(self._types))
        self.builder.emit(Stmt(op=Op.IF, target=self.results, args=(self.cond,),
                               regions=(self._then, self._else), pure=False,
                               movable=False, attrs=self._attrs))

    @property
    def result(self) -> Value:
        return self.results[0]

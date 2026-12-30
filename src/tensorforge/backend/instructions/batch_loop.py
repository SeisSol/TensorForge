# SPDX-FileCopyrightText: 2015 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""The per-element loop, as an instruction with a region.

In the IR rather than as raw text around a body handed in as a closure,
because two things depend on it:

*A prologue can be expressed.*  A pass that issues a transfer one element
ahead peels it for the first element, and with no loop to peel from it would
have to publish the peeled copy through a second list that nothing else
indexes or verifies.  With the loop a construct of the section's body, the
peel is a statement of that body ahead of the loop (`pir.wrap`).

*Barrier legality is representable.*  Whether a barrier inside the loop is
legal depends on the trip count being uniform across the barrier's scope, and
the trip count is a property of the traversal strategy.  ``uniform_scope``
states it, so ``verify`` can check it instead of the invariant living in a
comment.
"""

from contextlib import contextmanager
from enum import Enum
from typing import List, NamedTuple, Optional, Tuple

from tensorforge.common.basic_types import FlagMode, GeneralLexicon
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError

from tensorforge.backend import elementmask
from tensorforge.backend.pir.core import Uniformity
from tensorforge.plan import stacking
from .abstract_instruction import AbstractInstruction
from .memory import element_blocks


def _loop_body_fence(writer, text: str) -> None:
    """The fence at the head of a loop body that the compiler hoists no load
    across (`Lexic.loop_body_fence`, which says whether the target needs one
    and what it was spelled as).  A fence of the schedule to the IR
    (`engines.FenceKind`), which the target writes as the same scheduling
    barrier; the text, to a writer of text."""
    if hasattr(writer, 'fence'):
        from tensorforge.backend.pir.engines import FenceKind
        writer.fence(FenceKind.SCHEDULE)
    else:
        writer(text)


class LoopMode(Enum):
    """How the next element is obtained."""

    SINGLE = 'single'          # one element per block, no loop
    PERSISTENT = 'persistent'  # grid-stride loop
    LAUNCHCTRL = 'launchctrl'  # hardware work queue (Blackwell cluster launch)


class Trip(Enum):
    """What one trip of the loop hands the block."""

    #: An element a multiplication: each row of the block its own, the rows
    #: of a group driven together where the thread-block policy asks for it
    #: (`BatchLoop._grouped`).
    ELEMENT = 'element'
    #: A group of E consecutive elements for the whole block, the
    #: multi-element layout's (`plan.element_group`): one
    #: multiplication an element, all of them on every trip together, and
    #: the block's barriers legal in the body.  The group traversal is the
    #: body's need here and not the policy's choice, so a loop that cannot
    #: take it -- a work queue handing out elements, a stack of them, a
    #: block of more than the group -- is an error rather than a per-row
    #: loop.
    ELEMENT_GROUP = 'element_group'
    #: The same group on the lanes of a warp instead, the multi-element
    #: layout's lanes form (`element_group.Lanes`): a lane an element, and
    #: every warp of the block takes all E of them, each its share of the
    #: work.  The group starts at `E * blockIdx.x`; what a loop cannot take
    #: is what `ELEMENT_GROUP` cannot.
    LANE_GROUP = 'lane_group'


#: The keys under which an element-group loop publishes its group's first
#: element and the mask of any element of the group (`batch_indices`).
GROUP_KEY = 'group'
MASK_KEY = 'element_active'
#: And the group its next trip takes, where the loop strides on to it: a
#: function of the body's writer, called by what wants it (`_group_ahead`).
AHEAD_KEY = 'group_ahead'
#: What a scheduled traversal of the high-order tile publishes besides
#: (`TileSchedule`): the block's count of its trips, 0 on -- no longer the
#: group's distance from the block's first -- and the schedule, whose
#: fetcher the body's input warp is.
TRIPS_KEY = 'trips'
SCHEDULE_KEY = 'schedule'


class TileSchedule:
    """The high-order tile's tiles by cluster launch control
    (`element_group.TileRows.schedule`, the hand-written kernels' tsched.h,
    SCHED 2): a block a tile at most, its first its own, `blockIdx.x`.  At
    the head of each trip the fetcher -- lane 0 of the warp that stages the
    inputs -- claims the tile after it (`claim`: one try_cancel, which cancels
    a block of the launch not yet started and answers its id, completing on
    the mbarrier of the 1-slot ring `claims`); once the trip's inputs are
    staged it takes the answer, -1 where no block was left, and publishes it
    through `ring`, two slots of the block's ids, round `n` trip `n + 1`'s
    (`publish`); every warp of the block takes it at the foot of the trip
    (`take`), and -1 ends every warp's loop on the same trip.

    One kernel for either grid the launcher gives (`clc`, `auto`): where it
    gave the block fewer blocks than tiles, below two waves of the device
    under `auto`, no claim is made and the fetcher publishes the static
    stride's next tile, `gridDim.x` on."""

    def __init__(self, builder, lexic, elements: int, count, warps: int):
        from tensorforge.backend.pir.core import (BOOL, INDEX, SIZE, MemSpace,
                                                  Uniformity)
        from tensorforge.common.basic_types import Datatype
        b = builder
        leader = 'threadIdx.x == 0 && threadIdx.y == 0'
        self.elements = elements
        self.ring = b.mbarrier_ring('tq', 2, full=1, empty=warps,
                                    leader=leader,
                                    arena=GeneralLexicon.TOTAL_SHR_MEM)
        self.claims = b.mbarrier_ring('tc', 1, full=1, empty=1,
                                      leader=leader,
                                      arena=GeneralLexicon.TOTAL_SHR_MEM)
        if self.ring is None or self.claims is None:
            raise InternalError('the tile\'s schedule in a body without an '
                                'arena for its mbarriers')
        # The ring's slots, which its barriers hand over: no barrier of the
        # block's stands in for them (`barriers.handed_buffers`).
        self.ids = b.alloc(Datatype.I32, (2,), MemSpace.SHARED, hint='tq',
                           arena=GeneralLexicon.TOTAL_SHR_MEM,
                           lifetime='body', handed=True)
        # The claim's 16-byte answer, on sixteen bytes: the fetcher's alone,
        # its write the claim's, its read behind the claim's barrier.
        self.response = b.alloc(Datatype.F32, (4,), MemSpace.SHARED,
                                hint='tc', place_align=4,
                                arena=GeneralLexicon.TOTAL_SHR_MEM,
                                lifetime='body', handed=True)
        grid = b.extern_value(lexic.grid_dim_x, SIZE,
                              uniform=Uniformity.GRID, hint='grid')
        self.grid = grid
        self.tiles = b.op('div', SIZE, b.op('add', SIZE, count,
                                            elements - 1, hint='tiles'),
                          elements, hint='tiles')
        # A block a tile: the claims' grid (`clc`, `auto` from two waves on).
        self.claiming = b.op('ge', BOOL, grid, self.tiles, hint='claiming')

    def claim(self, b, issue) -> None:
        """The fetcher's claim of the tile after the trip's, at the head of
        the trip, by the thread `issue` picks: the arrival on the claims'
        mbarrier that announces the answer's sixteen bytes, and the
        try_cancel that completes them (`tensorforge::tileClaim`)."""
        from tensorforge.backend.pir.core import BOOL, Access, Effect, MemSpace
        who = b.op('and', BOOL, issue, self.claiming, hint='claim')
        b.call_stmt('tensorforge::tileClaim', self.response,
                    self.claims.object, who, accesses=(
                        Access(Effect.WRITE, MemSpace.SHARED, self.response),))

    def publish(self, b, trips, tile, issue) -> None:
        """The tile after the trip's -- the claim's answer, or the static
        stride's -- into the ring's round `trips`, by the thread `issue`
        picks, once the readers gave its slot back
        (`tensorforge::tileNext`)."""
        from tensorforge.backend.pir.core import INDEX, SIZE, Access, Effect, \
            MemSpace
        with b.if_(issue):
            nxt = b.call('tensorforge::tileNext', INDEX, self.response,
                         self.claims.object, b.op('rem', SIZE, trips, 2,
                                                  hint='tp'),
                         self.claiming, tile, self.grid, self.tiles,
                         hint='next', pure=False, movable=False,
                         effect=Effect.READ, accesses=(
                             Access(Effect.READ, MemSpace.SHARED,
                                    self.response),),
                         materialize=True)
            slot, parity = b.ring_round(self.ring, trips, hint='tq')
            b.ring_acquire(self.ring, slot, parity, writes=[self.ids])
            b.store(self.ids, nxt, slot)
            b.ring_publish(self.ring, slot, issue)

    def take(self, b, trips, lane0):
        """Every warp's read of the ring's round `trips`, the tile after the
        trip's, at its foot; the warp's lane 0 gives the slot back behind
        the warp's reads.  The block's: every warp reads the same id."""
        from tensorforge.backend.pir.core import INDEX, Participants, \
            Uniformity
        slot, parity = b.ring_round(self.ring, trips, hint='tq')
        b.ring_take(self.ring, slot, parity, reads=[self.ids])
        nxt = b.load(self.ids, slot, type_=INDEX, hint='next',
                     uniform=Uniformity.BLOCK)
        b.barrier(Participants.WAVE)
        b.ring_release(self.ring, slot, lane0)
        return nxt


class _NoPlan(Exception):
    """A region the element blocks do not take (`BatchLoop._element_plan`)."""


class _ElementPlan(NamedTuple):
    """How a region takes element blocks (`BatchLoop._element_plan`): the
    bindings it starts with and the instructions after them; the operands
    the device checks, by name, to their surfaces; the transfers that take
    blocks behind the check, and those that take them in either body
    because the promise covers their operand -- by `id`, to the surface."""
    bindings: list
    rest: list
    checked: dict
    chosen: dict
    unchecked: dict


class BatchLoop(AbstractInstruction):
    def __init__(self,
                 context: Context,
                 section_index: int,
                 mode: LoopMode,
                 start: str,
                 stride: str,
                 region: List[AbstractInstruction],
                 lookahead: int = 2,
                 flags: FlagMode = FlagMode.OPTIONAL,
                 queue_depth: int = 1,
                 group_size: int = 1,
                 narrow_group: bool = False,
                 stack: int = 1,
                 wave_rows: int = 0,
                 count_index: Optional[int] = None,
                 trip: Trip = Trip.ELEMENT,
                 producer_rows: int = 0,
                 lane_map: Optional[Tuple[int, int]] = None,
                 element_rows: Optional[int] = None,
                 schedule: Optional[str] = None):
        super().__init__(context)
        #: The high-order tile's schedule (`element_group.TileRows.
        #: schedule`): `clc` or `auto` traverses the groups by claims
        #: (`TileSchedule`, `_group_loop`), anything else as before.
        self._schedule = schedule if schedule in ('clc', 'auto') else None
        #: What the scheduled loop's trip publishes besides the group
        #: (`TRIPS_KEY`, `SCHEDULE_KEY`); nothing in a counted one.
        self._trip_keys = {}
        self._section_index = section_index
        #: Whose element count and flags this loop runs over: its own
        #: section's, or that of the first section of its cut kernel
        #: (`descriptions.BlockBarrierDescr`).
        self._count_index = (section_index if count_index is None
                             else count_index)
        self._mode = mode
        self._start = start
        self._stride = stride
        self._region = list(region)
        # whether this section has a `flags{i}` parameter, and whether it may
        # be null; `ABSENT` leaves the body unguarded
        self._flags = flags
        # how many elements ahead are bound as batchid1, batchid2, ...; only
        # the strided loop rebinds them per iteration
        self._lookahead = lookahead
        # The element index as a value, while the body is being built.
        self._induction = None
        self._first_lookahead = None
        # The end and the stride of a traversal over parts of the batch
        # (`Generator._parted_traversal`), as values, while the body is built;
        # None for the grid stride over the whole batch.
        self._parted = None
        # `LAUNCHCTRL` only: how many cancel requests are kept in flight.  One
        # is enough to hide the queue's own latency behind the body, because
        # the request for the next element is posted before the current one is
        # computed.  It is *not* enough to prefetch the next element's data:
        # at depth one the next index arrives at the bottom of the iteration,
        # with no body left to overlap a transfer with.  Two is the first
        # depth at which the index is known at the top.
        if mode is LoopMode.LAUNCHCTRL and queue_depth < 1:
            raise InternalError(
                f'the work queue needs at least one request in flight, '
                f'got {queue_depth}')
        self._queue_depth = queue_depth
        # How many multiplications share this loop's block.  Set once the
        # thread-block policy has decided; None until then, and `uniform_scope`
        # answers conservatively while it is.
        self._mults_per_block: Optional[int] = None
        # How many multiplications share a whole number of waves, and so the
        # smallest set a hardware barrier can separate.  `1` disables the group
        # traversal entirely and leaves the emission per row, which is what a
        # rotated section asks for: its start is taken modulo the stride, and a
        # leader's start plus a lane offset is then not the row's own element.
        self._group_size: int = max(1, int(group_size))
        # Whether the group may be narrower than the block.  Asked for by a
        # wave-collective instruction (`convergence_scope`), which needs the
        # rows of one wave in step and nothing of the rest of the block.
        self._narrow_group = bool(narrow_group)
        # How many consecutive elements a trip computes
        # (`Options.stack_elements`): the index is a stack's, and each element
        # of the stack has a mask of its own, bound at the top of the trip
        # (`_stack_actives`).
        self._stack = max(1, int(stack))
        # The lanes of the wave a group fills where each multiplication's row
        # is read as the wave's (`Options.wave_uniform_group_rows`), 0 where
        # the rows are the lanes' own.  The group is the wave then: one
        # multiplication per row of it.
        self._wave_rows = int(wave_rows)
        #: What a trip hands the block (`Trip`).
        self._trip = trip
        #: The block's rows past an element group's, a producer's
        #: (`element_group.ElementGroup.producers`): they take the group's
        #: trips without an element of their own, so the group starts at the
        #: block's first row and the block is the group's elements and them.
        self._producer_rows = int(producer_rows)
        #: The block's rows that are an element's own: the group's, a row an
        #: element, unless the group's layout says otherwise -- none in the
        #: high-order tile's on wgmma (`element_group.rowless`), whose rows
        #: all take the group's trips as a producer's do.
        self._element_rows = (self._group_size if element_rows is None
                              else int(element_rows))
        #: Where the group on the lanes takes several lanes an element
        #: (`Trip.LANE_GROUP`, the slot form's `element_group.SlotMapping`):
        #: `(elements, lanes)` -- each warp its own `elements`, on `lanes`
        #: consecutive lanes each, the lanes past them idle.  None where a
        #: lane is an element and every warp takes all of the group's.
        self._lane_map = (None if lane_map is None
                          else (int(lane_map[0]), int(lane_map[1])))
        if self._lane_map is not None and trip is not Trip.LANE_GROUP:
            raise InternalError(f'a lane map in a loop of {trip.value}: '
                                f'only a group on the lanes has one')
        if producer_rows and trip is not Trip.ELEMENT_GROUP:
            raise InternalError(f'producer rows in a loop of {trip.value}: '
                                f'only an element group has a producer')
        if trip in (Trip.ELEMENT_GROUP, Trip.LANE_GROUP):
            why = ('a work queue hands out elements, not groups'
                   if mode is LoopMode.LAUNCHCTRL else
                   f'a trip of {self._stack} stacked elements is no group'
                   if self._stack != 1 else
                   'a group of one element is no group'
                   if self._group_size < 2 else
                   'the group is the block, not part of it'
                   if self._narrow_group else None)
            if why is not None:
                raise InternalError(f'an element-group loop: {why}')
        self._is_ready = True

    # -- structure ------------------------------------------------------- #

    @property
    def region(self) -> List[AbstractInstruction]:
        return self._region

    def regions(self) -> Tuple[Tuple[AbstractInstruction, ...], ...]:
        return (tuple(self._region),)

    def replace_region(self, index: int,
                       instrs: List[AbstractInstruction]) -> None:
        assert index == 0, f'BatchLoop has one region, not {index + 1}'
        self._region = list(instrs)

    def append(self, instr: AbstractInstruction) -> None:
        self._region.append(instr)

    def set_mults_per_block(self, mults: int) -> None:
        if (self._trip is Trip.ELEMENT_GROUP
                and self._element_rows != self._group_size):
            # Rows none of which is an element's (`element_rows`): the
            # block is its producer rows alone.
            if mults != self._element_rows + self._producer_rows:
                raise InternalError(
                    f'an element group of {self._group_size} on '
                    f'{self._element_rows} rows and {self._producer_rows} '
                    f'producer rows in a block of {mults} multiplications')
            self._mults_per_block = int(mults)
            return
        if (self._trip is Trip.ELEMENT_GROUP
                and mults != self._group_size + self._producer_rows):
            raise InternalError(
                f'an element group of {self._group_size} and '
                f'{self._producer_rows} producer rows in a block of {mults} '
                f'multiplications: the group is the block')
        self._mults_per_block = int(mults)

    @property
    def trip(self) -> Trip:
        return self._trip

    def _grouped(self) -> bool:
        """Whether the traversal is driven by a group of rows rather than one.

        Only where the group is the whole block.  A group narrower than the
        block leaves the rows outside it free to run the body a different
        number of times, and the barrier this buys reaches the block -- so it
        would be licensing exactly what it is meant to make safe.  Sizing the
        block to the group is `AbstractThreadBlockPolicy._barrier_cap`.

        `LAUNCHCTRL` is excluded: its hand-off carries a block barrier of its
        own outside the size guard, and a second traversal on top of that is a
        second answer to a question already answered.

        Narrower than the block where that was asked for: a wave-collective
        instruction needs the group in step and nothing more, so the block
        may hold several groups -- and the loop is then uniform per group,
        which `uniform_scope` says, rather than per block.
        """
        if self._trip in (Trip.ELEMENT_GROUP, Trip.LANE_GROUP):
            # Checked where the loop was made and its block sized.
            return True
        return (self._group_size > 1
                and (self._narrow_group
                     or self._mults_per_block == self._group_size)
                and self._mode is not LoopMode.LAUNCHCTRL)

    def _group_batch(self) -> str:
        return f'{GeneralLexicon.BATCH_ID_NAME}Group{self._section_index}'

    def _lane(self) -> str:
        return f'{GeneralLexicon.BATCH_ID_NAME}Lane{self._section_index}'

    def _active(self) -> str:
        return f'{GeneralLexicon.BATCH_ID_NAME}Active{self._section_index}'

    def _group_start(self) -> str:
        """The leader's element index: the row rounded down to its group --
        or, where the group is on the lanes, the block's group."""
        lexic = self._context.target.lexic
        if self._trip is Trip.LANE_GROUP:
            return f'{self._group_size} * ({lexic.block_idx_x})'
        row = f'({lexic.thread_idx_y} - {self._lane()})'
        return f'{row} + {lexic.block_dim_y} * ({lexic.block_idx_x})'

    def _declare_lane(self, writer) -> None:
        lexic = self._context.target.lexic
        if self._trip is Trip.LANE_GROUP and self._lane_map is not None:
            # Several lanes an element, each warp its own elements: the
            # warp's first, and the run of lanes the lane is in.
            elements, lanes = self._lane_map
            writer(f'const auto {self._lane()} = {elements} * '
                   f'{lexic.thread_idx_y} + {lexic.thread_idx_x} / {lanes};')
            return
        if self._trip is Trip.LANE_GROUP:
            # A lane an element: the lanes are the group.
            writer(f'const auto {self._lane()} = {lexic.thread_idx_x};')
            return
        writer(f'const auto {self._lane()} = '
               f'{lexic.thread_idx_y} % {self._group_size};')

    def _declare_row_element(self, writer) -> str:
        """Bind this row's element and whether it has one, and return the mask.

        The index is clamped to the leader's, which the loop condition has just
        established is in range, so a row with no element of its own reads a
        duplicate rather than past the end.  What keeps the duplicate out of
        the result is the mask, which every global write runs under.
        """
        raw = f'{self._group_batch()} + {self._lane()}'
        cond = f'{raw} < {self._stacks()}'
        if self._lane_map is not None:
            # The lanes past a warp's elements hold none: first, so that
            # they read no flag of another warp's element.
            elements, lanes = self._lane_map
            lexic = self._context.target.lexic
            cond = f'{lexic.thread_idx_x} < {elements * lanes} && {cond}'
        if self._flags is not FlagMode.ABSENT:
            flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
            read = f'static_cast<bool>({flags}[{raw}])'
            if self._flags is FlagMode.OPTIONAL:
                read = f'({flags} == nullptr || {read})'
            # Folded into the mask instead of wrapping the body in a block.
            # A flags array is read per element, so the block would be entered
            # by some rows of the group and not others -- and the barrier the
            # group exists for sits inside it.
            cond = f'{cond} && {read}'
        writer(f'const bool {self._active()} = {cond};')
        writer(f'const size_t {self._batch(0)} = '
               f'{self._active()} ? {raw} : {self._group_batch()};')
        return self._active()

    def uniform_scope(self) -> Uniformity:
        """How far the body's execution count is uniform, i.e. the strongest
        barrier that may legally appear inside.

        Two things narrow it, and the answer is the weaker of them: how often
        the loop runs, and what the body sits under.  Both turn on the element
        index

            batchId0 = threadIdx.y + blockDim.y * blockIdx.x

        which is the same for every thread of one multiplication and different
        between the multiplications packed into a block.

        *The trip count.*  ``PERSISTENT`` runs
        ``ceil((numElements - batchId0) / stride)`` times.  Two rows of one
        block start at indices differing by their ``threadIdx.y``, so their
        trip counts differ by one whenever ``numElements`` is not a multiple of
        ``gridDim.x * blockDim.y`` -- and ``gridDim.x`` is occupancy-derived
        (``min(gridsize, ceil(numElements/blockDim.y))``), so alignment is a
        coincidence rather than a guarantee.  ``SINGLE`` runs
        once or not at all.  ``LAUNCHCTRL`` is the exception: every thread
        reads the same cancel response out of shared memory behind a barrier,
        so all of them leave on the same iteration.

        *The guards.*  The body sits under the size guard ``batchId0 <
        numElements``, and under ``flags[batchId0]`` where the section has a
        flags array.  Both are per element, so both are decided per row.

        At one multiplication per block the two coincide: ``blockDim.y == 1``
        makes ``batchId0`` equal to ``blockIdx.x``, so the trip count, the size
        guard and the flag guard are alike for every thread of the block, and a
        block barrier in the body meets all of them.  That is the whole reason
        `Target.sync_mult` reaches the thread-block policy: a target with no
        sub-block rendezvous can still run a multiplication wider than a wave,
        by being given a block that holds nothing else.

        Above one, a row that is masked off does not arrive, so the answer is
        the multiplication.  Widening it to a group of rows that share a wave
        needs the mask off the body and onto the accesses it guards, which is
        what an unguarded body would have to mean.
        """
        if self._mults_per_block == 1 or self._trip is Trip.LANE_GROUP or (
                self._grouped() and self._mults_per_block
                == self._element_rows + self._producer_rows):
            # A producer's rows take the group's trips (`producer_rows`).
            return Uniformity.BLOCK
        if self._grouped():
            return Uniformity.MULTGROUP
        return Uniformity.MULT

    def _index_uniformity(self):
        """How uniform the element index is, and with it every guard on it.

        The multiplication's own, except where `uniform_scope` finds the
        whole block alike: one multiplication a block, whose `batchId0` is
        the block's.  Stated as the multiplication's there, the size and flag
        guards made the body a region a block barrier may not enter, and a
        multiplication spread over several sub-groups -- 64 lanes on PVC's
        32-wide ones, which only the block meets -- exchanged its stagings
        through shared memory with no barrier between the writes and the
        reads (`pir.barriers` reported it and nothing else said a word):
        SeisSol's order-5 F64 `neighboringFlux` and `volume` raced on the
        Max 1550.
        """
        from tensorforge.backend.pir.core import Uniformity
        return (Uniformity.BLOCK if self.uniform_scope() is Uniformity.BLOCK
                else Uniformity.MULT)

    # -- data flow ------------------------------------------------------- #
    #
    # The union over the region, so the loop is not opaque to any pass.  A
    # symbol defined inside is *not* reported as a definition of the loop,
    # because it does not survive the iteration -- only the region's reads of
    # symbols defined outside are uses of the loop.

    def uses(self) -> Tuple:
        defined = set()
        out, seen = [], set()
        for instr in self._region:
            for sym in instr.uses():
                if id(sym) not in defined and id(sym) not in seen:
                    seen.add(id(sym))
                    out.append(sym)
            for sym in instr.defs():
                defined.add(id(sym))
        return tuple(out)

    def defs(self) -> Tuple:
        out, seen = [], set()
        for instr in self._region:
            for sym in instr.defs():
                if id(sym) not in seen:
                    seen.add(id(sym))
                    out.append(sym)
        return tuple(out)

    def accesses(self) -> Tuple:
        out = []
        for instr in self._region:
            out.extend(instr.accesses())
        return tuple(out)

    def barrier_scope(self) -> Uniformity:
        """A loop containing a barrier synchronizes, seen from outside."""
        inner = [i.barrier_scope() for i in self._region]
        return max((s for s in inner if s is not None), default=None)

    # -- emission -------------------------------------------------------- #

    def _batch(self, n: int = 0) -> str:
        return f'{GeneralLexicon.BATCH_ID_NAME}{n}'

    # -- the indices this loop binds, for the body it binds them in -------- #

    #: One entry per open loop: the builder it is being emitted into, and what
    #: it has bound so far.
    _indices: List[Tuple] = []

    @classmethod
    @contextmanager
    def batch_indices(cls, builder):
        """Publish the element indices this loop binds, while its body is open.

        A loop binds more than one -- ``batchId0`` is the element the body is
        on, ``batchId1..N`` are the ones it will be on -- and an address is
        entitled to name any of them, so this is a mapping and not a single
        value.  Keyed by the name the macro layer gives each index, which is
        the thing an address would otherwise have spelled.  Taking the
        innermost loop's induction instead answers a question about
        ``batchId0`` with whatever loop was entered last, and a ``VariantLoop``
        inside this one binds a counter that is not an element index at all.

        Filled as the bindings are emitted rather than up front, so that an
        instruction built before them sees exactly what exists at that point.

        Carried with the builder it belongs to, and that half is not
        bookkeeping.  A value belongs to one body and means nothing in another,
        and the same *name* means two different things on either side of the
        loop header: ``batchId1`` is the next element inside the body and the
        clamped first element ahead of it.  Handing one out across that
        boundary would address a different element and compile perfectly well.
        """
        frame = (builder, {})
        cls._indices.append(frame)
        try:
            yield frame[1]
        finally:
            cls._indices.pop()

    @classmethod
    def indices_in(cls, builder) -> Optional[dict]:
        """What the loop in ``builder``'s body binds, or ``None`` if it holds none.

        The distinction is what a caller needs: ``None`` says the indices this
        body names are bound somewhere else, so there is no value here to reach
        for -- not that the loop binds nothing.
        """
        for owner, bound in reversed(cls._indices):
            if owner is builder:
                return bound
        return None

    def _declare_windows_early(self, writer, guarded) -> None:
        """Declare the shared windows ahead of the flag guard.

        `s0 = &localShrMem0[512]` is where a transfer writes, and the offset
        comes from the allocator rather than from `batchId0` -- the window is
        the same for every element.  Declared by whichever instruction fills it,
        it would land inside the guard, and a transfer cannot be issued
        outside a guard that defines the buffer it fills.

        Nothing about this declaration depends on the element, so hoisting it
        cannot observe anything a masked element would not have.

        Unconditional, not tied to `enable_wrap_loads`: that switch has no
        business deciding whether the window a *consumer* reads is in scope
        where it reads it.  The declaration is emitted by whichever instruction
        fills the window first, so were that instruction left inside the flag
        guard the name would be scoped to the guard -- and every later reader
        of the same window would refer to something never declared where it
        stands.  Nothing about the hoist depends on prefetching: the offset
        comes from the allocator and is the same for every element.
        """
        for instr in guarded:
            declare = getattr(instr, 'gen_code_declare', None)
            if declare is None or not getattr(instr, '_declare', False):
                continue
            declare(writer)
            instr._declare = False
            # For this build only; `gen_code_inner` gives it back.
            cleared = getattr(self, '_cleared_declarations', None)
            if cleared is not None:
                cleared.append(instr)

    def prologue_index(self) -> str:
        """The index a peeled iteration should use.

        The loop variable does not exist before the loop, so a peeled iteration
        cannot name it.  The generator binds ``batchId_start`` ahead of the
        loop, and ``batchId1`` beside it as ``batchId_start`` clamped into
        range -- this returns the clamped one, and the distinction is not
        cosmetic.

        ``batchId_start`` is ``threadIdx.y + blockDim.y * blockIdx.x``, bounded
        by the launch geometry and not by the element count.  The grid is sized
        ``min(occupancy, numElements)`` *blocks* of ``blockDim.y`` rows, so at
        100 elements and 16 rows the last thread starts at 1599: the threads
        whose start is past the end are the common case, not the edge.  They
        never enter the loop, so the loop body never meets them --- but a
        peeled iteration runs *before* the guard, so it dereferences that
        index unconditionally.  With strided addressing that reads past the
        batch; with ``Addressing.PTR_BASED`` it reads a pointer past the end of
        the pointer array and then follows it.

        Clamping sends those threads to element 0, whose value they load and
        never use.
        """
        return f'{GeneralLexicon.BATCH_ID_NAME}1'

    def _num_elements(self) -> str:
        return f'{GeneralLexicon.NUM_ELEMENTS}{self._count_index}'

    def _stacks(self) -> str:
        """The trips the loop makes over the batch, as text: the element
        count, or the stacks it makes where a trip computes several elements
        (`stacking.count`).  What the index is compared against; an element of
        a stack is compared against the element count (`_stack_actives`)."""
        return stacking.count(self._count_index, self._stack)

    def _count(self, writer):
        """The element count, as a value where the body can hold one.

        A kernel parameter, so it comes through the seam rather than from a
        definition: `GRID`-uniform, `SIZE`, stated once instead of inferred at
        each use.  As text it would have none of the three, and a comparison
        against it would come out only as uniform as the index it is compared
        to -- `_join` skips what is not a value, so the answer would come from
        the other operand alone.

        Falls back to the name where the body is a `Writer` rather than a
        builder, which is the traversals spelled as text.
        """
        if not hasattr(writer, 'extern_value'):
            return self._stacks()
        if self._parted is not None:
            return self._parted[0]
        from tensorforge.backend.pir.core import SIZE, Uniformity
        return writer.extern_value(self._stacks(), SIZE,
                                   uniform=Uniformity.GRID)

    def _block_id(self, block: Optional[str] = None) -> str:
        """The same start expression the generator spells, and parenthesized
        for the same reason: it is a sum handed on as an operand, and whoever
        splices it decides the precedence."""
        lexic = self._context.target.lexic
        if block is None:
            block = lexic.block_idx_x
        return f'({lexic.thread_idx_y} + {lexic.block_dim_y} * ({block}))'

    def _size_guard(self) -> str:
        return f'{self._batch(0)} < {self._stacks()}'

    def _flag_guard(self, writer):
        """The per-element mask, as one definition where the IR can hold it.

        One definition and not a `bool` reassigned under an `if`: two
        assignments to one name is not a value, so the `if (allowed)` around
        the body would have to be raw text as well, and the body could say
        nothing about the condition it runs under.

        `OPTIONAL` spells the null check as a conditional expression for the
        same reason.  `?:` short-circuits, so `flags0[batchId0]` is still read
        only when the pointer is non-null, and it is still one value.
        `REQUIRED` has no null to check: the parameter has no default, so the
        caller supplied a pointer.
        """
        flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
        read = f'static_cast<bool>({flags}[{{0}}])'
        if self._flags is FlagMode.OPTIONAL:
            read = f'{flags} == nullptr ? true : {read}'
        if self._actives is not None:
            # A stack is visited where any of its elements is: each element's
            # mask has read its flag already, and the writes of the ones that
            # are masked run under their own (`Symbol.store`).
            from tensorforge.backend.pir.core import BOOL
            either = ' || '.join(f'{{{e}}}' for e in range(self._stack))
            return writer.decl_expr(
                'const bool allowed', either, BOOL, None,
                args=tuple(self._actives), hint='allowed', extern='allowed')
        if hasattr(writer, 'decl_expr') and self._induction is not None:
            from tensorforge.backend.pir.core import BOOL, Effect, MemSpace
            return writer.decl_expr(
                'const bool allowed', read,
                BOOL, None, args=(self._induction,), kind=Effect.READ,
                space=MemSpace.GLOBAL, hint='allowed', extern='allowed')
        writer(f'const bool allowed = '
               f'{read.format(self._batch(0))};')
        return 'allowed'

    def _parted_bounds(self, writer):
        """The start and the stride the persistent loop takes: the section's
        where it cut the batch into parts (`Generator._parted_traversal`) --
        whose end `_count` answers with, until the loop is built -- and the
        grid stride's from the launch geometry otherwise.

        Read off the section's bindings ahead of the loop, which are the
        values a part's geometry is computed into once; inside the loop the
        loop's own bindings answer, and they do not hold these.
        """
        bound = BatchLoop.indices_in(writer) or {}
        name = GeneralLexicon.BATCH_ID_NAME
        stride = bound.get(f'{name}_stride')
        if stride is None:
            return self._start, self._stride
        self._parted = (bound[f'{name}_end'], stride)
        return bound[f'{name}_start'], stride

    def _group_ahead(self, writer, group):
        """The group the block takes on its next trip, `group` and the
        loop's stride on, clamped to `group` past the batch's end as the
        lookahead indices are (`_lookahead_bindings`) -- or None in the
        scheduled loop, whose next group is a claim's answer.  Emitted where
        something asks for it, and nowhere else."""
        from tensorforge.backend.pir.core import SIZE, BOOL
        if self._trip_keys:
            return None
        step = self._stride if self._parted is None else self._parted[1]
        ahead = writer.op('add', SIZE, group, step, hint='gn')
        inside = writer.op('lt', BOOL, ahead, self._count(writer), hint='gn')
        return writer.op('select', SIZE, inside, ahead, group, hint='gn')

    def _lookahead_bindings(self, writer, bound: dict = None) -> None:
        """Bind batchid1..N as clamped element indices, for prefetching.

        Arithmetic and not an expression over text: an index is a `select` over
        a comparison, which is three ops the IR already knows, so there is
        nothing left for a raw expression to buy.  What it costs is everything
        a pass would want here -- CSE folds the two additions in one clamp into
        one statement and the `n`-th clamp's addend into the `n+1`-th's, and a
        consumer moved to another element is a substitution on an operand
        rather than a rewrite of a string.

        The stride and the element count stay text.  They are kernel
        parameters and grid queries, uniform by construction and opaque to the
        IR either way; as operands of an op they are literals it carries
        without reading, which is the same thing a name would have been and
        needs no seam to say so.

        No `extern`, so these are the IR's values with the macro layer's name
        only as a hint.  Nothing spells them: the addresses take them as
        operands, which is what the frame above is for.

        The first one escapes, and only it.  The loop names its successor index
        in an *attribute* --- `wrap_loads` reads it to rewrite a transfer to
        the next element --- and an attribute is not an operand, so the use
        chain does not see it and `dce` would take the definition away from
        under a pass that has not run yet.  That is what `escapes` says: this
        is referenced from somewhere the graph does not model.  The rest are
        ordinary values and disappear where nothing reads them.

        None in the high-order tile's scheduled loop (`_group_loop`): its
        next group is a claim's answer, not a stride on.
        """
        if self._trip_keys:
            return
        if not (hasattr(writer, 'op') and self._induction is not None):
            for n in range(1, self._lookahead + 1):
                prev = self._batch(n - 1)
                writer(f'const auto {self._batch(n)} = '
                       f'{prev} + {self._stride} < {self._stacks()} ? '
                       f'{prev} + {self._stride} : {prev};')
            return
        from tensorforge.backend.pir.core import SIZE, BOOL
        prev = self._induction
        first = None
        for n in range(1, self._lookahead + 1):
            # Clamped rather than wrapped: the last iterations of the loop ask
            # for an element past the end, and the answer that costs nothing is
            # the one they already hold -- a valid address they prefetch and
            # never read.
            step = self._stride if self._parted is None else self._parted[1]
            ahead = writer.op('add', SIZE, prev, step, hint=f'ahead{n}')
            inside = writer.op('lt', BOOL, ahead, self._count(writer),
                               hint=f'inbatch{n}')
            prev = writer.op('select', SIZE, inside, ahead, prev,
                             hint=self._batch(n), escapes=(n == 1))
            if bound is not None:
                bound[self._batch(n)] = prev
            if first is None:
                first = prev
        self._first_lookahead = first

    def _emit_body(self, writer) -> None:
        if self._flags is FlagMode.ABSENT:
            # Nothing to skip against, so no condition and no block.
            #
            # But without the block, nothing keeps the compiler from hoisting
            # the body's invariant loads out of the loop -- see
            # `Lexic.loop_body_fence`.  Only where there is a loop to hoist
            # out of.
            fence = self._context.target.lexic.loop_body_fence()
            if fence and self._mode is not LoopMode.SINGLE:
                _loop_body_fence(writer, fence)
            self._emit_guarded(writer, list(self._region))
            return
        cond = self._flag_guard(writer)
        # A real `Op.IF` where the condition is a value.  A raw block would
        # make the whole body one opaque region as far as any pass is
        # concerned -- `wrap_loads` looks into the loop, finds the guard, and
        # would find no transfers because none are *its* statements.  The
        # guard says what it is, since a body holds other guards too: a
        # transfer's tail lanes are one.
        guard = (writer.if_(cond, attrs=(('guard', 'element'),))
                 if hasattr(writer, 'if_') and not isinstance(cond, str)
                 else writer.If(cond))
        with guard:
            self._emit_guarded(writer, list(self._region))

    def _flag_word(self):
        """How an element's flag is read, as the word it is stored as, with
        the element at `{0}`; None where the section has no mask.

        Stated on the loop for a pass that issues work for another element
        than the body's (`pir.wrap`, `pir.prefetch`): it reads that element's
        flag the way the traversal reads its own.  `1` and not `1u` where the
        mask may be absent: the conditional converts it to the word's type
        anyway, and the oracle that reads kernels in the tests parses C
        literals without suffixes.
        """
        if self._flags is FlagMode.ABSENT:
            return None
        flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
        read = f'{flags}[{{0}}]'
        if self._stack > 1:
            # A stack's word: whether any of its elements is flagged.  Read
            # only for the elements in the batch, as the masks read theirs.
            k, n = self._stack, self._num_elements()
            read = ' || '.join(
                [f'{flags}[{k} * {{0}}]']
                + [f'({k} * {{0}} + {e} < {n} && {flags}[{k} * {{0}} + {e}])'
                   for e in range(1, k)])
            read = f'({read})'
        if self._flags is FlagMode.OPTIONAL:
            read = f'{flags} == nullptr ? 1 : {read}'
        return read

    #: The masks of the stack's elements while its trip is built, or None
    #: where a trip computes one element (`_stack_actives`).
    _actives = None

    #: The frame of the traversal whose body is being built, where it reads
    #: its element's entries of the index list into values there
    #: (`_bind_entries`); None for a traversal spelled as text, and for a
    #: group of rows each multiplication reads as the wave's, whose addresses
    #: read the list themselves.
    _entry_frame = None

    def _reads_index_list(self) -> bool:
        """Whether a binding of the region reaches its operand through the
        launch's index list (`GetElementPtr.reads_index_list`)."""
        from .ptr_manip import GetElementPtr

        def reads(instrs) -> bool:
            return any((isinstance(i, GetElementPtr) and i.reads_index_list())
                       or any(reads(r) for r in i.regions())
                       for i in instrs)
        return reads(self._region)

    def _bind_entries(self, writer) -> None:
        """Read the element's entry of the launch's index list into a value at
        the top of what the element computes, for every address through the
        list to take (`GetElementPtr.entry_value`): one per element of a
        stack, picked as the stack's addresses pick their element
        (`stacking.element`).  Only where `Options.carry_element_index` is not
        `never` and the region has such an address -- the body is otherwise
        the one it always was.

        Once, where each address spelling `elementIndices[batchId0]` read it
        once per operand -- and a value, which is what the carry needs: where
        `pir.wrap` reads the next element's entry for the transfers it issues
        ahead, the loop hands that one to the next iteration in place of
        this read, and the element's addresses wait for their pointers
        alone.

        Inside the element guard, where the addresses are: a masked
        element's entry is held to nothing, and it is not read for one, as
        it was not.  At its top, where the addresses through the list always
        stood: where the loop does not carry the entry (`pir.entries`), the
        element reads it there.
        """
        from tensorforge.common.options import carry_mode
        bound = self._entry_frame
        if (bound is None or not hasattr(writer, 'decl_expr')
                or carry_mode(self._context.get_user_options()
                              .carry_element_index) == 'never'
                or not self._reads_index_list()):
            return
        from tensorforge.backend.pir.core import SCALAR_LAYOUT, SIZE
        from .ptr_manip import GetElementPtr
        name = GeneralLexicon.ELEMENT_INDEX
        element = bound[self._batch(0)]
        if self._actives is None:
            reads = [(name, GetElementPtr.list_entry('{0}'), (element,))]
        else:
            k = self._stack
            reads = [(f'{name}_s{e}',
                      GetElementPtr.list_entry(stacking.element(k, e)),
                      (element, *self._actives)) for e in range(k)]
        for e, (decl, text, args) in enumerate(reads):
            # Carried across the back edge as the flag words are, so typed
            # and laid out as they are (`ahead.ElementLoop.word`): a loop
            # declares what it carries from those.
            bound[stacking.entry_key(e)] = writer.decl_expr(
                f'const size_t {decl}', text, SIZE, None, args=args,
                hint=decl, extern=decl, layout=SCALAR_LAYOUT,
                attrs=(('element_index', True),))

    def _active_name(self, e: int) -> str:
        return f'{GeneralLexicon.BATCH_ID_NAME}Stack{self._section_index}_{e}'

    def _stack_actives(self, writer, stack) -> list:
        """Whether each element of `stack` is one to write: in the batch, and
        not masked by its flag.

        The writes run under these (`Symbol.store`), and only the writes:
        every element of a stack is read and computed, where one that does
        not exist reads its stack's first element instead
        (`ptr_manip.GetElementPtr`), which is in the batch whenever the stack
        is.  Named, because the guard a write runs under is spelled as text.
        The flag is read only for an element in the batch, as `&&` reads it.
        """
        from tensorforge.backend.pir.core import BOOL, Effect, MemSpace
        k, n = self._stack, self._num_elements()
        out = []
        for e in range(k):
            element = f'{k} * {{0}} + {e}'
            cond = f'{element} < {n}'
            kind, space = Effect.NONE, None
            if self._flags is not FlagMode.ABSENT:
                flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
                read = f'static_cast<bool>({flags}[{element}])'
                if self._flags is FlagMode.OPTIONAL:
                    read = f'({flags} == nullptr || {read})'
                cond = f'{cond} && {read}'
                kind, space = Effect.READ, MemSpace.GLOBAL
            out.append(writer.decl_expr(
                f'const bool {self._active_name(e)}', cond, BOOL, None,
                kind=kind, space=space, args=(stack,),
                hint=self._active_name(e), extern=self._active_name(e)))
        return out

    @contextmanager
    def _stacked(self, writer, stack, bound: dict, actives=None):
        """Build the trip with the masks of its stack's elements bound
        (`_stack_actives`) and published: by name to the element pointers,
        which pick the element they read through them (`GetElementPtr`), and
        to the writes, which run under them (`elementmask.stacked`).  Nothing
        where a trip computes one element."""
        if self._stack == 1:
            yield
            return
        if actives is None:
            actives = self._stack_actives(writer, stack)
        for e, value in enumerate(actives):
            bound[stacking.mask_key(e)] = value
        self._actives = actives
        try:
            with elementmask.stacked(
                    actives, [self._active_name(e) for e in range(self._stack)]):
                yield
        finally:
            self._actives = None

    def _refuse_stack(self, why: str) -> None:
        if self._stack > 1:
            from tensorforge.common.exceptions import GenerationError
            raise GenerationError(
                f'stack_elements = {self._stack}: {why} -- a stack of elements '
                f'is visited by the grid-stride loop built as IR')

    def _prologue_element(self, writer):
        """The element the peel fetches: `prologue_index`, bound before the loop.

        The section's binding where the body holds one
        (`Generator._traversal_indices`), and the seam otherwise.
        """
        bound = BatchLoop.indices_in(writer)
        if bound is not None and self.prologue_index() in bound:
            return bound[self.prologue_index()]
        if hasattr(writer, 'batch_id'):
            return writer.batch_id(1)
        return self.prologue_index()

    def _peel_index(self, writer):
        """What the loop tells `wrap_loads` its peel should fetch.

        An attribute and not an operand, so the use chain does not see it: the
        value is marked as escaping, or `dce` would take its definition away
        before the pass that reads it has run.  Only where that pass runs --
        everywhere else nothing reads it, and the definition may go.
        """
        if not self._context.get_user_options().enable_wrap_loads:
            return None
        element = self._prologue_element(writer)
        if hasattr(writer, 'pin'):
            writer.pin(element)
        return element

    def _first_group(self, writer, start: str):
        """What a loop over groups of rows tells `wrap_loads` its peel should
        fetch for: the group's first index, clamped to 0 where it is past the
        end, as `prologue_index` clamps a row's.  Each row's element in it
        the pass computes the way the body does, from the group's index.

        Marked as escaping, as `_peel_index` marks its value, and only where
        that pass runs.
        """
        if not self._context.get_user_options().enable_wrap_loads:
            return None
        from tensorforge.backend.pir.core import BOOL, SIZE, Uniformity
        # The group's start, the same for every row of the group.
        begin = writer.extern_value(start, SIZE, uniform=Uniformity.MULTGROUP,
                                    hint=f'{self._group_batch()}_start')
        inside = writer.op('lt', BOOL, begin, self._count(writer),
                           hint='groupStartInBatch')
        first = writer.op('select', SIZE, inside, begin, 0,
                          hint=f'{self._group_batch()}First')
        writer.pin(first)
        return first

    def _emit_guarded(self, writer, guarded) -> None:
        """The part of the region that a mask, if there is one, may skip."""
        if AbstractInstruction._shared_body:
            # Already inside one -- opened by `gen_code` around the loop.
            self._bind_entries(writer)
            self._emit_versions(writer, guarded)
        else:
            # one body for every instruction of the region
            AbstractInstruction.build_shared_body(
                self._context, writer,
                lambda _builder: self._emit_versions(writer, guarded))

    def _emit_versions(self, writer, guarded) -> None:
        """The region, once -- or, where its element's operands are read and
        written by 2D blocks (`Options.sycl_element_blocks`), twice: the
        blocks behind the element's check (`tensorforge::elementBlocks`),
        today's transfers behind its failure.

        One check for the element and the body twice, not a branch around
        each transfer: around each, the branch kept IGC from moving a read
        over it and cost moves on both sides of every join -- a fifth of the
        instructions the blocks save in SeisSol's order-6 volume, against
        the whole of them here, at twice the static code.  The bindings go
        first, once: the check reads the element's pointers.  An operand the
        caller promised the alignment of (`Options.element_base_align`) is
        read by blocks in both bodies, and where every one is, there is one
        body and no check."""
        plan = self._element_plan(writer, guarded)
        if plan is None:
            for instr in guarded:
                instr.gen_code(writer)
            return
        for instr in plan.bindings:
            instr.gen_code(writer)
        cond = self._element_check(writer, plan.bindings, plan.checked)
        if cond is None:
            with element_blocks.building(self._context, plan.unchecked):
                for instr in plan.rest:
                    instr.gen_code(writer)
            return
        branch = writer.if_else(cond, [], attrs=(('guard', 'element_blocks'),))
        with branch.then():
            with element_blocks.building(self._context, plan.chosen):
                for instr in plan.rest:
                    instr.gen_code(writer)
        with branch.otherwise():
            with element_blocks.building(self._context, plan.unchecked):
                for instr in plan.rest:
                    instr.gen_code(writer)

    def _element_plan(self, writer, guarded) -> Optional['_ElementPlan']:
        """How the region takes element blocks (`_ElementPlan`), or None:
        the bindings the region starts with, the instructions after them,
        and the transfers that read or write an operand by blocks, split by
        whether the device checks the operand or the promise covers it.

        Only transfers of the region itself, not of a loop inside it, and of
        an operand the region reads and writes only a read before its first
        write and a write after its last read: the pseudo-IR takes a read of
        what the lane stored from the register it stored (`pir.forward`),
        which a block is no read or store for -- the derivative's
        accumulations would read memory back.  None where the option is off,
        the target has no blocks, the body is text, or no transfer takes a
        block: then the body is what it always was."""
        if (not element_blocks.wanted(self._context)
                or element_blocks.target_refusal(self._context) is not None
                or not hasattr(writer, 'if_else')
                or not hasattr(writer, 'rawexpr')):
            return None
        from .memory.load import GlbToRegLoader
        from .memory.store import StoreRegToGlb
        from .ptr_manip import GetElementPtr
        guarded = list(guarded)
        cut = 0
        while cut < len(guarded) and isinstance(guarded[cut], GetElementPtr):
            cut += 1
        bindings, rest = guarded[:cut], guarded[cut:]
        bound = {b._dest.name for b in bindings}

        def transfers(instrs, top):
            for instr in instrs:
                if isinstance(instr, GetElementPtr):
                    # A binding after the start: the check before the body
                    # could not read it.
                    raise _NoPlan()
                if isinstance(instr, GlbToRegLoader):
                    yield instr, instr._src, 'load', top
                elif isinstance(instr, StoreRegToGlb):
                    yield instr, instr._dest, 'store', top
                regions = getattr(instr, 'regions', None)
                for region in (regions() if regions is not None else ()):
                    yield from transfers(region, False)

        try:
            seen = list(transfers(rest, True))
        except _NoPlan:
            return None
        first_store, last_load = {}, {}
        for at, (_, symbol, kind, _) in enumerate(seen):
            if kind == 'store':
                first_store.setdefault(symbol.name, at)
            else:
                last_load[symbol.name] = at
        chosen, surfaces = {}, {}
        for at, (instr, symbol, kind, top) in enumerate(seen):
            if not top or symbol.name not in bound:
                continue
            if kind == 'load' and at > first_store.get(symbol.name, at):
                continue
            if kind == 'store' and at < last_load.get(symbol.name, at):
                continue
            surface = instr.element_surface()
            if surface is not None:
                chosen[id(instr)] = surface
                surfaces[symbol.name] = surface
        if not chosen:
            return None
        if element_blocks.auto(self._context):
            # `auto`: the blocks where pvcport J6b's timings say they pay
            # (`element_blocks.auto_refusal`), the body as it was elsewhere.
            def first_row(instr, kind):
                if kind == 'store':
                    return (instr._src.data_view.get_bbox().lower()[0]
                            + instr._dest_offset[0])
                return instr._bbox.lower()[0] + instr._offset[0]
            why = element_blocks.auto_refusal(
                self._context,
                [(kind, symbol.name, first_row(instr, kind))
                 for instr, symbol, kind, _ in seen
                 if symbol.name in bound],
                surfaces)
            if why is not None:
                return None
        if getattr(self._context.get_user_options(),
                   'sycl_element_streaming', False):
            # Through IGC's cache-opts forms: refused, naming the reason,
            # where the ocloc on PATH does not resolve them.
            element_blocks.cacheopts_refusal(self._context,
                                             'sycl_element_streaming')
        checked = {n: s for n, s in surfaces.items()
                   if element_blocks.needs_check(self._context, s)}
        by_instr = {id(i): sym.name for i, sym, _, _ in seen}
        unchecked = {k: v for k, v in chosen.items()
                     if by_instr[k] not in checked}
        return _ElementPlan(bindings, rest, checked, chosen, unchecked)

    def _element_check(self, writer, bindings, checked):
        """The element's check for the `checked` operands, one boolean of
        the sub-group, or None where there is nothing to check."""
        if not checked:
            return None
        from tensorforge.backend.pir.core import BOOL
        lexic = self._context.target.lexic
        by_name = {b._dest.name: b._dest for b in bindings}
        cond = None
        for name in sorted(checked):
            buffer = by_name[name].pir_buffer(writer)
            text = lexic.element_blocks_check(checked[name].pitch, '{0}')
            if buffer is None or text is None:
                raise InternalError(f'{name}: an element check with no '
                                    f'binding or spelling in this body')
            fits = writer.rawexpr(text, buffer, type_=BOOL,
                                  hint=f'{name}_blocks', crosslane=True)
            cond = fits if cond is None else writer.op(
                'and', BOOL, cond, fits, hint='blocks')
        return cond

    def gen_code(self, writer) -> None:
        # Deliberately no writer.Scope() and no comment: adding either would
        # change the generated text.
        if self._structured_loop(writer):
            # One body for the whole section, with the loop *inside* it.
            #
            # Were the builder opened by `_emit_body`, one level further in,
            # every body would sit within the loop and none could name it --
            # and a transfer could not be moved to the previous iteration:
            # `can_reorder` licenses swaps inside a body, and nothing licenses
            # a move across a back edge made of Writer text.
            AbstractInstruction.build_shared_body(
                self._context, writer, self.gen_code_inner)
            return
        self.gen_code_inner(writer)

    def _structured_loop(self, writer) -> bool:
        """Should this loop be a construct in the IR rather than Writer text?

        Wherever there is a loop at all.  `PERSISTENT` is an `Op.FOR` over the
        stride; `LAUNCHCTRL` is an `Op.WHILE`, whose successor is the result
        of `cursor.next(queue)` in its own body and which leaves through an
        `Op.EXIT` when that answers -1.  `SINGLE` has no loop, so there is
        nothing to put anywhere.

        What the construct buys is the same in both cases and is not
        cosmetic.  `batchId0` is a value, so the size guard is an `Op.IF` over
        it and the body's reads of it are operands rather than text.  The
        region a pass walks is the whole loop rather than the part between the
        braces, which is what lets a prologue be expressed and a move across
        the back edge be licensed by something other than luck.  And the loop
        states how far entering its body is agreed across threads, so `verify`
        can decide barrier legality from the form instead of from a comment.

        Not when a body is already open: `shared_body` nests, and a second
        one would put the loop inside the body it is meant to contain.
        """
        if self._mode is LoopMode.SINGLE:
            return False
        if AbstractInstruction._shared_body:
            return False
        # `for_` is the builder's; the Writer has only the raw `For`.  Testing
        # for `alloc` would not do it -- `Writer` carries a `VarAlloc` under
        # that name, so the check would pass for neither and the path would
        # never run, while the corpus reported no drift.
        return not hasattr(writer, 'for_')

    def gen_code_inner(self, writer) -> None:
        """The loop, with the hoisted window declarations given back after.

        `_declare_windows_early` declares a window ahead of the flag guard and
        clears `_declare` on the instruction that fills it, so that one does
        not declare it a second time.  That is a statement about one build.  A
        body built twice -- `_fused_if_over_budget`, when a moved broadcast
        takes it over the register budget -- runs this again, and with the
        flag still cleared nobody would declare the window: the kernel would
        name an `s0` that no statement introduces.
        """
        cleared = []
        self._cleared_declarations = cleared
        try:
            self._gen_code_inner(writer)
        finally:
            self._cleared_declarations = None
            for instr in cleared:
                instr._declare = True

    def _lane_anchor(self) -> bool:
        """Whether the per-element loop's body spells the lane as a value of
        the loop (`Options.sycl_lane_anchor`): asked for, under DPC++'s SPMD
        lowering -- the explicit vector holds every lane in one work-item, and
        AdaptiveCpp's lowering was not measured -- and not under `sycl_dpas`,
        whose operator tiles have an anchor of their own
        (`intel_spmd._Product._anchor`) and whose exchange reads the lane all
        through the body (the order-6 `neighborFluxExt[0]` spilled 6464 B
        there and 11456 B anchored)."""
        context = self._context
        if not context.get_user_options().sycl_lane_anchor:
            return False
        target = context.target
        if target.explicit_simd or target.backend != 'oneapi':
            return False
        from tensorforge.backend.instructions.compute.primitives import \
            intel_spmd
        return not intel_spmd.enabled(context)

    def _gen_code_inner(self, writer) -> None:
        if self._grouped():
            self._gen_grouped(writer)
            return
        if self._mode is not LoopMode.PERSISTENT:
            self._refuse_stack(f'a {self._mode.value} traversal')
        if self._mode is LoopMode.PERSISTENT:
            # TODO: OMP target
            # TODO: maybe iterate over adjacent elements? (for indirect pointers)
            # Before the loop, not merely before the guard.  The window is the
            # same for every element, and a transfer peeled for the first
            # element is issued outside the loop (`pir.wrap`) -- with the
            # declaration inside it, the peel would name a value whose `extern`
            # binding happens later, which renders and does not compile.
            self._declare_windows_early(writer, list(self._region))
            if hasattr(writer, 'for_'):
                from tensorforge.backend.pir.core import (SIZE,
                                                          Uniformity)
                # Neither `extern` nor `ctype`.  The name is nobody's business,
                # since every reader of the index takes it as an operand, and
                # the width is the induction value's own -- an override on the
                # header would widen the variable and leave everything computed
                # from it at `int32_t`.
                peel = self._peel_index(writer)
                start, stride = self._parted_bounds(writer)
                with writer.for_(start, self._count(writer),
                                 stride, hint=self._batch(0),
                                 index_type=SIZE, peel_index=peel,
                                 uniform=self._index_uniformity(),
                                 flag_word=self._flag_word(),
                                 lane_anchor=self._lane_anchor()) as loop:
                    # The induction *value*, not just its name.  Anything
                    # inside that mentions `batchId0` has to say so as an
                    # operand, or the IR sees a computation with no inputs and
                    # hoists it out of the loop that defines the thing it
                    # reads -- silently, with only the generated text to show
                    # it.
                    self._induction = loop.induction
                    try:
                        with BatchLoop.batch_indices(writer) as bound:
                            bound[self._batch(0)] = loop.induction
                            self._lookahead_bindings(writer, bound)
                            # The first lookahead binding is what this loop
                            # calls the next element, and `wrap_loads` needs
                            # exactly that: it moves a transfer one element
                            # ahead and has no way to know how the traversal
                            # clamps.
                            loop._next_index = self._first_lookahead
                            self._entry_frame = bound
                            with self._stacked(writer, loop.induction, bound):
                                self._emit_body(writer)
                    finally:
                        self._induction = None
                        self._parted = None
                        self._entry_frame = None
                return
            self._refuse_stack('a traversal spelled as text')
            with writer.For(f'size_t {self._batch(0)} = {self._start}; '
                            f'{self._batch(0)} < {self._stacks()}; '
                            f'{self._batch(0)} += {self._stride}'):
                self._lookahead_bindings(writer)
                self._emit_body(writer)
        elif self._mode is LoopMode.LAUNCHCTRL:
            self._declare_windows_early(writer, list(self._region))
            depth = self._queue_depth
            writer(f'__shared__ tensorforge::ClusterLaunchQueue<{depth}> '
                   f'launchQueue{self._section_index};')
            # The cursor is a *local*: it is per-thread state, and every thread
            # of the block advances it identically.  In shared memory the
            # parity would be one word 128 threads flip, which is a race whose
            # symptom is a wait for a phase that has already gone past.
            writer(f'tensorforge::ClusterLaunchCursor<{depth}> '
                   f'launchCursor{self._section_index};')
            writer(f'launchCursor{self._section_index}'
                   f'.start(launchQueue{self._section_index});')
            if hasattr(writer, 'while_'):
                self._queried_loop(writer)
                return
            writer(f'size_t {self._batch(0)} = {self._block_id()};')
            with writer.While('true'):
                with writer.If(self._size_guard()):
                    self._emit_body(writer)
                # Outside the size guard, deliberately.  `next` contains the
                # block barrier that separates one element's shared memory
                # from the next one's, and the guard is per element: the rows
                # of a block hold different elements, so a barrier inside it
                # is reached by some rows and not others.  That does not
                # reliably deadlock -- `bar.sync` pairs arrivals by barrier
                # *number*, so the rows that skipped rendezvous at the next
                # one instead and the loop limps on one barrier out of step,
                # reusing the tile an iteration early.  Measured both ways: a
                # block barrier under the guard hangs outright once a flag
                # mask makes the rows disagree persistently.
                writer(f'const int nextBlock{self._section_index} = '
                       f'launchCursor{self._section_index}'
                       f'.next(launchQueue{self._section_index});')
                with writer.If(f'nextBlock{self._section_index} < 0'):
                    writer('break;')
                writer(f'{self._batch(0)} = '
                       f'{self._block_id(f"nextBlock{self._section_index}")};')
        elif hasattr(writer, 'if_'):
            # One element: the index is a value, and the size guard an `Op.IF`
            # over it, as inside a loop.
            from tensorforge.backend.pir.core import BOOL, SIZE, Uniformity
            index = writer.rawexpr(self._block_id(), type_=SIZE,
                                   hint=self._batch(0), pure=True,
                                   movable=True,
                                   uniform=self._index_uniformity())
            inside = writer.op('lt', BOOL, index, self._count(writer),
                               hint='inbatch0')
            with BatchLoop.batch_indices(writer) as bound:
                bound[self._batch(0)] = index
                self._induction = index
                self._entry_frame = bound
                try:
                    with writer.if_(inside):
                        self._emit_body(writer)
                finally:
                    self._induction = None
                    self._entry_frame = None
        else:
            writer(f'const size_t {self._batch(0)} = {self._block_id()};')
            with writer.If(self._size_guard()):
                self._emit_body(writer)

    def _queried_loop(self, builder) -> None:
        """The launch-control traversal, as an `Op.WHILE` over the work queue.

        Three things are values here rather than text, and each of them is a
        fact some pass needs.

        The element index is the loop's induction, `MULT`-uniform because the
        rows of a block hold different elements -- so the size guard is an
        `Op.IF` over it and every read of it in the body is an operand.

        The hand-off is an `Op.CALL` carrying `Effect.BARRIER` and its access
        to the queue.  `next` contains a block barrier, and a pass that cannot
        see it would be free to move a shared-memory access across the point
        where one element's tile stops being live.  The access is keyed on the
        queue by name, so it provably does not conflict with the arena.

        The exit is where the trip count is decided, and its condition is
        `BLOCK`-uniform: every thread reads the same cancel response out of
        shared memory behind that barrier, so all of them leave on the same
        iteration.  `_entry_uniformity` reads exactly that off the exit, which
        is what makes a block barrier legal in this body -- and it stays
        illegal under the size guard, whose condition is only `MULT`-uniform.
        """
        from tensorforge.backend.pir.core import SIZE, Uniformity

        index = self._section_index
        queue = f'launchQueue{index}'
        lexic = self._context.target.lexic

        # Ahead of the loop, where the section's binding of the first element
        # answers rather than the loop's.
        lookahead = self._context.get_user_options().enable_wrap_loads
        peel = self._peel_index(builder) if lookahead else None
        with builder.while_(self._block_id(), hint=self._batch(0),
                            index_type=SIZE,
                            uniform=Uniformity.MULT) as loop:
            loop._peel_index = peel
            self._induction = loop.induction
            # Only `batchId0`: this traversal binds no lookahead, because the
            # next element is whatever the queue answers and there is nothing
            # to compute it from ahead of time.  So an address naming
            # `batchId1` in here is naming the *prologue's* binding, which is a
            # different element -- and it says so rather than resolving
            # against a name that happens to be in scope.
            try:
                with BatchLoop.batch_indices(builder) as bound:
                    bound[self._batch(0)] = loop.induction
                    self._entry_frame = bound
                    if lookahead:
                        self._queried_lookahead(builder, loop, index, queue,
                                                lexic)
                    else:
                        self._queried_body(builder, loop, index, queue, lexic)
            finally:
                self._induction = None
                self._entry_frame = None

    def _queried_lookahead(self, builder, loop, index, queue, lexic) -> None:
        """The body of the queried traversal where a pass moves transfers
        ahead for the next element (`pir.wrap`): that element is the one the
        queue answers next, read off it at the top (`ClusterLaunchCursor.peek`,
        two requests in flight at least -- the generator refuses less).

        The loop names it (`next`) as a counted loop names its successor:
        held where there is none -- past the last block, or a row past the
        end -- at this element, or at element 0 where this one is past the
        end too, so that what is fetched for it is an element that exists.
        The first element, the section's start clamped into range, it names
        as well (`_queried_loop`): a transfer peeled ahead of the loop fetches
        for it.

        The size check and the mask are one element guard, the guard a pass
        finds the element's statements in: nested, the transfers would be
        two constructs deep.  The flag is read only for an element in range,
        as `&&` reads it.
        """
        from tensorforge.backend.pir.core import (INDEX, SIZE, BOOL, Access,
                                                  Effect, MemSpace, Uniformity)
        count = self._count(builder)
        ahead = builder.call(
            f'launchCursor{index}.peek', INDEX, queue, hint='ahead',
            pure=False, movable=False, effect=Effect.READ,
            accesses=(Access(Effect.READ, MemSpace.SHARED, queue),),
            uniform=Uniformity.BLOCK, materialize=True)
        rows = builder.op('mul', INDEX, lexic.block_dim_y, ahead,
                          hint='aheadRow')
        element = builder.op('add', SIZE, builder.thread_id('y'), rows,
                             hint='aheadElement')
        granted = builder.op('ge', BOOL, ahead, 0, hint='aheadGranted')
        fits = builder.op('lt', BOOL, element, count, hint='aheadInBatch')
        valid = builder.op('and', BOOL, granted, fits, hint='aheadValid')
        inside = builder.op('lt', BOOL, loop.induction, count, hint='inrange')
        held = builder.op('select', SIZE, inside, loop.induction, 0,
                          hint='held')
        loop._next_index = builder.op('select', SIZE, valid, element, held,
                                      hint=self._batch(1), escapes=True)
        loop._flag_word = self._flag_word()
        cond = inside
        if self._flags is not FlagMode.ABSENT:
            flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
            read = f'static_cast<bool>({flags}[{{0}}])'
            if self._flags is FlagMode.OPTIONAL:
                read = f'({flags} == nullptr || {read})'
            cond = builder.decl_expr(
                'const bool allowed', f'{{0}} < {self._num_elements()} && '
                f'{read}', BOOL, None, args=(loop.induction,),
                hint='allowed', extern='allowed')
        with builder.if_(cond, attrs=(('guard', 'element'),)):
            self._emit_guarded(builder, list(self._region))
        # As in `_queried_body`: outside the guard, which the rows of a
        # block decide differently, since `next` carries a block barrier.
        # It answers what `peek` answered, and lets the slot go.
        nxt = builder.call(
            f'launchCursor{index}.next', INDEX, queue,
            hint='next', pure=False, movable=False,
            effect=Effect.BARRIER,
            accesses=(Access(Effect.READ | Effect.WRITE,
                             MemSpace.SHARED, queue),),
            uniform=Uniformity.BLOCK, materialize=True)
        loop.exit_when(builder.op('lt', BOOL, nxt, 0, hint='drained'))
        offset = builder.op('mul', INDEX, lexic.block_dim_y, nxt, hint='row')
        loop.yield_(builder.op('add', SIZE, builder.thread_id('y'), offset,
                               hint=self._batch(0)))

    def _queried_body(self, builder, loop, index, queue, lexic) -> None:
        """The body of the queried traversal, once its index is published."""
        from tensorforge.backend.pir.core import (INDEX, SIZE, BOOL, Access,
                                                  Effect, MemSpace, Uniformity)
        guard = builder.op('lt', BOOL, loop.induction,
                           self._count(builder), hint='inrange')
        with builder.if_(guard):
            self._emit_body(builder)
        # Outside the size guard, deliberately.  The barrier `next`
        # carries separates one element's shared memory from the next
        # one's, and the guard is per element: the rows of a block
        # hold different elements, so a barrier inside it is reached
        # by some rows and not others.  That does not reliably
        # deadlock -- `bar.sync` pairs arrivals by barrier *number*,
        # so the rows that skipped rendezvous at the next one instead
        # and the loop limps on one barrier out of step, reusing the
        # tile an iteration early.
        nxt = builder.call(
            f'launchCursor{index}.next', INDEX, queue,
            hint='next', pure=False, movable=False,
            effect=Effect.BARRIER,
            accesses=(Access(Effect.READ | Effect.WRITE,
                             MemSpace.SHARED, queue),),
            uniform=Uniformity.BLOCK, materialize=True)
        loop.exit_when(builder.op('lt', BOOL, nxt, 0, hint='drained'))
        # The successor index, in the same shape the initial one has.
        # `threadIdx.y` is the multiplication's index and says so, so
        # the sum comes out `MULT` without anyone claiming it.
        offset = builder.op('mul', INDEX, lexic.block_dim_y, nxt,
                            hint='row')
        loop.yield_(builder.op('add', SIZE, builder.thread_id('y'),
                               offset, hint=self._batch(0)))

    def _gen_grouped(self, writer) -> None:
        """One traversal for a whole group of rows.

        The loop is driven by the group leader, whose index is the lowest in
        the group, so it runs as often as the row that has the most to do and
        no row is cut short.  Every row of the group therefore reaches the same
        barriers the same number of times, which is the whole point: the rows
        share a wave, so a barrier cannot separate them and each one has to
        arrive.
        """
        if (self._mults_per_block is not None
                and self._trip is not Trip.LANE_GROUP
                and (self._mults_per_block - self._producer_rows)
                % self._group_size):
            raise InternalError(
                f'a block of {self._mults_per_block} multiplications does not '
                f'hold whole groups of {self._group_size}')
        # The group a wave-collective instruction asked for is traversed as
        # IR, and so is the multi-element layout's where its staging is by
        # asynchronous copies, which the transfer passes take one trip ahead
        # (`pir.wrap`, `element_group.async_staging`); the block-wide group
        # is emitted as text.
        from tensorforge.plan.element_group import async_staging
        if ((self._narrow_group or (self._trip is Trip.ELEMENT_GROUP
                                    and async_staging(self._context)))
                and self._mode is LoopMode.PERSISTENT
                and hasattr(writer, 'for_')):
            self._gen_grouped_ir(writer)
            return
        if self._producer_rows:
            raise InternalError('a producer\'s rows traversed as text: the '
                                'group\'s start is the IR traversal\'s')
        self._refuse_stack('a group of rows traversed as text')
        self._declare_lane(writer)
        self._declare_windows_early(writer, list(self._region))
        # The group takes every trip together, which is the point of driving
        # it from the leader; the head is text, so the IR is told.
        uniform = self.uniform_scope()
        if self._mode is LoopMode.PERSISTENT:
            with writer.For(f'size_t {self._group_batch()} = '
                            f'{self._group_start()}; '
                            f'{self._group_batch()} < {self._stacks()}; '
                            f'{self._group_batch()} += {self._stride}',
                            uniform=uniform, batch=True):
                mask = self._declare_row_element(writer)
                self._lookahead_bindings(writer)
                with self._spelled_indices(writer), \
                        elementmask.element_mask(None, mask):
                    self._emit_guarded(writer, list(self._region))
            return
        writer(f'const size_t {self._group_batch()} = {self._group_start()};')
        with writer.If(f'{self._group_batch()} < {self._stacks()}',
                       uniform=uniform):
            mask = self._declare_row_element(writer)
            with self._spelled_indices(writer), \
                    elementmask.element_mask(None, mask):
                self._emit_guarded(writer, list(self._region))

    @contextmanager
    def _spelled_indices(self, writer):
        """Publish the indices a traversal spelled as text declares.

        Through the seam, as values bound to the names the text declares: a
        body built inside then takes the element this traversal is on, not the
        section's bindings ahead of it, which the innermost published frame
        would otherwise answer with.
        """
        if not hasattr(writer, 'batch_id'):
            yield
            return
        with BatchLoop.batch_indices(writer) as bound:
            for n in range(self._lookahead + 1):
                bound[self._batch(n)] = writer.batch_id(n)
            if any(getattr(i, 'reads_the_group', False)
                   for i in self._region):
                # The block's first element and the mask of any of its own,
                # as the traversal in IR publishes them: what a lane reads
                # another's element by (`multi_element.rowpart`).
                from tensorforge.backend.pir.core import SIZE, Uniformity
                cond, kind, space = self._holds_element()
                bound[GROUP_KEY] = writer.extern_value(
                    self._group_batch(), SIZE, uniform=Uniformity.BLOCK,
                    hint='group')
                bound[MASK_KEY] = (
                    lambda w, element, n=[0]: self._element_active(
                        w, element, cond, kind, space, n))
            yield

    def _holds_element(self) -> tuple:
        """Whether an element, `{0}`, is one of the batch, as text: within the
        count and, where the section has them, its flag set, folded into it
        as the text path folds it -- `&&` keeps a row past the end from
        reading; and what it reads."""
        from tensorforge.backend.pir.core import Effect, MemSpace
        cond = '{0} < ' + self._num_elements()
        if self._flags is FlagMode.ABSENT:
            return cond, Effect.NONE, None
        flags = f'{GeneralLexicon.FLAGS_NAME}{self._count_index}'
        read = f'static_cast<bool>({flags}[{{0}}])'
        if self._flags is FlagMode.OPTIONAL:
            read = f'({flags} == nullptr || {read})'
        return f'{cond} && {read}', Effect.READ, MemSpace.GLOBAL

    def _gen_grouped_ir(self, writer) -> None:
        """`_gen_grouped`'s persistent traversal, as IR.

        Spelled as text, the lane, the mask, the element and the lookahead
        clamps would be statements that declare no accesses, so every pass
        reasoning about the body -- the allocator and the barrier placement
        among them -- would have to assume each touches everything.  As values they are arithmetic and
        one declared read of the flags, and the loop is one the IR can see.

        The start stays text, as it does for the per-row loop: a bound carries
        no uniformity then, and the induction states it -- the group's, which
        is what a wave-wide rendezvous inside needs.
        """
        from tensorforge.backend.pir.core import BOOL, SIZE, Effect
        lexic = self._context.target.lexic
        self._declare_windows_early(writer, list(self._region))
        # Where each multiplication reads its row as the wave's, the row's
        # place in its group says so: `pir.rows` gives each multiplication a
        # copy of what reads memory through it, with the place a constant.
        # Not for a stack of elements a trip, whose masks are no row's.
        wave = self._wave_rows if self._stack == 1 else 0
        lane = writer.op('rem', SIZE, writer.thread_id('y'), self._group_size,
                         hint=self._lane(),
                         attrs=((('mult_lane', self._group_size),) if wave
                                else ()))
        start = (f'({lexic.thread_idx_y} - {lexic.thread_idx_y} % '
                 f'{self._group_size}) + {lexic.block_dim_y} * '
                 f'({lexic.block_idx_x})')
        if self._producer_rows:
            # The group is the block's first rows, whatever row this is: a
            # producer's row takes the group's trips (`producer_rows`).
            start = f'{self._group_size} * ({lexic.block_idx_x})'
        if wave:
            # The group's first element is the same on every lane of its
            # wave.  Read as the wave's, the loop counts on the scalar unit,
            # and so does each multiplication's row, that plus a constant --
            # and with it what the row reads.
            start = lexic.first_lane(start, wave, 'unsigned')
        # The group's: the block's where the block is one group, whose
        # multiplications then all take the same trips (`uniform_scope`) --
        # as a block barrier in the body needs, which `pir.shards` puts there
        # for what the whole block copies in.
        with self._group_loop(writer, start) as (loop, group):
            row = writer.op('add', SIZE, group, lane, hint='row')
            # One named declaration, because every global write spells the
            # mask as text (`Symbol.store`).
            cond, kind, space = self._holds_element()
            args = (row,)
            actives = None
            if self._stack > 1:
                # The row's stack is one to compute where any of its elements
                # is; each element's mask is the row's own, a row past the end
                # having none.
                actives = self._stack_actives(writer, row)
                cond = ' || '.join(f'{{{e}}}' for e in range(self._stack))
                kind, space, args = Effect.NONE, None, tuple(actives)
            # The flag word is read through the row: once per multiplication
            # where each reads its row as the wave's (`pir.rows`).
            active = writer.decl_expr(f'const bool {self._active()}', cond,
                                      BOOL, None, kind=kind, space=space,
                                      args=args, hint=self._active(),
                                      extern=self._active(),
                                      attrs=((('per_mult', True),)
                                             if wave and kind is Effect.READ
                                             else ()))
            batch = writer.op('select', SIZE, active, row, group,
                              hint=self._batch(0))
            self._induction = batch
            try:
                with BatchLoop.batch_indices(writer) as bound:
                    bound[self._batch(0)] = batch
                    # The group's first element, and the mask of any
                    # element of it: what a producer's lanes take theirs by
                    # (`compute.multi_element`).
                    bound[GROUP_KEY] = group
                    bound[AHEAD_KEY] = (lambda w, group=group:
                                        self._group_ahead(w, group))
                    bound[MASK_KEY] = (
                        lambda w, element, cond=cond, kind=kind,
                        space=space, n=[0]: self._element_active(
                            w, element, cond, kind, space, n))
                    # The scheduled loop's trip count and schedule.
                    bound.update(self._trip_keys)
                    self._lookahead_bindings(writer, bound)
                    loop._next_index = self._first_lookahead
                    loop._element_index = batch
                    # Not where each multiplication reads its row as the
                    # wave's: `pir.rows` copies what an address reads
                    # through the row once per multiplication, the entry
                    # with it, and a value read once for the lanes would be
                    # left behind unread.
                    self._entry_frame = None if wave else bound
                    # No block around the body: the mask holds only the global
                    # writes, so every read runs on every trip -- the case
                    # `_emit_body` fences when the flags are absent, and here
                    # it is every case.  Without it, local_flux on gfx942 would
                    # hold the staged operators across the loop: 332 VGPRs and
                    # 76 AGPRs against 232 and 40 for the per-row loop.
                    fence = lexic.loop_body_fence()
                    if fence:
                        _loop_body_fence(writer, fence)
                    with elementmask.element_mask(active, self._active()), \
                            self._stacked(writer, batch, bound, actives), \
                            self._rows_per_mult(wave > 0):
                        self._emit_guarded(writer, list(self._region))
            finally:
                self._induction = None
                self._entry_frame = None

    @contextmanager
    def _group_loop(self, writer, start: str):
        """The group traversal's loop (`_gen_grouped_ir`), and the group's
        first element in it: counted, the groups a grid of them apart from
        the block's `start` -- or the high-order tile's groups by claims
        (`TileSchedule`): a loop whose carried value is the block's tile and
        its count of trips -- the tile in the low 32 bits, the count above --
        the first its own, `blockIdx.x`; the group the tile's `group_size`
        elements on, masked past the count as the counted loop masks them;
        at the foot every warp takes the next tile from the schedule's ring,
        and -1 ends the loop on the same trip for every warp.  No lookahead
        there: the next group is not known ahead of the trip's foot."""
        from tensorforge.backend.pir.core import BOOL, SIZE, Uniformity
        if self._schedule is None:
            with writer.for_(start, self._stacks(), self._stride,
                             hint=self._group_batch(), index_type=SIZE,
                             uniform=self.uniform_scope(),
                             peel_index=self._first_group(writer, start),
                             flag_word=self._flag_word()) as loop:
                yield loop, loop.induction
            return
        lexic = self._context.target.lexic
        schedule = TileSchedule(writer, lexic, self._group_size,
                                self._count(writer),
                                self._element_rows + self._producer_rows)
        first = writer.extern_value(lexic.block_idx_x, SIZE,
                                    uniform=Uniformity.BLOCK, hint='tile')
        with writer.while_(first, hint=f'{self._group_batch()}Tile',
                           index_type=SIZE, uniform=Uniformity.BLOCK) as loop:
            carried = loop.induction
            tile = writer.op('bitand', SIZE, carried, 0xFFFFFFFF, hint='tile')
            trips = writer.op('shr', SIZE, carried, 32, hint='trips')
            self._trip_keys = {TRIPS_KEY: trips, SCHEDULE_KEY: (schedule, tile)}
            try:
                yield loop, writer.op('mul', SIZE, tile, self._group_size,
                                      hint=self._group_batch())
            finally:
                self._trip_keys = {}
            lane0 = writer.op('eq', BOOL, writer.thread_id('x'), 0,
                              hint='first')
            nxt = schedule.take(writer, trips, lane0)
            loop.exit_when(writer.op('lt', BOOL, nxt, 0, hint='drained'))
            loop.yield_(writer.op('bitor', SIZE, writer.op(
                'shl', SIZE, writer.op('add', SIZE, trips, 1, hint='trips'),
                32, hint='tile'), nxt, hint='tile'))

    def _element_active(self, writer, element, cond, kind, space, count):
        """Whether `element` -- any of the group's -- is one of the batch, as
        the traversal says it of a row's own (`_gen_grouped_ir`): within
        the count and, where the section has them, its flag set."""
        from tensorforge.backend.pir.core import BOOL
        count[0] += 1
        name = f'{self._active()}e{count[0]}'
        return writer.decl_expr(f'const bool {name}', cond, BOOL, None,
                                kind=kind, space=space, args=(element,),
                                hint=name, extern=name)

    @contextmanager
    def _rows_per_mult(self, on: bool):
        """Publish whether each multiplication reads its row as the wave's
        (`wave_uniform_group_rows`), for the element pointers the body binds
        (`GetElementPtr._emit_binding`)."""
        lexic = self._context.target.lexic
        saved = getattr(lexic, 'rows_per_mult', False)
        lexic.rows_per_mult = on
        try:
            yield
        finally:
            lexic.rows_per_mult = saved

    def __str__(self) -> str:
        trip = (f'{self._trip.value}({self._group_size}) '
                if self._trip in (Trip.ELEMENT_GROUP, Trip.LANE_GROUP)
                else '')
        return (f'batchloop.{self._mode.value} {trip}'
                f'[{self._num_elements()}] '
                f'uniform={self.uniform_scope().name.lower()} '
                f'({len(self._region)} instructions)')

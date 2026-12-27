# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What is streamed through the block's shared memory a chunk at a time: a
step's operators (`_ring`, `_OperatorRing`), in the pieces an engine takes
them in (`_pieces`), and the elements' operand of the high-order tile
(`_InputChunks`)."""

from __future__ import annotations

from typing import Optional

from tensorforge.backend.instructions.compute.multi_element.access import (
    _address, _as_float, _bound, _hint, _index)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          Uniformity)
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.exceptions import InternalError


def _round_up(value: int, step: int) -> int:
    return -(-value // step) * step


def _plan(stage):
    """The emulated product a step of K takes on an asynchronous engine
    (`element_group.async_plan`, which the plan's check of F32's accuracy
    reads too, `tf32_refusal`): its products, `(A's half, B's half)`, in
    their order."""
    from tensorforge.generators.element_group import async_plan
    return async_plan(stage)


def _ring(trip, step, stages):
    """The step's ring in the block's shared memory (`element_group.
    RING_SLOTS` slots of `RING_CHUNK` rows of K of B, both halves where
    split), on 128 bytes, and the slot's size in elements."""
    from tensorforge.generators.element_group import (RING_CHUNK,
                                                      RING_SLOTS)
    width = max(st.width for st in stages)
    halves = 2 if stages[0].split else 1
    slot = RING_CHUNK * width * halves
    ring = trip.builder.alloc(trip.section.dtype, (RING_SLOTS * slot,),
                              MemSpace.SHARED,
                              arena=GeneralLexicon.TOTAL_SHR_MEM,
                              hint=_hint('r', step.dest), place_align=32)
    return ring, slot


def _ring_cells(trip, stage, k0, rows):
    """The hops of a chunk's cells over the block's threads (`_ring_fetch`,
    `_ring_put`): a hop's cell `(n, k)` -- row `n` of N, row `k` of the
    chunk's K -- the operator's `(row, col)` there and whether that is
    inside the stage's window, by hop; the last hop's lanes past the chunk
    take the first cell and `live` says which they are."""
    b = trip.builder
    (r0, r1), (d0, d1) = stage.window
    cells = rows * stage.width
    threads = 32 * trip.group.elements
    tid = b.op('add', INDEX, trip.lane, b.op('mul', INDEX, trip.slot, 32,
                                             hint='tid'), hint='tid')
    for hop in range(0, cells, threads):
        index = _index(b, 'add', tid, hop, 'i')
        live = None
        if hop + threads > cells:
            live = b.op('lt', BOOL, index, cells, hint='in')
            index = b.op('select', INDEX, live, index, 0, hint='i')
        n = b.op('div', INDEX, index, rows, hint='n')
        k = b.op('rem', INDEX, index, rows, hint='k')
        row = _index(b, 'add', n, stage.n0, 'r')
        col = _index(b, 'add', k, d0 + k0, 'c')
        inside = b.op('and', BOOL, b.op(
            'and', BOOL, b.op('ge', BOOL, row, r0, hint='in'),
            b.op('lt', BOOL, row, r1, hint='in'), hint='in'),
            b.op('lt', BOOL, col, d1, hint='in'), hint='in')
        yield n, k, row, col, inside, live


def _ring_fetch(trip, stage, k0, rows) -> list:
    """Rows `k0` to `k0 + rows` of K of the stage's B as the kernel is
    handed it, into registers: a value a hop of the block's threads over the
    chunk's cells (`_ring_cells`), read as `MultiElementOperators.
    _canonical` reads it -- a cell outside the window reads the operator's
    first, which `_ring_put` takes for a zero.  No load waits for another,
    and nothing reads them before the chunk is put: the loads are in flight
    while the engine multiplies the chunk before (`_pieces`)."""
    b = trip.builder
    fp = trip.fp
    source = _bound(b, trip.symbols[id(stage.tensor)])
    values = []
    for _, _, row, col, inside, _ in _ring_cells(trip, stage, k0, rows):
        address = b.op('select', INDEX, inside,
                       _address(b, stage.tensor, row, col), 0, hint='a')
        values.append(b.load(source, address, type_=fp, hint='k'))
    return values


def _ring_put(trip, stage, ring, at, k0, rows, values) -> None:
    """The chunk `_ring_fetch` read into the ring from element `at` on, in
    the canonical K-major order over `rows` -- core matrices of eight rows of
    N by four of K, 128 bytes apart along K and `rows` x 32 along N -- the
    upper halves, then the lower: every thread of the block its hops' cells,
    zeros outside the window -- past its contraction too
    (`element_group.Stage`).  The engine reads them through the async
    proxy: the caller fences and meets."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    b = trip.builder
    fp = trip.fp
    cells = rows * stage.width
    for (n, k, _, _, inside, live), value in zip(
            _ring_cells(trip, stage, k0, rows), values):
        value = b.op('select', fp, inside, value, b.const(0.0, fp),
                     hint='k')
        place = b.op('add', INDEX, b.op('add', INDEX, b.op(
            'mul', INDEX, b.op('div', INDEX, n, 8, hint='s'), rows * 8,
            hint='s'), b.op('mul', INDEX, b.op('div', INDEX, k, 4,
                                               hint='s'), 32, hint='s'),
            hint='s'), b.op('add', INDEX, b.op(
                'mul', INDEX, b.op('rem', INDEX, n, 8, hint='s'), 4,
                hint='s'), b.op('rem', INDEX, k, 4, hint='s'), hint='s'),
            hint='s')
        place = _index(b, 'add', place, at, 's')
        if stage.split:
            (upper, lower), = nvidia.tfconvert(b, [value])
            b.store(ring, _as_float(b, upper), place, predicate=live)
            b.store(ring, _as_float(b, lower),
                    b.op('add', INDEX, place, cells, hint='s'),
                    predicate=live)
        else:
            b.store(ring, value, place, predicate=live)


class _Piece:
    """A piece of a step's B the engine multiplies through descriptors:
    the rows `k0` to `k0 + rows` of K of a product's stage, in the
    canonical K-major order over `rows` from element `at` of `buffer` --
    the resident stage, whole (`rows` its depth), or a slot of the step's
    ring (`_pieces`)."""

    def __init__(self, product, stage, k0, rows, buffer, at, lo=0,
                 width=None):
        self.product, self.stage = product, stage
        self.k0, self.rows = k0, rows
        self.buffer, self.at = buffer, at
        #: The rows of N it holds, from the stage's first: its whole width,
        #: or the high-order tile's span of it (`element_group.
        #: tile_chunks`), D's columns `lo` on.
        self.lo = lo
        self.width = stage.width if width is None else width

    def descriptors(self, b, kt, form, column: int = 0):
        """The descriptors of the step of K at `kt` of the piece: the upper
        halves', and the lower halves' where the stage is split -- or each
        of its three BF16 terms' (`Stage.form`) -- from its `column` of N
        on, a multiple of eight, each eight a core matrix's SBO on.  `at` is
        a number, or a value where the piece's slot of a ring is one
        (`_OperatorRing`).  In four-byte words: BF16's terms two to a word,
        the descriptors of BF16 over them."""
        from tensorforge.backend.pir.engines import MatrixDescType
        size = self.stage.size
        elem = Datatype.TF32 if size == 4 else Datatype.BF16
        desc = MatrixDescType(elem, lbo=self.stage.leading,
                              sbo=self.rows * 8 * size, form=form)
        half = self.rows * self.width * size // 4
        return [b.matrix_desc(self.buffer, _index(
                    b, 'add', self.at, h * half + kt * 2 * size
                    + column * self.rows * size // 4, 'b'), desc=desc,
                    hint='b')
                for h in range(self.stage.parts)]


def _pieces(trip, step):
    """A step's B as the engine takes it (`_Piece`), and how the next piece
    gets where it is read: the resident stages, a piece a product; or, where
    they are streamed (`Stage.streamed`), the chunks of the step's ring
    (`_ring`), each product's depth cut at `RING_CHUNK`, the slots in turn,
    and a callable that puts piece `i` into its slot (`_ring_put`) and
    reads piece `i + 1` ahead (`_ring_fetch`) -- None for the resident
    ones."""
    from tensorforge.generators.element_group import (RING_CHUNK,
                                                      RING_SLOTS)
    section = trip.section
    stages = [section.stage(p.first.tensor, (p.rows, p.depth))
              for p in step.products]
    if not stages[0].streamed:
        return [_Piece(p, st, 0, st.depth,
                       trip.operators[(id(st.tensor), st.window)], 0)
                for p, st in zip(step.products, stages)], None
    ring, slot = _ring(trip, step, stages)
    pieces = []
    for product, stage in zip(step.products, stages):
        for k0 in range(0, stage.depth, RING_CHUNK):
            at = (len(pieces) % RING_SLOTS) * slot
            pieces.append(_Piece(product, stage, k0,
                                 min(RING_CHUNK, stage.depth - k0), ring,
                                 at))

    # A chunk is read a piece ahead: putting piece `i` into its slot, the
    # block issues the loads of piece `i + 1`, which the engine's products of
    # piece `i` and the waits behind them hide, and puts them a piece later.
    # Read where it is put, the load was a latency a hop the block sat out
    # before every chunk (p5d's ncu: 46 % of tcgen05's samples at o8).
    ahead = {}

    def fetch(i):
        piece = pieces[i]
        return _ring_fetch(trip, piece.stage, piece.k0, piece.rows)

    def copy(i):
        piece = pieces[i]
        values = ahead.pop(i) if i in ahead else fetch(i)
        _ring_put(trip, piece.stage, ring, piece.at, piece.k0, piece.rows,
                  values)
        if i + 1 < len(pieces):
            ahead[i + 1] = fetch(i + 1)
    return pieces, copy


def _trip_count(trip):
    """The block's count of its trips, 0 on, as both roles read it off the
    group's first element (`MultiElementSection._ring`): the block's trips
    are its groups in turn, `gridDim.x` groups apart -- or, where the
    high-order tile's blocks take their tiles by claims, the count the
    scheduled loop carries (`batch_loop.TRIPS_KEY`)."""
    from tensorforge.backend.instructions.batch_loop import (BatchLoop,
                                                             GROUP_KEY,
                                                             TRIPS_KEY)
    found = getattr(trip, 'trips', None)
    if found is not None:
        return found
    b = trip.builder
    bound = BatchLoop.indices_in(b)
    if not bound or GROUP_KEY not in bound:
        raise InternalError('a ring\'s trip outside the element group\'s '
                            'loop')
    if TRIPS_KEY in bound:
        trip.trips = b.op('add', INDEX, bound[TRIPS_KEY], 0, hint='k')
        return trip.trips
    block = b.extern_value('blockIdx.x', INDEX, uniform=Uniformity.BLOCK,
                           hint='bid')
    grid = b.extern_value('gridDim.x', INDEX, uniform=Uniformity.GRID,
                          hint='grid')
    trip.trips = b.op('div', INDEX, b.op('sub', INDEX, b.op(
        'div', INDEX, bound[GROUP_KEY], trip.group.elements, hint='k'),
        block, hint='k'), grid, hint='k')
    return trip.trips


class _InputChunks:
    """The high-order tile's I streamed in chunks (`element_group.TileRows.
    chunk`): a ring of its own of `cslots` slots in the block's shared
    memory for the whole body, each a chunk of every element -- element
    `e`'s rows `[lo, lo + rows)` of I's box, a column `rows` floats from the
    next, the elements `rows x width` apart -- handed over by the ring's
    barriers alone: full counting the producer's arrival and the chunk's
    bytes, empty a consumer warp's arrival each (`_tile_consumers`), behind
    its reads of every block of the chunk.  A trip's rounds are its chunks
    in the order the blocks of K read them, a pass's again (`element_group.
    tile_input_rounds`): round `i` of trip `t` is the ring's `t R + i`."""

    def __init__(self, buffer, ring, storage, rows, elements, order,
                 table=None, per_element=None):
        self.buffer, self.ring, self.storage = buffer, ring, storage
        #: The group's pointers to I a trip, in shared memory, where the
        #: elected lane's copies take them once a trip (`TileRows.pointers`
        #: `trip`); or None.
        self.table = table
        #: Rows of K a chunk; I's columns; a slot's elements, an element's
        #: chunk `per_element` from the next (`element_group.chunk_floats`).
        self.rows = rows
        self.width = buffer.cols[1] - buffer.cols[0]
        self.per_element = per_element or rows * self.width
        self.size = elements * self.per_element
        #: The chunk of each round of a trip.
        self.order = order

    def base(self, trip):
        """The ring's round of the trip's first chunk."""
        return _index(trip.builder, 'mul', _trip_count(trip),
                      len(self.order), 'ic')

    def round(self, trip, i, base):
        """Round `i` of the trip -- a number or a value -- as the ring's
        slot, the parity of its phase, and where the slot starts."""
        b = trip.builder
        slot, parity = b.ring_round(self.ring, _index(b, 'add', base, i,
                                                      'ic'), hint='ik')
        return slot, parity, b.op('mul', INDEX, slot, self.size, hint='ia')

    def row(self, builder, h):
        """The first row of chunk `h` of I's box, a number or a value."""
        return _index(builder, 'add', _index(builder, 'mul', h, self.rows,
                                             'ir'), self.buffer.rows[0], 'ir')

    def take(self, trip, slot, parity) -> None:
        """A consumer's wait for the slot's chunk as its bytes land."""
        trip.builder.ring_take(self.ring, slot, parity,
                               writes=[self.storage])

    def release(self, trip, slot, when=None) -> None:
        """The slot back, behind the warp's reads of it: the warp's barrier
        and its first lane's arrival -- where `when` holds, a value the
        warp agrees on, if given."""
        b = trip.builder
        b.barrier(Participants.WAVE)
        first = b.op('eq', BOOL, trip.lane, 0, hint='first')
        if when is not None:
            first = b.op('and', BOOL, first, when, hint='first')
        b.ring_release(self.ring, slot, first)


class _OperatorRing:
    """A step's B streamed prepared (`element_group.Stage.prepared`): the
    table of the generated file its halves are in (`element_group.
    prepared_table`), cut into chunks (`element_group.ring_chunks`), and a
    ring of `slots` slots in the block's shared memory that the block's
    first thread fills by bulk copies from the table, a chunk a slot, the
    slots handed over on a pair of mbarriers each (`IRBuilder.
    mbarrier_ring`): the full side counts that thread's arrival and the
    chunk's bytes, the empty side the consumers -- tcgen05's commit of the
    chunk's products, or each element warp's arrival behind its wait for
    them on wgmma.

    The products hold a slot for the ring's `hold` chunks
    (`engines.RingSpec.hold`), its own and the ones after it: tcgen05's
    commit gives it back as soon as they complete, wgmma's warps behind the
    wait that retires them -- by default the wait behind the next chunk.
    The first thread fills the first `lead` chunks of a trip at the trip's
    head (`head`), and every later chunk into the slot the chunk `slots`
    before it read, as soon as the products of that one let it go
    (`ahead`): never past the trip's last chunk, so that no copy is in
    flight where a trip ends.  The chunks are counted across the block's
    trips (`_trip_count`) -- chunk `i` of a pass `p` of the step in trip `t`
    is round `((t P + p) C + i)` of the ring, `P` the step's passes (the
    tiles a warpgroup takes, one on the volume) and `C` its chunks -- the
    slot that modulo `slots`, the phase its round's."""

    def __init__(self, step, ring, storage, size, chunks, table, offsets,
                 volumes, stages, length):
        self.step, self.ring, self.storage = step, ring, storage
        #: Elements a slot holds: the largest chunk.
        self.size = size
        self.chunks = chunks
        #: The table's name, where each chunk starts in it and how many
        #: elements it is, and the stages of the step's products.
        self.table, self.offsets, self.volumes = table, offsets, volumes
        self.stages = stages
        self.length = length
        self.passes = 1

    @property
    def slots(self) -> int:
        return self.ring.slots

    @property
    def hold(self) -> int:
        """How many chunks the products hold a slot for (`Ring.hold`)."""
        return self.ring.hold

    @property
    def lead(self) -> int:
        """How many chunks past the one in hand the first thread fills
        (`head`, `ahead`): into the slot the products gave back last.  On
        wgmma, `slots - hold + 1` -- the warps give a chunk's slot back
        behind the wait that retired its products, and the chunk `slots`
        past it may go in at once (`slots - 1` at the default hold of 2).
        On tcgen05 one fewer: the commit of a chunk's products arrives once
        they complete, and the issuing thread, which fills the ring, takes
        the slot of the chunk before, so as never to wait for the products
        it has just committed."""
        return self.slots - self.hold + (self.step.lowering != 'tcgen05')

    def round(self, trip, i, base=None, offset=None):
        """The ring's round of chunk `i + offset` of the trip's step, its
        slot and the parity of its phase, as values -- and where the slot
        starts in the ring's buffer.  Numbered by the trip where the high-
        order tile says so (`TileRows.slots` `trip`, `_by_trip`); there an
        `offset` given says `i` is a multiple of the slots."""
        b = trip.builder
        tile = trip.section.tile
        if tile is not None and tile.slots == 'trip':
            return self._by_trip(trip, i, offset)
        if base is None:
            base = self.base(trip, 0)
        g = _index(b, 'add', _index(b, 'add', base, i, 'g'), offset or 0,
                   'g')
        slot, parity = b.ring_round(self.ring, g, hint='bk')
        return slot, parity, b.op('mul', INDEX, slot, self.size, hint='bs')

    def _by_trip(self, trip, i, offset):
        """`round` with the ring numbered by the trip, as A's is (`_Fold.
        round`): chunk `c = i + offset` takes slot `c % slots` every trip,
        the slot used `ceil((chunks - slot) / slots)` times a trip, its rounds
        counted over the trips (`_trip_count`).  Where `i` is a number, or a
        multiple of the slots -- the group loop's base, written out a slot at
        a time (`_tcgen05_groups`) -- the slot is the number `offset %
        slots` and its parity a sum of the trip's and numbers; a value
        otherwise."""
        b = trip.builder
        slots, count = self.slots, len(self.chunks)
        trips = _trip_count(trip)
        if isinstance(i, int) or offset is not None:
            chunk = (i if isinstance(i, int) else 0) + (offset or 0)
            s_ = chunk % slots
            uses = -(-(count - s_) // slots)
            # The round in the trip: the chunk's index over the slots, the
            # loop's base apart where it is a value.
            within = chunk // slots if isinstance(i, int) else _index(
                b, 'add', b.op('div', INDEX, i, slots, hint='bkr'),
                chunk // slots, 'bkr')
            parity = b.op('rem', INDEX, _index(b, 'add', _index(
                b, 'mul', trips, uses, 'bkr'), within, 'bkr'), 2, hint='bkp')
            return b.const(s_, INDEX), parity, s_ * self.size
        s_ = b.op('rem', INDEX, i, slots, hint='bks')
        uses = b.op('div', INDEX, b.op('sub', INDEX, count + slots - 1, s_,
                                        hint='bku'), slots, hint='bku')
        parity = b.op('rem', INDEX, b.op('add', INDEX, b.op(
            'mul', INDEX, trips, uses, hint='bkr'), b.op(
            'div', INDEX, i, slots, hint='bkr'), hint='bkr'), 2, hint='bkp')
        return s_, parity, b.op('mul', INDEX, s_, self.size, hint='bs')

    def base(self, trip, pass_):
        """The round of the first chunk of pass `pass_` of the trip."""
        b = trip.builder
        count = len(self.chunks)
        trips = _trip_count(trip)
        return _index(b, 'mul', _index(b, 'add', _index(
            b, 'mul', trips, self.passes, 'g'), pass_, 'g'), count, 'g')

    def issue(self, trip):
        """The block's first thread, which fills the ring."""
        b = trip.builder
        return b.op('eq', BOOL, b.op('add', INDEX, trip.lane, b.op(
            'mul', INDEX, trip.slot, 32, hint='tid'), hint='tid'), 0,
            hint='issue')

    def table_value(self, trip):
        """The table as a buffer of global memory: what the bulk copies
        read, by its name in the generated file -- floats, or words of two
        BF16 terms (`element_group.table_type`)."""
        from tensorforge.backend.pir.core import BufferType
        dtype = (Datatype.F32 if self.stages[0].form == '3xtf32'
                 else Datatype.U32)
        return trip.builder.extern_value(
            self.table, BufferType(dtype, (self.length,),
                                   MemSpace.GLOBAL, readonly=True),
            uniform=Uniformity.GRID, hint='bk')

    def fill(self, trip, j, base, issue) -> None:
        """Chunk `j` into its slot, by the thread `issue` picks -- under
        a branch it takes, as the wait is that thread's: the slot back from
        its last round's consumers, the copy of the chunk from the table,
        and the arrival that announces its bytes on the slot's full side."""
        from tensorforge.backend.pir.build import RingSlot
        b = trip.builder
        slot, parity, at = self.round(trip, j, base)
        b.ring_acquire(self.ring, slot, parity, writes=[self.storage])
        token = b.copy_bulk(self.storage, self.table_value(trip),
                            barrier=RingSlot(self.ring, slot),
                            dst_index=(at,), src_index=(self.offsets[j],),
                            elems=self.volumes[j], predicate=issue)
        b.ring_publish(self.ring, slot, issue,
                       tx=self.volumes[j] * Datatype.F32.size(),
                       tokens=[token])

    def head(self, trip, base=None, when=None) -> None:
        """The first `lead` chunks of the trip's step -- of its pass at
        `base` -- by the block's first thread, where `when` holds too: at
        the trip's head, behind which the trip stages and mixes while they
        land."""
        b = trip.builder
        issue = self.issue(trip)
        if base is None:
            base = self.base(trip, 0)
        cond = issue if when is None else b.op('and', BOOL, issue, when,
                                               hint='issue')
        with b.if_(cond):
            for j in range(min(self.lead, len(self.chunks))):
                self.fill(trip, j, base, issue)

    def ahead(self, trip, i, base) -> None:
        """Behind chunk `i`'s products and the release they let go: the
        chunk `lead` past `i` into the slot given back last, where the trip
        has it."""
        j = i + self.lead
        if j >= len(self.chunks):
            return
        b = trip.builder
        issue = self.issue(trip)
        with b.if_(issue):
            self.fill(trip, j, base, issue)

    def take(self, trip, i, base, issue=None, wait=True, form=None) -> list:
        """Chunk `i`'s slot as its bytes land -- the wait of the thread
        `issue` picks, or of every thread where it is None; none where the
        caller's wait was it (`wait` False) -- and its pieces (`_Piece`) in
        the slot.  `form` how the thread waits (`engines.ring_wait`)."""
        b = trip.builder
        slot, parity, at = self.round(trip, i, base)
        if wait and issue is None:
            b.ring_take(self.ring, slot, parity, writes=[self.storage],
                        form=form)
        elif wait:
            with b.if_(issue):
                b.ring_take(self.ring, slot, parity, writes=[self.storage],
                            form=form)
        pieces, offset = [], 0
        for piece in self.chunks[i]:
            p, k0, rows = piece[:3]
            stage = self.stages[p]
            # The high-order tile's piece names its rows of N
            # (`element_group.tile_chunks`).
            lo, hi = piece[3:] or (0, stage.width)
            pieces.append(_Piece(self.step.products[p], stage, k0, rows,
                                 self.storage,
                                 _index(b, 'add', at, offset, 'b'), lo,
                                 hi - lo))
            # Every part of it, in four-byte words.
            offset += stage.parts * rows * (hi - lo) * stage.size // 4
        return pieces

    def release(self, trip, i, base, issue=None, offset=None) -> None:
        """Chunk `i + offset`'s slot back to its producer (`round`):
        tcgen05's products of it committed onto its empty side by the thread
        `issue` picks, which they arrive at once complete; elsewhere each
        warp's first lane's arrival, behind the warp's wait for them and the
        warp's barrier, which hands what every lane of it is done with to
        the arrival."""
        b = trip.builder
        slot, _, _ = self.round(trip, i, base, offset)
        if issue is not None:
            b.ring_release(self.ring, slot, issue, engine='tcgen05')
            return
        b.barrier(Participants.WAVE)
        b.ring_release(self.ring, slot,
                       b.op('eq', BOOL, trip.lane, 0, hint='first'))

    def flat_pieces(self):
        """Every piece of the step, chunk after chunk: `(chunk, piece)`."""
        return [(i, piece) for i, chunk in enumerate(self.chunks)
                for piece in chunk]


#: Where the four 8x8 matrices of a warp's A start in its 16 rows of a step
#: of K (`IRBuilder.matrix_load`'s `origins`): mma_sync's A of m16n8k8 over
#: TF32, which a warp of a warpgroup holds as wgmma's A from registers
#: (`nvidia.wgmma_a_fragment_bits`).
A_ORIGINS = ((0, 0), (8, 0), (0, 4), (8, 4))


def _wait_form(trip) -> Optional[str]:
    """How the high-order tile's mma warp waits for a slot (`TileRows.
    wait`): a form of `engines.RING_WAIT_FORMS`, or None to `try_wait`
    again -- as everywhere outside the tile."""
    tile = trip.section.tile
    if tile is None or tile.wait == 'try':
        return None
    return tile.wait

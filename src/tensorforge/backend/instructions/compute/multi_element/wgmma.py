# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The tiling of an operator step on Hopper's asynchronous engine
(`_wgmma`): D in the registers of a warpgroup, A from registers or shared
memory, B from shared memory; and the high-order tile on it
(`_wgmma_tile`)."""

from __future__ import annotations

from typing import Optional

from tensorforge.backend.instructions.compute.multi_element.access import (
    _address, _as_float, _index)
from tensorforge.backend.instructions.compute.multi_element.rings import (
    A_ORIGINS, _pieces, _plan, _round_up)
from tensorforge.backend.instructions.compute.multi_element.star import (
    _Fold, _star_numbers, _star_pieces, _star_quad)
from tensorforge.backend.instructions.compute.multi_element.steps import (
    _bulk_output, _d_writer, _group_index, _output_box, _output_put)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.exceptions import InternalError


def _wgmma(trip, step) -> None:
    """The tiling of an F32 operator step on wgmma (sm_90a), 3xTF32: a
    warpgroup takes tiles of 64 of the group's rows and the whole of N --
    the step's rows rounded to 8, one instruction -- D in its registers
    across the products (`wgmma_d_fragment_bits`), then handed to the
    destination as `_matrix` hands its own (`_d_writer`).

    A is wgmma's from registers, which a warp of the warpgroup holds as
    mma_sync's A, its 16 rows (`wgmma_a_fragment_bits`): ldmatrix over the
    pitched buffer, as `_matrix` loads it, then the two TF32 halves.  B is
    the product's stage in the canonical K-major order, its halves through
    two descriptors.  A step of K is the fence of the registers, the three
    products (`TF32_TERMS`), the commit and the wait for the group: the
    next step's A rewrites registers the products read.  Or, as
    `Options.wgmma_pending` asks, the wait leaves that many of the latest
    groups in flight: each step's A is in registers of its own, so the
    next step loads and splits its A while the last one's products run,
    and a wait retires the steps that many behind -- their A may be
    written again behind it -- and the last one, D's.

    Where B is streamed (`_pieces`), the first chunk is copied ahead; a
    chunk's steps of K take their A into registers of their own, and one
    commit closes them; while the engine multiplies, the block converts
    the next chunk into the other slot -- last read by the chunk before,
    which its wait retired -- from the registers it read it into a chunk
    before, and reads the one after it, then the wait, the fence of the
    async proxy and the block's barrier.  A chunk waits for itself whatever
    `wgmma_pending` says: the block's next copy writes the slot the chunk
    before read, which every warpgroup has to have retired.  Where B
    streams prepared (`_OperatorRing`), nobody converts it: every thread
    waits for a chunk's bytes, and the slots go back behind the waits
    (`_wgmma_ring`).

    The tile loop runs as often in every warpgroup -- the collective's
    arrival is the block's, a multiplication being a warp -- so that a
    warpgroup past the last tile multiplies the first rows again and
    writes nothing."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import (WARPGROUP_WARPS,
                                                      folded, matrix_shape)
    b = trip.builder
    section = trip.section
    fp = trip.fp
    rows, cols = step.rows, step.cols
    width = cols[1] - cols[0]
    height = rows[1] - rows[0]
    m_, n_, k_ = matrix_shape('wgmma', 90)
    n = _round_up(height, n_)
    M = trip.group.elements * width
    groups = trip.group.elements // WARPGROUP_WARPS
    tiles = -(-M // m_)
    passes = -(-tiles // groups)
    padded = passes * groups * m_ > M
    lane = trip.lane
    wg = b.op('div', INDEX, trip.slot, WARPGROUP_WARPS, hint='wg')
    warp = b.op('rem', INDEX, trip.slot, WARPGROUP_WARPS, hint='w')
    quad = b.op('div', INDEX, lane, 4, hint='q')
    inquad = b.op('rem', INDEX, lane, 4, hint='q')
    # ldmatrix.x4 (`IRBuilder.matrix_load`): lane `l` names row `l % 8 + 8
    # ((l / 8) % 2)` of the warp's 16 at column `4 (l / 16)` (`_matrix`).
    lrow = b.op('add', INDEX, b.op('rem', INDEX, lane, 8, hint='l'),
                b.op('mul', INDEX, b.op('rem', INDEX, b.op(
                    'div', INDEX, lane, 8, hint='l'), 2, hint='l'), 8,
                    hint='l'), hint='l')
    lcol = b.op('mul', INDEX, b.op('div', INDEX, lane, 16, hint='l'), 4,
                hint='l')
    layouts = (nvidia.wgmma_a_fragment_bits(), None,
               nvidia.wgmma_d_fragment_bits(n))
    write = _d_writer(trip, step)
    # The staged columns of the output where the step adds D by bulk
    # reductions (`_bulk_output`), ahead of the tiles that fill it.
    box = _output_box(trip, step) if step.output else None
    with b.for_(0, passes, 1, hint='t', uniform=Uniformity.BLOCK) as loop:
        tile = b.op('add', INDEX, wg, b.op('mul', INDEX, loop.induction,
                                           groups, hint='t'), hint='t')
        top = b.op('add', INDEX, b.op('mul', INDEX, tile, m_, hint='m'),
                   b.op('mul', INDEX, warp, 16, hint='m'), hint='m')
        lm = b.op('add', INDEX, top, lrow, hint='m')
        if padded:
            lm = b.op('select', INDEX, b.op('lt', BOOL, lm, M, hint='in'),
                      lm, 0, hint='m')
        accs = [b.declare(fp, hint='c', uniform=Uniformity.LANE)
                for _ in range(n // 2)]
        ring = trip.rings.get(id(step))
        star = folded(section, step)
        pieces, copy = (([], None) if ring is not None or star
                        else _pieces(trip, step))
        if star:
            _wgmma_star(trip, step, ring, loop.induction, accs, layouts, n,
                        b.op('mul', INDEX, tile, m_, hint='m'))
        elif ring is not None:
            _wgmma_ring(trip, step, ring, loop.induction, accs, lm, lcol,
                        layouts, n)
        # The groups committed and not retired, oldest first: the A
        # registers each read, and its descriptors.
        flight = []
        pending = (trip.context.get_user_options().wgmma_pending
                   if copy is None else 0)
        if copy is not None:
            copy(0)
            b.fence(FenceKind.PROXY)
            b.barrier(trip.meet)
        first = True
        for i, piece in enumerate(pieces):
            product, stage = piece.product, piece.stage
            group = section.buffer(product.second.tensor)
            source = trip.buffers[id(product.second.tensor)]
            plan = _plan(stage)
            k_lo = product.depth[0] + piece.k0
            registers, reads = list(accs), []
            for kt in range(0, piece.rows, k_):
                at = _group_index(b, lm, width, group, cols[0],
                                  _index(b, 'add', lcol, k_lo + kt, 'k'))
                halves = _wgmma_a(trip, group, source, at)
                bs = piece.descriptors(b, kt, 'wgmma')
                own = accs + halves[0] + halves[1]
                b.fence(FenceKind.REGISTERS, engine='wgmma', registers=own)
                for ia, ib in plan.products:
                    b.wgmma(n, halves[ia], bs[ib], accs,
                            scale_d=0 if first else 1, layouts=layouts,
                            term=(ia, ib), plan=plan)
                    first = False
                if copy is None:
                    b.commit_group('wgmma')
                    flight.append((halves[0] + halves[1], bs))
                    if len(flight) > pending:
                        flight = _wgmma_retire(b, flight, pending, accs)
                    continue
                registers += halves[0] + halves[1]
                reads += bs
            if copy is None:
                continue
            b.commit_group('wgmma')
            if i + 1 < len(pieces):
                copy(i + 1)
            b.matrix_wait('wgmma', 0, registers=registers, reads=reads)
            b.fence(FenceKind.PROXY)
            b.barrier(trip.meet)
        if flight:
            _wgmma_retire(b, flight, 0, accs)
        # D: register `i` of the lane is row `16 w + g + 8 ((i % 4) / 2)`,
        # column `8 (i / 4) + 2 t + i % 2` (PTX's D of m64nN).
        for i in range(n // 2):
            r = 8 * ((i % 4) // 2)
            m = b.op('add', INDEX, top, _index(b, 'add', quad, r, 'm'),
                     hint='m')
            col = b.op('add', INDEX, b.op('mul', INDEX, inquad, 2,
                                          hint='n'), 8 * (i // 4) + i % 2,
                       hint='n')
            if box is not None:
                live = b.op('lt', BOOL, col, height, hint='in')
                if padded:
                    live = b.op('and', BOOL, live, b.op(
                        'lt', BOOL, m, M, hint='in'), hint='in')
                _output_put(trip, step, box, b.op(
                    'select', INDEX, live, m, 0, hint='m'), col, accs[i],
                    live)
                continue
            # An output in blocks of rows: the column as the lane's part and
            # the register's (`_split_address`), `2 t` below seven.
            split = ((b.op('mul', INDEX, inquad, 2, hint='n'),
                      8 * (i // 4) + i % 2, 7)
                     if getattr(step.dest, 'row_blocks', None) is not None
                     else None)
            write(m, col, accs[i], ('w', r), padded, split=split)
    if box is not None:
        _bulk_output(trip, step, box)


def _wgmma_ring(trip, step, ring, pass_, accs, lm, lcol, layouts,
                n) -> None:
    """`_wgmma`'s products of pass `pass_` where B streams prepared through
    the step's ring (`_OperatorRing`): a chunk at a time every thread waits
    for the chunk's bytes; its steps of K load and split A as without the
    ring, each into registers of its own, and issue the products through
    descriptors into the slot; one commit closes the chunk.  Then the wait
    that leaves the ring's `hold - 1` latest chunks in flight -- by default
    this one, retiring the one before -- retires the chunk `hold - 1`
    back, which each warp's first lane gives back to the ring -- ahead of
    the block's first thread's wait for that slot, which fills the chunk
    `lead` ahead into it (`_OperatorRing.lead`).  Behind the last chunk,
    the wait for all of them, and the slots still held given back.  A later
    pass's first chunks are filled at its head, as the trip's head filled
    the first pass's."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import matrix_shape
    b = trip.builder
    section = trip.section
    cols = step.cols
    width = cols[1] - cols[0]
    _, _, k_ = matrix_shape('wgmma', 90)
    base = ring.base(trip, pass_)
    if ring.passes > 1:
        ring.head(trip, base, when=b.op('gt', BOOL, pass_, 0, hint='later'))
    flight, first = [], True
    for i in range(len(ring.chunks)):
        registers, reads = [], []
        for piece in ring.take(trip, i, base):
            product, stage = piece.product, piece.stage
            group = section.buffer(product.second.tensor)
            source = trip.buffers[id(product.second.tensor)]
            k_lo = product.depth[0] + piece.k0
            for kt in range(0, piece.rows, k_):
                at = _group_index(b, lm, width, group, cols[0],
                                  _index(b, 'add', lcol, k_lo + kt, 'k'))
                halves = _wgmma_a(trip, group, source, at)
                bs = piece.descriptors(b, kt, 'wgmma')
                b.fence(FenceKind.REGISTERS, engine='wgmma',
                        registers=accs + halves[0] + halves[1])
                plan = _plan(stage)
                for ia, ib in plan.products:
                    b.wgmma(n, halves[ia], bs[ib], accs,
                            scale_d=0 if first else 1, layouts=layouts,
                            term=(ia, ib), plan=plan)
                    first = False
                registers += halves[0] + halves[1]
                reads += bs
        b.commit_group('wgmma')
        flight.append((registers, reads))
        if len(flight) >= ring.hold:
            flight = _wgmma_retire(b, flight, ring.hold - 1, accs)
            ring.release(trip, i - ring.hold + 1, base)
        ring.ahead(trip, i, base)
    if flight:
        _wgmma_retire(b, flight, 0, accs)
    for i in range(max(0, len(ring.chunks) - ring.hold + 1),
                   len(ring.chunks)):
        ring.release(trip, i, base)


def _wgmma_a(trip, buffer, source, at) -> tuple:
    """A warp's A of a step of K for wgmma, as the instruction takes it from
    registers -- its TF32 halves, the upper and the lower ones -- from the
    group operand's buffer at the lane's row `at`, by ldmatrix
    (`A_ORIGINS`): split here, or, where the star step wrote both halves
    (`element_group.Buffer.halves`), the upper ones where the values would
    be and the lower ones past the group's upper ones, each by an ldmatrix of
    its own and converted by nothing."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    b = trip.builder
    a = list(b.matrix_load(source, at, count=4, type_=trip.fp,
                           origins=A_ORIGINS, hint='a'))
    if buffer.halves:
        lower = list(b.matrix_load(source, _index(
            b, 'add', at, buffer.half_offset(trip.group.elements), 'a'),
            count=4, type_=trip.fp, origins=A_ORIGINS, hint='a'))
        return ([nvidia._as_tf32(b, u) for u in a],
                [nvidia._as_tf32(b, lo) for lo in lower])
    split = nvidia.tfconvert(b, a)
    return [u for u, _ in split], [lo for _, lo in split]


def _wgmma_star(trip, step, ring, pass_, accs, layouts, n, top) -> None:
    """`_wgmma`'s products of pass `pass_` with the star step folded in
    (`element_group.GroupSection.star`): A computed here, a block of
    `STAR_ROWS` rows of K of every product at a time, its TF32 halves
    written into shared memory in the canonical K-major layout the
    instruction reads A through a descriptor in -- no ldmatrix, no split in
    the loop of K, and A never in shared memory as values.

    Each warpgroup computes the rows of its own tile, two threads a row,
    each four rows of K of a block (`top`: the tile's first row), into its
    own ring of `STAR_SLOTS` slots: a block's slot is written once the
    wait behind the block before retired the products that read it, the
    stores fenced for the async proxy and met by the element warps' barrier
    ahead of the block's products, whose B is the prepared ring's chunk
    (`_OperatorRing`) or the resident stages.  One commit a block; the wait
    that leaves this block in flight retires the one before, and with it
    B's slot (`_OperatorRing.release`) -- or, where the ring holds a slot
    for its own chunk alone (`hold` 1), the wait for this block retires it
    and its slot."""
    from tensorforge.backend.pir.engines import FenceKind, MatrixDescType
    from tensorforge.generators.element_group import (STAR_ROWS, STAR_SLOTS,
                                                      WARPGROUP_WARPS)
    from tensorforge.backend.instructions.compute.primitives import nvidia
    b, section = trip.builder, trip.section
    width = step.cols[1] - step.cols[0]
    count = len(step.products)
    slots = STAR_SLOTS['wgmma']
    stages = [section.stage(p.first.tensor, (p.rows, p.depth))
              for p in step.products]
    blocks = -(-max(st.depth for st in stages) // STAR_ROWS)
    groups = max(1, trip.group.elements // WARPGROUP_WARPS)
    M = trip.group.elements * width
    # A warpgroup's slot: each product's upper halves, then its lower ones,
    # 64 rows of a block each in the canonical layout (core matrices of
    # eight rows of four of K, 128 bytes apart along K, `STAR_ROWS` x 32
    # along the rows).
    half = 64 * STAR_ROWS
    slot_size = 2 * count * half
    area = trip.stars.get(id(step))
    if area is None:
        area = trip.stars[id(step)] = b.alloc(
            section.dtype, (groups * slots * slot_size,), MemSpace.SHARED,
            arena=GeneralLexicon.TOTAL_SHR_MEM, hint='astar', place_align=32)
    wg = b.op('div', INDEX, trip.slot, WARPGROUP_WARPS, hint='wg')
    t = b.op('add', INDEX, b.op('mul', INDEX, b.op(
        'rem', INDEX, trip.slot, WARPGROUP_WARPS, hint='w'), 32, hint='t'),
        trip.lane, hint='t')
    r = b.op('rem', INDEX, t, 64, hint='r')
    h = b.op('div', INDEX, t, 64, hint='h')
    m = b.op('add', INDEX, top, r, hint='m')
    live = b.op('lt', BOOL, m, M, hint='in')
    row = b.op('select', INDEX, live, m, 0, hint='m')
    element = b.op('div', INDEX, row, width, hint='e')
    column = _index(b, 'add', b.op('rem', INDEX, row, width, hint='p'),
                    step.cols[0], 'p')
    numbers = _star_numbers(trip, step, element, column)
    # The thread's sixteen bytes of a core matrix's row: row `r` of the
    # tile, the block's rows of K `4 h` on.
    mine = b.op('add', INDEX, b.op('add', INDEX, b.op(
        'mul', INDEX, b.op('div', INDEX, r, 8, hint='c'), STAR_ROWS * 8,
        hint='c'), b.op('mul', INDEX, h, 32, hint='c'), hint='c'), b.op(
        'mul', INDEX, b.op('rem', INDEX, r, 8, hint='c'), 4, hint='c'),
        hint='c')
    region = b.op('mul', INDEX, wg, slots * slot_size, hint='ar')
    desc = MatrixDescType(Datatype.TF32, lbo=128, sbo=STAR_ROWS * 32,
                          form='wgmma')
    vector = ScalarType(section.dtype, 4)
    base = ring.base(trip, pass_) if ring is not None else None
    if ring is not None and ring.passes > 1:
        ring.head(trip, base, when=b.op('gt', BOOL, pass_, 0, hint='later'))
    # The blocks a slot of A, and of B's ring, is held for: the wait
    # behind a block leaves `hold - 1` in flight, which A's slots bound.
    hold = slots if ring is None else ring.hold
    flight, start = [], True
    for j in range(blocks):
        at = _index(b, 'add', region, (j % slots) * slot_size, 'as')
        # Rows `4 h` to `4 h + 4` of the block, of every product.
        values = _star_quad(trip, step, numbers, element, _index(
            b, 'add', b.op('mul', INDEX, h, 4, hint='k'), j * STAR_ROWS, 'k'),
            live)
        for p, xs in enumerate(values):
            split = nvidia.tfconvert(b, xs)
            for part, picked in ((0, [_as_float(b, u) for u, _ in split]),
                                 (1, [_as_float(b, lo) for _, lo in split])):
                b.store(area, b.pack(vector, *picked, hint='y'), _index(
                    b, 'add', _index(b, 'add', at, (2 * p + part) * half,
                                     'as'), mine, 'as'), align=16)
        b.fence(FenceKind.PROXY)
        b.barrier(trip.meet)
        pieces = _star_pieces(trip, step, ring, j, base, None)
        reads = []
        for piece, k0 in pieces:
            p = step.products.index(piece.product)
            rows = min(STAR_ROWS, piece.stage.depth - j * STAR_ROWS)
            for kt in range(0, rows, 8):
                bs = piece.descriptors(b, k0 + kt, 'wgmma')
                upper = b.matrix_desc(area, _index(b, 'add', at, (2 * p)
                                                   * half + kt * 8, 'ad'),
                                      desc=desc, hint='a')
                lower = b.matrix_desc(area, _index(b, 'add', at, (2 * p + 1)
                                                   * half + kt * 8, 'ad'),
                                      desc=desc, hint='a')
                b.fence(FenceKind.REGISTERS, engine='wgmma', registers=accs)
                plan = _plan(piece.stage)
                for ia, ib in plan.products:
                    b.wgmma(n, [(upper, lower)[ia]], bs[ib], accs,
                            scale_d=0 if start else 1, layouts=layouts,
                            term=(ia, ib), plan=plan)
                    start = False
                reads += bs + [upper, lower]
        b.commit_group('wgmma')
        flight.append(([], reads))
        if len(flight) >= hold:
            flight = _wgmma_retire(b, flight, hold - 1, accs)
            if ring is not None:
                ring.release(trip, j - hold + 1, base)
        if ring is not None:
            ring.ahead(trip, j, base)
    if flight:
        _wgmma_retire(b, flight, 0, accs)
    if ring is not None:
        for j in range(max(0, blocks - hold + 1), blocks):
            ring.release(trip, j, base)


def _nothing() -> None:
    """A `done` with nothing left to do."""


class _WgmmaBig:
    """`6xbf16/2` on wgmma's tile (`element_group.bf16x6_2_plan`): D big and
    its total, register sets of a lane beside the accumulators of D -- the
    passes over N count all three (`element_group.tile_passes`).  A block's
    leading products go into D big as their own group behind its products
    of D (`issue`); where a period of D big ends between two blocks of K
    (`period`, `Stage.restart`), the lane adds D big into its total and
    zeroes it (`drain`), behind the wait that retired the block before; at a
    pass's end the partials meet (`meet`)."""

    def __init__(self, b, fp, count: int, restart: int):
        self.bigs = [b.declare(fp, hint='cb', uniform=Uniformity.LANE)
                     for _ in range(count)]
        self.totals = [b.declare(fp, hint='ct', uniform=Uniformity.LANE)
                       for _ in range(count)]
        self.restart = restart

    def period(self, block):
        """The period of D big block of K `block` (a number, or a value) is
        in; 0 throughout where it is never drained."""
        if not self.restart:
            return 0
        return block // self.restart

    def drain(self, b, fp) -> None:
        """D big added into its total, F32 rounded to nearest, and zeroed --
        in place (`IRBuilder.accumulate`), each register as it is then: a
        sum of the two registers as values (`IRBuilder.op`) would be one
        value for every drain, the first's, the builder sharing a result
        over the same operands."""
        for total, acc in zip(self.totals, self.bigs):
            b.accumulate(total, acc)
            b.assign(acc, b.const(0.0, fp))

    def issue(self, b, issued, element) -> list:
        """The block's leading products -- `issued`, its pieces' widths,
        A's and B's descriptors, plans and fragment shapes -- into D big's
        first registers at each piece's width, adding; their commit.  The
        descriptors they read."""
        from tensorforge.backend.pir.engines import FenceKind
        b.fence(FenceKind.REGISTERS, engine='wgmma', registers=self.bigs)
        reads = []
        for width, a_parts, bs, plan, shapes in issued:
            for ia, ib in _Fold.terms_of(plan, 0):
                b.wgmma(width, [a_parts[ia]], bs[ib], self.bigs[:width // 2],
                        scale_d=1, layouts=shapes, term=(ia, ib), plan=plan,
                        element=element)
            reads += bs + a_parts
        b.commit_group('wgmma')
        return reads

    def meet(self, b, fp, accs) -> None:
        """D out of the partials (`pir.terms.TermPlan.close`): the total and
        D big, then D, F32 rounded to nearest, into D's accumulators -- in
        place, as `drain`, so that every pass meets its own partials (D plus
        the sum is the sum plus D: an F32 sum is its operands' either
        way)."""
        for acc, total, lead in zip(accs, self.totals, self.bigs):
            b.accumulate(total, lead)
            b.accumulate(acc, total)


def _wgmma_big(b, fp, stage, count: int) -> Optional[_WgmmaBig]:
    """`_WgmmaBig` of `count` registers a set where the step's stages split
    in `6xbf16/2`, else None."""
    from tensorforge.generators.element_group import BF16X6_2
    if not stage.split or stage.form != BF16X6_2:
        return None
    return _WgmmaBig(b, fp, count, stage.restart)


def _wgmma_tile(trip, step, t, area, done) -> None:
    """Tile `t` of the high-order tile on wgmma (`element_group.TileRows`,
    `MultiElementSection._tile`), by its consumer warpgroup: the group's
    rows `used * t` on, whole elements, `used` of the instruction's 64 --
    the rest of the tile padding: rows of A of zeros, whose rows of D
    nobody writes.

    As `_wgmma_star` does it, with the tile's rows: two threads a row, each
    four rows of K of a block of every product, computed from the row's
    element's star numbers and the staged group operand into the
    warpgroup's own slots of A (`area`), both TF32 halves in the canonical
    layout; the warpgroup's barrier (its role's); the block's products, B
    the prepared ring's chunk, which the producer fills; one commit a block,
    the wait that leaves `hold - 1` blocks in flight retiring the ones
    before and giving their chunks back -- the next block's A computed
    while this block's products run, into the other slot.  `done` gives
    the trip's input slot back, behind the last block of A.  Then D, every
    cell added through its row's element's pointer (`_d_writer`).

    Split in 6xBF16 (`TileRows.split`): a block of 16 rows of K, each of
    the two threads of a row eight of them -- two star quads -- split into
    three BF16 terms a pair (`nvidia.bf16x3`), each term's four words one
    16-byte store into its part's slot; the products m64nNk16 over the
    parts' descriptors, BF16 over the words.  A part of a block is 32 bytes
    of K a row either way, so every offset in four-byte words is 3xTF32's."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    from tensorforge.backend.pir.engines import FenceKind, MatrixDescType
    from tensorforge.generators.element_group import (PART_UNITS, STAR_SLOTS,
                                                      WARPGROUP_WARPS,
                                                      matrix_shape)
    b, section = trip.builder, trip.section
    tile = section.tile
    fp = trip.fp
    width = step.cols[1] - step.cols[0]
    height = step.rows[1] - step.rows[0]
    _, n_, _ = matrix_shape('wgmma', 90)
    n = _round_up(height, n_)
    M = trip.group.elements * width
    count = len(step.products)
    slots = STAR_SLOTS['wgmma']
    stages = [section.stage(p.first.tensor, (p.rows, p.depth))
              for p in step.products]
    if any(st.width != n for st in stages):
        # D's columns are B's stages' rows of N, laid last first.
        raise InternalError(f'{step.dest.alias}: a stage of B narrower or '
                            f'wider than D\'s {n} columns')
    # The split: its parts, the bytes of a part's element, the engine's K
    # -- a block's rows of K.
    parts, size = stages[0].parts, stages[0].size
    _, _, rows_k = matrix_shape('wgmma', 90, stages[0].form)
    element_ = Datatype.TF32 if size == 4 else Datatype.BF16
    blocks = -(-max(st.depth for st in stages) // rows_k)
    half = 64 * PART_UNITS
    slot_size = parts * count * half
    ring = trip.rings[id(step)]
    lane = trip.lane
    w = b.op('rem', INDEX, b.thread_id('y'), WARPGROUP_WARPS, hint='w')
    tt = b.op('add', INDEX, b.op('mul', INDEX, w, 32, hint='t'), lane,
              hint='t')
    r = b.op('rem', INDEX, tt, 64, hint='r')
    h = b.op('div', INDEX, tt, 64, hint='h')
    live = b.op('lt', BOOL, r, tile.used, hint='in')
    m = _index(b, 'add', r, tile.used * t, 'm')
    row = b.op('select', INDEX, live, m, 0, hint='m')
    element = b.op('div', INDEX, row, width, hint='e')
    column = _index(b, 'add', b.op('rem', INDEX, row, width, hint='p'),
                    step.cols[0], 'p')
    numbers = _star_numbers(trip, step, element, column)
    if trip.chunks is not None:
        # I streams in chunks through a ring of its own: the input slot
        # holds the trip's star matrices alone, in registers now -- back at
        # once, the next trip's staged under this one.
        done()
        done = _nothing
    # The thread's sixteen bytes of a core matrix's row: row `r` of the
    # tile, the block's rows of K `4 h` on -- 6xBF16's `8 h` on.
    mine = b.op('add', INDEX, b.op('add', INDEX, b.op(
        'mul', INDEX, b.op('div', INDEX, r, 8, hint='c'), PART_UNITS * 8,
        hint='c'), b.op('mul', INDEX, h, 32, hint='c'), hint='c'), b.op(
        'mul', INDEX, b.op('rem', INDEX, r, 8, hint='c'), 4, hint='c'),
        hint='c')
    desc = MatrixDescType(element_, lbo=128, sbo=rows_k * 8 * size,
                          form='wgmma')
    vector = ScalarType(section.dtype, 4)
    layouts = (nvidia.wgmma_a_fragment_bits(), None,
               nvidia.wgmma_d_fragment_bits(n))
    # With passes over N (`TileRows.passes`), each pass's D in the
    # accumulators in turn, as wide as the widest pass.
    from tensorforge.generators.element_group import (tile_pass_bounds,
                                                      tile_pass_chunks)
    bounds = tile_pass_bounds(section, step)
    widest = _round_up(max(hi - lo for lo, hi in bounds), n_)
    accs = [b.declare(fp, hint='c', uniform=Uniformity.LANE)
            for _ in range(widest // 2)]
    # `6xbf16/2` (`_wgmma_big`): D big and its total, each as many.
    big = _wgmma_big(b, fp, stages[0], len(accs))
    base = ring.base(trip, 0)
    hold = ring.hold
    passes = tile_pass_chunks(section, step)
    # I in chunks (`_InputChunks`): each block's chunk and its round, taken
    # by the pass's first block to read it, given back behind its last.
    chunks = trip.chunks
    if chunks is not None:
        from tensorforge.generators.element_group import tile_input_reads
        reads_of = tile_input_reads(section, step)
        cbase = chunks.base(trip)
    for pass_, ((first, count), (plo, phi)) in enumerate(zip(passes,
                                                            bounds)):
        last = pass_ + 1 == len(passes)
        end = first + count
        if pass_ and tile.groups == 'loop':
            # The pass's D from zeros, every product adding into it.
            for acc in accs:
                b.assign(acc, b.const(0.0, fp))
        if pass_ and big is not None:
            # The pass's D big and total from zeros.
            for acc in big.bigs + big.totals:
                b.assign(acc, b.const(0.0, fp))
        flight, start = [], True
        if tile.groups == 'loop':
            # The pass's blocks as one loop (`_wgmma_groups`), its last
            # `hold - 1` chunks given back below.
            _wgmma_groups(trip, step, ring, base, area,
                          done if last else None, accs,
                          (numbers, element, live, h, mine), first, count,
                          big=big)
        for j in range(end if tile.groups == 'loop' else first, end):
            at = (j % slots) * slot_size
            # The chunk's block of K: the block `j` without passes.
            k0 = ring.chunks[j][0][1]
            chunk = None
            if chunks is not None:
                hh, i, take, give = reads_of[j]
                cslot, cparity, cat = chunks.round(trip, i, cbase)
                if take:
                    chunks.take(trip, cslot, cparity)
                chunk = (cat, chunks.row(b, hh))
            if parts == 2:
                values = _star_quad(trip, step, numbers, element, _index(
                    b, 'add', b.op('mul', INDEX, h, 4, hint='k'), k0, 'k'),
                    live, chunk)
                for p, xs in enumerate(values):
                    split = nvidia.tfconvert(b, xs)
                    for part, picked in ((0, [_as_float(b, u)
                                              for u, _ in split]),
                                         (1, [_as_float(b, lo)
                                              for _, lo in split])):
                        b.store(area, b.pack(vector, *picked, hint='y'),
                                _index(b, 'add', mine,
                                       at + (2 * p + part) * half, 'as'),
                                align=16)
            else:
                # The thread's eight rows of K `8 h` on: two quads, their
                # pairs' three terms a word each.
                quads = [_star_quad(trip, step, numbers, element, _index(
                    b, 'add', b.op('mul', INDEX, h, 8, hint='k'), k0 + r0,
                    'k'), live, chunk) for r0 in (0, 4)]
                for p in range(len(step.products)):
                    words = nvidia.bf16x3(b, quads[0][p] + quads[1][p])
                    for part in range(parts):
                        picked = [_as_float(b, w[part]) for w in words]
                        b.store(area, b.pack(vector, *picked, hint='y'),
                                _index(b, 'add', mine,
                                       at + (parts * p + part) * half, 'as'),
                                align=16)
            b.fence(FenceKind.PROXY)
            # The warpgroup's: its role's.
            b.barrier(Participants.ROLE)
            if chunks is not None and give:
                # The pass's last read of the chunk behind: its slot back.
                chunks.release(trip, cslot)
            if last and j + 1 == end:
                # Every read of the trip's inputs is behind: the slot back.
                done()
            reads = []
            issued = []
            for piece, k1 in _star_pieces(trip, step, ring, j, base, None):
                p = step.products.index(piece.product)
                rows = min(rows_k, piece.stage.depth - k0)
                for kt in range(0, rows, rows_k):
                    bs = piece.descriptors(b, k1 + kt, 'wgmma')
                    # A's parts: the upper halves and the lower, or the
                    # three BF16 terms.
                    a_parts = [b.matrix_desc(area, at + (parts * p + q) * half
                                             + kt * 2 * size, desc=desc,
                                             hint='a')
                               for q in range(parts)]
                    b.fence(FenceKind.REGISTERS, engine='wgmma',
                            registers=accs)
                    plan = _plan(piece.stage)
                    # The piece's span: its N, D's first registers -- its
                    # tiles of N laid last first (`TileRows.descending`),
                    # so that every span's products start at the
                    # accumulators' first one.
                    span = accs[:piece.width // 2]
                    shapes = (layouts[0], None,
                              nvidia.wgmma_d_fragment_bits(piece.width))
                    for ia, ib in _Fold.terms_of(plan, 1):
                        b.wgmma(piece.width, [a_parts[ia]], bs[ib],
                                span, scale_d=0 if start else 1,
                                layouts=shapes, term=(ia, ib), plan=plan,
                                element=element_)
                        start = False
                    reads += bs + a_parts
                    issued.append((piece.width, a_parts, bs, plan, shapes))
            b.commit_group('wgmma')
            flight.append(([], reads))
            if len(flight) >= hold:
                flight = _wgmma_retire(b, flight, hold - 1, accs)
                ring.release(trip, j - hold + 1, base)
            if big is not None:
                # The block before's D big retired with it: drained where a
                # period of D big ends between the two blocks; then the
                # block's leading products into D big, their own group.
                if j > first and big.period(k0 // rows_k) != big.period(
                        ring.chunks[j - 1][0][1] // rows_k):
                    big.drain(b, fp)
                flight.append((list(big.bigs),
                               big.issue(b, issued, element_)))
        if flight:
            # The pass's every product retired: its D whole.
            flight = _wgmma_retire(b, flight, 0, accs)
        for j in range(max(first, end - hold + 1), end):
            ring.release(trip, j, base)
        if big is not None:
            # The partials met: D = (total + D big) + D.
            big.meet(b, fp, accs)
        # D: register `i` of the lane is the tile's row `16 w + g + 8 ((i %
        # 4) / 2)`, column `8 (i / 4) + 2 t + i % 2` of the descending
        # order (PTX's D of m64nN): the step's column `phi - 8 (i / 4 + 1)
        # + 2 t + i % 2`, B's tiles of N laid last first from the pass's
        # last row `phi` (`TileRows.descending`).  A row past the tile's
        # elements is past the group's to the writer.
        if step.output == 'bulk':
            # By bulk reductions, a row of D each, staged in A's slots.
            _wgmma_bulk(trip, step, t, area, accs, w, plo, phi)
            continue
        write = _d_writer(trip, step)
        quad = b.op('div', INDEX, lane, 4, hint='q')
        inquad = b.op('rem', INDEX, lane, 4, hint='q')
        for i in range(_round_up(phi - plo, n_) // 2):
            rr = 8 * ((i % 4) // 2)
            local = _index(b, 'add', b.op('add', INDEX, b.op(
                'mul', INDEX, w, 16, hint='m'), quad, hint='m'), rr, 'm')
            dm = b.op('select', INDEX, b.op('lt', BOOL, local, tile.used,
                                            hint='in'),
                      _index(b, 'add', local, tile.used * t, 'm'), M,
                      hint='m')
            col = b.op('add', INDEX, b.op('mul', INDEX, inquad, 2, hint='n'),
                       phi - 8 * (i // 4 + 1) + i % 2, hint='n')
            write(dm, col, accs[i], ('w', pass_, rr), True)


def _wgmma_bulk(trip, step, t, area, accs, w, plo, phi) -> None:
    """Tile `t`'s D of a pass over N -- its rows `plo` to `phi` of the
    step's stages -- added into the output by bulk reductions on wgmma
    (`element_group.Step.output` `bulk`, `wgmma_bulk_geometry`): a reduction
    a row of D, an element's column of the output, the pass's rows of it
    and the rows around them out to sixteen bytes, which receive +0.0.

    Staged in the warpgroup's slots of A (`area`), free behind the pass's
    last wait: each warp its rows -- `16 w + g` and `16 w + g + 8`, the
    quad `g` of lanes holding each -- in rounds of `rows` rows of a half: the
    quad's four lanes store their cells of its row (D's register `i` the
    step's row `phi - 8 (i / 4 + 1) + 2 l + i % 2`, the descending order),
    the quad's first lane the rows no cell of the pass is; fenced for the
    async proxy and the warp's barrier; the quad's first lane adds the row
    through its element's pointer -- nothing for a row past the tile's
    elements, nor for a masked element -- and waits for the reduction to
    have read it, which the warp's barrier hands to the next round.  Behind
    the last round the warpgroup meets: the next pass's or trip's blocks of
    A write the slots again."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import wgmma_bulk_geometry
    b, section, fp = trip.builder, trip.section, trip.fp
    tile = section.tile
    tensor = step.dest
    lane = trip.lane
    lo, hi, stride, rows = wgmma_bulk_geometry(section, step, plo, phi)
    height = step.rows[1] - step.rows[0]
    first = int(tensor.bbox.lower()[0])
    width = step.cols[1] - step.cols[0]
    # Where the step's row `n` stands in a staged row.
    shift = step.rows[0] - first - lo
    count = _round_up(phi - plo, 8) // 2
    covered = {phi - 8 * (i // 4 + 1) + i % 2 + 2 * l + shift
               for i in range(count) for l in range(4)
               if phi - 8 * (i // 4 + 1) + i % 2 + 2 * l < height}
    blanks = [r for r in range(hi - lo) if r not in covered]
    zero = b.const(0.0, fp)
    quad = b.op('div', INDEX, lane, 4, hint='q')
    inquad = b.op('rem', INDEX, lane, 4, hint='q')
    lead = b.op('eq', BOOL, inquad, 0, hint='ql')
    for half in (0, 8):
        for g0 in range(0, 8, rows):
            mine = b.op('and', BOOL, b.op('ge', BOOL, quad, g0, hint='qr'),
                        b.op('lt', BOOL, quad, g0 + rows, hint='qr'),
                        hint='qr')
            at = b.op('mul', INDEX, b.op('add', INDEX, b.op(
                'mul', INDEX, w, rows, hint='qs'), b.op(
                'sub', INDEX, quad, g0, hint='qs'), hint='qs'), stride,
                hint='qs')
            with b.if_(mine):
                for i in range(count):
                    if 8 * ((i % 4) // 2) != half:
                        continue
                    top = phi - 8 * (i // 4 + 1) + i % 2
                    if top >= height:
                        continue
                    n = b.op('add', INDEX, b.op('mul', INDEX, inquad, 2,
                                                hint='n'), top, hint='n')
                    inside = (None if top + 6 < height else
                              b.op('lt', BOOL, n, height, hint='in'))
                    b.store(area, accs[i], b.op('add', INDEX, at, _index(
                        b, 'add', n, shift, 'n'), hint='qa'),
                            predicate=inside)
                if blanks:
                    with b.if_(lead):
                        for r in blanks:
                            b.store(area, zero, _index(b, 'add', at, r,
                                                       'qa'))
            b.fence(FenceKind.PROXY)
            b.barrier(Participants.WAVE)
            local = _index(b, 'add', b.op('add', INDEX, b.op(
                'mul', INDEX, w, 16, hint='m'), quad, hint='m'), half, 'm')
            inside = b.op('lt', BOOL, local, tile.used, hint='in')
            m = b.op('select', INDEX, inside, _index(
                b, 'add', local, tile.used * t, 'm'), 0, hint='m')
            element = b.op('div', INDEX, m, width, hint='e')
            quantity = _index(b, 'add', b.op('rem', INDEX, m, width,
                                             hint='j'), step.cols[0], 'j')
            pointer, held = trip.pointer(tensor, element)
            issue = b.op('and', BOOL, b.op('and', BOOL, mine, lead,
                                           hint='issue'), b.op(
                'and', BOOL, inside, held, hint='issue'), hint='issue')
            token = b.reduce_bulk(pointer, area, elems=hi - lo, issue=issue,
                                  dst_index=(_address(b, tensor, first + lo,
                                                      quantity),),
                                  src_index=(at,))
            # The reduction's reads of the row done, in the lane that issued
            # it; the warp's barrier hands them to its next round's stores.
            b.wait(token)
            b.barrier(Participants.WAVE)
    # Every warp's reductions read: the slots of A free for the next blocks.
    b.barrier(Participants.ROLE)


def _wgmma_groups(trip, step, ring, base, area, done, accs, rows,
                  first: int = 0, taken: Optional[int] = None,
                  big: Optional[_WgmmaBig] = None) -> None:
    """The high-order tile's blocks of K on wgmma as one loop -- the group
    engine (`TileRows.groups` `loop`, `Options.matrix_groups`): its body
    written once, as `_wgmma_tile` writes a block out.  Block `j`'s A, two
    threads a row of the tile (`rows`: the row's star numbers, element and
    whether it is the tile's, the thread's half of the block and its
    sixteen bytes of a core matrix), into slot `j % 2` of `area`; the
    warpgroup's barrier; the block's chunk of B as it lands; one fence; and
    one dispatch on the block's width -- a table of the generated file,
    every product of a block that wide (`element_group.tile_chunks`) -- to
    the block's products at that immediate N, into the accumulators from
    their first register, the descriptors made ahead of it; one commit; the
    wait that leaves `hold - 1` blocks in flight, and the chunk it retired
    back to the ring.  D starts at the zeros the accumulators are declared
    with, every product adding into it: none writes D fresh under a branch.
    `done` gives the trip's input slot back behind the loop (None: a pass
    before the last); the last `hold - 1` chunks are the caller's to give
    back, behind the wait that retires every product.  With passes over N
    (`TileRows.passes`), the loop is a pass's: its `taken` chunks from
    `first` on, each block's rows of K read off a table, its blocks with
    no piece in the pass none of the loop's.  Split in 6xBF16 as
    `_wgmma_tile` writes it: a block of 16 rows of K, each thread's eight
    of them two star quads into three parts' stores.  Under `6xbf16/2`
    (`big`) the dispatch's products are D's, and behind the wait, D big
    drained where a table says a period of it ended before the block, a
    second dispatch puts the block's leading products into D big, their
    own commit."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    from tensorforge.backend.pir.engines import FenceKind, MatrixDescType
    from tensorforge.generators.element_group import (PART_UNITS, STAR_SLOTS,
                                                      matrix_shape)
    b, section = trip.builder, trip.section
    numbers, element, live, h, mine = rows
    count = len(step.products)
    slots = STAR_SLOTS['wgmma']
    stages = ring.stages
    # The split: its parts, the bytes of a part's element, the engine's K
    # -- a block's rows of K -- and what the products multiply.
    parts, size = stages[0].parts, stages[0].size
    _, _, rows_k = matrix_shape('wgmma', 90, stages[0].form)
    element_ = Datatype.TF32 if size == 4 else Datatype.BF16
    half = 64 * PART_UNITS
    slot_size = parts * count * half
    desc = MatrixDescType(element_, lbo=128, sbo=rows_k * 8 * size,
                          form='wgmma')
    vector = ScalarType(section.dtype, 4)
    chunks = ring.chunks
    widths = []
    for chunk in chunks:
        spans = {piece[3:] for piece in chunk}
        if len(spans) != 1 or len(chunk) != count or any(
                piece[2] != rows_k for piece in chunk):
            raise InternalError(f'{step.dest.alias}: a block of the group '
                                f'loop whose pieces are not every product\'s '
                                f'{rows_k} rows of one width')
        (lo, hi), = spans
        widths.append(hi - lo)
    table = trip.table('tw', [w // 8 for w in widths])
    hold = ring.hold
    taken = len(chunks) if taken is None else taken
    blocks = [chunk[0][1] // rows_k for chunk in chunks]
    stride = blocks != list(range(len(chunks)))
    # The blocks a pass reads, where they are no longer the chunks in turn.
    kts = trip.table('tk', blocks) if stride else None
    # I in chunks (`_InputChunks`): each block's chunk's round of the trip,
    # and whether the block is its pass's last to read it, off tables.
    ichunks = trip.chunks
    if ichunks is not None:
        from tensorforge.generators.element_group import tile_input_reads
        reads_of = tile_input_reads(section, step)
        rounds = trip.table('tq', [r[1] for r in reads_of])
        gives = trip.table('tr', [int(r[3]) for r in reads_of])
        cbase = ichunks.base(trip)
        per = ichunks.rows // rows_k
    if big is not None:
        # Whether a period of D big ends before a block: a block of K of
        # another period than the one before it in its pass.
        from tensorforge.generators.element_group import tile_pass_chunks
        firsts = {f for f, _ in tile_pass_chunks(section, step)}
        drains = trip.table('tbd', [
            int(c not in firsts
                and big.period(blocks[c]) != big.period(blocks[c - 1]))
            for c in range(len(chunks))])
    with b.for_(first, first + taken, unroll=1, hint='g') as loop:
        j = loop.induction
        at = b.op('mul', INDEX, b.op('rem', INDEX, j, slots, hint='gs'),
                  slot_size, hint='ga')
        block = (b.rawexpr(f'{kts}[{{0}}]', j, type_=INDEX, pure=True,
                           movable=True, hint='gk') if stride else j)
        chunk = None
        if ichunks is not None:
            # Its chunk's slot as it lands: every block waits, a wait on a
            # phase complete returning at once.
            cslot, cparity, cat = ichunks.round(trip, b.rawexpr(
                f'{rounds}[{{0}}]', j, type_=INDEX, pure=True, movable=True,
                hint='gq'), cbase)
            ichunks.take(trip, cslot, cparity)
            chunk = (cat, ichunks.row(b, b.op('div', INDEX, block, per,
                                              hint='gh')))
        if parts == 2:
            values = _star_quad(trip, step, numbers, element, b.op(
                'add', INDEX, b.op('mul', INDEX, h, 4, hint='k'), b.op(
                    'mul', INDEX, block, rows_k, hint='k'), hint='k'), live,
                chunk)
            for p, xs in enumerate(values):
                split = nvidia.tfconvert(b, xs)
                for part, picked in ((0, [_as_float(b, u) for u, _ in split]),
                                     (1, [_as_float(b, lo)
                                          for _, lo in split])):
                    b.store(area, b.pack(vector, *picked, hint='y'), b.op(
                        'add', INDEX, b.op('add', INDEX, mine, at, hint='as'),
                        (2 * p + part) * half, hint='as'), align=16)
        else:
            # The thread's eight rows of K `8 h` on: two quads, their
            # pairs' three terms a word each, a part a 16-byte store.
            k0 = b.op('add', INDEX, b.op('mul', INDEX, h, 8, hint='k'),
                      b.op('mul', INDEX, block, rows_k, hint='k'), hint='k')
            quads = [_star_quad(trip, step, numbers, element,
                                _index(b, 'add', k0, r0, 'k'), live, chunk)
                     for r0 in (0, 4)]
            for p in range(count):
                words = nvidia.bf16x3(b, quads[0][p] + quads[1][p])
                for part in range(parts):
                    picked = [_as_float(b, w[part]) for w in words]
                    b.store(area, b.pack(vector, *picked, hint='y'), b.op(
                        'add', INDEX, b.op('add', INDEX, mine, at, hint='as'),
                        (parts * p + part) * half, hint='as'), align=16)
        b.fence(FenceKind.PROXY)
        # The warpgroup's: its role's.
        b.barrier(Participants.ROLE)
        if ichunks is not None:
            # The pass's last read of the chunk behind: its slot back.
            ichunks.release(trip, cslot, b.op('ne', BOOL, b.rawexpr(
                f'{gives}[{{0}}]', j, type_=INDEX, pure=True, movable=True,
                hint='gr'), 0, hint='gr'))
        # The block's width, the warp's alike as ptxas can tell: a dispatch
        # on a value it cannot tell is would serialize every wgmma of the
        # chain (C7519, the arrives it puts in a divergent path).
        eighths = b.lane_broadcast(b.rawexpr(
            f'{table}[{{0}}]', j, type_=INDEX, pure=True, movable=True,
            hint='gw'), 0, 32, hint='gw')
        slot, parity, start = ring.round(trip, j, base)
        b.ring_take(ring.ring, slot, parity, writes=[ring.storage])
        # A product's pieces in the chunk: every part of its rows of K by
        # the block's width -- both halves, or the three BF16 terms, a part
        # 32 bytes of K a row (`PART_UNITS` words) -- each that far behind
        # the one before.
        part = b.op('mul', INDEX, eighths, 8 * PART_UNITS, hint='gp')
        operands = []
        for p, stage in enumerate(stages):
            bdesc = MatrixDescType(element_, lbo=stage.leading,
                                   sbo=rows_k * 8 * size, form='wgmma')
            bs = [b.matrix_desc(ring.storage, b.op('add', INDEX, start, b.op(
                'mul', INDEX, part, parts * p + k, hint='gb'), hint='gb'),
                                desc=bdesc, hint='b')
                  for k in range(stage.parts)]
            a_parts = tuple(
                b.matrix_desc(area, b.op('add', INDEX, at,
                                         (parts * p + q) * half, hint='ga'),
                              desc=desc, hint='a')
                for q in range(parts))
            operands.append((a_parts, bs, _plan(stage)))
        b.fence(FenceKind.REGISTERS, engine='wgmma', registers=accs)
        for width in sorted(set(widths)):
            with b.if_(b.op('eq', BOOL, eighths, width // 8, hint='gk')):
                shapes = (nvidia.wgmma_a_fragment_bits(), None,
                          nvidia.wgmma_d_fragment_bits(width))
                for (a, bs, plan) in operands:
                    for ia, ib in _Fold.terms_of(plan, 1):
                        b.wgmma(width, [a[ia]], bs[ib], accs[:width // 2],
                                scale_d=1, layouts=shapes, term=(ia, ib),
                                plan=plan, element=element_)
        b.commit_group('wgmma')
        b.matrix_wait('wgmma', hold - 1, reads=[
            x for a, bs, _ in operands for x in list(a) + bs],
            **({} if big is None else {'registers': list(big.bigs)}))
        if hold > 1:
            with b.if_(b.op('ge', BOOL, j, first + hold - 1, hint='gr')):
                ring.release(trip, b.op('sub', INDEX, j, hold - 1,
                                        hint='gr'), base)
        else:
            ring.release(trip, j, base)
        if big is not None:
            # The block before's D big retired by the wait: drained where a
            # period of it ended before this block, then the block's
            # leading products into it at its width, their own commit.
            with b.if_(b.op('ne', BOOL, b.rawexpr(
                    f'{drains}[{{0}}]', j, type_=INDEX, pure=True,
                    movable=True, hint='gd'), 0, hint='gd')):
                big.drain(b, trip.fp)
            b.fence(FenceKind.REGISTERS, engine='wgmma', registers=big.bigs)
            for width in sorted(set(widths)):
                with b.if_(b.op('eq', BOOL, eighths, width // 8, hint='gk')):
                    shapes = (nvidia.wgmma_a_fragment_bits(), None,
                              nvidia.wgmma_d_fragment_bits(width))
                    for (a, bs, plan) in operands:
                        for ia, ib in _Fold.terms_of(plan, 0):
                            b.wgmma(width, [a[ia]], bs[ib],
                                    big.bigs[:width // 2], scale_d=1,
                                    layouts=shapes, term=(ia, ib), plan=plan,
                                    element=element_)
            b.commit_group('wgmma')
    if done is not None:
        # Every block of A computed: the trip's input slot back.
        done()
    # The descriptors' buffers, for the wait that retires every product.
    reads = [b.matrix_desc(area, 0, desc=desc, hint='a')] + [
        b.matrix_desc(ring.storage, 0, desc=MatrixDescType(
            element_, lbo=stages[0].leading, sbo=rows_k * 8 * size,
            form='wgmma'), hint='b')]
    b.matrix_wait('wgmma', 0, registers=list(accs) + (
        [] if big is None else list(big.bigs)), reads=reads)


def _wgmma_retire(b, flight, keep: int, accs) -> list:
    """The wait that leaves the `keep` latest groups of `flight` in flight
    (`wgmma.wait_group`): the A registers and the descriptors of the ones
    it retires may be written again behind it, and where it retires all of
    them, D's accumulators are valid.  The groups still in flight."""
    done, rest = flight[:len(flight) - keep], flight[len(flight) - keep:]
    registers = [r for regs, _ in done for r in regs]
    if not keep:
        registers = list(accs) + registers
    b.matrix_wait('wgmma', keep, registers=registers,
                  reads=[x for _, reads in done for x in reads])
    return rest

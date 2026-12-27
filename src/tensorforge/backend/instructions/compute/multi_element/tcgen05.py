# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The tiling of an operator step on Blackwell's asynchronous engine
(`_tcgen05`): A and D in tensor memory, B from shared memory; the high-order
tile's roles, groups and drains on it (`_tcgen05_roles`, `_tile_output`)."""

from __future__ import annotations

import contextlib

from tensorforge.backend.instructions.compute.multi_element.access import (
    _address, _as_float, _index)
from tensorforge.backend.instructions.compute.multi_element.operators import (
    TMEM_CHUNK, _tcgen05_columns)
from tensorforge.backend.instructions.compute.multi_element.rings import (
    _pieces, _plan, _round_up, _trip_count, _wait_form)
from tensorforge.backend.instructions.compute.multi_element.star import (
    TCGEN05_N_MAX, _Fold, _tcgen05_star)
from tensorforge.backend.instructions.compute.multi_element.steps import (
    _bulk_output, _d_writer, _group_index, _output_box)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.exceptions import InternalError


#: The sixteen bytes of the box `6xbf16/2`'s drains of D big read and
#: write back a group at a time (`_tile_drain`), and the meeting of the
#: partials (`_tile_output`): every read of a group ahead of its writes, so
#: that the role's barriers `pir.barriers` places -- it cannot tell a
#: lane's row of the box from another's -- fence a group, two of them,
#: rather than every sixteen bytes.  A drain's group a chunk of tensor
#: memory's eight, beside the chunk's row of D big; the meeting's four,
#: beside its rows of D and D big.  A vector at a time, J-bf2b (Horizon
#: 133872) at o8: 60 barriers a drain, 41 % of the drains' samples waiting
#: on them, 6xbf16/2 drained every block at 1.84 times 3xTF32's time.
DRAIN_GROUP = 8
MEET_GROUP = 4


def _tcgen05(trip, step) -> None:
    """The tiling of an F32 operator step on tcgen05 (sm_100a), 3xTF32:
    the group's rows -- at most 128 (`element_group.engine_elements`) -- are
    the instruction's M, the lanes of tensor memory, which the block's
    first four warps hold, a thread its row; N is the step's rows rounded
    to 16, D's columns in tensor memory from 0.

    A product at a time: those four warps store their rows of A into
    tensor memory, both TF32 halves, behind D's columns (`tmem_st`); the
    engine's fences around a block barrier show them to the thread that
    issues; it issues the three products of each step of K (`TF32_TERMS`),
    B the stage in the canonical K-major order through descriptors of
    tcgen05's format, and commits them onto the block's mbarrier
    (`bulk_channel`); every thread waits for the phase.  Where B is
    streamed (`_pieces`), a product's chunks are committed one at a time:
    the first copied ahead, and while the engine multiplies one, the block
    converts the next into the other slot -- read into registers a chunk
    before -- and reads the one after it, the fence of the async proxy
    and a barrier closing each.  Then the four warps load D's columns
    (`tmem_ld`), a thread its row, into a stage in shared memory
    (`d_stage_stride`), and every element warp hands a share of it to the
    destination as `_matrix` hands its own (`_d_writer`).  The tensor
    memory is the
    block's, allocated ahead of the batch loop and freed behind it
    (`MultiElementOperators.tmem`): an allocation gives up the block's
    permit to allocate again (`tmemAlloc`), so a trip may not allocate.

    Where B streams prepared (`_OperatorRing`), the block converts nothing:
    the issuing thread waits for each chunk's bytes, issues and commits its
    products onto the slot's empty side, and fills the ring ahead
    (`_tcgen05_ring`)."""
    from tensorforge.generators.element_group import (TCGEN05_ROWS,
                                                      matrix_shape)
    b = trip.builder
    rows, cols = step.rows, step.cols
    width = cols[1] - cols[0]
    height = rows[1] - rows[0]
    _, n_, _ = matrix_shape('tcgen05', 100)
    n = _round_up(height, n_)
    M = trip.group.elements * width
    if M > TCGEN05_ROWS:
        raise InternalError(f'a tcgen05 step over {M} rows of the group, '
                            f'past its {TCGEN05_ROWS} lanes')
    padded = M < TCGEN05_ROWS
    tmem = trip.tmem
    if tmem is None:
        raise InternalError('a tcgen05 step without the block\'s tensor '
                            'memory (`MultiElementOperators.tmem`)')
    # The block's one mbarrier, which every warp waits on: in the block's
    # arena, not in a warp's window of the multiplications'.
    cursor = b.bulk_channel('tcmma', 'threadIdx.x == 0 && threadIdx.y == 0',
                            participants=trip.meet,
                            arena=GeneralLexicon.TOTAL_SHR_MEM)
    if cursor is None:
        raise InternalError('a tcgen05 step in a body without an arena for '
                            'its mbarrier')
    issue = b.op('eq', BOOL, b.op('add', INDEX, trip.lane, b.op(
        'mul', INDEX, trip.slot, 32, hint='tid'), hint='tid'), 0,
        hint='issue')
    holds = b.op('lt', BOOL, trip.slot, 4, hint='lanes')
    m = b.op('add', INDEX, b.op('mul', INDEX, trip.slot, 32, hint='m'),
             trip.lane, hint='m')
    live = b.op('lt', BOOL, m, M, hint='in') if padded else None
    row = b.op('select', INDEX, live, m, 0, hint='m') if padded else m
    from tensorforge.generators.element_group import folded
    ring = trip.rings.get(id(step))
    if folded(trip.section, step):
        _tcgen05_star(trip, step, cursor, issue, n, M)
    elif ring is not None:
        _tcgen05_ring(trip, step, ring, cursor, issue, n, M)
    else:
        _tcgen05_resident(trip, step, cursor, issue, n, M)
    _tcgen05_epilogue(trip, step, holds, row, live)


def _tcgen05_roles(trip, step, split, stage) -> None:
    """`_tcgen05` with its star folded, in the three roles of `split`
    (`Options.matrix_roles`): the parts of the fold (`_Fold`) each in its
    role, which meet on the rings alone.

    * `star`, the element warps: the trip's elements staged (`stage`),
      then A computed a block at a time into its ring in tensor memory,
      the bands as without the roles (`_Fold.fill`).
    * `operator`, a warp: its first lane fills B's prepared ring with every
      chunk of the trip in turn (`_OperatorRing.fill`) -- waiting for a
      slot back from the products of its last round, a bulk copy, the
      chunk's bytes announced -- ahead of the products as far as the
      ring's slots allow.
    * `mma`, a warpgroup: its first thread takes each block's A and B and
      issues and commits its products (`_Fold.issue`) -- onto A's slot, and
      onto the slot of B's chunk the ring's hold reaches back to
      (`engines.RingSpec.hold`): this block's at the default 1, which the
      products arrive at once complete, the one before at 2, which the
      next block's products hold too; behind the last,
      the products committed onto D's mbarrier, which the role waits for;
      then each warp takes its quarter of tensor memory's lanes, a row of
      D a thread, and adds it into the output through its row's element's
      pointer (`_tcgen05_role_epilogue`), and the role meets ahead of the
      next trip's products, which write D again."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import (TCGEN05_ROWS,
                                                      matrix_shape)
    b = trip.builder
    rows, cols = step.rows, step.cols
    _, n_, _ = matrix_shape('tcgen05', 100)
    n = _round_up(rows[1] - rows[0], n_)
    M = trip.group.elements * (cols[1] - cols[0])
    if M > TCGEN05_ROWS:
        raise InternalError(f'a tcgen05 step over {M} rows of the group, '
                            f'past its {TCGEN05_ROWS} lanes')
    if trip.tmem is None:
        raise InternalError('a tcgen05 step without the block\'s tensor '
                            'memory (`MultiElementOperators.tmem`)')
    mma = split.role('mma')
    cursor = b.bulk_channel('tcmma', 'threadIdx.x == 0 && threadIdx.y == 0',
                            participants=Participants.ROLE,
                            threads=mma.threads,
                            arena=GeneralLexicon.TOTAL_SHR_MEM)
    fold = _Fold(trip, step, M, producer='star', consumers=('mma',))
    ring = fold.ring
    if ring is None:
        raise InternalError('three roles without B\'s prepared ring, which '
                            'the operator role fills')
    trips = _trip_count(trip)
    base = ring.base(trip, 0)
    warp = b.thread_id('y')

    def first_of(role):
        return b.op('and', BOOL, b.op('eq', BOOL, warp,
                                      split.role(role).warps[0], hint=role),
                    b.op('eq', BOOL, trip.lane, 0, hint=role), hint=role)

    tile = trip.section.tile
    loop = tile is not None and tile.groups == 'loop'
    roles = b.split_roles(split)
    with roles.role('star'):
        stage()
        held = fold.rows(trip, M)
        every = b.const(True, BOOL)
        if loop:
            # The high-order tile's group engine (`_tcgen05_groups`).
            fold.fill_loop(trip, held, trips, every)
        for j in range(0 if loop else fold.blocks):
            slot, parity, at = fold.round(trips, j)
            fold.fill(trip, held, j, slot, parity, at, every)
    with roles.role('operator'):
        issue = first_of('operator')
        with b.if_(issue):
            for j in range(len(ring.chunks)):
                ring.fill(trip, j, base, issue)
    with roles.role('mma'):
        issue = first_of('mma')
        start, hold = True, ring.hold
        if loop:
            _tcgen05_groups(trip, step, fold, ring, base, trips, issue)
        for j in range(0 if loop else fold.blocks):
            slot, parity, at = fold.round(trips, j)
            start = fold.issue(trip, j, slot, parity, at, issue, base, n,
                               start, release=False)
            if j >= hold - 1:
                ring.release(trip, j - hold + 1, base, issue)
        for j in range(max(0, fold.blocks - hold + 1), fold.blocks):
            ring.release(trip, j, base, issue)
        b.commit_group('tcgen05', object=cursor, issue=issue)
        b.matrix_wait('tcgen05', object=cursor, tmem=[trip.tmem])
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        _tcgen05_role_epilogue(trip, step, M)
        # The next trip's products write D again: behind every warp's
        # loads of it, between the engine's fences.
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
        b.barrier(Participants.ROLE)


def _tcgen05_groups(trip, step, fold, ring, base, trips, issue,
                    d_base=None) -> None:
    """The mma role's blocks as one loop -- tcgen05's group engine
    (`TileRows.groups` `loop`, `_tcgen05_roles`): its body written once, the
    thread `issue` picks taking block `j`'s slot of A as it lands and its
    chunk of B, then the block's products at the block's N into D's
    columns from the block's first -- both read off tables of the
    generated file (`element_group.tile_chunks`: every product of a block
    of one span), the instruction descriptor and the addresses in
    registers, as the hand-written kernels issue -- and their commit onto
    A's slot, and onto the slot of B's chunk the ring's hold reaches back
    to.  D written fresh by the first product of the trip's first block,
    whose span is whole.  The last `hold - 1` chunks are the caller's to
    give back."""
    from tensorforge.generators.element_group import tile_depth
    b = trip.builder
    chunks = ring.chunks
    spans = []
    for chunk in chunks:
        found = {piece[3:] for piece in chunk}
        if len(found) != 1 or len(chunk) != len(step.products) or any(
                piece[2] != fold.rows_k for piece in chunk):
            raise InternalError(f'{step.dest.alias}: a block of the group '
                                f'loop whose pieces are not every product\'s '
                                f'{fold.rows_k} rows of one span')
        (span,) = found
        spans.append(span)
    widths = sorted({hi - lo for lo, hi in spans})
    # In constant memory where the plan says so (`TileRows.tables`): a
    # uniform load each, which the products' operands take from uniform
    # registers, where a load from global memory puts it in a lane's.
    space = 'constant' if trip.section.tile.tables == 'constant' else None
    los = trip.table('tl', [lo for lo, _ in spans], space)
    ns = trip.table('tn', [hi - lo for lo, hi in spans], space)
    # Numbered by the trip (`TileRows.slots` `trip`): the body written out
    # once a slot of both rings' depth (`element_group.tile_depth`), each
    # its slots numbers -- the bodies past the last block guarded.
    depth = tile_depth(trip.section)
    count = len(chunks)
    with b.for_(0, count, depth, unroll=1, hint='g') as loop:
        base0 = loop.induction
        for offset in range(depth):
            past = count % depth and offset >= count % depth
            with (b.if_(b.op('lt', BOOL, _index(b, 'add', base0, offset,
                                                'g'), count, hint='gx'))
                  if past else contextlib.nullcontext()):
                _tcgen05_group(trip, step, fold, ring, base, trips, issue,
                               d_base, los, ns, widths, base0,
                               offset if depth > 1 else None)


def _tcgen05_group(trip, step, fold, ring, base, trips, issue, d_base, los,
                   ns, widths, j0, offset) -> None:
    """A block of tcgen05's group loop (`_tcgen05_groups`): block `j0`, or
    `j0 + offset` where the loop is written out a slot at a time -- its
    slots of A's ring and of B's then numbers."""
    from tensorforge.backend.pir.engines import FenceKind, MatrixDescType
    from tensorforge.generators.element_group import PART_UNITS
    b = trip.builder
    tmem = trip.tmem
    hold = ring.hold
    if offset is None:
        j = j0
        slot, parity, at = fold.round_of(trips, j)
    else:
        j = _index(b, 'add', j0, offset, 'g')
        slot, parity, at = fold.round_at(trips, j0, offset)
    # One ring for A and B (`_Fold.shared`): its full side's wait, for both,
    # makes B's slot visible too.
    form = _wait_form(trip)
    with b.if_(issue):
        b.ring_take(fold.areas, slot, parity,
                    writes=[ring.storage] if fold.shared else (), form=form)
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
    bslot, bparity, start = ring.round(trip, j0, base, offset)
    if not fold.shared:
        with b.if_(issue):
            b.ring_take(ring.ring, bslot, bparity, writes=[ring.storage],
                        form=form)
    lo = b.rawexpr(f'{los}[{{0}}]', j, type_=INDEX, pure=True,
                   movable=True, hint='gl')
    # The block's span in D big's columns (`6xbf16/2`): from its own first.
    span = lo
    if d_base is not None:
        # D's slot in tensor memory (`TileRows.dslots`).
        lo = b.op('add', INDEX, lo, d_base, hint='gl')
    n = b.rawexpr(f'{ns}[{{0}}]', j, type_=INDEX, pure=True,
                  movable=True, hint='gn')
    # A product's piece in the chunk: every part of its rows of K by the
    # block's width -- both halves, or the three BF16 terms, a part 32
    # bytes of K a row (`PART_UNITS` words) -- each that far behind the
    # one before.
    part = b.op('mul', INDEX, n, PART_UNITS, hint='gp')
    if fold.halves is not None:
        # `6xbf16/block` (`_Fold.halves`): D in its parts, the block's
        # products term by term over the members (`_tcgen05_group_block`).
        _tcgen05_group_block(trip, fold, ring, start, part, at, span, d_base,
                             n, issue, j, trips)
    fresh = (b.op('ne', BOOL, j, 0, hint='gf') if fold.halves is None
             else None)
    first = True
    operands = []
    for p, stage in enumerate(ring.stages if fold.halves is None else ()):
        desc = MatrixDescType(fold.element, lbo=stage.leading,
                              sbo=fold.rows_k * 8 * stage.size,
                              form='tcgen05')
        bs = [b.matrix_desc(ring.storage, b.op('add', INDEX, start, b.op(
            'mul', INDEX, part, stage.parts * p + k, hint='gb'), hint='gb'),
                            desc=desc, hint='b')
              for k in range(stage.parts)]
        plan = _plan(stage)
        operands.append((p, stage, bs, plan))
        if widths[-1] > TCGEN05_N_MAX:
            # D wider than an instruction's N (o12, `element_group.
            # tile_tmem`): a block's products in two, its first 256
            # columns and, where the block is wider, the rest.
            head = b.op('select', INDEX, b.op(
                'lt', BOOL, n, TCGEN05_N_MAX, hint='gw'), n,
                TCGEN05_N_MAX, hint='gh')
            _tcgen05_cut(b, tmem, ring, start, part, p, stage, plan,
                         at, lo, issue, fresh if first else 1, head, 0,
                         sorted({min(w, TCGEN05_N_MAX) for w in widths}))
            with b.if_(b.op('gt', BOOL, n, TCGEN05_N_MAX, hint='gw')):
                _tcgen05_cut(
                    b, tmem, ring, start, part, p, stage, plan, at, lo,
                    issue, fresh if first else 1,
                    b.op('sub', INDEX, n, TCGEN05_N_MAX, hint='gt'),
                    TCGEN05_N_MAX, sorted({w - TCGEN05_N_MAX
                                           for w in widths
                                           if w > TCGEN05_N_MAX}))
            first = False
            continue
        for ia, ib in fold.terms_of(plan, 1):
            # A's part `ia` of product `p` (`_Fold.column`); not `offset`,
            # the block's own, which gives B's slot back below.
            a_offset = stage.parts * PART_UNITS * p + PART_UNITS * ia
            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,
                      enable_input_d=fresh if first else 1,
                      a_column=(at + a_offset
                                if isinstance(at, int) else b.op(
                                    'add', INDEX, at, a_offset, hint='gc')),
                      d_column=lo, term=(ia, ib), plan=plan,
                      widths=widths, element=fold.element)
            first = False
    if fold.big is not None:
        _tcgen05_group_big(trip, fold, operands, at, span, n, widths, issue,
                           j, trips)
    b.ring_release(fold.areas, slot, issue, engine='tcgen05')
    if fold.shared:
        # The one commit gives B's slot back with A's.
        return
    if hold > 1:
        with b.if_(b.op('ge', BOOL, j, hold - 1, hint='gr')):
            if offset is None:
                ring.release(trip, b.op('sub', INDEX, j, hold - 1,
                                        hint='gr'), base, issue)
            else:
                ring.release(trip, j0, base, issue, offset - hold + 1)
    elif offset is None:
        ring.release(trip, j, base, issue)
    else:
        ring.release(trip, j0, base, issue, offset)


def _tcgen05_group_big(trip, fold, operands, at, span, n, widths, issue, j,
                       trips) -> None:
    """A block of tcgen05's group loop into D big (`6xbf16/2`, `_Fold.big`):
    where block `j` starts a period of D big, its slot taken back from the
    epilogue (`_Fold.tb`), which drained and zeroed it; every product's
    leading term adding into D big at the block's span, `span` its first
    column; where the block ends the period -- every `restart` blocks, and
    the trip's last -- their commit onto D big's full side.  `operands` the
    block's products' B descriptors and plans, by product."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import PART_UNITS
    b = trip.builder
    tmem = trip.tmem
    if widths[-1] > TCGEN05_N_MAX:
        raise InternalError('D big wider than an instruction\'s N')
    period = fold.period(j)
    if fold.restart == 1:
        starts = ends = None
    else:
        starts = b.op('eq', BOOL, j if not fold.restart else b.op(
            'rem', INDEX, j, fold.restart, hint='tk'), 0, hint='tk')
        ends = b.op('eq', BOOL, j, fold.blocks - 1, hint='tk')
        if fold.restart:
            ends = b.op('or', BOOL, ends, b.op('eq', BOOL, b.op(
                'rem', INDEX, j, fold.restart, hint='tk'),
                fold.restart - 1, hint='tk'), hint='tk')
    take = issue if starts is None else b.op('and', BOOL, issue, starts,
                                             hint='tk')
    with b.if_(take):
        b.ring_acquire(fold.tb, 0, fold.tb_parity(trips, period),
                       form=_wait_form(trip))
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
    column = b.op('add', INDEX, span, fold.big, hint='gl')
    for p, stage, bs, plan in operands:
        for ia, ib in fold.terms_of(plan, 0):
            # A's part `ia` of product `p` (`_Fold.column`).
            offset = PART_UNITS * (stage.parts * p + ia)
            b.tcgen05(n, tmem, bs[ib], tmem, issue=issue, enable_input_d=1,
                      a_column=(at + offset if isinstance(at, int) else
                                b.op('add', INDEX, at, offset, hint='gc')),
                      d_column=column, term=(ia, ib), plan=plan,
                      widths=widths, element=fold.element)
    b.commit_group('tcgen05', object=fold.tb, issue=issue if ends is None
                   else b.op('and', BOOL, issue, ends, hint='tk'), slot=0,
                   side='full')


def _tcgen05_group_block(trip, fold, ring, start, part, at, span, d_base, n,
                         issue, j, trips) -> None:
    """A block of tcgen05's group loop under `6xbf16/block` (`_Fold.halves`):
    D part by part (`element_group.drain_halves`: two halves of N, or D
    whole in pieces of an instruction's N), each slot of the drains' ring
    (`_Fold.tb`) taken back from the epilogue, which drained the block
    before out of it (`_block_drain`); in each of the slot's parts its
    columns of the block's span -- `span` its first column, `n` its width --
    the plan's products term by term, each over every product of the step,
    the chain's members, before the next (`terms.TermPlan.across`): the
    five below the leading one, then every member's (0,0); the first of
    them writing the columns from nothing, the others adding; then their
    commit onto the slot's full side.  A part the block's span misses takes
    no product, its slot taken and committed all the same: a round a block
    every slot, as the epilogue counts them.  B's descriptors that many
    columns into the block's piece, `PART_UNITS` words a column
    (`_tcgen05_cut`)."""
    from tensorforge.backend.pir.engines import FenceKind, MatrixDescType
    from tensorforge.generators.element_group import PART_UNITS
    b = trip.builder
    tmem = trip.tmem
    parity = fold.tb_parity(trips, j)
    end = b.op('add', INDEX, span, n, hint='ge')
    plan = _plan(ring.stages[0])
    for slot in fold.drain_slots:
        with b.if_(issue):
            # The slot back from the epilogue's drain of the block before.
            b.ring_acquire(fold.tb, slot, parity, form=_wait_form(trip))
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        for first, last, of in fold.halves:
            if of != slot:
                continue
            # The part's columns of each block's span: the products' N.
            reach = [min(hi, last) - max(lo, first) for lo, hi in fold.spans]
            widths = sorted({w for w in reach if w > 0})
            if not widths:
                continue
            low = all(lo >= first for lo, _ in fold.spans)
            high = all(hi <= last for _, hi in fold.spans)
            c0 = span if low else b.op('select', INDEX, b.op(
                'lt', BOOL, span, first, hint='gq'), first, span, hint='gq')
            c1 = end if high else b.op('select', INDEX, b.op(
                'lt', BOOL, end, last, hint='gq'), end, last, hint='gq')
            missed = any(w <= 0 for w in reach)
            with (b.if_(b.op('lt', BOOL, c0, c1, hint='gq')) if missed
                  else contextlib.nullcontext()):
                width = n if low and high else b.op('sub', INDEX, c1, c0,
                                                    hint='gq')
                skip = 0 if low else b.op('mul', INDEX, b.op(
                    'sub', INDEX, c0, span, hint='gq'), PART_UNITS, hint='gq')
                column = _index(b, 'add', c0, d_base, 'gq') \
                    if d_base is not None else c0
                bs = []
                for p, stage in enumerate(ring.stages):
                    desc = MatrixDescType(fold.element, lbo=stage.leading,
                                          sbo=fold.rows_k * 8 * stage.size,
                                          form='tcgen05')
                    bs.append([b.matrix_desc(ring.storage, _index(
                        b, 'add', b.op('add', INDEX, start, b.op(
                            'mul', INDEX, part, stage.parts * p + k,
                            hint='gb'), hint='gb'), skip, 'gb'),
                        desc=desc, hint='b') for k in range(stage.parts)])
                fresh = True
                for ia, ib in plan.products:
                    for p, stage in enumerate(ring.stages):
                        # A's part `ia` of product `p` (`_Fold.column`).
                        offset = PART_UNITS * (stage.parts * p + ia)
                        b.tcgen05(width, tmem, bs[p][ib], tmem, issue=issue,
                                  enable_input_d=0 if fresh else 1,
                                  a_column=(at + offset
                                            if isinstance(at, int) else b.op(
                                                'add', INDEX, at, offset,
                                                hint='gc')),
                                  d_column=column, term=(ia, ib),
                                  plan=_plan(stage), widths=widths,
                                  element=fold.element)
                        fresh = False
        b.commit_group('tcgen05', object=fold.tb, issue=issue, slot=slot,
                       side='full')


def _tcgen05_cut(b, tmem, ring, start, part, p, stage, plan, at, lo, issue,
                 enable, n, column: int, widths) -> None:
    """Product `p`'s terms of a block of tcgen05's group loop over its N
    `n` columns from `column` on (`_tcgen05_groups`, where D is wider than
    an instruction's N): B's descriptors that many core matrices of N on --
    eight columns an SBO, `PART_UNITS * 8` words -- D's columns from the
    block's first plus `column`, the first term `enable`, every term of the
    cut before the next cut's, a run of the plan each."""
    from tensorforge.backend.pir.engines import MatrixDescType
    from tensorforge.generators.element_group import PART_UNITS, SPLIT_ROWS
    element = Datatype.TF32 if stage.size == 4 else Datatype.BF16
    desc = MatrixDescType(element, lbo=stage.leading,
                          sbo=SPLIT_ROWS[stage.form] * 8 * stage.size,
                          form='tcgen05')
    bs = [b.matrix_desc(ring.storage, b.op('add', INDEX, b.op(
        'add', INDEX, start, b.op('mul', INDEX, part, stage.parts * p + k,
                                  hint='gb'),
        hint='gb'), column * PART_UNITS, hint='gb'), desc=desc, hint='b')
          for k in range(stage.parts)]
    d = b.op('add', INDEX, lo, column, hint='gl') if column else lo
    for ia, ib in plan.products:
        # A's part `ia` of product `p` (`_Fold.column`).
        offset = stage.parts * PART_UNITS * p + PART_UNITS * ia
        b.tcgen05(n, tmem, bs[ib], tmem, issue=issue, enable_input_d=enable,
                  a_column=(at + offset
                            if isinstance(at, int) else b.op(
                                'add', INDEX, at, offset, hint='gc')),
                  d_column=d, term=(ia, ib), plan=plan, widths=widths,
                  element=element)
        enable = 1


def _tile_output(trip, step, M, base, release, fold=None) -> None:
    """The tcgen05 tile's epilogue by bulk reductions (`element_group.Step.
    output`, `TILE_TCGEN05`): each thread of the epilogue warpgroup its row
    `m` of D's slot at column `base` -- 32 (w % 4) + its lane, the element
    `m / width`'s column `m % width` -- loaded from tensor memory, the slot
    given back at once (`release`); the row's span of the output's column
    staged into the box (`_output_box`, `output_geometry`), sixteen bytes a
    store, zeros outside the step's rows; fenced for the async proxy, the
    role's barrier; then `bulk` each thread adds its own column through its
    element's pointer (`_group_pointer`), `box` the thread of an element's
    first column the element's whole box -- nothing for a row past the
    group, nor for a masked element -- and waits for its reductions to have
    read the box, which the next trip's epilogue writes again behind the
    role's barrier.

    Under `6xbf16/2` (`fold`'s D big, `_Fold.big`): D big's row loaded
    beside D's and zeroed behind them, and the row staged is the meeting of
    the partials -- the total of the trip's drains in the box (`_tile_drain`;
    none where the trip has one period) and D big, F32 rounded to nearest,
    plus D (`pir.terms.TermPlan.close`), a group of `MEET_GROUP` of the
    total read before any of it is written.  Under `6xbf16/block` (`_Fold.
    halves`) the row staged is the trip's last drain (`_block_drain`): the
    total and the last block's D."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import output_geometry
    big = fold.big if fold is not None else None
    drained = big is not None and fold.periods > 1
    bigs = {}
    b = trip.builder
    tensor = step.dest
    box = _output_box(trip, step)
    lo, hi, stride = output_geometry(trip.section, step)
    first = int(tensor.bbox.lower()[0])
    shift = step.rows[0] - first - lo
    height = step.rows[1] - step.rows[0]
    width = step.cols[1] - step.cols[0]
    unit = 16 // trip.section.dtype.size()
    vector = ScalarType(trip.section.dtype, unit)
    # The thread's lane of tensor memory: its warp's quarter, its lane in it.
    quarter = b.op('rem', INDEX, b.thread_id('y'), 4, hint='q')
    m = b.op('add', INDEX, b.op('mul', INDEX, quarter, 32, hint='m'),
             trip.lane, hint='m')
    live = b.op('lt', BOOL, m, M, hint='in')
    zero = b.const(0.0, trip.fp)
    row = b.op('select', INDEX, live, m, 0, hint='m')
    at = b.op('mul', INDEX, row, stride, hint='d')
    staged = {}
    stored = 0

    def store(loaded):
        # Every sixteen bytes of the column whose cells of D are loaded --
        # those of D's columns below `loaded` -- or are none of D's: so that
        # a chunk's cells leave the registers before the next is loaded.
        nonlocal stored
        ready = []
        while stored < hi - lo and not any(
                loaded <= stored + i - shift < height for i in range(unit)):
            ready.append(stored)
            stored += unit
        if big is None:
            for cell in ready:
                b.store(box, b.pack(vector, *(staged.get(cell + i, zero)
                                              for i in range(unit)),
                                    hint='y'),
                        _index(b, 'add', at, cell, 'd'), predicate=live,
                        align=16)
            return
        # The partials met: (total + D big) + D, zero past D's rows -- a
        # group's totals read ahead of its sums written (`MEET_GROUP`).
        for g in range(0, len(ready), MEET_GROUP):
            group = ready[g:g + MEET_GROUP]
            wheres = [_index(b, 'add', at, cell, 'd') for cell in group]
            totals = ([b.load(box, where, type_=vector, align=16,
                              predicate=live, hint='tt') for where in wheres]
                      if drained else [None] * len(group))
            for cell, where, total in zip(group, wheres, totals):
                values = []
                for i in range(unit):
                    if cell + i not in staged:
                        values.append(zero)
                        continue
                    lead = bigs[cell + i]
                    if total is not None:
                        lead = b.op('add', trip.fp, b.extract(
                            total, i, hint='tt'), lead, hint='tt')
                    values.append(b.op('add', trip.fp, lead,
                                       staged[cell + i], hint='tt'))
                b.store(box, b.pack(vector, *values, hint='y'), where,
                        predicate=live, align=16)
    c0, end = 0, _round_up(height, 8)
    if fold is not None and fold.halves is not None:
        # `6xbf16/block`: the meeting is the trip's last drain, every cell
        # of the row staged and the slots given back (`_block_drain`).
        _block_drain(trip, step, M, fold, None, fold.blocks - 1, None, base,
                     release)
        c0 = end
    while c0 < end:
        count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
        column = b.op('add', INDEX, base, c0, hint='dc')
        for j, value in enumerate(b.tmem_ld(trip.tmem, column, count)):
            if c0 + j < height:
                staged[shift + c0 + j] = value
        if big is not None:
            # D big's columns beside D's, zeroed behind their load for the
            # next trip's first period.
            for j, value in enumerate(b.tmem_ld(trip.tmem, big + c0,
                                                count)):
                if c0 + j < height:
                    bigs[shift + c0 + j] = value
            b.tmem_st(trip.tmem, big + c0, [zero] * count)
        c0 += count
        if c0 >= end:
            # The row of D in registers: the slot back to the mma warp.
            release()
        store(c0)
    b.fence(FenceKind.PROXY)
    b.barrier(Participants.ROLE)
    element = b.op('div', INDEX, row, width, hint='e')
    quantity = b.op('rem', INDEX, row, width, hint='j')
    pointer, held = trip.pointer(tensor, element)
    issue = b.op('and', BOOL, live, held, hint='issue')
    if step.output == 'box':
        issue = b.op('and', BOOL, issue, b.op('eq', BOOL, quantity, 0,
                                              hint='issue'), hint='issue')
        elems = width * stride
        src = b.op('mul', INDEX, element, width * stride, hint='c')
        dst = _address(b, tensor, first, step.cols[0])
    else:
        elems = hi - lo
        src = at
        dst = _address(b, tensor, first + lo, _index(
            b, 'add', quantity, step.cols[0], 'j'))
    token = b.reduce_bulk(pointer, box, elems=elems, issue=issue,
                          dst_index=(dst,), src_index=(src,))
    # The reductions' reads of the box done, in the thread that issued them.
    b.wait(token)
    # The box's next writes, the next trip's, behind every reduction's reads
    # of it: an element's box is read by one thread and written by all of
    # its columns'.
    b.barrier(Participants.ROLE)


def _tile_drain(trip, step, M, fold, trips, k: int, lane0) -> None:
    """Period `k`'s drain of D big (`6xbf16/2`, `_Fold.big`) by the tile's
    epilogue warpgroup on tcgen05 -- every period of the trip's but its last,
    which meets D in `_tile_output`: D big's slot as the period's leading
    products complete (`_Fold.tb`); each thread its row of D big, loaded and
    zeroed behind the load, added into the trip's total -- F32 rounded to
    nearest, the first drain of a trip the row itself -- staged where the
    epilogue stages D (`_output_box`, `output_geometry`): sixteen bytes a
    store, zeros past D's rows, a group of `DRAIN_GROUP` read before any of
    it is written; the slot back to the mma warp behind every warp's loads
    and stores of tensor memory.  The box is free: the trip's reductions
    before read it before the role's barrier ended that trip."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import output_geometry
    b = trip.builder
    tensor = step.dest
    box = _output_box(trip, step)
    lo, hi, stride = output_geometry(trip.section, step)
    shift = step.rows[0] - int(tensor.bbox.lower()[0]) - lo
    height = step.rows[1] - step.rows[0]
    unit = 16 // trip.section.dtype.size()
    vector = ScalarType(trip.section.dtype, unit)
    quarter = b.op('rem', INDEX, b.thread_id('y'), 4, hint='q')
    m = b.op('add', INDEX, b.op('mul', INDEX, quarter, 32, hint='m'),
             trip.lane, hint='m')
    live = b.op('lt', BOOL, m, M, hint='in')
    zero = b.const(0.0, trip.fp)
    at = b.op('mul', INDEX, b.op('select', INDEX, live, m, 0, hint='m'),
              stride, hint='d')
    b.ring_take(fold.tb, 0, fold.tb_parity(trips, k))
    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
    loaded = {}
    stored = 0

    def drain(upto):
        # Every sixteen bytes of the row whose cells of D big are loaded, a
        # group's totals read ahead of its sums written (`DRAIN_GROUP`).
        nonlocal stored
        ready = []
        while stored < hi - lo and not any(
                upto <= stored + i - shift < height for i in range(unit)):
            ready.append(stored)
            stored += unit
        for g in range(0, len(ready), DRAIN_GROUP):
            group = ready[g:g + DRAIN_GROUP]
            wheres = [_index(b, 'add', at, cell, 'd') for cell in group]
            totals = [None] * len(group)
            if k:
                totals = [b.load(box, where, type_=vector, align=16,
                                 predicate=live, hint='tt')
                          for where in wheres]
            for cell, where, total in zip(group, wheres, totals):
                values = [loaded.get(cell + i, zero) for i in range(unit)]
                if total is not None:
                    values = [values[i] if cell + i not in loaded else b.op(
                        'add', trip.fp, b.extract(total, i, hint='tt'),
                        values[i], hint='tt') for i in range(unit)]
                b.store(box, b.pack(vector, *values, hint='y'), where,
                        predicate=live, align=16)
    c0, end = 0, _round_up(height, 8)
    while c0 < end:
        count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
        for j, value in enumerate(b.tmem_ld(trip.tmem, fold.big + c0,
                                            count)):
            if c0 + j < height:
                loaded[shift + c0 + j] = value
        b.tmem_st(trip.tmem, fold.big + c0, [zero] * count)
        c0 += count
        drain(c0)
    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
    b.barrier(Participants.WAVE)
    b.ring_release(fold.tb, 0, lane0)


def _block_drain(trip, step, M, fold, trips, k: int, lane0, base,
                 release=None) -> None:
    """Block `k`'s drain of D under `6xbf16/block` (`_Fold.halves`) by the
    tile's epilogue warpgroup on tcgen05 -- every block of the trip's but
    its last, and the last as the meeting (`_tile_output`, `release` its
    callback, the slots taken by the caller): slot by slot of the drains'
    ring (`_Fold.tb`) as the block's products into its parts complete --
    the meeting every part at once -- each thread its row of the columns
    of the block's span in the slot's parts (`_Fold.spans`: the products
    wrote those alone, from nothing, and no zeros go back), `TMEM_CHUNK`
    columns or fewer a load at a multiple of its count, added into the
    trip's total -- F32 rounded to nearest; a cell no drain of the trip
    staged yet takes D's alone -- staged where the epilogue stages D
    (`_output_box`, `output_geometry`): sixteen bytes a store, a group of
    `DRAIN_GROUP` read before any of it is written; the slot back to the
    mma warp behind the warp's last load of it.  Which cells hold a total
    is known here, block by block: the drains before staged their spans.
    The meeting stages every cell of the row -- the total where the last
    span misses it, zero where no drain staged it and past D's rows.  The
    box is free: the trip's reductions before read it before the role's
    barrier ended that trip."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import output_geometry
    b = trip.builder
    tensor = step.dest
    box = _output_box(trip, step)
    lo, hi, stride = output_geometry(trip.section, step)
    shift = step.rows[0] - int(tensor.bbox.lower()[0]) - lo
    height = step.rows[1] - step.rows[0]
    end = _round_up(height, 8)
    unit = 16 // trip.section.dtype.size()
    vector = ScalarType(trip.section.dtype, unit)
    quarter = b.op('rem', INDEX, b.thread_id('y'), 4, hint='q')
    m = b.op('add', INDEX, b.op('mul', INDEX, quarter, 32, hint='m'),
             trip.lane, hint='m')
    live = b.op('lt', BOOL, m, M, hint='in')
    zero = b.const(0.0, trip.fp)
    at = b.op('mul', INDEX, b.op('select', INDEX, live, m, 0, hint='m'),
              stride, hint='d')
    meet = release is not None
    # The cells a drain of the trip before this one staged: a total each.
    held = {shift + c for c0, c1 in fold.spans[:k]
            for c in range(c0, min(c1, height))}
    first, last = fold.spans[k]
    parts = [[(max(c0, first), min(c1, last, end))
              for c0, c1, of in fold.halves if of == half]
             for half in fold.drain_slots]
    if meet:
        parts = [[span for part in parts for span in part]]

    def give_back(half):
        # The slot's columns in registers: the slot back to the mma warp --
        # at the meeting D's and every part's (`release`).
        if meet:
            release()
            return
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
        b.barrier(Participants.WAVE)
        b.ring_release(fold.tb, half, lane0)

    def flush(upto, pending, cells, loaded):
        # Every sixteen bytes whose cells drained here are loaded -- those
        # of D's columns below `upto` -- a group's totals read ahead of its
        # sums written (`DRAIN_GROUP`).
        ready = []
        while pending and not any(
                cell in cells and cell - shift >= upto
                for cell in range(pending[0], pending[0] + unit)):
            ready.append(pending.pop(0))
        for g0 in range(0, len(ready), DRAIN_GROUP):
            group = ready[g0:g0 + DRAIN_GROUP]
            wheres = [_index(b, 'add', at, cell, 'd') for cell in group]
            totals = [b.load(box, where, type_=vector, align=16,
                             predicate=live, hint='tt')
                      if any(cell + i in held for i in range(unit))
                      else None for cell, where in zip(group, wheres)]
            for cell, where, total in zip(group, wheres, totals):
                values = []
                for i in range(unit):
                    old = (b.extract(total, i, hint='tt')
                           if cell + i in held else None)
                    new = loaded.get(cell + i)
                    values.append(b.op('add', trip.fp, old, new, hint='tt')
                                  if old is not None and new is not None
                                  else new if new is not None
                                  else old if old is not None else zero)
                b.store(box, b.pack(vector, *values, hint='y'), where,
                        predicate=live, align=16)

    for g, spans in enumerate(parts):
        spans = sorted((c0, c1) for c0, c1 in spans if c1 > c0)
        half = None if meet else fold.drain_slots[g]
        if not meet:
            b.ring_take(fold.tb, half, fold.tb_parity(trips, k))
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        cells = {shift + c for c0, c1 in spans
                 for c in range(c0, min(c1, height))}
        # The row's sixteen bytes holding a cell drained here; at the
        # meeting every one of the row's.
        pending = (list(range(0, hi - lo, unit)) if meet
                   else sorted({cell - cell % unit for cell in cells}))
        loaded = {}
        for r, (c0, c1) in enumerate(spans):
            c = c0
            while c < c1:
                count = 1 << (min(TMEM_CHUNK, c1 - c).bit_length() - 1)
                while c % count:
                    count //= 2
                for i, value in enumerate(b.tmem_ld(
                        trip.tmem, _index(b, 'add', base, c, 'dc'), count)):
                    if c + i < height:
                        loaded[shift + c + i] = value
                c += count
                if c >= c1 and r == len(spans) - 1:
                    give_back(half)
                flush(c, pending, cells, loaded)
        if not spans:
            give_back(half)
        flush(end + unit, pending, cells, loaded)
        held |= cells


def _tcgen05_role_epilogue(trip, step, M, base=None) -> None:
    """D out of tensor memory by the mma role's warpgroup (`_tcgen05_roles`):
    each warp its quarter of the lanes -- the warp's index modulo four --
    a row of D a thread, the step's rows to the next eight in the widths
    the load has, each cell added into the output through the pointer of
    its row's element (`_d_writer`, `_group_pointer`), nothing for a row
    past the group."""
    from tensorforge.generators.element_group import TCGEN05_ROWS
    b = trip.builder
    height = step.rows[1] - step.rows[0]
    m = b.op('add', INDEX, b.op('mul', INDEX, b.op(
        'rem', INDEX, b.thread_id('y'), 4, hint='q'), 32, hint='m'),
        trip.lane, hint='m')
    write = _d_writer(trip, step)
    c0, end = 0, _round_up(height, 8)
    while c0 < end:
        count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
        column = c0 if base is None else b.op('add', INDEX, base, c0,
                                               hint='dc')
        for j, value in enumerate(b.tmem_ld(trip.tmem, column, count)):
            if c0 + j < height:
                write(m, c0 + j, value, 'row', M < TCGEN05_ROWS)
        c0 += count


def _tcgen05_ring(trip, step, ring, cursor, issue, n, M) -> None:
    """`_tcgen05`'s products where B streams prepared through the step's
    ring (`_OperatorRing`): A as without it -- every product's apart ahead
    of all, where tensor memory holds them, else a product's at a time --
    and a chunk at a time the issuing thread waits for the chunk's bytes,
    issues its products and commits them onto the slot's empty side, which
    they arrive at once complete, and fills the chunk `lead` ahead
    (`_OperatorRing.lead`, `slots - 1`) into the slot the chunk before
    read.  No barrier and no wait of the
    block a chunk: only where a product's A columns are written again, and
    behind the step's last chunk, every thread waits for the products
    committed onto the block's mbarrier -- a commit tracks every product its
    thread issued before it."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import matrix_shape
    b = trip.builder
    section = trip.section
    tmem = trip.tmem
    _, _, k_ = matrix_shape('tcgen05', 100)
    _, columns, apart = _tcgen05_columns(section, step)

    def stored(product, stage, at):
        _tcgen05_a(trip, product, stage, tmem, at, M)

    def shown():
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
        b.barrier(trip.meet)
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')

    if apart:
        for p, product in enumerate(step.products):
            stored(product, ring.stages[p], columns[p])
        shown()
    base = ring.base(trip, 0)
    first, reads = True, []
    for i, chunk in enumerate(ring.chunks):
        if not apart:
            # A's columns are the products' in turn: a product's A stored
            # where its first piece comes, behind the wait for the one before.
            for p, k0, _ in chunk:
                if k0 == 0:
                    stored(step.products[p], ring.stages[p], columns[p])
                    shown()
        for piece in ring.take(trip, i, base, issue):
            stage = piece.stage
            upper_at = columns[step.products.index(piece.product)]
            lower_at = upper_at + stage.depth
            plan = _plan(stage)
            for kt in range(0, piece.rows, k_):
                bs = piece.descriptors(b, kt, 'tcgen05')
                for ia, ib in plan.products:
                    b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,
                              enable_input_d=0 if first else 1,
                              a_column=(upper_at, lower_at)[ia]
                              + piece.k0 + kt, term=(ia, ib), plan=plan)
                    first = False
                reads += bs
        ring.release(trip, i, base, issue)
        ring.ahead(trip, i, base)
        last = i + 1 == len(ring.chunks)
        # Where the next chunk starts a product, its A goes where the last
        # product's was: the block waits for that one's products first.
        turns = not apart and not last and any(
            k0 == 0 for _, k0, _ in ring.chunks[i + 1])
        if not (last or turns):
            continue
        b.commit_group('tcgen05', object=cursor, issue=issue)
        b.matrix_wait('tcgen05', object=cursor, reads=reads, tmem=[tmem])
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        reads = []


def _tcgen05_resident(trip, step, cursor, issue, n, M) -> None:
    """`_tcgen05`'s products where B is resident, or streamed through the
    ring the element warps convert it into (`_pieces`)."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import matrix_shape
    b = trip.builder
    section = trip.section
    tmem = trip.tmem
    _, _, k_ = matrix_shape('tcgen05', 100)
    pieces, copy = _pieces(trip, step)
    if copy is not None:
        copy(0)
        b.fence(FenceKind.PROXY)
        b.barrier(trip.meet)
    first = True
    _, columns, apart = _tcgen05_columns(section, step)
    if apart:
        # Every product's A ahead of all of them, in columns of its own,
        # behind one barrier: one round of products, one commit and one
        # wait for the step.
        for piece, at in zip(pieces, columns):
            _tcgen05_a(trip, piece.product, piece.stage, tmem, at, M)
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
        b.barrier(trip.meet)
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
    reads = []
    for i, piece in enumerate(pieces):
        product, stage = piece.product, piece.stage
        upper_at = columns[step.products.index(product)]
        lower_at = upper_at + stage.depth
        if piece.k0 == 0 and not apart:
            # A's rows into tensor memory, eight columns at a time.
            _tcgen05_a(trip, product, stage, tmem, upper_at, M)
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
            b.barrier(trip.meet)
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        if not apart:
            reads = []
        plan = _plan(stage)
        for kt in range(0, piece.rows, k_):
            bs = piece.descriptors(b, kt, 'tcgen05')
            for ia, ib in plan.products:
                b.tcgen05(n, tmem, bs[ib], tmem, issue=issue,
                          enable_input_d=0 if first else 1,
                          a_column=(upper_at, lower_at)[ia] + piece.k0 + kt,
                          term=(ia, ib), plan=plan)
                first = False
            reads += bs
        if apart and i + 1 < len(pieces):
            continue
        b.commit_group('tcgen05', object=cursor, issue=issue)
        if copy is not None and i + 1 < len(pieces):
            copy(i + 1)
        b.matrix_wait('tcgen05', object=cursor, reads=reads, tmem=[tmem])
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        if copy is not None:
            b.fence(FenceKind.PROXY)
            b.barrier(trip.meet)


def _tcgen05_epilogue(trip, step, holds, row, live) -> None:
    """`_tcgen05`'s D, the products done: from tensor memory into the
    trip's stage of it, then to the destination by every element warp --
    or, where the step adds it by bulk reductions (`element_group.Step.
    output`), into the staged columns of the output those take
    (`_bulk_output`)."""
    from tensorforge.backend.pir.engines import FenceKind
    b = trip.builder
    if step.output:
        _tcgen05_output(trip, step, holds, row, live)
        return
    fp = trip.fp
    tmem = trip.tmem
    height = step.rows[1] - step.rows[0]
    M = trip.group.elements * (step.cols[1] - step.cols[0])
    write = _d_writer(trip, step)
    # D through shared memory, a row a lane-holding thread, so that every
    # element warp writes a share of it: the writes are reductions through
    # the elements' pointers, which the four warps holding the lanes --
    # two at o8 -- would otherwise issue alone (`D_STAGE`).
    stride = d_stage_stride(height)
    staged = _d_stage(trip)
    with b.if_(holds):
        # The step's rows of D, to the next eight, in widths the load has:
        # N's padding past them holds zeros nobody reads.
        c0, end = 0, _round_up(height, 8)
        while c0 < end:
            count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
            for j, value in enumerate(b.tmem_ld(tmem, c0, count)):
                if c0 + j < height:
                    b.store(staged, value, _index(
                        b, 'add', b.op('mul', INDEX, row, stride, hint='d'),
                        c0 + j, 'd'), predicate=live)
            c0 += count
    # The block's next use of the tensor memory, the next step's or the
    # next trip's, is behind a barrier between the engine's fences; the
    # staged rows behind the same barrier for every element warp.
    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
    b.barrier(trip.meet)
    threads = trip.group.threads * trip.group.elements
    tid = b.op('add', INDEX, trip.lane, b.op('mul', INDEX, trip.slot,
                                             trip.group.threads, hint='t'),
               hint='t')
    # A cell a thread a hop, the step's rows of a row in turn: the
    # consecutive threads' writes are one element's column, contiguous.
    with b.for_(tid, M * height, threads, hint='c',
                uniform=Uniformity.LANE) as loop:
        row = b.op('div', INDEX, loop.induction, height, hint='m')
        col = b.op('rem', INDEX, loop.induction, height, hint='n')
        value = b.load(staged, _index(b, 'add', b.op(
            'mul', INDEX, row, stride, hint='d'), col, 'd'), type_=fp,
            hint='d')
        write(row, col, value, 'cell', False)


def _tcgen05_output(trip, step, holds, row, live) -> None:
    """`_tcgen05_epilogue` where the step adds D by bulk reductions
    (`element_group.Step.output`): each lane-holding thread its row of D --
    a column of an element's output -- from tensor memory into the staged
    columns, sixteen bytes a store over the whole span the reductions add,
    zeros outside the step's windows.  A warp's stores reach eight rows of
    the group a phase, an odd number of sixteen bytes apart under `bulk`
    (`element_group.output_geometry`): on distinct banks."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.generators.element_group import output_geometry
    b = trip.builder
    box = _output_box(trip, step)
    lo, hi, stride = output_geometry(trip.section, step)
    shift = step.rows[0] - int(step.dest.bbox.lower()[0]) - lo
    height = step.rows[1] - step.rows[0]
    unit = 16 // trip.section.dtype.size()
    vector = ScalarType(trip.section.dtype, unit)
    with b.if_(holds):
        staged = {}
        c0, end = 0, _round_up(height, 8)
        while c0 < end:
            count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
            for j, value in enumerate(b.tmem_ld(trip.tmem, c0, count)):
                if c0 + j < height:
                    staged[shift + c0 + j] = value
            c0 += count
        zero = b.const(0.0, trip.fp)
        base = b.op('mul', INDEX, row, stride, hint='d')
        for r in range(0, hi - lo, unit):
            b.store(box, b.pack(vector, *(staged.get(r + i, zero)
                                          for i in range(unit)), hint='y'),
                    _index(b, 'add', base, r, 'd'), predicate=live,
                    align=16)
    # The block's next use of the tensor memory is behind the barrier
    # between the engine's fences that `_bulk_output` meets on.
    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
    _bulk_output(trip, step, box, zeroed=True)


def d_stage_stride(height: int) -> int:
    """The floats between two rows of D staged in shared memory (`_tcgen05`):
    the step's rows, odd, so that the lane-holding threads' stores of one
    column -- a row each -- fall into distinct banks."""
    return height | 1


def _d_stage(trip):
    """The trip's stage of D in shared memory (`_tcgen05`): one buffer for
    all of its tcgen05 steps, the widest step's rows of the group -- what
    `element_group.shared_bytes` counts -- which each step writes in turn.
    A step writes it behind the barrier ahead of its products, which every
    element warp reaches done reading the step before's.  A buffer a step,
    the chain's two steps took 27 kB more than the plan had, and on a GB200
    the block outgrew its 227 kB with the producer's ring."""
    if trip.dstage is None:
        size = max(trip.group.elements * (s.cols[1] - s.cols[0])
                   * d_stage_stride(s.rows[1] - s.rows[0])
                   for s in trip.section.steps if s.lowering == 'tcgen05')
        trip.dstage = trip.builder.alloc(
            trip.fp.base, (size,), MemSpace.SHARED,
            arena=GeneralLexicon.TOTAL_SHR_MEM, hint='dstage')
    return trip.dstage


def _tcgen05_a(trip, product, stage, tmem, at, M) -> None:
    """The product's A into tensor memory, its upper halves from column
    `at` on and its lower halves the depth behind, eight columns at a time
    -- by every band of four warps the group holds whole, a band a chunk
    of eight in turn: a warp reaches the lanes 32 (w % 4) on whatever its
    band (PTX ISA, "Tensor Memory"), the thread its row (`_tcgen05`)."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    b = trip.builder
    fp = trip.fp
    section = trip.section
    group = section.buffer(product.second.tensor)
    source = trip.buffers[id(product.second.tensor)]
    width = product.cols[1] - product.cols[0]
    k_lo, k_hi = product.depth
    bands = max(1, trip.group.elements // 4)
    band = b.op('div', INDEX, trip.slot, 4, hint='band')
    m = b.op('add', INDEX, b.op('mul', INDEX, b.op(
        'rem', INDEX, trip.slot, 4, hint='q'), 32, hint='m'), trip.lane,
        hint='m')
    from tensorforge.generators.element_group import TCGEN05_ROWS
    live = b.op('lt', BOOL, m, M, hint='in') if M < TCGEN05_ROWS else None
    row = b.op('select', INDEX, live, m, 0, hint='m') if live is not None \
        else m
    lower = group.half_offset(trip.group.elements) if group.halves else None
    for kt in range(0, stage.depth, 8):
        mine = b.op('eq', BOOL, band, (kt // 8) % bands, hint='mine')
        with b.if_(mine):
            values, lowers = [], []
            for x in range(kt, kt + 8):
                if k_lo + x >= k_hi:
                    values.append(b.const(0.0, fp))
                    lowers.append(b.const(0.0, fp))
                    continue
                at_ = _group_index(b, row, width, group, product.cols[0],
                                   k_lo + x)
                for out, offset in ((values, 0), (lowers, lower)):
                    if offset is None:
                        continue
                    value = b.load(source, _index(b, 'add', at_, offset, 'a'),
                                   type_=fp, hint='a')
                    if live is not None:
                        value = b.op('select', fp, live, value,
                                     b.const(0.0, fp), hint='a')
                    out.append(value)
            if lower is not None:
                # Both halves as the star step split them
                # (`element_group.Buffer.halves`): stored as they are.
                b.tmem_st(tmem, at + kt, values)
                b.tmem_st(tmem, at + stage.depth + kt, lowers)
                continue
            split = nvidia.tfconvert(b, values)
            b.tmem_st(tmem, at + kt, [_as_float(b, u) for u, _ in split])
            b.tmem_st(tmem, at + stage.depth + kt,
                      [_as_float(b, lo) for _, lo in split])

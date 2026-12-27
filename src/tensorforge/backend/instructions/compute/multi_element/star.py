# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The star step folded into the high-order tile's: a thread's row of A as
the sum the star step makes of the group operand's row (`_star_block`,
`_star_quad`), and the bands and slots it is handed over in (`_Fold`)."""

from __future__ import annotations

from tensorforge.backend.instructions.compute.multi_element.access import (
    _as_float, _box_index, _index, _scalar)
from tensorforge.backend.instructions.compute.multi_element.operators import (
    _big_column, _tcgen05_columns)
from tensorforge.backend.instructions.compute.multi_element.rings import (
    _Piece, _plan, _trip_count, _wait_form)
from tensorforge.backend.pir.core import BOOL, INDEX, ScalarType, Uniformity
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.exceptions import InternalError


def _star_numbers(trip, step, element, column) -> list:
    """The numbers a thread holds of the folded star step (`element_group.
    GroupSection.star`): for each product of `step`, its star step's small
    operand's column `column` of the thread's element `element` -- the
    volume's 27, a star's column for each direction -- read once a trip
    from the group's buffers.  Scaled products' factors (`element_group.
    Product.scalar`) are in them: the star step's product's and `step`'s
    product's, both scaling that product's A (`_star_factor`)."""
    from tensorforge.generators.element_group import star_mixes
    b, section = trip.builder, trip.section
    numbers = []
    for mix, p in zip(star_mixes(section, step), step.products):
        m = mix.products[0]
        small = section.buffer(m.second.tensor)
        source = trip.buffers[id(small.tensor)]
        base = b.op('mul', INDEX, element, small.per_element, hint='b')
        values = [b.load(source, _index(b, 'add', base, _box_index(
            b, q, column, (small.rows[0], small.cols[0]), small.pitch), 'a'),
            type_=trip.fp, hint='s') for q in range(*m.depth)]
        factor = _star_factor(trip, m, p)
        if factor is not None:
            values = [b.op('mul', trip.fp, v, factor, hint='s')
                      for v in values]
        numbers.append(values)
    return numbers


def _star_factor(trip, mixing, product):
    """The factor of a folded product's A (`_star_numbers`): the star
    step's product's (`mixing`) times the asynchronous step's (`product`),
    each a number or the value the kernel is handed (`_scalar`) -- a
    product of the two alone none -- or None where neither is scaled."""
    factors = [_scalar(trip, p.scalar) for p in (mixing, product)
               if p.scalar is not None]
    if not factors:
        return None
    if len(factors) == 1:
        return factors[0]
    return trip.builder.op('mul', trip.fp, factors[0], factors[1], hint='f')


def _star_named(trip, step) -> bool:
    """Whether the folded star step `step`'s sums are each in a variable of
    its own (`element_group.star_sums`, `_star_link`)."""
    from tensorforge.generators.element_group import star_sums
    return star_sums(trip.section, step, trip.context) == 'named'


def _star_link(b, fp, w, x, acc, named: bool):
    """A link of a folded star step's sum (`_star_block`, `_star_quad`):
    `w x`, added to the sum so far `acc` where there is one.  The last
    link `named` is kept in a variable of its own: the select that keeps
    the sum takes its name, which nvcc compiles as an FSEL -- the sum
    written into the select, nvcc branches around it, its FMAs one
    dependent chain."""
    attrs = (('no_inline', True),) if named else ()
    if acc is None:
        return b.op('mul', fp, w, x, hint='y', attrs=attrs)
    return b.op('fma', fp, w, x, acc, hint='y', attrs=attrs)


def _star_block(trip, step, numbers, element, k0, rows, live,
                chunk=None) -> list:
    """A thread's row of A of every product of `step` over `rows` rows of K
    from `k0` (the products' own, from their contraction's start): what
    the folded star step computes, `sum_q G(e, k, q) S_p(q, c)` -- the
    group operand `G` of the thread's element `element` read once for every
    product, 16 bytes of a column at a time where its buffer's pitch and
    the rows allow -- zero past each product's contraction and on a row
    past the group (`live` false), each sum in a variable of its own where
    the options say so (`_star_link`).  By product, `rows` values.  Read
    from the chunk of I `chunk` names where I streams in chunks
    (`_star_source`), its first row a number."""
    from tensorforge.generators.element_group import star_mixes
    b, section, fp = trip.builder, trip.section, trip.fp
    mixes = star_mixes(section, step)
    lead = mixes[0].products[0]
    group = section.buffer(lead.first.tensor)
    source, base, top, pitch = _star_source(trip, group, element, chunk)
    start = step.products[0].depth[0]
    end = [p.depth[1] for p in step.products]
    vec = 16 // section.dtype.size()
    vector = ScalarType(section.dtype, vec)
    accs = [[None] * rows for _ in step.products]
    named = _star_named(trip, step)
    last = len(range(*lead.depth)) - 1
    for i, q in enumerate(range(*lead.depth)):
        xs = []
        for r0 in range(0, rows, vec):
            k = start + k0 + r0
            span = [k + v < group.rows[1] for v in range(vec)]
            if not any(span):
                xs += [None] * vec
                continue
            at = _index(b, 'add', base, _box_index(
                b, k, q, (top, group.cols[0]), pitch), 'a')
            if (all(span) and pitch % vec == 0
                    and (k - group.rows[0]) % vec == 0):
                x = b.load(source, at, type_=vector, align=16, hint='x')
                xs += [b.extract(x, v, hint='x') for v in range(vec)]
                continue
            xs += [b.load(source, _index(b, 'add', at, v, 'a'), type_=fp,
                          hint='x') if span[v] else None
                   for v in range(vec)]
        for p in range(len(step.products)):
            w = numbers[p][i]
            for r in range(rows):
                if xs[r] is None or start + k0 + r >= end[p]:
                    continue
                accs[p][r] = _star_link(b, fp, w, xs[r], accs[p][r],
                                        named and i == last)
    zero = b.const(0.0, fp)
    out = []
    for p in range(len(step.products)):
        values = []
        for r in range(rows):
            value = accs[p][r]
            if value is None:
                values.append(zero)
                continue
            if live is not None:
                value = b.op('select', fp, live, value, zero, hint='y')
            values.append(value)
        out.append(values)
    return out


def _star_pieces(trip, step, ring, j, base, issue, wait=True, form=None):
    """The pieces of B a block `j` of K of the folded star's step reads
    (`_Piece`): the prepared ring's chunk, waited for by the thread `issue`
    picks (`_OperatorRing.take`) -- but where the wait for A's slot is B's
    too, one ring for both (`wait` False) -- or each product's resident
    stage whole, the block's steps of K at its rows."""
    from tensorforge.generators.element_group import STAR_ROWS
    if ring is not None:
        return [(piece, 0) for piece in ring.take(trip, j, base, issue,
                                                  wait=wait, form=form)]
    section = trip.section
    out = []
    for p in step.products:
        stage = section.stage(p.first.tensor, (p.rows, p.depth))
        if j * STAR_ROWS >= stage.depth:
            continue
        out.append((_Piece(p, stage, 0, stage.depth,
                           trip.operators[(id(stage.tensor), stage.window)],
                           0), j * STAR_ROWS))
    return out


def _tcgen05_star(trip, step, cursor, issue, n, M) -> None:
    """`_tcgen05`'s products with the star step folded in (`element_group.
    GroupSection.star`): A computed here, a block of `STAR_ROWS` rows of K
    of every product at a time, straight into tensor memory, and never in
    shared memory as values.

    The group's rows are tcgen05's 128 lanes, which the warps reach a
    quarter each (`w % 4`): the element warps in bands of four, band `j %
    bands` computing block `j` -- a thread its row, from its element's 27
    star numbers, held a trip, and the staged group operand -- splitting
    it into TF32 halves and storing them into the block's slot of A's ring
    in tensor memory, behind D's columns (`_tcgen05_columns`).  The ring's
    mbarriers hand the slots over: full counts the band's 128 threads,
    behind the engine's fence; empty the products' commit.  The issuing
    thread waits for a block's A and for its B -- the prepared ring's
    chunk (`_OperatorRing`), or the resident stages -- issues the block's
    products, commits them onto A's slot and B's, and fills B's ring
    ahead; the bands run on into the next blocks, `STAR_SLOTS` ahead at
    most.  Behind the last block the products are committed onto the
    block's mbarrier, which every thread waits for, ahead of D.

    The block's warps do all of it here; in the three roles the element
    warps fill A, a warp of its own fills B and a warpgroup issues
    (`_tcgen05_roles`) -- the same parts (`_Fold`)."""
    from tensorforge.backend.pir.engines import FenceKind
    b = trip.builder
    fold = _Fold(trip, step, M)
    rows = fold.rows(trip, M)
    # Block `j` takes slot `j % slots` of A's ring in every trip, so that
    # its columns are numbers the products name; the slot's rounds are
    # counted over the trips (`_trip_count`), `uses` a trip.
    trips = _trip_count(trip)
    every = b.const(True, BOOL)
    ring = fold.ring
    base = ring.base(trip, 0) if ring is not None else None
    start = True
    for j in range(fold.blocks):
        slot, parity, at = fold.round(trips, j)
        fold.fill(trip, rows, j, slot, parity, at, every)
        start = fold.issue(trip, j, slot, parity, at, issue, base, n, start)
        if ring is not None:
            ring.ahead(trip, j, base)
    b.commit_group('tcgen05', object=cursor, issue=issue)
    b.matrix_wait('tcgen05', object=cursor, tmem=[fold.tmem])
    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')


class _Fold:
    """The folded star of a tcgen05 step (`_tcgen05_star`): A's ring of
    `STAR_SLOTS` slots in tensor memory behind D's columns, set up here,
    and the parts its blocks take -- the bands' fill of a block's slot
    (`fill`), and the issuing thread's take of it and of B, its products
    and its releases (`issue`) -- which the block's warps take in turn, or
    the three roles each their own (`_tcgen05_roles`).  `named` names the
    ring's roles where it hands A from one to another."""

    def __init__(self, trip, step, M, **named):
        from tensorforge.generators.element_group import (BF16X6_BLOCK,
                                                          PART_UNITS,
                                                          STAR_SLOTS,
                                                          drain_halves,
                                                          matrix_shape,
                                                          ring_chunks)
        b, section = trip.builder, trip.section
        self.step, self.builder = step, b
        self.tmem = trip.tmem
        self.width = step.cols[1] - step.cols[0]
        count = len(step.products)
        self.slots = STAR_SLOTS['tcgen05']
        if section.tile is not None:
            # The high-order tile's A slots (`TileRows.aslots`).
            self.slots = section.tile.aslots
        stages = [section.stage(p.first.tensor, (p.rows, p.depth))
                  for p in step.products]
        #: The split (`element_group.Stage.form`): its parts, the rows of K
        #: a block -- the engine's K -- and the bytes of a part's element.
        self.form = stages[0].form
        self.parts = stages[0].parts
        self.size = stages[0].size
        _, _, self.k = matrix_shape('tcgen05', 100, self.form)
        self.rows_k = self.k
        depth = max(st.depth for st in stages)
        self.blocks = -(-depth // self.rows_k)
        self.ring = trip.rings.get(id(step))
        if self.ring is not None and \
                len(ring_chunks(section, step)) != self.blocks:
            raise InternalError(f'{step.dest.alias}: B\'s ring is not cut '
                                f'into the folded star\'s blocks of K')
        _, self.columns, _ = _tcgen05_columns(section, step)
        #: A product's part of a block: `PART_UNITS` columns, 32 bytes of K
        #: a row whatever the split.
        self.part_columns = PART_UNITS
        self.slot_columns = self.parts * PART_UNITS * count
        #: `6xbf16/2`'s D big (`_big_column`): its first column, else None;
        #: the blocks a period of it lives (`Stage.restart`, 0 the trip's
        #: whole K), the periods a trip, and its ring of one slot between the
        #: mma warp and the epilogue (`tb`, `_tile_tcgen05`).
        self.big = _big_column(section, step)
        #: `6xbf16/block` (`TileRows.drain`): D's parts, `(first, end, slot)`
        #: each -- its columns and the slot of the drains' ring (`tb`) the
        #: epilogue takes it in (`element_group.drain_halves`) -- and every
        #: block's span of D's columns (`spans`), which its products write
        #: from nothing and its drain reads (`_block_drain`); None for the
        #: other splits.
        self.halves = self.spans = None
        self.drain_slots = ()
        tile = section.tile
        if (tile is not None and tile.split == BF16X6_BLOCK
                and step.lowering == 'tcgen05'):
            _, n_, _ = matrix_shape('tcgen05', 100)
            if tile.dslots != 1 or self.ring is None:
                raise InternalError(f'{step.dest.alias}: 6xbf16/block drains '
                                    f'one slot of D, its B streamed; '
                                    f'{tile.dslots} slots here')
            self.halves = drain_halves(
                -(-(step.rows[1] - step.rows[0]) // n_) * n_, tile.drain)
            self.drain_slots = tuple(sorted({s for _, _, s in self.halves}))
            self.spans = []
            for chunk in self.ring.chunks:
                found = {piece[3:] for piece in chunk}
                if len(found) != 1:
                    raise InternalError(f'{step.dest.alias}: a block of '
                                        f'6xbf16/block whose pieces are not '
                                        f'of one span')
                self.spans.extend(found)
        self.restart = stages[0].restart
        self.periods = (-(-self.blocks // self.restart) if self.restart
                        else 1)
        self.tb = None
        if named:
            # Between roles, each slot one band's (`_fold_bands`): a slot's
            # rounds filled by one band in turn.  Rounds of one slot from
            # bands in turn let a band ask for the slot's next round while
            # the slot is two phases short of it -- the round the band
            # filled last and the next band's not read yet -- and a wait on
            # the phase's parity cannot tell the two apart: the band would
            # write A the products have not read.
            bands = _fold_bands(trip)
            self.slots = bands * (self.slots // bands)
        #: Whether A's ring is B's too (`TileRows.handoffs` `one`): a
        #: block's one wait for both and one commit.
        self.shared = (section.tile is not None
                       and section.tile.handoffs == 'one')
        if self.shared:
            if self.ring is None or self.ring.slots != self.slots:
                raise InternalError(f'{step.dest.alias}: one ring for A and '
                                    f'B without B\'s ring of A\'s slots')
            self.areas = self.ring.ring
        else:
            self.areas = _fold_ring(trip, step, self.slots, named)

    @property
    def element(self):
        """What the products multiply (`IRBuilder.tcgen05`'s `element`):
        TF32 halves, or BF16 terms."""
        return Datatype.TF32 if self.parts == 2 else Datatype.BF16

    def column(self, at, p: int, part: int):
        """The first column of tensor memory of part `part` of product
        `p`'s A in the slot whose first column is `at` -- a number, or a
        value: `PART_UNITS` columns a part, the parts of a product in turn,
        the products in turn."""
        offset = self.parts * self.part_columns * p + self.part_columns * part
        if isinstance(at, int):
            return at + offset
        return self.builder.op('add', INDEX, at, offset, hint='tc')

    @staticmethod
    def terms_of(plan, partial: int):
        """The plan's products into accumulator `partial`, in its order --
        `6xbf16/2`'s five of D (1) or its leading one of D big (0) -- or all
        of them where the plan has one accumulator."""
        return plan.products if plan.count == 1 else plan.sequence(partial)

    def period(self, j):
        """The period of D big block `j` is in (`restart`): a number for a
        number, a value for a value."""
        if not self.restart:
            return 0
        if isinstance(j, int):
            return j // self.restart
        return self.builder.op('div', INDEX, j, self.restart, hint='tk')

    def tb_parity(self, trips, k):
        """The phase of D big's ring (`tb`, one slot) in period `k` of the
        trip: its round `trips * periods + k`, which the mma warp's take and
        commit and the epilogue's drain and release each count."""
        b = self.builder
        return b.op('rem', INDEX, _index(b, 'add', _index(
            b, 'mul', trips, self.periods, 'tb'), k, 'tb'), 2, hint='tbp')

    def store(self, at, p: int, xs) -> None:
        """A thread's row of product `p`'s A over a block, `xs` its rows of
        K, into the slot whose first column is `at`: both TF32 halves
        (`nvidia.tfconvert`), the upper then the lower -- or the three BF16
        terms of each pair of rows (`nvidia.bf16x3`), two to a column, the
        lower K in the low half -- a tcgen05.st of eight columns a part."""
        from tensorforge.backend.instructions.compute.primitives import \
            nvidia
        b, tmem = self.builder, self.tmem
        if self.parts == 2:
            split = nvidia.tfconvert(b, xs)
            b.tmem_st(tmem, self.column(at, p, 0),
                      [_as_float(b, u) for u, _ in split])
            b.tmem_st(tmem, self.column(at, p, 1),
                      [_as_float(b, lo) for _, lo in split])
            return
        words = nvidia.bf16x3(b, xs)
        for part in range(self.parts):
            b.tmem_st(tmem, self.column(at, p, part),
                      [_as_float(b, w[part]) for w in words])

    def rows(self, trip, M):
        """What a thread of the bands holds for its row of A: its band,
        whether it is in one and its row is the group's, its row's element
        and column, and its element's star numbers (`_star_numbers`)."""
        b, step = self.builder, self.step
        bands = max(1, trip.group.elements // 4)
        band = b.op('div', INDEX, trip.slot, 4, hint='band')
        if trip.section.tile is not None:
            # The high-order tile's star bands (`TileRows.bands`).
            bands = trip.section.tile.bands
        m = b.op('add', INDEX, b.op('mul', INDEX, b.op(
            'rem', INDEX, trip.slot, 4, hint='q'), 32, hint='m'), trip.lane,
            hint='m')
        live = b.op('lt', BOOL, m, M, hint='in') if M < 128 else None
        row = b.op('select', INDEX, live, m, 0, hint='m') \
            if live is not None else m
        element = b.op('div', INDEX, row, self.width, hint='e')
        column = _index(b, 'add', b.op('rem', INDEX, row, self.width,
                                       hint='p'), step.cols[0], 'p')
        inband = b.op('lt', BOOL, trip.slot, 4 * bands, hint='inband')
        # Every thread's, the warps past the bands' a row's they never use:
        # read where every block's branch sees them.
        numbers = _star_numbers(trip, step, element, column)
        return (bands, band, live, element, inband, numbers)

    def round(self, trips, j):
        """Block `j`'s slot of A's ring, the parity of its round -- the
        slot's rounds counted over the trips, `uses` a trip -- and its
        first column of tensor memory."""
        b = self.builder
        s_ = j % self.slots
        uses = -(-(self.blocks - s_) // self.slots)
        parity = b.op('rem', INDEX, _index(b, 'add', _index(
            b, 'mul', trips, uses, 'ta'), j // self.slots, 'ta'), 2,
            hint='tap')
        slot = b.const(s_, INDEX)
        return slot, parity, self.columns[0] + s_ * self.slot_columns

    def round_of(self, trips, j):
        """`round`'s for a block `j` that is a value (`fill_loop`,
        `_tcgen05_groups`): its slot `j % slots`, used `ceil((blocks -
        slot) / slots)` times a trip."""
        b = self.builder
        s_ = b.op('rem', INDEX, j, self.slots, hint='tas')
        uses = b.op('div', INDEX, b.op('sub', INDEX,
                                        self.blocks + self.slots - 1, s_,
                                        hint='tau'), self.slots, hint='tau')
        parity = b.op('rem', INDEX, b.op('add', INDEX, b.op(
            'mul', INDEX, trips, uses, hint='ta'), b.op(
            'div', INDEX, j, self.slots, hint='ta'), hint='ta'), 2,
            hint='tap')
        at = b.op('add', INDEX, b.op('mul', INDEX, s_, self.slot_columns,
                                     hint='tac'), self.columns[0],
                  hint='tac')
        return s_, parity, at

    def round_at(self, trips, base, offset: int):
        """`round`'s for block `base + offset`, `base` a value that is a
        multiple of the slots (`_tcgen05_groups` written out a slot at a
        time): its slot the number `offset % slots`, its first column a
        number, its parity the trip's rounds and the block's."""
        b = self.builder
        s_ = offset % self.slots
        uses = -(-(self.blocks - s_) // self.slots)
        within = _index(b, 'add', b.op('div', INDEX, base, self.slots,
                                        hint='ta'), offset // self.slots,
                        'ta')
        parity = b.op('rem', INDEX, _index(b, 'add', _index(
            b, 'mul', trips, uses, 'ta'), within, 'ta'), 2, hint='tap')
        return (b.const(s_, INDEX), parity,
                self.columns[0] + s_ * self.slot_columns)

    def fill_loop(self, trip, rows, trips, every) -> None:
        """Every block's A as one loop a band (`TileRows.groups` `loop`):
        band `b` the blocks `b`, `b + bands`, ... as `fill` takes them, the
        body written once -- the block's slot and rows of K values.  Where
        I streams in chunks (`_InputChunks`), a loop of the chunks around
        it: every band takes each chunk's slot as it lands, its blocks of
        the chunk, and gives the slot back behind them -- a band with none
        in the chunk too, so that each round's arrivals are every band's."""
        b = self.builder
        bands, band, live, element, inband, numbers = rows
        chunks = trip.chunks
        with b.if_(inband):
            if chunks is None:
                with b.for_(band, self.blocks, bands, unroll=1, hint='g',
                            uniform=Uniformity.MULT) as loop:
                    self._fill_one(trip, rows, trips, every, loop.induction)
                return
            per = chunks.rows // self.rows_k
            cbase = chunks.base(trip)
            with b.for_(0, -(-self.blocks // per), unroll=1, hint='h',
                        uniform=Uniformity.MULT) as outer:
                h = outer.induction
                cslot, cparity, cat = chunks.round(trip, h, cbase)
                chunks.take(trip, cslot, cparity)
                lo = b.op('mul', INDEX, h, per, hint='hl')
                # The band's first block of the chunk, `lo` on.
                start = b.op('add', INDEX, lo, b.op('rem', INDEX, b.op(
                    'sub', INDEX, b.op('add', INDEX, band, bands, hint='hf'),
                    b.op('rem', INDEX, lo, bands, hint='hf'), hint='hf'),
                    bands, hint='hf'), hint='hf')
                end = b.op('min', INDEX, b.op('add', INDEX, lo, per,
                                               hint='he'), self.blocks,
                           hint='he')
                with b.for_(start, end, bands, unroll=1, hint='g',
                            uniform=Uniformity.MULT) as loop:
                    self._fill_one(trip, rows, trips, every, loop.induction,
                                   (cat, chunks.row(b, h)))
                chunks.release(trip, cslot)

    def _fill_one(self, trip, rows, trips, every, j, chunk=None) -> None:
        """`fill_loop`'s body: block `j`'s A, a value -- the slot back from
        the products of its last round, the band's rows of every product
        into it, every part (`store`), behind the engine's fence its
        arrival."""
        from tensorforge.backend.pir.engines import FenceKind
        b, step = self.builder, self.step
        bands, band, live, element, inband, numbers = rows
        slot, parity, at = self.round_of(trips, j)
        # The slot back from the products of its last round.
        b.ring_acquire(self.areas, slot, parity=parity)
        k0 = b.op('mul', INDEX, j, self.rows_k, hint='k')
        halves = [_star_quad(trip, step, numbers, element, b.op(
            'add', INDEX, k0, r0, hint='k'), live, chunk)
                  for r0 in range(0, self.rows_k, 4)]
        for p in range(len(step.products)):
            xs = [x for quad in halves for x in quad[p]]
            self.store(at, p, xs)
        b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
        b.ring_publish(self.areas, slot, every)

    def fill(self, trip, rows, j, slot, parity, at, every,
             chunk=None) -> None:
        """Block `j`'s A, by its band: the slot back from the products of
        its last round, the band's rows of every product into it, every
        part (`store`), behind the engine's fence its arrival -- every
        thread of the band (`every`).  I from the chunk `chunk` names where
        it streams in chunks (`_star_source`)."""
        from tensorforge.backend.pir.engines import FenceKind
        b, step = self.builder, self.step
        bands, band, live, element, inband, numbers = rows
        mine = b.op('and', BOOL, inband, b.op('eq', BOOL, band, j % bands,
                                              hint='mine'), hint='mine')
        with b.if_(mine):
            b.ring_acquire(self.areas, slot, parity)
            values = _star_block(trip, step, numbers, element,
                                 j * self.rows_k, self.rows_k, live, chunk)
            for p, xs in enumerate(values):
                self.store(at, p, xs)
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='before')
            b.ring_publish(self.areas, slot, every)

    def issue(self, trip, j, slot, parity, at, issue, base, n, start,
              release=True, d_base=None, trips=None):
        """Block `j`'s products, by the thread `issue` picks: its A's slot
        as it lands, behind the engine's fence; its B (`_star_pieces`); the
        products, D written fresh by the first of them (`start`); their
        commit onto A's slot -- and onto B's, where `release`: the three
        roles commit B's slots as the ring's hold says (`_tcgen05_roles`).
        Whether the next block's first product starts D still.  A's term
        `ia` of product `p` at `column(at, p, ia)` -- its K a column a TF32
        half, two BF16 terms a column -- B's its descriptor `ib`.  Under
        `6xbf16/2` (`big`) the pieces' products of D first, then their
        leading ones into D big (`issue_big`)."""
        from tensorforge.backend.pir.engines import FenceKind
        b, step, tmem, ring = self.builder, self.step, self.tmem, self.ring
        form = _wait_form(trip)
        with b.if_(issue):
            # One ring for A and B (`shared`): the one wait for both.
            b.ring_take(self.areas, slot, parity,
                        writes=[ring.storage] if self.shared else (),
                        form=form)
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        pieces = _star_pieces(trip, step, ring, j, base, issue,
                              wait=not self.shared, form=form)
        if self.big is not None:
            # Walked twice: D's products, then D big's.
            pieces = list(pieces)
        for piece, k0 in pieces:
            p = step.products.index(piece.product)
            rows = min(self.rows_k, piece.stage.depth - j * self.rows_k)
            plan = _plan(piece.stage)
            for kt in range(0, rows, self.k):
                bs = piece.descriptors(b, k0 + kt, 'tcgen05')
                # A's columns of the step of K at `kt` within the block.
                shift = kt * self.size // 4
                wide = (n if piece.width == piece.stage.width
                        and not piece.lo else piece.width)
                if wide > TCGEN05_N_MAX:
                    # D wider than an instruction's N (o12, `element_group.
                    # tile_tmem`): the piece's columns in products of at
                    # most 256, each its own of D's columns -- every term of
                    # one before the next's, a run of the plan each.
                    for c0 in range(0, wide, TCGEN05_N_MAX):
                        cut = piece.descriptors(b, k0 + kt, 'tcgen05', c0)
                        column = piece.lo + c0
                        # Each cut's columns written fresh by its first
                        # term where the block's first product starts D.
                        fresh = start
                        for ia, ib in self.terms_of(plan, 1):
                            b.tcgen05(min(TCGEN05_N_MAX, wide - c0), tmem,
                                      cut[ib], tmem, issue=issue,
                                      enable_input_d=0 if fresh else 1,
                                      a_column=(self.column(at, p, ia)
                                                + shift),
                                      d_column=column if d_base is None
                                      else b.op('add', INDEX, d_base, column,
                                                hint='dc'),
                                      term=(ia, ib), plan=plan,
                                      element=self.element)
                            fresh = False
                    start = False
                    continue
                for ia, ib in self.terms_of(plan, 1):
                    # The piece's N and D's columns: the high-order tile's
                    # span of them (`element_group.tile_chunks`), else
                    # the step's.
                    b.tcgen05(n if piece.width == piece.stage.width
                              and not piece.lo else piece.width, tmem,
                              bs[ib], tmem, issue=issue,
                              enable_input_d=0 if start else 1,
                              a_column=self.column(at, p, ia) + shift,
                              d_column=piece.lo
                              if d_base is None else b.op(
                                  'add', INDEX, d_base, piece.lo, hint='dc'),
                              term=(ia, ib), plan=plan,
                              element=self.element)
                    start = False
        if self.big is not None:
            self.issue_big(trip, j, at, issue, pieces, n, trips)
        b.ring_release(self.areas, slot, issue, engine='tcgen05')
        if ring is not None and release:
            ring.release(trip, j, base, issue)
        return start

    def issue_big(self, trip, j, at, issue, pieces, n, trips) -> None:
        """Block `j`'s leading products into D big (`6xbf16/2`, `big`), the
        block's `pieces` walked again: where the block starts a period of D
        big, its slot taken back from the epilogue (`tb`, `tb_parity`), which
        drained and zeroed it; every piece's (0,0) adding into it at the
        piece's columns, none fresh -- a piece's span is its own, and D big
        is all of them; where the block ends the period, their commit onto
        D big's full side.  `j` a number."""
        from tensorforge.backend.pir.engines import FenceKind
        b, step, tmem = self.builder, self.step, self.tmem
        if (self.restart and j % self.restart == 0) or j == 0:
            with b.if_(issue):
                b.ring_acquire(self.tb, 0, self.tb_parity(trips,
                                                          self.period(j)),
                               form=_wait_form(trip))
                b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')
        for piece, k0 in pieces:
            p = step.products.index(piece.product)
            rows = min(self.rows_k, piece.stage.depth - j * self.rows_k)
            plan = _plan(piece.stage)
            for kt in range(0, rows, self.k):
                bs = piece.descriptors(b, k0 + kt, 'tcgen05')
                shift = kt * self.size // 4
                wide = (n if piece.width == piece.stage.width
                        and not piece.lo else piece.width)
                if wide > TCGEN05_N_MAX:
                    raise InternalError(f'{step.dest.alias}: D big wider than '
                                        f'an instruction\'s N')
                for ia, ib in self.terms_of(plan, 0):
                    b.tcgen05(wide, tmem, bs[ib], tmem, issue=issue,
                              enable_input_d=1,
                              a_column=self.column(at, p, ia) + shift,
                              d_column=self.big + piece.lo,
                              term=(ia, ib), plan=plan, element=self.element)
        if (self.restart and (j + 1) % self.restart == 0) \
                or j + 1 == self.blocks:
            b.commit_group('tcgen05', object=self.tb, issue=issue, slot=0,
                           side='full')


#: The widest N one tcgen05.mma takes (PTX ISA, "tcgen05.mma": N to 256).
TCGEN05_N_MAX = 256


def _fold_bands(trip) -> int:
    """The bands of four warps the folded star step's A is computed in
    (`_Fold.rows`): the high-order tile's own (`TileRows.bands`), or the
    element warps' whole fours."""
    tile = getattr(trip.section, 'tile', None)
    if tile is not None:
        return tile.bands
    return max(1, trip.group.elements // 4)


def _fold_ring(trip, step, slots, named):
    """A's ring of a folded tcgen05 step (`_Fold`): full counting a band's
    128 threads, empty the products' commit; between the roles `named`
    gives, where the block runs in roles."""
    b, section = trip.builder, trip.section
    # A ring of the step's own, named after its place in the section as B's
    # prepared ring is (`bk{n}`): a section of several folded steps sets up
    # one each, which a shared name would declare twice in one scope.
    areas = b.mbarrier_ring(f'ta{section.steps.index(step)}', slots,
                            full=128, empty=1,
                            leader='threadIdx.x == 0 && threadIdx.y == 0',
                            arena=GeneralLexicon.TOTAL_SHR_MEM, **named)
    if areas is None:
        raise InternalError('a folded star in a body without an arena for '
                            'its mbarriers')
    return areas


def _star_source(trip, group, element, chunk):
    """Where the folded star step reads the group operand `group` of the
    element `element`: `(buffer, the element's first cell, the row of the
    group operand that cell holds, its pitch)` -- its box in the trip's
    buffer; or where it streams in chunks (`_InputChunks`), the chunk
    `chunk` gives, `(its slot's start, its first row)`."""
    b = trip.builder
    if chunk is None:
        return (trip.buffers[id(group.tensor)],
                b.op('mul', INDEX, element, group.per_element, hint='b'),
                group.rows[0], group.pitch)
    chunks = trip.chunks
    at, row = chunk
    return (chunks.storage, b.op('add', INDEX, at, b.op(
        'mul', INDEX, element, chunks.per_element, hint='b'), hint='b'), row,
        chunks.rows)


def _star_quad(trip, step, numbers, element, first, live,
               chunk=None) -> list:
    """Four rows of K of every product from row `first` of the products'
    contraction on, `first` a value on four rows: what a thread of wgmma's
    folded star step computes of its row of A (`_wgmma_star`) -- the group
    operand's four rows of a column one 16-byte read, from the group's
    first row where they lie past what the star step writes, and zero
    there, each sum in a variable of its own where the options say so
    (`_star_link`) -- as `_star_block` does for a block a number gives.
    Read from the chunk of I `chunk` names where I streams in chunks
    (`_star_source`): from its first row there."""
    from tensorforge.generators.element_group import star_mixes
    b, section, fp = trip.builder, trip.section, trip.fp
    mixes = star_mixes(section, step)
    lead = mixes[0].products[0]
    group = section.buffer(lead.first.tensor)
    source, base, top, pitch = _star_source(trip, group, element, chunk)
    start = step.products[0].depth[0]
    if pitch % 4 or (start - group.rows[0]) % 4:
        raise InternalError(f'{group.tensor.alias}: rows of K a folded star '
                            f'step reads four at a time off four floats')
    k = _index(b, 'add', first, start, 'k')
    bound = [min(p.depth[1], group.rows[1]) for p in step.products]
    inside = {e: [b.op('lt', BOOL, _index(b, 'add', k, v, 'k'), e,
                       hint='in') for v in range(4)] for e in set(bound)}
    # The read stays inside the group's rows: past them it reads its first.
    read = b.op('select', INDEX, inside[max(bound)][0], k, top, hint='k')
    vector = ScalarType(section.dtype, 4)
    accs = [[None] * 4 for _ in step.products]
    named = _star_named(trip, step)
    last = len(range(*lead.depth)) - 1
    for i, q in enumerate(range(*lead.depth)):
        at = _index(b, 'add', base, _box_index(
            b, read, q, (top, group.cols[0]), pitch), 'a')
        x = b.load(source, at, type_=vector, align=16, hint='x')
        xs = [b.extract(x, v, hint='x') for v in range(4)]
        for p in range(len(step.products)):
            w = numbers[p][i]
            for v in range(4):
                accs[p][v] = _star_link(b, fp, w, xs[v], accs[p][v],
                                        named and i == last)
    zero = b.const(0.0, fp)
    out = []
    for p in range(len(step.products)):
        values = []
        for v in range(4):
            keep = inside[bound[p]][v]
            if live is not None:
                keep = b.op('and', BOOL, keep, live, hint='in')
            values.append(b.op('select', fp, keep, accs[p][v], zero,
                               hint='y'))
        out.append(values)
    return out

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The section's operators (`MultiElementOperators`): staged once ahead of
the batch loop, or handed to the loop's body as tables of the generated file
(`_module_table`); the columns of tensor memory the steps take
(`tmem_columns`), which the kernel allocates there and gives back behind the
loop (`MultiElementRelease`)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction)
from tensorforge.backend.instructions.compute.multi_element.access import (
    WORD, _address, _as_float, _bound, _hint, _index)
from tensorforge.backend.instructions.compute.multi_element.rings import (
    _InputChunks, _OperatorRing, _round_up)
from tensorforge.backend.instructions.compute.multi_element.roles import (
    _roles, _rowless, _tile_consumers)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError


def _tcgen05_columns(section, step):
    """`(columns, at, apart)`: the columns of tensor memory a tcgen05 step
    takes, where each product's A starts, by product -- its upper TF32
    halves there and its lower ones the depth behind -- and whether the
    products are apart.  D's columns first, N rounded to 16.  Every
    product's A apart, where B is resident and the 512 columns hold them,
    so that the step stores them all ahead of one round of its products
    (`_tcgen05`); else every product's at D's end, one product a round.

    Apart is this decision, not columns that differ: a step of one product
    has its own columns either way, and with B streamed its pieces are the
    ring's chunks, each its own round."""
    from tensorforge.generators.element_group import (PART_UNITS, STAR_SLOTS,
                                                      folded, matrix_shape)
    _, n_, _ = matrix_shape('tcgen05', 100)
    n = -(-(step.rows[1] - step.rows[0]) // n_) * n_
    if folded(section, step):
        # D, then the folded star's ring of A (`_tcgen05_star`): a slot a
        # block of K of every product, every part -- both halves, or the
        # three BF16 terms -- `PART_UNITS` columns each.  The high-order
        # tile's D in its slots (`TileRows.dslots`), A's ring behind them.
        parts = section.stage(step.products[0].first.tensor,
                              (step.products[0].rows,
                               step.products[0].depth)).parts
        slot = parts * PART_UNITS * len(step.products)
        slots = STAR_SLOTS['tcgen05']
        if section.tile is not None:
            # D big behind D's slots where the tile splits in `6xbf16/2`
            # (`_big_column`), A's ring behind it.
            big = n if _big_column(section, step) is not None else 0
            n = n * section.tile.dslots + big
            slots = section.tile.aslots
        return (n + slots * slot,
                tuple(n + parts * PART_UNITS * p
                      for p in range(len(step.products))),
                False)
    depths = [section.stage(p.first.tensor, (p.rows, p.depth)).depth
              for p in step.products]
    streamed = any(section.stage(p.first.tensor, (p.rows, p.depth)).streamed
                   for p in step.products)
    columns = n + 2 * sum(depths)
    if not streamed and columns <= 512:
        at, column = [], n
        for depth in depths:
            at.append(column)
            column += 2 * depth
        return columns, tuple(at), True
    return n + 2 * max(depths), tuple(n for _ in depths), False


def _big_column(section, step) -> Optional[int]:
    """The first column of D big in tensor memory, where the high-order
    tile on tcgen05 splits in `6xbf16/2` (`element_group.bf16x6_2_plan`):
    one slot of D's columns behind D's slots (`TileRows.dslots`), the
    leading products' accumulator, which the epilogue warpgroup drains
    (`_tile_drain`); None otherwise."""
    from tensorforge.generators.element_group import BF16X6_2, matrix_shape
    tile = section.tile
    if tile is None or tile.split != BF16X6_2 or step.lowering != 'tcgen05':
        return None
    _, n_, _ = matrix_shape('tcgen05', 100)
    return -(-(step.rows[1] - step.rows[0]) // n_) * n_ * tile.dslots


def tmem_columns(section) -> int:
    """The columns of tensor memory the section's tcgen05 steps take, the
    widest of them -- a power of two of at least 32 -- or 0 where none is
    tcgen05's: D's columns, N rounded to 16, then both TF32 halves of A's
    deepest product (`_tcgen05`)."""
    widest = 0
    for step in section.steps:
        if step.lowering != 'tcgen05':
            continue
        widest = max(widest, _tcgen05_columns(section, step)[0])
    if not widest:
        return 0
    columns = max(32, 1 << (widest - 1).bit_length())
    if columns > 512:
        raise InternalError(f'a tcgen05 step needs {widest} columns of tensor '
                            f'memory, past its 512')
    return columns


def _module_table(instruction, prefix: str, numbers, space=None) -> str:
    """The name of a table of integers in the generated file, which says
    which numbers it holds (`multilinear._module_table_name`), kept by
    `instruction` for its `module_tables`; one zero where it holds none.
    In constant memory where `space` says `constant` (`Options.
    tile_tables`), its name its own: a kernel of the file that reads the
    same numbers from global memory names another table."""
    from tensorforge.backend.instructions.compute.multilinear import \
        _module_table_name
    numbers = tuple(int(n) for n in numbers) or (0,)
    if space == 'constant':
        prefix += 'c'
    name = _module_table_name(prefix, Datatype.I32, numbers)
    instruction._module_tables[name] = ((Datatype.I32, numbers)
                                        if space is None else
                                        (Datatype.I32, numbers, None, space))
    instruction._context.module_tables[name] = numbers
    return name


class MultiElementOperators(AbstractInstruction):
    """The section's operators, copied into the block's shared memory once,
    ahead of the batch loop, as the section stages them
    (`element_group.Stage`): as stored, or as a matrix product's B -- its
    window, zero elsewhere -- and, for a step that walks its operators'
    nonzeros (`element_group.Terms`), those nonzeros packed.  Every thread of
    the block a share of the entries, then the block's barrier.

    The copies are handed to the section (`buffers`, by tensor and window;
    `tables`, by a step's terms), which reads them in every trip."""

    def __init__(self, context: Context, group, symbols: Sequence):
        super().__init__(context)
        self._group = group
        #: The operators' symbols, in the section's order of its operators.
        self.symbols = tuple(symbols)
        self.buffers: Optional[Dict[int, object]] = None
        #: A sparse step's tables, by `id` of its terms: the values, the
        #: contraction indices and the row data (`_pack`).
        self.tables: Optional[Dict[int, tuple]] = None
        #: The generated file's tables the packing copies from, by name
        #: (`module_tables`).
        self._module_tables: Dict[str, tuple] = {}
        #: The block's tensor memory, where a step is tcgen05's
        #: (`tmem_columns`): allocated here, ahead of the loop, once -- an
        #: allocation gives up the block's permit to allocate again -- and
        #: freed behind the loop (`MultiElementRelease`).
        self.tmem = None
        #: The ring a producer fills the inputs through (`IRBuilder.
        #: mbarrier_ring`), where the plan has one, and by input the identity
        #: of its slots' windows (`GroupSection.ring`).
        self.ring = None
        self.ring_slots: Dict[int, object] = {}
        #: The high-order tile's I in chunks through a ring of its own,
        #: where the plan streams it so (`_InputChunks`).
        self.chunks = None
        #: The prepared rings of the steps whose B streams prepared
        #: (`_OperatorRing`), by the step's `id`.
        self.rings: Dict[int, _OperatorRing] = {}
        self._is_ready = True
        for symbol in self.symbols:
            symbol.add_user(self)

    def _zero_big(self, builder) -> None:
        """D big zeroed once, ahead of the loop, where the tile on tcgen05
        splits in `6xbf16/2` (`_big_column`): every period's leading
        products add into it, and the epilogue zeroes it again behind each
        of its reads (`_tile_drain`) -- the block's first four warps each
        their quarter of the lanes, then the engine's fence and the block's
        barrier, ahead of the mma warp's first product."""
        from tensorforge.backend.pir.engines import FenceKind
        section = self._group.section
        steps = [s for s in section.steps if s.lowering == 'tcgen05']
        big = _big_column(section, steps[0]) if steps else None
        if big is None or self.tmem is None:
            return
        step = steps[0]
        height = step.rows[1] - step.rows[0]
        zero = builder.const(0.0, ScalarType(section.dtype))
        with builder.if_(builder.op('lt', BOOL, builder.thread_id('y'), 4,
                                    hint='zb')):
            c0, end = 0, _round_up(height, 8)
            while c0 < end:
                count = 1 << (min(TMEM_CHUNK, end - c0).bit_length() - 1)
                builder.tmem_st(self.tmem, big + c0, [zero] * count)
                c0 += count
            builder.fence(FenceKind.THREAD_SYNC, engine='tcgen05',
                          side='before')
        builder.barrier(Participants.BLOCK)

    def _budgets(self, builder) -> None:
        """The registers the producer's warpgroup gives the element warps
        (`element_group.register_budgets`): lowered first, behind the
        block's barrier raised -- a raise waits until the pool holds what it
        asks for -- each by the warpgroups of its role, whole, as the
        collective is (`pir.roles.emit_budgets`)."""
        from tensorforge.backend.pir.roles import emit_budgets
        from tensorforge.generators.element_group import register_budgets
        budgets = register_budgets(self._group)
        if budgets is None:
            return
        entry, mine, theirs = budgets
        emit_budgets(builder, _roles(self._context, self._group),
                     {'producer': mine, 'elements': theirs}, entry)

    def _ring(self, builder, tid, threads) -> None:
        """The producer's ring, its slots' windows of every input zeroed:
        the copies write a box's rows, and the pitch past them is what the
        matrix tiling's padded steps read, zeros (`element_group.Buffer`).
        A slot's full side counts the producer's arrival, its empty side
        one of each element warp's."""
        section = self._group.section
        elements = self._group.elements
        self.ring = builder.mbarrier_ring(
            'me', section.ring, full=1, empty=elements,
            leader='threadIdx.x == 0 && threadIdx.y == 0',
            arena=GeneralLexicon.TOTAL_SHR_MEM, producer='producer',
            consumers=('elements',))
        if self.ring is None:
            raise InternalError('a producer\'s ring in a body without an '
                                'arena for its mbarriers')
        self._ring_windows(builder, tid, threads)

    def _tile_ring(self, builder, tid, threads) -> None:
        """The high-order tile's input ring (`MultiElementSection._tile`):
        `_ring`'s, its empty side counting a consumer warp's arrival each,
        the consumer warpgroups its roles (`_tile_roles`)."""
        section = self._group.section
        arrivals, roles = _tile_consumers(section)
        # tcgen05's input warp is a role of its own (`_tile_tcgen05`).
        producer = 'input' if section.tile.engine == 'tcgen05' else 'producer'
        self.ring = builder.mbarrier_ring(
            'me', section.ring, full=1, empty=arrivals,
            leader='threadIdx.x == 0 && threadIdx.y == 0',
            arena=GeneralLexicon.TOTAL_SHR_MEM, producer=producer,
            consumers=roles)
        if self.ring is None:
            raise InternalError('the tile\'s input ring in a body without '
                                'an arena for its mbarriers')
        self._ring_windows(builder, tid, threads)
        self._input_chunks(builder, producer, arrivals, roles)

    def _input_chunks(self, builder, producer, arrivals, roles) -> None:
        """The tile's ring of I's chunks (`_InputChunks`), where the plan
        streams I so (`element_group.chunked_input`): its slots, on 16
        bytes, and its barriers, between the input ring's producer and its
        consumers.  Not zeroed: the readers read the rows a copy wrote, the
        last chunk's rounded to four floats as the copy moves them."""
        from tensorforge.generators.element_group import (chunk_floats,
                                                          chunked_input,
                                                          tile_input_rounds)
        section = self._group.section
        chunked = chunked_input(section)
        if chunked is None:
            return
        tile = section.tile
        (step,) = [s for s in section.steps if s.lowering in
                   ('wgmma', 'tcgen05')]
        elements = self._group.elements
        width = chunked.cols[1] - chunked.cols[0]
        per = chunk_floats(tile, width, section.dtype.size())
        storage = builder.alloc(section.dtype,
                                (tile.cslots * elements * per,),
                                MemSpace.SHARED,
                                arena=GeneralLexicon.TOTAL_SHR_MEM,
                                hint=_hint('ik', chunked.tensor),
                                place_align=4, lifetime='body', handed=True)
        ring = builder.mbarrier_ring(
            'ik', tile.cslots, full=1, empty=arrivals,
            leader='threadIdx.x == 0 && threadIdx.y == 0',
            arena=GeneralLexicon.TOTAL_SHR_MEM, producer=producer,
            consumers=roles)
        if ring is None:
            raise InternalError('the tile\'s ring of I\'s chunks in a body '
                                'without an arena for its mbarriers')
        table = None
        if tile.pointers == 'trip':
            # The group's pointers to I, 8 bytes an element, in the arena's
            # elements (`_produce_chunks`): handed over within the warp that
            # fills it by the warp's own barriers -- the fill's, and each
            # round's ahead of its arrival, behind its reads -- where the
            # placement's, a barrier of the role, would wait on wgmma for
            # the producer's second warp, which never reaches it.
            unit = max(1, WORD.base.size() // section.dtype.size())
            table = builder.alloc(Datatype.I64, (elements,), MemSpace.SHARED,
                                  arena=GeneralLexicon.TOTAL_SHR_MEM,
                                  hint=_hint('pi', chunked.tensor),
                                  place_align=unit if unit > 1 else None,
                                  lifetime='body', handed=True)
        self.chunks = _InputChunks(chunked, ring, storage, tile.chunk,
                                   elements, tile_input_rounds(section, step),
                                   table, per)

    def _ring_windows(self, builder, tid, threads) -> None:
        """The producer's ring's slots' windows of every input, zeroed
        (`_ring`)."""
        from tensorforge.generators.element_group import chunked_input
        section = self._group.section
        elements = self._group.elements
        fp = ScalarType(section.dtype)
        chunked = chunked_input(section)
        for buffer in section.inputs:
            if chunked is not None and buffer.tensor is chunked.tensor:
                # In chunks through a ring of its own (`_input_chunks`).
                continue
            key = self.ring_slots[id(buffer.tensor)] = object()
            for slot in range(section.ring):
                window = builder.alloc(
                    section.dtype, (elements * buffer.per_element,),
                    MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                    hint=_hint('r', buffer.tensor), stages=section.ring,
                    stage=slot, identity=key, lifetime='body', handed=True)
                with builder.for_(tid, elements * buffer.per_element,
                                  threads, hint='z',
                                  uniform=Uniformity.LANE) as loop:
                    builder.store(window, builder.const(0.0, fp),
                                  loop.induction)

    def module_tables(self):
        """The numbers this instruction reads by name at namespace scope:
        the nonzeros' cells in the operators, their contraction indices, and
        the row data (`_pack`), as `MultilinearInstruction.module_tables`
        hands its own out."""
        return dict(self._module_tables)

    def _table(self, prefix: str, numbers) -> str:
        return _module_table(self, prefix, numbers)

    def uses(self):
        return self.symbols

    def barrier_scope(self) -> Uniformity:
        return Uniformity.BLOCK

    def gen_ir(self, builder) -> None:
        section = self._group.section
        fp = ScalarType(section.dtype)
        # Every warp of the block, a producer's included.
        threads = self._group.threads * self._group.warps
        tid = builder.op('add', INDEX, builder.thread_id('x'),
                         builder.op('mul', INDEX, builder.thread_id('y'),
                                    self._group.threads, hint='w'),
                         hint='tid')
        symbols = {id(t): s for t, s in zip(section.operators, self.symbols)}
        buffers = {}
        for stage in section.stages:
            if stage.streamed:
                # Its step streams it through a ring, a trip at a time
                # (`_ring_fetch`, `_ring_put`; prepared, `_OperatorRing`).
                continue
            tensor = stage.tensor
            shared = builder.alloc(section.dtype, (stage.volume,),
                                   MemSpace.SHARED,
                                   arena=GeneralLexicon.TOTAL_SHR_MEM,
                                   hint=_hint('k' if stage.window is None
                                              else 'b', tensor),
                                   place_align=(None if stage.window is None
                                                else 4))
            buffers[(id(tensor), stage.window)] = shared
            if stage.prepared:
                # Copied from its table below (`_prepared`).
                continue
            source = _bound(builder, symbols[id(tensor)])
            if stage.window is None:
                with builder.for_(tid, stage.volume, threads, hint='i',
                                  uniform=Uniformity.LANE) as loop:
                    value = builder.load(source, loop.induction, type_=fp,
                                         hint='k')
                    builder.store(shared, value, loop.induction)
            elif stage.order == 'canonical':
                self._canonical(builder, stage, source, shared, fp, tid,
                                threads)
            else:
                self._fragments(builder, stage, source, shared, fp, tid,
                                threads)
        self._prepared(builder, buffers)
        tables = {id(step.terms): self._pack(builder, step, symbols, tid,
                                             threads)
                  for step in section.steps if step.terms is not None}
        if _rowless(section):
            self._tile_ring(builder, tid, threads)
        elif section.ring:
            self._ring(builder, tid, threads)
        columns = tmem_columns(section)
        # Its slot is the block's: the block's first warp writes the address
        # there, and every warp -- an element each, with a window of its own
        # of the multiplications' arena -- reads it.
        self.tmem = builder.tmem_alloc(
            columns, arena=GeneralLexicon.TOTAL_SHR_MEM) if columns else None
        if any(stage.order == 'canonical' and not stage.streamed
               and not stage.prepared for stage in section.stages):
            # The asynchronous engines read B through the async proxy, and
            # it was written through the generic one: each thread fences
            # its stores ahead of the barrier.  A prepared stage's bulk
            # copy writes through the async proxy itself.
            from tensorforge.backend.pir.engines import FenceKind
            builder.fence(FenceKind.PROXY)
        builder.barrier(Participants.BLOCK)
        self._zero_big(builder)
        self._budgets(builder)
        self.buffers = buffers
        self.tables = tables

    def _prepared(self, builder, buffers) -> None:
        """The steps whose B is prepared at generation
        (`element_group.Stage.prepared`): the table of the generated file
        each step's halves are in (`element_group.prepared_table`), 128
        bytes aligned, and from it a resident stage by one bulk copy a
        product, waited for here -- or, streamed, the step's ring
        (`_OperatorRing`): its slots in the block's shared memory, each the
        largest chunk, on 128 bytes, for the whole body, handed over by the
        ring's barriers alone; full counting the block's first thread, empty
        the consumers -- tcgen05's commit, or each element warp on wgmma --
        who hold a slot for the chunks `element_group.ring_hold` says."""
        from tensorforge.backend.instructions.compute.primitives import \
            nvidia
        from tensorforge.generators.element_group import (
            ASYNC_LOWERINGS, WARPGROUP_WARPS, chunk_volume, prepared_table,
            ring_chunks, ring_hold, table_type, tile_chunks)
        section = self._group.section
        sm = nvidia.sm_of(self._context)
        for n, step in enumerate(section.steps):
            if step.lowering not in ASYNC_LOWERINGS:
                continue
            stages = [section.stage(p.first.tensor, (p.rows, p.depth))
                      for p in step.products]
            if not stages[0].prepared:
                continue
            name, numbers, offsets = prepared_table(section, step, sm)
            # Floats, or 32-bit words of two BF16 terms (`table_type`).
            dtype = table_type(section, step)
            self._module_tables[name] = (dtype, numbers, 128)
            if not stages[0].streamed:
                from tensorforge.backend.pir.core import BufferType
                table = builder.extern_value(
                    name, BufferType(dtype, (len(numbers),),
                                     MemSpace.GLOBAL, readonly=True),
                    uniform=Uniformity.GRID, hint='bk')
                for p, stage in enumerate(stages):
                    cursor = builder.bulk_channel(
                        f'bk{n}_{p}', 'threadIdx.x == 0 && threadIdx.y == 0',
                        participants=Participants.BLOCK,
                        arena=GeneralLexicon.TOTAL_SHR_MEM)
                    if cursor is None:
                        raise InternalError('a prepared stage in a body '
                                            'without an arena for its '
                                            'mbarrier')
                    builder.wait(builder.copy_bulk(
                        buffers[(id(stage.tensor), stage.window)], table,
                        barrier=cursor, dst_index=(0,),
                        src_index=(offsets[(p, 0)],), elems=stage.volume))
                continue
            chunks = (tile_chunks(section, step) if section.tile is not None
                      else ring_chunks(section, step))
            volumes = [chunk_volume(section, step, chunk)
                       for chunk in chunks]
            starts = [offsets[chunk[0][:2]] for chunk in chunks]
            if section.tile is not None:
                # A chunk's own, a block's in each pass over N.
                starts = [offsets[tuple(chunk[0])] for chunk in chunks]
            size = max(volumes)
            slots = section.ring_slots
            storage = builder.alloc(Datatype.F32, (slots * size,),
                                    MemSpace.SHARED,
                                    arena=GeneralLexicon.TOTAL_SHR_MEM,
                                    hint=f'bk{n}', place_align=32,
                                    lifetime='body', handed=True)
            elements = self._group.elements
            consumers = 1 if step.lowering == 'tcgen05' else elements
            # In the three roles the operator producer fills it and the mma
            # role drains it (`_tcgen05_roles`).
            named = (dict(producer='operator', consumers=('mma',))
                     if section.roles else {})
            full = 1
            if _rowless(section) and step.lowering == 'tcgen05':
                # tcgen05's tile: the operator warp fills it, the mma warp's
                # products commit each chunk's slot back (`_tile_tcgen05`).
                named = dict(producer='operator', consumers=('mma',))
                if section.tile.handoffs == 'one':
                    # A's ring too (`TileRows.handoffs` `one`, `_Fold`): a
                    # slot's full side the star band's 128 threads besides
                    # the operator warp's arrival, its empty side the
                    # products' one commit, which both producers wait for.
                    full = 128 + 1
                    named = dict(producer=('star', 'operator'),
                                 consumers=('mma',))
            elif _rowless(section):
                # The high-order tile's producer fills it, its consumer
                # warpgroups drain it, a warp's arrival each (`_tile`).
                consumers, roles = _tile_consumers(section)
                named = dict(producer='producer', consumers=roles)
            ring = builder.mbarrier_ring(
                f'bk{n}', slots, full=full, empty=consumers,
                leader='threadIdx.x == 0 && threadIdx.y == 0',
                arena=GeneralLexicon.TOTAL_SHR_MEM,
                hold=ring_hold(section, step), **named)
            if ring is None:
                raise InternalError('a prepared ring in a body without an '
                                    'arena for its mbarriers')
            found = _OperatorRing(step, ring, storage, size, chunks, name,
                                  starts, volumes, stages, len(numbers))
            if step.lowering == 'wgmma' and not _rowless(section):
                # The tiles of the group's rows a warpgroup takes in turn
                # (`_wgmma`), each a pass of the step over every chunk.
                width = step.cols[1] - step.cols[0]
                tiles = -(-elements * width // 64)
                found.passes = -(-tiles // (elements // WARPGROUP_WARPS))
            self.rings[id(step)] = found

    def _pack(self, builder, step, symbols, tid, threads) -> tuple:
        """A sparse step's tables in the block's shared memory
        (`element_group.Terms`): the values, gathered from each operator's
        memory at its nonzeros' cells -- the numbers the kernel is handed,
        the pattern the description's -- and the contraction indices and the
        row data, copied from the generated file's tables."""
        b = builder
        section = self._group.section
        terms = step.terms
        fp = ScalarType(section.dtype)

        def shared(elem, length, hint):
            return b.alloc(elem, (max(1, length),), MemSpace.SHARED,
                           arena=GeneralLexicon.TOTAL_SHR_MEM,
                           hint=_hint(hint, step.dest))

        def copy(length, store):
            with b.for_(tid, length, threads, hint='e',
                        uniform=Uniformity.LANE) as loop:
                store(loop.induction)

        values = shared(section.dtype, terms.entries, 'v')
        cols = shared(Datatype.I32, terms.entries, 'l')
        rows = shared(Datatype.I32, len(terms.order) * terms.stride, 'r')
        for p, product in enumerate(step.products):
            cells = terms.cells[p]
            if not cells:
                continue
            name = self._table('mec', cells)
            source = _bound(b, symbols[id(product.first.tensor)])
            base = terms.base(p)

            def gather(e, name=name, source=source, base=base):
                at = b.rawexpr(f'{name}[{{0}}]', e, type_=INDEX, pure=True,
                               movable=True, hint='a')
                b.store(values, b.load(source, at, type_=fp, hint='k'),
                        _index(b, 'add', e, base, 'e'))
            copy(len(cells), gather)
        for buffer, numbers, prefix in (
                (cols, [k for ks in terms.cols for k in ks], 'mek'),
                (rows, terms.rows_table(), 'mer')):
            if not numbers:
                continue
            name = self._table(prefix, numbers)

            def fill(e, name=name, buffer=buffer):
                b.store(buffer, b.rawexpr(f'{name}[{{0}}]', e, type_=INDEX,
                                          pure=True, movable=True, hint='n'),
                        e)
            copy(len(numbers), fill)
        return values, cols, rows

    def _fragments(self, builder, stage, source, shared, fp, tid, threads):
        """A matrix product's B in the order the instruction's fragments are
        read (`element_group.Stage`): cell after cell of its stored tiles --
        lane `l`'s register `j` of tile `(kt, nt)` is `B(kt k + l % 4 + 4 j,
        8 nt + l / 4)`, the operator's `(n0 + n, k0 + k)` inside the
        product's window and zero outside it -- written where the lane reads
        it, its two TF32 halves apart where the stage is split; a tile's
        `(kt, nt)` from the generated file's tables.  The operator is read
        at a clamped address, so that no lane reads past it."""
        from tensorforge.backend.instructions.compute.primitives import \
            nvidia
        b = builder
        (r0, r1), (d0, d1) = stage.window
        kregs = stage.k // 4
        cells = len(stage.tiles) * stage.k * 8
        kts = self._table('mbk', [kt for kt, _ in stage.tiles])
        nts = self._table('mbn', [nt for _, nt in stage.tiles])
        with b.for_(tid, cells, threads, hint='i',
                    uniform=Uniformity.LANE) as loop:
            fragment = b.op('div', INDEX, loop.induction, kregs, hint='f')
            j = b.op('rem', INDEX, loop.induction, kregs, hint='j')
            lane = b.op('rem', INDEX, fragment, 32, hint='l')
            tile = b.op('div', INDEX, fragment, 32, hint='t')
            k = b.op('add', INDEX, b.op('add', INDEX, b.op(
                'mul', INDEX, b.rawexpr(f'{kts}[{{0}}]', tile, type_=INDEX,
                                        pure=True, movable=True, hint='t'),
                stage.k, hint='k'), b.op('rem', INDEX, lane, 4, hint='k'),
                hint='k'), b.op('mul', INDEX, j, 4, hint='k'), hint='k')
            n = b.op('add', INDEX, b.op('mul', INDEX, b.rawexpr(
                f'{nts}[{{0}}]', tile, type_=INDEX, pure=True, movable=True,
                hint='t'), 8, hint='n'),
                b.op('div', INDEX, lane, 4, hint='n'), hint='n')
            row = _index(b, 'add', n, stage.n0, 'r')
            col = _index(b, 'add', k, d0, 'c')
            inside = b.op('and', BOOL, b.op(
                'and', BOOL, b.op('ge', BOOL, row, r0, hint='in'),
                b.op('lt', BOOL, row, r1, hint='in'), hint='in'),
                b.op('lt', BOOL, col, d1, hint='in'), hint='in')
            at = b.op('select', INDEX, inside,
                      _address(b, stage.tensor, row, col), 0, hint='a')
            value = b.op('select', fp, inside,
                         b.load(source, at, type_=fp, hint='k'),
                         b.const(0.0, fp), hint='k')
            slot = b.op('add', INDEX, b.op('mul', INDEX, fragment,
                                           stage.regs, hint='s'), j,
                        hint='s')
            if stage.split:
                (upper, lower), = nvidia.tfconvert(b, [value])
                b.store(shared, _as_float(b, upper), slot)
                b.store(shared, _as_float(b, lower),
                        b.op('add', INDEX, slot, kregs, hint='s'))
            else:
                b.store(shared, value, slot)

    @staticmethod
    def _canonical(builder, stage, source, shared, fp, tid, threads):
        """A matrix product's B in the canonical K-major layout an
        asynchronous engine reads through a descriptor
        (`element_group.Stage.canonical_offset`): `B(k, n)` the operator's
        `(n0 + n, k0 + k)` inside the product's window, zero outside it --
        past the window's contraction too, which the padded steps of K
        multiply an input's padding by (`element_group.Stage`) -- each cell
        written where its core matrix holds it, its two TF32 halves a layout
        apart, the upper ones first.  Read at a clamped address, as
        `_fragments` reads it."""
        from tensorforge.backend.instructions.compute.primitives import \
            nvidia
        b = builder
        (r0, r1), (d0, d1) = stage.window
        cells = stage.depth * stage.width
        with b.for_(tid, cells, threads, hint='i',
                    uniform=Uniformity.LANE) as loop:
            n = b.op('div', INDEX, loop.induction, stage.depth, hint='n')
            k = b.op('rem', INDEX, loop.induction, stage.depth, hint='k')
            row = _index(b, 'add', n, stage.n0, 'r')
            col = _index(b, 'add', k, d0, 'c')
            inside = b.op('and', BOOL, b.op(
                'and', BOOL, b.op('ge', BOOL, row, r0, hint='in'),
                b.op('lt', BOOL, row, r1, hint='in'), hint='in'),
                b.op('lt', BOOL, col, d1, hint='in'), hint='in')
            at = b.op('select', INDEX, inside,
                      _address(b, stage.tensor, row, col), 0, hint='a')
            value = b.op('select', fp, inside,
                         b.load(source, at, type_=fp, hint='k'),
                         b.const(0.0, fp), hint='k')
            # `(n / 8) depth 8 + (k / 4) 32 + (n % 8) 4 + k % 4`
            slot = b.op('add', INDEX, b.op('add', INDEX, b.op(
                'mul', INDEX, b.op('div', INDEX, n, 8, hint='s'),
                stage.depth * 8, hint='s'), b.op(
                'mul', INDEX, b.op('div', INDEX, k, 4, hint='s'), 32,
                hint='s'), hint='s'), b.op('add', INDEX, b.op(
                'mul', INDEX, b.op('rem', INDEX, n, 8, hint='s'), 4,
                hint='s'), b.op('rem', INDEX, k, 4, hint='s'), hint='s'),
                hint='s')
            if stage.split:
                (upper, lower), = nvidia.tfconvert(b, [value])
                b.store(shared, _as_float(b, upper), slot)
                b.store(shared, _as_float(b, lower),
                        b.op('add', INDEX, slot, cells, hint='s'))
            else:
                b.store(shared, value, slot)

    def __str__(self) -> str:
        return (f'multi-element operators '
                f'{", ".join(s.name for s in self.symbols)}')


#: Columns a warp loads of tensor memory at once in the epilogue: D's row
#: a thread, a few of its columns live at a time.
TMEM_CHUNK = 32


class MultiElementRelease(AbstractInstruction):
    """Behind the batch loop: the block's tensor memory freed
    (`MultiElementOperators.tmem`), as a block frees what it allocated
    before it exits -- behind a block barrier between the engine's fences,
    which the free brings (`engines.tmem_dealloc`)."""

    def __init__(self, context: Context, operators):
        super().__init__(context)
        self._operators = operators
        self._is_ready = True

    def uses(self):
        return ()

    def barrier_scope(self) -> Uniformity:
        return Uniformity.BLOCK

    def gen_ir(self, builder) -> None:
        if self._operators.tmem is not None:
            builder.tmem_dealloc(self._operators.tmem)

    def __str__(self) -> str:
        return 'multi-element release of the tensor memory'

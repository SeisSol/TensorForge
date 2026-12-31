# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The loop's body (`MultiElementSection`): the operands copied, the steps
run by their lowerings (`LOWERINGS`), the barriers between them."""

from __future__ import annotations

import contextlib
from typing import Dict, Optional

from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction)
from tensorforge.backend.instructions.compute.multi_element.access import (
    WORD, _address, _bound, _box_index, _element_pointer, _hint, _index,
    _sparse_read, _stored_cells, _table_pointer)
from tensorforge.backend.instructions.compute.multi_element.lanes import (
    _LaneTrip, _chained, _lanes)
from tensorforge.backend.instructions.compute.multi_element.operators import (
    MultiElementOperators, _module_table)
from tensorforge.backend.instructions.compute.multi_element.rings import (
    _round_up, _trip_count, _wait_form)
from tensorforge.backend.instructions.compute.multi_element.roles import (
    _group_pointer, _input_issue, _input_issuers, _roles, _rowless,
    _three_roles, _tile_roles)
from tensorforge.backend.instructions.compute.multi_element.rowpart import (
    _by_rows)
from tensorforge.backend.instructions.compute.multi_element.slots import (
    _SlotTrip, _slot_areas, _slot_chained, _slot_tails, _slots)
from tensorforge.backend.instructions.compute.multi_element.star import _Fold
from tensorforge.backend.instructions.compute.multi_element.steps import (
    _Trip, _fma, _matrix, _mix, _per_output, _step_reads, _units)
from tensorforge.backend.instructions.compute.multi_element.tcgen05 import (
    _block_drain, _tcgen05, _tcgen05_groups, _tcgen05_role_epilogue,
    _tcgen05_roles, _tile_drain, _tile_output)
from tensorforge.backend.instructions.compute.multi_element.wgmma import (
    _wgmma, _wgmma_tile)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          Uniformity)
from tensorforge.common.basic_types import Datatype, GeneralLexicon
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError


#: Each step's lowering (`element_group.Step.lowering`).  The lanes form has
#: one alone (`_lane`), which its columns call.
LOWERINGS = {'fma': _fma, 'rows': _per_output,
             'mix': lambda trip, step: _mix(trip, [step]),
             'mma_sync': _matrix, 'dmma': _matrix,
             'wgmma': _wgmma, 'tcgen05': _tcgen05}


class MultiElementSection(AbstractInstruction):
    """One trip of a section over a group of elements (see the module).

    `symbols` are the section's symbols of its inputs and outputs, by
    tensor (`id`); the operators come staged
    (`MultiElementOperators.buffers`) -- but in the lanes form, which has
    none: its operators' nonzeros are literals, or read where the operators
    are stored (`element_group.lane_literals`), through their symbols."""

    def __init__(self, context: Context, group, symbols: Dict[int, object],
                 operators: Optional[MultiElementOperators],
                 pointers: Optional[Dict[int, object]] = None):
        super().__init__(context)
        self._group = group
        self._symbols = dict(symbols)
        #: The bindings of the tensors that a family's members have each for
        #: itself (`element_group.Alike.own`), by the tensor's `id`.
        self._pointers = {} if pointers is None else dict(pointers)
        self._operators = operators
        #: The tables of numbers the section reads, by name: (dtype,
        #: numbers) (`module_tables`).
        self._tables: Dict[str, tuple] = {}
        self._is_ready = True
        section = group.section
        self._inputs = tuple(self._symbols[id(b.tensor)]
                             for b in section.inputs)
        #: Whether a lane reads other elements of its group than its own by
        #: the group's index (`BatchLoop`): the part by rows does.
        self.reads_the_group = bool(section.by_rows)
        read = {id(b.tensor) for b in section.inputs}
        for tensor in (t for part in section.by_rows for t in part.inputs()):
            if id(tensor) not in read:
                read.add(id(tensor))
                self._inputs += (self._symbols[id(tensor)],)
        from tensorforge.plan import element_group
        if (group.lanes is not None
                and element_group.lane_values(context) == 'memory'):
            self._inputs += tuple(self._symbols[id(t)]
                                  for t in section.operators)
        self._inputs += tuple(self._symbols[id(t)] for t in section.scalars
                              if not t.has_values())
        self._inputs += tuple(self._symbols[id(t)] for t in section.flags)
        self._outputs = tuple(self._symbols[id(t)] for t in (
            *section.outputs, *(t for part in section.by_rows
                                for t in part.results)))
        written = {id(t) for t in section.outputs}
        for each in section.alike:
            for tensor, members in each.own.items():
                mine = tuple(self._symbols[id(t)] for t in members[1:])
                if tensor in written:
                    self._outputs += mine
                else:
                    self._inputs += mine
        #: The generated file's tables a trip reads, by name: the matrix
        #: tiling's walk (`_matrix`).
        self._module_tables: Dict[str, tuple] = {}
        for symbol in self._inputs + self._outputs:
            symbol.add_user(self)

    def defs(self):
        return self._outputs

    def uses(self):
        return self._inputs + self._outputs

    def module_tables(self):
        """The numbers the section reads by name at namespace scope -- the
        lanes form's `table` (`_LaneTrip.number`), the places of a sparse
        operand's cells (`_sparse_read`), the matrix tiling's walk
        (`_matrix`) -- as `MultiElementOperators.module_tables` hands its
        own out."""
        return {**self._tables, **self._module_tables}

    def barrier_scope(self) -> Uniformity:
        return Uniformity.BLOCK

    def gen_ir(self, builder) -> None:
        section = self._group.section
        if self._group.lanes is not None:
            # The lanes form: nothing staged, a lane its element's
            # (`_lanes`) -- a chained section's phases one after another
            # (`_chained`); its slot form a lane a column (`_slots`).
            if self._group.lanes.mapping is not None:
                if self._group.lanes.phases:
                    trips = _slot_chained(builder, self._context,
                                          self._group, self._symbols,
                                          self._pointers)
                else:
                    trips = [_SlotTrip(builder, self._context, self._group,
                                       self._symbols)]
                    trips[0].areas = _slot_areas(
                        self._context, self._group, self._symbols)
                    trips[0].tails = _slot_tails(
                        self._group, self._symbols, trips[0].areas)
                    trips[0].ask(section, [self._group.lanes])
                    _by_rows(trips[0], section.rows)
                    _slots(trips[0])
            elif self._group.lanes.phases:
                trips = _chained(builder, self._context, self._group,
                                 self._symbols)
            else:
                trips = [_LaneTrip(builder, self._context, self._group,
                                   self._symbols)]
                _lanes(trips[0])
            dtype = section.dtype
            self._tables = {}
            for trip in trips:
                self._tables.update({name: (dtype, numbers)
                                     for name, numbers in trip.tables.items()})
                self._tables.update(trip.int_tables)
            return
        self._tables = {}
        trip = _Trip(builder, self._context, self._group, self._symbols,
                     self._operators.buffers, self._operators.tables)
        trip.table = lambda prefix, numbers, space=None: _module_table(
            self, prefix, numbers, space)
        trip.tmem = self._operators.tmem
        trip.rings = dict(self._operators.rings)
        if _rowless(section):
            # The high-order tile's own layout on wgmma (`_tile`).
            self._tile(trip)
            return
        if section.ring:
            self._ring(trip)
            return
        if section.roles:
            self._three(trip)
            return
        # The prepared rings' first chunks, at the trip's head: they land
        # while the trip stages and mixes (`_OperatorRing.head`).
        for ring in trip.rings.values():
            ring.head(trip)
        elements = self._group.elements
        for buffer in section.inputs + section.intermediates:
            if buffer.held:
                # The folded star step's: in the engine's operand memory.
                continue
            trip.buffers[id(buffer.tensor)] = builder.alloc(
                section.dtype, (elements * buffer.room,),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                hint=_hint('g', buffer.tensor))
        # A pointer table's entries on 8 bytes, in the arena's elements.
        unit = max(1, WORD.base.size() // self._context.fp_type.size())
        for tensor in section.pointer_tables:
            trip.pointers[id(tensor)] = builder.alloc(
                Datatype.I64, (elements,), MemSpace.SHARED,
                arena=GeneralLexicon.TOTAL_SHR_MEM, hint=_hint('p', tensor),
                place_align=unit if unit > 1 else None)
        # The block meets before any warp overwrites the group's buffers, so
        # that the last trip's reads of them are done -- a barrier of the
        # instruction's own where nothing places them (`Options.
        # enable_sync_block_opt`), where the trip stages by loads and stores
        # (`element_group.async_staging`: the batch loop is text then, whose
        # back edge the placement does not see), or where the plan declined
        # the inputs' second stage (`element_group.second_stages`): ahead of
        # the staging it keeps `pir.wrap` from taking the copies a trip
        # ahead.  Otherwise the placement's, which meets them where the pass
        # put them.
        from tensorforge.plan.element_group import (async_staging,
                                                    second_stages)
        if (not self._context.get_user_options().enable_sync_block_opt
                or not async_staging(self._context)
                or second_stages(section, self._context) > section.doubled):
            builder.barrier(Participants.BLOCK)
        tokens = []
        for buffer, symbol in zip(section.inputs, self._inputs):
            tokens += self._stage(trip, buffer, symbol)
        for buffer in section.intermediates:
            if buffer.pitch > buffer.height and not buffer.held:
                self._pad(trip, buffer)
        if tokens:
            builder.wait(*tokens)
        for tensor in section.pointer_tables:
            trip.publish(tensor)
        # What was written and read since the block last met: a step that
        # reads what is written, or writes what is written or read, waits --
        # a run of `mix` steps as one (`_units`).
        written = {id(b.tensor) for b in section.inputs}
        read = set()
        for unit in _units(section.steps):
            if unit[0].lowering == 'fused':
                # Folded into the step that reads it (`_tcgen05_star`,
                # `_wgmma_star`).
                continue
            reads = {id(t) for step in unit
                     for t in _step_reads(section, step)}
            dests = {id(step.dest) for step in unit}
            if written & reads or dests & (written | read):
                builder.barrier(Participants.BLOCK)
                written, read = set(), set()
            if unit[0].lowering == 'mix':
                _mix(trip, unit)
            else:
                LOWERINGS[unit[0].lowering](trip, unit[0])
            written |= dests
            read |= reads

    def _ring(self, trip) -> None:
        """A trip with the inputs through the producer's ring: the block in
        two roles (`IRBuilder.roles`) -- the producer's warp behind the
        element warps, and theirs -- which meet on the ring's barriers alone
        and each on a named barrier of its own.

        The trip's slot and the parity of its round are the trip's count's
        (`IRBuilder.ring_round`), which both roles read off the group's first
        element: the block's trips are its blocks' in turn.  The slot's
        windows are the inputs' buffers for the trip (`MultiElementOperators.
        ring_slots`); the intermediates and the pointer tables stay the
        element warps', a trip each."""
        from tensorforge.backend.instructions.batch_loop import (
            BatchLoop, GROUP_KEY, MASK_KEY)
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        ring = self._operators.ring
        bound = BatchLoop.indices_in(b)
        if not bound or GROUP_KEY not in bound:
            raise InternalError('a producer\'s trip outside the element '
                                'group\'s loop')
        group = bound[GROUP_KEY]
        block = b.extern_value('blockIdx.x', INDEX, uniform=Uniformity.BLOCK,
                               hint='bid')
        grid = b.extern_value('gridDim.x', INDEX, uniform=Uniformity.GRID,
                              hint='grid')
        count = b.op('div', INDEX, b.op('sub', INDEX, b.op(
            'div', INDEX, group, elements, hint='k'), block, hint='k'),
            grid, hint='k')
        # The prepared operator rings count their rounds from it too.
        trip.trips = count
        slot, parity = b.ring_round(ring, count)
        for buffer in section.inputs:
            trip.buffers[id(buffer.tensor)] = b.alloc(
                section.dtype, (elements * buffer.per_element,),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                hint=_hint('r', buffer.tensor), stages=section.ring,
                stage=slot, identity=self._operators.ring_slots[
                    id(buffer.tensor)], handed=True)
        for buffer in section.intermediates:
            if buffer.held:
                continue
            trip.buffers[id(buffer.tensor)] = b.alloc(
                section.dtype, (elements * buffer.per_element,),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                hint=_hint('g', buffer.tensor))
        unit = max(1, WORD.base.size() // self._context.fp_type.size())
        for tensor in section.pointer_tables:
            trip.pointers[id(tensor)] = b.alloc(
                Datatype.I64, (elements,), MemSpace.SHARED,
                arena=GeneralLexicon.TOTAL_SHR_MEM, hint=_hint('p', tensor),
                place_align=unit if unit > 1 else None)
        trip.meet = Participants.ROLE
        roles = b.split_roles(_roles(self._context, self._group))
        with roles.role('producer'):
            self._produce(trip, ring, slot, parity, group, bound[MASK_KEY])
        with roles.role('elements'):
            self._consume(trip, ring, slot, parity)

    def _tile_windows(self, trip, slot) -> list:
        """The trip's slot `slot` of the tile's input ring: each input's
        window of it, as the trip's buffers -- I's not, where it streams in
        chunks through a ring of its own (`trip.chunks`)."""
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        trip.chunks = self._operators.chunks
        chunked = trip.chunks.buffer if trip.chunks is not None else None
        windows = []
        for buffer in section.inputs:
            if chunked is not None and buffer.tensor is chunked.tensor:
                continue
            trip.buffers[id(buffer.tensor)] = window = b.alloc(
                section.dtype, (elements * buffer.per_element,),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                stages=section.ring, stage=slot,
                hint=_hint('r', buffer.tensor), identity=self._operators.
                ring_slots[id(buffer.tensor)], handed=True)
            windows.append(window)
        return windows

    def _tile(self, trip) -> None:
        """A trip of the high-order tile's own layout on wgmma
        (`element_group.rowless`, `TileRows`): the block in a role a
        consumer warpgroup and the producer's (`_tile_roles`), meeting on the
        rings alone and each on a named barrier of its own.

        * `producer`: its first warp takes the trip's slot of the input ring
          back from the consumers' last round of it and stages the group's
          elements into it, lane `e` element `e` (`_produce`); its second
          warp's first lane fills B's prepared ring with every chunk of the
          trip in turn (`_OperatorRing.fill`), as far ahead as the ring's
          slots allow.
        * `tile0`, `tile1`, ...: each warpgroup its own tile of the group's
          rows (`_wgmma_tile`) -- the slot's inputs as they land, A computed
          into its own slots, the products, D added through its rows'
          elements' pointers (`_group_pointer`) -- giving the input slot
          back once its last block of A is computed.

        The trip's slot of the input ring and its parity are the trip's
        count's (`_trip_count`), which every role reads off the group's
        first element; A's slots, every warpgroup's, are set up ahead of the
        roles."""
        from tensorforge.backend.instructions.batch_loop import (
            BatchLoop, GROUP_KEY, MASK_KEY)
        from tensorforge.plan.element_group import (PART_UNITS,
                                                    STAR_SLOTS,
                                                    WARPGROUP_WARPS)
        b = trip.builder
        section = self._group.section
        tile = section.tile
        if tile.engine == 'tcgen05':
            # tcgen05's own layout (`_tile_tcgen05`).
            self._tile_tcgen05(trip)
            return
        ring = self._operators.ring
        bound = BatchLoop.indices_in(b)
        if not bound or GROUP_KEY not in bound:
            raise InternalError('the high-order tile\'s trip outside the '
                                'element group\'s loop')
        if bound.get('schedule') is not None:
            # Nobody here would claim (`batch_loop.TileSchedule`): every
            # warp would wait at the trip's foot for a tile never published.
            raise InternalError('the high-order tile on wgmma claims no '
                                'tiles: its schedule is static')
        (step,) = [s for s in section.steps if s.lowering == 'wgmma']
        operator = trip.rings.get(id(step))
        if operator is None:
            raise InternalError('the high-order tile without B\'s prepared '
                                'ring, which its producer fills')
        slot, parity = b.ring_round(ring, _trip_count(trip))
        windows = self._tile_windows(trip, slot)
        # A's slots, a buffer each warpgroup's -- no role's accesses meet
        # another's -- in the canonical layout its products read
        # (`_wgmma_tile`): every part of every product, `PART_UNITS` words
        # a row of the tile's 64.
        parts = section.stage(step.products[0].first.tensor,
                              (step.products[0].rows,
                               step.products[0].depth)).parts
        slot_size = parts * len(step.products) * 64 * PART_UNITS
        areas = [b.alloc(section.dtype, (STAR_SLOTS['wgmma'] * slot_size,),
                         MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                         hint=f'astar{t}', place_align=32)
                 for t in range(tile.tiles)]
        trip.pointer = lambda tensor, element: _group_pointer(
            trip, self._context, tensor, element)
        first = WARPGROUP_WARPS * tile.tiles
        roles = b.split_roles(_tile_roles(self._context, self._group))
        for t in range(tile.tiles):
            with roles.role(f'tile{t}'):
                b.ring_take(ring, slot, parity, writes=windows)

                def done():
                    b.barrier(Participants.WAVE)
                    b.ring_release(ring, slot, b.op('eq', BOOL, trip.lane,
                                                    0, hint='first'))
                _wgmma_tile(trip, step, t, areas[t], done)
        with roles.role('producer'):
            warp = b.thread_id('y')
            # The two warps' arms of one branch: neither waits for the
            # other's -- the first's rounds of I's chunks wait for blocks
            # whose B the second fills.
            arms = b.if_else(b.op('eq', BOOL, warp, first, hint='pin'), ())
            with arms.then():
                ahead = self._reach_ahead(trip, bound, first)
                self._produce(trip, ring, slot, parity, bound[GROUP_KEY],
                              bound[MASK_KEY], warp=first)
                self._produce_chunks(trip, bound[GROUP_KEY], bound[MASK_KEY],
                                     first)
                self._prefetch_ahead(trip, ahead)
            with arms.otherwise():
                issue = b.op('and', BOOL, b.op('eq', BOOL, warp, first + 1,
                                               hint='pop'),
                             b.op('eq', BOOL, trip.lane, 0, hint='pop'),
                             hint='pop')
                with b.if_(issue):
                    base = operator.base(trip, 0)
                    for j in range(len(operator.chunks)):
                        operator.fill(trip, j, base, issue)

    def _tile_tcgen05(self, trip) -> None:
        """A trip of the high-order tile's own layout on tcgen05
        (`element_group.TILE_TCGEN05`): five roles meeting on rings alone,
        each on a named barrier of its own -- the hand-written kernels'
        overlap, where the three roles had the element warps stage their
        own inputs and the mma warpgroup issue, wait and add D in turn.

        * `star`, the bands: the trip's slot of the input ring as it lands,
          A computed a block at a time into its ring in tensor memory
          (`_Fold`), the input slot given back behind the last block.
        * `input`, a warp: the slot back from the bands' last round of it,
          the group's elements staged into it, lane `e` element `e`, a bulk
          copy a column (`_produce`) -- a trip ahead where the ring has two
          slots.
        * `operator`, a warp: its first lane fills B's prepared ring.
        * `mma`, a warp: its first lane takes D's slot of the trip back from
          the epilogue (`TileRows.dslots`), issues every block's products
          into it as A and B land (`_tcgen05_groups`, `_Fold.issue`) and
          commits them onto that slot's full side.
        * `epilogue`, a warpgroup: D's slot as the products complete, each
          warp its quarter of the lanes, every cell added through its row's
          element's pointer (`_tcgen05_role_epilogue`), the slot given back
          -- under the next trip's products, in the other slot."""
        from tensorforge.backend.instructions.batch_loop import (
            BatchLoop, GROUP_KEY, MASK_KEY, SCHEDULE_KEY)
        from tensorforge.backend.pir.engines import FenceKind
        from tensorforge.plan.element_group import (TILE_TCGEN05,
                                                    WARPGROUP_WARPS,
                                                    matrix_shape)
        b = trip.builder
        section = self._group.section
        tile = section.tile
        ring = self._operators.ring
        bound = BatchLoop.indices_in(b)
        if not bound or GROUP_KEY not in bound:
            raise InternalError('the high-order tile\'s trip outside the '
                                'element group\'s loop')
        (step,) = [s for s in section.steps if s.lowering == 'tcgen05']
        operator = trip.rings.get(id(step))
        if operator is None:
            raise InternalError('the high-order tile without B\'s prepared '
                                'ring, which its operator warp fills')
        if trip.tmem is None:
            raise InternalError('a tcgen05 step without the block\'s tensor '
                                'memory (`MultiElementOperators.tmem`)')
        trips = _trip_count(trip)
        slot, parity = b.ring_round(ring, trips)
        elements = self._group.elements
        windows = self._tile_windows(trip, slot)
        trip.pointer = lambda tensor, element: _group_pointer(
            trip, self._context, tensor, element)
        _, n16, _ = matrix_shape('tcgen05', 100)
        n = _round_up(step.rows[1] - step.rows[0], n16)
        M = elements * (step.cols[1] - step.cols[0])
        # A's ring in tensor memory, from the star bands to the mma warp.
        fold = _Fold(trip, step, M, producer='star', consumers=('mma',))
        # D's ring in tensor memory: a slot a trip, full where the trip's
        # products complete (their commit), empty where every epilogue
        # warp is done reading it.
        dring = b.mbarrier_ring('td', tile.dslots, full=1,
                                empty=WARPGROUP_WARPS,
                                leader='threadIdx.x == 0 && threadIdx.y == 0',
                                arena=GeneralLexicon.TOTAL_SHR_MEM,
                                producer='mma', consumers=('epilogue',))
        if dring is None:
            raise InternalError('D\'s ring in a body without an arena for '
                                'its mbarriers')
        dslot, dparity = b.ring_round(dring, trips, hint='td')
        dbase = b.op('mul', INDEX, dslot, n, hint='db')
        if fold.big is not None:
            # D big's ring (`6xbf16/2`): one slot, a round a period of D big,
            # full where the period's leading products complete, empty where
            # every epilogue warp drained and zeroed it (`_tile_drain`).
            fold.tb = b.mbarrier_ring(
                'tb', 1, full=1, empty=WARPGROUP_WARPS,
                leader='threadIdx.x == 0 && threadIdx.y == 0',
                arena=GeneralLexicon.TOTAL_SHR_MEM, producer='mma',
                consumers=('epilogue',))
        if fold.halves is not None:
            # D's parts' ring (`6xbf16/block`, `_Fold.halves`): a slot a half
            # of N -- one where D goes whole -- a round a block, full where
            # the block's products into it complete, empty where every
            # epilogue warp drained it (`_block_drain`).
            fold.tb = b.mbarrier_ring(
                'th', len(fold.drain_slots), full=1, empty=WARPGROUP_WARPS,
                leader='threadIdx.x == 0 && threadIdx.y == 0',
                arena=GeneralLexicon.TOTAL_SHR_MEM, producer='mma',
                consumers=('epilogue',))
        base = operator.base(trip, 0)
        warps = {}
        first = 0
        for name in TILE_TCGEN05:
            warps[name] = first
            first += (WARPGROUP_WARPS * tile.bands if name == 'star' else
                      WARPGROUP_WARPS if name == 'epilogue' else 1)
        lane0 = b.op('eq', BOOL, trip.lane, 0, hint='first')
        roles = b.split_roles(_tile_roles(self._context, self._group))
        with roles.role('star'):
            b.ring_take(ring, slot, parity, writes=windows)
            held = fold.rows(trip, M)
            if trip.chunks is not None:
                # I streams in chunks through a ring of its own: the
                # input slot holds the trip's star matrices alone, in
                # registers now -- back at once, the next trip's staged
                # under this one.
                b.barrier(Participants.WAVE)
                b.ring_release(ring, slot, lane0)
            every = b.const(True, BOOL)
            if tile.groups == 'loop':
                fold.fill_loop(trip, held, trips, every)
            else:
                # I in chunks (`_InputChunks`): every band takes a
                # chunk's slot at its first block and gives it back
                # behind its last.
                chunks = trip.chunks
                per = (chunks.rows // fold.rows_k if chunks is not None
                       else 0)
                cbase = (chunks.base(trip) if chunks is not None
                         else None)
                for j in range(fold.blocks):
                    chunk = None
                    if chunks is not None:
                        cslot, cparity, cat = chunks.round(trip, j // per,
                                                           cbase)
                        if j % per == 0:
                            chunks.take(trip, cslot, cparity)
                        chunk = (cat, chunks.row(b, j // per))
                    jslot, jparity, at = fold.round(trips, j)
                    fold.fill(trip, held, j, jslot, jparity, at, every,
                              chunk)
                    if chunks is not None and (j % per == per - 1
                                               or j + 1 == fold.blocks):
                        chunks.release(trip, cslot)
            if trip.chunks is None:
                # Every block of A computed: the input slot back.
                b.barrier(Participants.WAVE)
                b.ring_release(ring, slot, lane0)
        with roles.role('epilogue'):
            if fold.big is not None:
                # D big drained into the staged D every period but the
                # trip's last, which meets D below (`_tile_drain`).
                if not step.output:
                    raise InternalError(f'{step.dest.alias}: 6xbf16/2 on '
                                        f'tcgen05 without the staged D of '
                                        f'the bulk epilogue')
                for k in range(fold.periods - 1):
                    _tile_drain(trip, step, M, fold, trips, k, lane0)
                b.ring_take(fold.tb, 0, fold.tb_parity(trips,
                                                       fold.periods - 1))
            if fold.halves is not None:
                # D drained into the staged D every block but the trip's
                # last, which the meeting drains (`_block_drain`).
                if not step.output:
                    raise InternalError(f'{step.dest.alias}: 6xbf16/block on '
                                        f'tcgen05 without the staged D of '
                                        f'the bulk epilogue')
                for k in range(fold.blocks - 1):
                    _block_drain(trip, step, M, fold, trips, k, lane0, dbase)
                for half in fold.drain_slots:
                    b.ring_take(fold.tb, half, fold.tb_parity(
                        trips, fold.blocks - 1))
            b.ring_take(dring, dslot, dparity)
            b.fence(FenceKind.THREAD_SYNC, engine='tcgen05', side='after')

            def release():
                # Behind every warp's loads of D: the slot back to the mma
                # warp -- and D big's, zeroed, under `6xbf16/2`.
                b.fence(FenceKind.THREAD_SYNC, engine='tcgen05',
                        side='before')
                b.barrier(Participants.WAVE)
                b.ring_release(dring, dslot, lane0)
                if fold.big is not None:
                    b.ring_release(fold.tb, 0, lane0)
                for half in fold.drain_slots:
                    # D's parts under `6xbf16/block`, the last block drained.
                    b.ring_release(fold.tb, half, lane0)
            if step.output:
                _tile_output(trip, step, M, dbase, release, fold)
            else:
                _tcgen05_role_epilogue(trip, step, M, base=dbase)
                release()
        with roles.role('input'):
            # The tiles by claims (`batch_loop.TileSchedule`): its lane 0
            # the fetcher, claiming the next tile while it stages this one.
            scheduled = bound.get(SCHEDULE_KEY)
            if scheduled is not None:
                scheduled[0].claim(b, lane0)
            ahead = self._reach_ahead(trip, bound, warps['input'])
            self._produce(trip, ring, slot, parity, bound[GROUP_KEY],
                          bound[MASK_KEY], warp=warps['input'])
            self._produce_chunks(trip, bound[GROUP_KEY], bound[MASK_KEY],
                                 warps['input'])
            self._prefetch_ahead(trip, ahead)
            if scheduled is not None:
                scheduled[0].publish(b, trips, scheduled[1], lane0)
        with roles.role('operator'):
            with b.if_(lane0):
                for j in range(len(operator.chunks)):
                    operator.fill(trip, j, base, lane0)
        with roles.role('mma'):
            hold = operator.hold
            # The thread that issues (`TileRows.issue`): the warp's first
            # lane, each wait, product and commit under its predicate; or
            # the lane elect.sync picks -- every lane of the warp here, at
            # the role's head -- and the trip in one branch that lane alone
            # takes, in which ptxas issues the products back to back from
            # uniform registers, where under the first lane's predicate it
            # wraps each in a loop over the lanes that might issue it.
            if tile.issue == 'elect':
                issue = b.rawexpr('tensorforge::electOne()', type_=BOOL,
                                  hint='elect', uniform=Uniformity.LANE,
                                  crosslane=True)
                branch = b.if_(issue)
            else:
                issue, branch = lane0, contextlib.nullcontext()
            with branch:
                with b.if_(issue):
                    # D's slot back from the epilogue's last round of it.
                    b.ring_acquire(dring, dslot, dparity,
                                   form=_wait_form(trip))
                    b.fence(FenceKind.THREAD_SYNC, engine='tcgen05',
                            side='after')
                if tile.groups == 'loop':
                    _tcgen05_groups(trip, step, fold, operator, base, trips,
                                    issue, d_base=dbase)
                else:
                    start = True
                    for j in range(fold.blocks):
                        jslot, jparity, at = fold.round(trips, j)
                        start = fold.issue(trip, j, jslot, jparity, at, issue,
                                           base, n, start, release=False,
                                           d_base=dbase, trips=trips)
                        if j >= hold - 1 and not fold.shared:
                            operator.release(trip, j - hold + 1, base, issue)
                # One ring for A and B: the products' one commit a block
                # gave B's slots back with A's.
                for j in (range(max(0, fold.blocks - hold + 1), fold.blocks)
                          if not fold.shared else ()):
                    operator.release(trip, j, base, issue)
                b.commit_group('tcgen05', object=dring, issue=issue,
                               slot=dslot, side='full')

    def _three(self, trip) -> None:
        """A trip in the three roles (`Options.matrix_roles`,
        `element_group.roles_refusal`): the section's one tcgen05 step with
        its star step folded, the block split into the element warps
        (`star`), the operator producer's warp (`operator`) and the
        warpgroup behind it (`mma`), meeting on the rings alone
        (`_tcgen05_roles`).  The element warps stage their elements'
        operands as without the roles, into the group's buffers, which
        their role alone reads; no pointer table: the mma role computes
        the pointers of its rows' elements (`_group_pointer`)."""
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        (step,) = [s for s in section.steps if s.lowering == 'tcgen05']
        for buffer in section.inputs + section.intermediates:
            if buffer.held:
                continue
            trip.buffers[id(buffer.tensor)] = b.alloc(
                section.dtype, (elements * buffer.room,),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                hint=_hint('g', buffer.tensor))
        trip.meet = Participants.ROLE
        trip.pointer = lambda tensor, element: _group_pointer(
            trip, self._context, tensor, element)

        def stage() -> None:
            # The last trip's reads of the group's buffers met, the trip's
            # elements staged, and met again for the bands, which read
            # every element's rows.
            b.barrier(Participants.ROLE)
            tokens = []
            for buffer, symbol in zip(section.inputs, self._inputs):
                tokens += self._stage(trip, buffer, symbol)
            for buffer in section.intermediates:
                if buffer.pitch > buffer.height and not buffer.held:
                    self._pad(trip, buffer)
            if tokens:
                b.wait(*tokens)
            b.barrier(Participants.ROLE)
        _tcgen05_roles(trip, step, _three_roles(self._context, self._group),
                       stage)

    def _produce(self, trip, ring, slot, parity, group, active_of,
                 warp=None) -> None:
        """The producer's trip: the slot back from the element warps' last
        round of it, then lane `e` takes element `e` of the group -- the
        group's first where `e` is none of the batch, so that every copy
        reads an element's memory and the slot's bytes stay what its full
        side announces -- a bulk copy a column of an input the copy takes
        (`element_group.bulk_input`); the others a cell an asynchronous copy
        of the warp's lanes, each lane a share of its element's
        (`_produce_copies`); the warp meets, and its first lane announces
        the bulk copies' bytes on the full side, their tokens with them.
        `warp` is the producer's first warp, by default the one behind the
        element warps (the high-order tile's: behind its consumer
        warpgroups, `_tile`)."""
        from tensorforge.backend.pir.build import RingSlot
        from tensorforge.backend.pir.core import SIZE
        from tensorforge.plan.element_group import (bulk_input,
                                                    bulk_rows)
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        lane = trip.lane
        windows = [trip.buffers[id(buf.tensor)] for buf in section.inputs
                   if id(buf.tensor) in trip.buffers]
        b.ring_acquire(ring, slot, parity, writes=windows)
        # The producer's first warp: where the producer is a warpgroup
        # (`element_group.register_budgets`), the others keep its trips and
        # do nothing else.
        first_warp = b.op('eq', BOOL, b.thread_id('y'),
                          elements if warp is None else warp, hint='pw')
        issue = _input_issue(b, section, first_warp)
        mine = b.op('and', BOOL, first_warp,
                    b.op('lt', BOOL, lane, elements, hint='mine'),
                    hint='mine')
        element = b.op('add', SIZE, group, lane, hint='e')
        source = b.op('select', SIZE, active_of(b, element), element, group,
                      hint='e')
        tokens, nbytes, rest = [], 0, []
        chunked = trip.chunks.buffer if trip.chunks is not None else None
        for buffer, symbol in zip(section.inputs, self._inputs):
            if chunked is not None and buffer.tensor is chunked.tensor:
                # Its chunks through a ring of their own (`_produce_chunks`).
                continue
            window = trip.buffers[id(buffer.tensor)]
            if not bulk_input(buffer):
                rest.append((buffer, symbol, window))
                continue
            width = buffer.cols[1] - buffer.cols[0]
            rows = bulk_rows(buffer)
            for pointer, base, predicate in _input_issuers(
                    b, self._context, symbol, section, group, active_of,
                    source, lane, buffer.per_element, mine, issue,
                    elements):
                for c in range(width):
                    tokens.append(b.copy_bulk(
                        window, pointer, barrier=RingSlot(ring, slot),
                        dst_index=(_index(b, 'add', base, c * buffer.pitch,
                                          'd'),),
                        src_index=(_address(b, buffer.tensor,
                                            buffer.rows[0],
                                            buffer.cols[0] + c),),
                        elems=rows, predicate=predicate))
            nbytes += elements * width * rows * section.dtype.size()
        if rest:
            with b.if_(first_warp):
                self._produce_copies(trip, rest, group, active_of)
        # The lanes' copies, each lane's waited for, ahead of the first
        # lane's arrival, which hands them over with the bulk copies' bytes
        # -- the elected lane's, where it issued them.
        b.barrier(Participants.WAVE)
        b.ring_publish(ring, slot, issue if issue is not None else b.op(
            'and', BOOL, first_warp, b.op('eq', BOOL, lane, 0),
            hint='first'), tx=nbytes, tokens=tokens)

    def _produce_chunks(self, trip, group, active_of, warp) -> None:
        """The trip's chunks of I (`_InputChunks`), by the producer's warp
        `warp` behind the trip's other inputs, a round at a time in the
        trip's order (`element_group.tile_input_rounds`): the slot back from
        its last round's consumers; lane `e` element `e` of the group -- the
        group's first where `e` is none of the batch, as `_produce` takes it
        -- a bulk copy a column of the chunk's rows, rounded to four floats
        (`element_group.bulk_rows`'s rule: inside the column, `_bulk_source`
        says); the warp's barrier, and its first lane's arrival announcing
        the chunk's bytes on the slot's full side."""
        from tensorforge.backend.pir.build import RingSlot
        from tensorforge.backend.pir.core import SIZE
        from tensorforge.plan.element_group import input_chunks
        chunks = trip.chunks
        if chunks is None:
            return
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        lane = trip.lane
        buffer = chunks.buffer
        (symbol,) = [sym for buf, sym in zip(section.inputs, self._inputs)
                     if buf.tensor is buffer.tensor]
        first_warp = b.op('eq', BOOL, b.thread_id('y'), warp, hint='pw')
        if section.tile.inputs == 'lanes':
            self._produce_chunk_lanes(trip, group, active_of, first_warp,
                                      symbol)
            return
        issue = _input_issue(b, section, first_warp)
        mine = b.op('and', BOOL, first_warp,
                    b.op('lt', BOOL, lane, elements, hint='mine'),
                    hint='mine')
        element = b.op('add', SIZE, group, lane, hint='e')
        source = b.op('select', SIZE, active_of(b, element), element, group,
                      hint='e')
        def issuers():
            return _input_issuers(b, self._context, symbol, section, group,
                                  active_of, source, lane,
                                  chunks.per_element, mine, issue, elements)
        # Each lane its own element's pointer, loaded once a trip; the
        # elected lane every element's, loaded again each round -- held over
        # the rounds' waits, the group's pointers spilled (576 B at o8) --
        # or, where the table is (`TileRows.pointers` `trip`), each element's
        # lane its own into it once a trip, the warp's barrier behind, and
        # every round reading the group's from it -- the next trip's stores
        # behind the last round's barrier.
        once = issuers() if issue is None else None
        if issue is not None and chunks.table is not None:
            own = _element_pointer(b, self._context, symbol, source,
                                   section.dtype)
            word = b.rawexpr('reinterpret_cast<int64_t>({0})', own,
                             type_=WORD, hint='p', pure=True, movable=True)
            b.store(chunks.table, word, lane, predicate=mine)
            b.barrier(Participants.WAVE)

            def issuers():
                return [(_table_pointer(b, symbol, chunks.table, e,
                                        section.dtype),
                         e * chunks.per_element, issue)
                        for e in range(elements)]
        first = issue if issue is not None else b.op(
            'and', BOOL, first_warp, b.op('eq', BOOL, lane, 0), hint='first')
        cbase = chunks.base(trip)
        cuts = input_chunks(buffer, chunks.rows)
        for i, h in enumerate(chunks.order):
            lo, hi = cuts[h]
            rows = -(-(hi - lo) // 4) * 4
            slot, parity, at = chunks.round(trip, i, cbase)
            b.ring_acquire(chunks.ring, slot, parity,
                           writes=[chunks.storage])
            tokens = []
            for pointer, base, predicate in (once if once is not None
                                             else issuers()):
                start = _index(b, 'add', at, base, 'ib')
                tokens += [b.copy_bulk(
                    chunks.storage, pointer,
                    barrier=RingSlot(chunks.ring, slot),
                    dst_index=(_index(b, 'add', start, c * chunks.rows,
                                      'd'),),
                    src_index=(_address(b, buffer.tensor, lo,
                                        buffer.cols[0] + c),),
                    elems=rows, predicate=predicate)
                    for c in range(chunks.width)]
            b.barrier(Participants.WAVE)
            b.ring_publish(chunks.ring, slot, first,
                           tx=elements * chunks.width * rows
                           * section.dtype.size(), tokens=tokens)

    def _produce_chunk_lanes(self, trip, group, active_of, first_warp,
                             symbol) -> None:
        """`_produce_chunks` by every lane of the warp (`TileRows.inputs`
        `lanes`): lane `l` takes element `l % E` of the group's `E` -- the
        group's first where `l % E` is none of the batch, its pointer loaded
        once a trip -- and with the other `32 // E` lanes of that element
        every `32 // E`-th run of 16 bytes of each column of the chunk, a
        run an asynchronous copy (cp.async, LDGSTS.E.BYPASS.128): an
        element's lanes side by side in a sector, the last chunk's rows
        rounded to the run as the bulk copies round them.  Each round: the
        slot back from its last round's consumers; the lanes' copies, each
        lane waiting for its own; the warp's barrier, and its first lane's
        arrival on the slot's full side, the chunk landed -- no bytes
        announced, as `_produce_copies` hands its copies over."""
        from tensorforge.backend.pir.core import SIZE
        from tensorforge.plan.element_group import input_chunks
        b, chunks = trip.builder, trip.chunks
        section = self._group.section
        elements = self._group.elements
        buffer = chunks.buffer
        lanes = trip.group.threads
        per = max(1, lanes // elements)
        vec = 16 // section.dtype.size()
        lane = trip.lane
        mine = b.op('rem', INDEX, lane, elements, hint='me')
        share = b.op('div', INDEX, lane, elements, hint='sh')
        element = b.op('add', SIZE, group, mine, hint='e')
        source = b.op('select', SIZE, active_of(b, element), element, group,
                      hint='e')
        pointer = _element_pointer(b, self._context, symbol, source,
                                   section.dtype)
        base = b.op('mul', INDEX, mine, chunks.per_element, hint='b')
        first = b.op('and', BOOL, first_warp, b.op('eq', BOOL, lane, 0),
                     hint='first')
        busy = b.op('and', BOOL, first_warp, b.op(
            'lt', BOOL, lane, per * elements, hint='in'), hint='in')
        cbase = chunks.base(trip)
        cuts = input_chunks(buffer, chunks.rows)
        for i, h in enumerate(chunks.order):
            lo, hi = cuts[h]
            runs = -(-(hi - lo) // vec)
            slot, parity, at = chunks.round(trip, i, cbase)
            b.ring_acquire(chunks.ring, slot, parity,
                           writes=(chunks.storage,))
            start = _index(b, 'add', at, base, 'ib')
            copied = []
            with b.if_(busy):
                for k in range(0, runs, per):
                    run = _index(b, 'add', share, k, 'q')
                    inside = (contextlib.nullcontext() if k + per <= runs
                              else b.if_(b.op('lt', BOOL, run, runs,
                                              hint='in')))
                    with inside:
                        row = b.op('mul', INDEX, run, vec, hint='q')
                        for c in range(chunks.width):
                            copied.append(b.copy_async(
                                chunks.storage, pointer,
                                dst_index=(_index(b, 'add', start, _index(
                                    b, 'add', row, c * chunks.rows, 'd'),
                                                  'd'),),
                                src_index=(_address(b, buffer.tensor, _index(
                                    b, 'add', row, lo, 'r'),
                                    buffer.cols[0] + c),),
                                elems=vec, threads=lanes))
                b.wait(*copied)
            b.barrier(Participants.WAVE)
            b.ring_publish(chunks.ring, slot, first)

    def _reach_ahead(self, trip, bound, warp):
        """Where the tile reaches for the next trip's I a trip ahead
        (`TileRows.ahead` `l2`), at the trip's head: the next trip's
        element pointers of I -- I's chunked buffer, or the inputs its bulk
        copies take -- each element's lane its own in the producer's warp
        `warp`, the next trip's group the loop's (`batch_loop.AHEAD_KEY`):
        `(pointer, buffer, mine)` an input, for `_prefetch_ahead`; or
        None."""
        from tensorforge.backend.instructions.batch_loop import (AHEAD_KEY,
                                                                 MASK_KEY)
        from tensorforge.backend.pir.core import SIZE
        from tensorforge.plan.element_group import bulk_input
        section = self._group.section
        tile = section.tile
        if tile is None or tile.ahead != 'l2':
            return None
        b = trip.builder
        group = bound[AHEAD_KEY](b)
        if group is None:
            return None
        elements = self._group.elements
        lane = trip.lane
        chunked = trip.chunks.buffer if trip.chunks is not None else None
        buffers = ([chunked] if chunked is not None else
                   [buf for buf in section.inputs if bulk_input(buf)])
        first_warp = b.op('eq', BOOL, b.thread_id('y'), warp, hint='pw')
        mine = b.op('and', BOOL, first_warp,
                    b.op('lt', BOOL, lane, elements, hint='mine'),
                    hint='mine')
        element = b.op('add', SIZE, group, lane, hint='en')
        source = b.op('select', SIZE, bound[MASK_KEY](b, element), element,
                      group, hint='en')
        out = []
        for buffer, symbol in zip(section.inputs, self._inputs):
            if not any(buffer.tensor is buf.tensor for buf in buffers):
                continue
            out.append((_element_pointer(b, self._context, symbol, source,
                                         section.dtype), buffer, mine))
        return out

    def _prefetch_ahead(self, trip, ahead) -> None:
        """The next trip's I asked of L2 at the trip's end (`_reach_ahead`'s
        pointers, loaded at its head): each element's lane its element's
        columns, a hint a line of each."""
        if not ahead:
            return
        b = trip.builder
        line = max(1, 128 // self._group.section.dtype.size())
        for pointer, buffer, mine in ahead:
            for c in range(buffer.cols[0], buffer.cols[1]):
                for r in range(buffer.rows[0], buffer.rows[1], line):
                    b.prefetch(pointer, _address(b, buffer.tensor, r, c),
                               level='l2', predicate=mine)

    def _produce_copies(self, trip, buffers, group, active_of) -> None:
        """The inputs no bulk copy takes, by the producer's first warp, each
        cell an asynchronous copy (`IRBuilder.copy_async`), every copy of the
        trip issued before the warp waits for any.

        Lane `l` takes element `l % E` of the group's `E`, and with the other
        `32 // E` lanes of that element every `32 // E`-th cell of its box:
        at o6's sixteen, two lanes an element, 41 hops a star matrix of 81
        cells.  A lane holds its own element's pointers and nothing else --
        the warp over one element at a time would hold the group's 48 of
        them, and ptxas spilled them -- and a hop's lanes are pairs of
        adjacent cells of sixteen elements, the sectors the hops after it
        read again.

        Not a lane's loads and stores: a load through the element's pointer
        may alias the window the store before it wrote, so the compiler
        issued them a load and a store at a time, one latency each -- 243 of
        them a trip, which held the element warps at the ring for five times
        their own trip (p5d's ncu).  A copy has no value to wait for.

        An input stored sparse -- SeisSol's `star` under its GPU memory
        layout, 24 of 81 cells -- is copied a stored cell a copy, the cells
        `_sparse_read` stages without the ring: each from its place among
        the stored entries to where the box holds it (`_stored_cells`), the
        lanes of an element every `32 // E`-th of them, a branch a share of
        the lanes.  The cells it does not store are the slot's zeros, which
        nothing writes after the prologue (`MultiElementOperators._ring`)."""
        from tensorforge.backend.pir.core import SIZE
        b = trip.builder
        section = self._group.section
        elements = self._group.elements
        lanes = trip.group.threads
        per = max(1, lanes // elements)
        lane = trip.lane
        mine = b.op('rem', INDEX, lane, elements, hint='me')
        share = b.op('div', INDEX, lane, elements, hint='sh')
        element = b.op('add', SIZE, group, mine, hint='e')
        source = b.op('select', SIZE, active_of(b, element), element, group,
                      hint='e')
        copies = []
        guard = (b.if_(b.op('lt', BOOL, lane, per * elements, hint='in'))
                 if per * elements < lanes else contextlib.nullcontext())
        with guard:
            for buffer, symbol, window in buffers:
                pointer = _element_pointer(b, self._context, symbol, source,
                                           section.dtype)
                base = b.op('mul', INDEX, mine, buffer.per_element, hint='b')
                if not buffer.tensor.is_dense():
                    cells = _stored_cells(buffer)
                    for k in range(per):
                        ours = cells[k::per]
                        if not ours:
                            continue
                        with b.if_(b.op('eq', BOOL, share, k, hint='sh')):
                            for at, place in ours:
                                copies.append(b.copy_async(
                                    window, pointer,
                                    dst_index=(_index(b, 'add', base, at,
                                                      'd'),),
                                    src_index=(place,), elems=1,
                                    threads=lanes))
                    continue
                height = buffer.height
                total = height * (buffer.cols[1] - buffer.cols[0])
                for hop in range(0, total, per):
                    cell = _index(b, 'add', share, hop, 'j')
                    inside = (contextlib.nullcontext() if hop + per <= total
                              else b.if_(b.op('lt', BOOL, cell, total,
                                              hint='in')))
                    with inside:
                        row = _index(b, 'add', b.op('rem', INDEX, cell, height,
                                                    hint='r'),
                                     buffer.rows[0], 'r')
                        col = _index(b, 'add', b.op('div', INDEX, cell, height,
                                                    hint='c'),
                                     buffer.cols[0], 'c')
                        copies.append(b.copy_async(
                            window, pointer,
                            dst_index=(_index(b, 'add', base, _box_index(
                                b, row, col,
                                (buffer.rows[0], buffer.cols[0]),
                                buffer.pitch), 'd'),),
                            src_index=(_address(b, buffer.tensor, row, col),),
                            elems=1, threads=lanes))
            b.wait(*copies)

    def _consume(self, trip, ring, slot, parity) -> None:
        """The element warps' trip: the slot as its bytes land, the steps
        as without the ring -- meeting on their role's barrier, the inputs
        already the slot's -- and each warp's first lane gives the slot
        back behind the warp's barrier, done with it."""
        b = trip.builder
        section = self._group.section
        # The prepared rings' first chunks, at the element warps' head of
        # the trip (`_OperatorRing.head`): the block's first thread is one
        # of theirs.
        for found in trip.rings.values():
            found.head(trip)
        windows = [trip.buffers[id(buf.tensor)] for buf in section.inputs]
        b.ring_take(ring, slot, parity, writes=windows)
        if not self._context.get_user_options().enable_sync_block_opt:
            # Nothing places the role's barriers: the last trip's reads of
            # the intermediates and the pointer tables are met here, as the
            # block's barrier meets them without the ring.
            b.barrier(trip.meet)
        # Zeros past the rows of the intermediates, as without the ring: the
        # matrix tiling's padded steps of K read them, and nothing else
        # writes them -- shared memory as a kernel finds it may hold NaN,
        # which no zero of B takes out.  The inputs' slots are zeroed once,
        # ahead of the loop (`MultiElementOperators._ring`).
        padded = [buffer for buffer in section.intermediates
                  if buffer.pitch > buffer.height and not buffer.held]
        for buffer in padded:
            self._pad(trip, buffer)
        for tensor in section.pointer_tables:
            trip.publish(tensor)
        # The steps as without the ring (`gen_ir`), a run of `mix` steps as
        # one (`_units`) -- `mix` takes the element warps' threads, a row of
        # A each -- meeting on the role's barrier.  The inputs are the
        # slot's, which its full side showed every element warp; the zeros
        # each warp wrote into its element's intermediates are met as the
        # staging is without the ring: `mix` writes the rows past every
        # element's window up to its 16 bytes.
        written, read = {id(buffer.tensor) for buffer in padded}, set()
        for unit in _units(section.steps):
            if unit[0].lowering == 'fused':
                continue
            reads = {id(t) for step in unit
                     for t in _step_reads(section, step)}
            dests = {id(step.dest) for step in unit}
            if written & reads or dests & (written | read):
                b.barrier(trip.meet)
                written, read = set(), set()
            if unit[0].lowering == 'mix':
                _mix(trip, unit)
            else:
                LOWERINGS[unit[0].lowering](trip, unit[0])
            written |= dests
            read |= reads
        b.barrier(Participants.WAVE)
        b.ring_release(ring, slot, b.op('eq', BOOL, trip.lane, 0,
                                        hint='first'))

    def _stage(self, trip, buffer, symbol) -> list:
        """The warp's element's box of an operand, from its own memory into
        the group's buffer -- over its pitch where it has one: the lanes
        write consecutive cells, where a column's padding would leave a gap,
        and two lanes of a warp a bank.  Their tokens, where the copies are
        asynchronous.

        A dense operand where the target's copies are
        (`element_group.async_staging`) goes by asynchronous copies
        (`IRBuilder.copy_async`), a cell a lane a hop, every hop issued
        before the trip waits for any, so that `pir.wrap` can take them a
        trip ahead.  A cell of the padding copies its column's first row:
        a number, which the zeros of B's padding take out of the tiling's
        padded steps of K (`_matrix`) and `mix` reads past and leaves out
        -- a zero stored there would be a second writer of the buffer, which
        the pass does not take a trip ahead.  The last hop's lanes past the
        box stand outside a guard block, as a loader's ragged tail does: a
        copy predicated itself is one the pass does not take either.
        Otherwise by loads and stores, the padding written zero in the same
        pass, and a sparse operand's cells read through its table
        (`_sparse_read`)."""
        from tensorforge.plan.element_group import async_staging
        b = trip.builder
        source = _bound(b, symbol)
        height, pitch = buffer.height, buffer.pitch
        width = buffer.cols[1] - buffer.cols[0]
        if buffer.tensor.is_dense() and async_staging(self._context):
            total = pitch * width
            lanes = trip.group.threads
            tokens = []
            for hop in range(0, total, lanes):
                index = _index(b, 'add', trip.lane, hop, 'j')
                guard = (contextlib.nullcontext() if hop + lanes <= total
                         else b.if_(b.op('lt', BOOL, index, total,
                                         hint='in')))
                with guard:
                    r = b.op('rem', INDEX, index, pitch, hint='r')
                    row = _index(b, 'add', r, buffer.rows[0], 'r')
                    col = _index(b, 'add', b.op('div', INDEX, index, pitch,
                                                hint='c'), buffer.cols[0], 'c')
                    # A cell of the padding copies its column's first row,
                    # and is never zeroed: B's padding is zero, and `mix`
                    # selects zero past the rows, so the number reaches no
                    # result.  Even an Inf or a NaN there could only reach
                    # its own element's row, whose data is bad already.
                    read = row if pitch == height else _index(b, 'add', b.op(
                        'select', INDEX, b.op('lt', BOOL, r, height,
                                              hint='in'), r, 0, hint='r'),
                        buffer.rows[0], 'r')
                    tokens.append(b.copy_async(
                        trip.buffers[id(buffer.tensor)], source,
                        dst_index=(trip.at(buffer, row, col),),
                        src_index=(_address(b, buffer.tensor, read, col),),
                        elems=1, threads=lanes))
            return tokens
        with b.for_(trip.lane, pitch * width, trip.group.threads,
                    hint='j', uniform=Uniformity.LANE) as loop:
            r = b.op('rem', INDEX, loop.induction, pitch, hint='r')
            row = _index(b, 'add', r, buffer.rows[0], 'r')
            col = _index(b, 'add', b.op('div', INDEX, loop.induction,
                                        pitch, hint='c'),
                         buffer.cols[0], 'c')
            # A cell of the padding reads the column's first row, and writes
            # a zero.
            inside = (None if pitch == height else
                      b.op('lt', BOOL, r, height, hint='in'))
            read = row if inside is None else _index(b, 'add', b.op(
                'select', INDEX, inside, r, 0, hint='r'), buffer.rows[0],
                'r')
            if buffer.tensor.is_dense():
                value = b.load(source, _address(b, buffer.tensor, read, col),
                               type_=trip.fp, hint='s')
            else:
                value = _sparse_read(b, self._context, self._tables, source,
                                     buffer.tensor,
                                     _address(b, buffer.tensor, read, col),
                                     trip.fp)
            if inside is not None:
                value = b.op('select', trip.fp, inside, value,
                             b.const(0.0, trip.fp), hint='s')
            b.store(trip.buffers[id(buffer.tensor)], value,
                    trip.at(buffer, row, col))
        return []

    @staticmethod
    def _pad(trip, buffer) -> None:
        """Zeros past the rows of every column of the warp's element, where
        an intermediate's buffer has a pitch (`element_group.Buffer`): what
        the matrix tiling's padded steps of K read, to multiply zeros -- of
        both TF32 halves, where the buffer holds them.  An input's are
        staged (`_stage`)."""
        b = trip.builder
        pad = buffer.pitch - buffer.height
        width = buffer.cols[1] - buffer.cols[0]
        target = trip.buffers[id(buffer.tensor)]
        with b.for_(trip.lane, pad * width, trip.group.threads, hint='z',
                    uniform=Uniformity.LANE) as loop:
            row = _index(b, 'add', b.op('rem', INDEX, loop.induction, pad,
                                        hint='r'), buffer.rows[1], 'r')
            col = _index(b, 'add', b.op('div', INDEX, loop.induction, pad,
                                        hint='c'), buffer.cols[0], 'c')
            zero = b.const(0.0, trip.fp)
            at = trip.at(buffer, row, col)
            b.store(target, zero, at)
            if buffer.halves:
                b.store(target, zero, _index(
                    b, 'add', at, buffer.half_offset(trip.group.elements),
                    'a'))

    def __str__(self) -> str:
        section = self._group.section
        return (f'multi-element section, {len(section.steps)} steps into '
                f'{", ".join(t.alias for t in section.outputs)}, '
                f'{self._group.elements} elements a block')

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The high-order tile (`Options.matrix_tile` `high`): one output of many
rows by an asynchronous matrix engine, its operands streamed (`TileRows`,
`tile_plan`); the group a kernel's block holds (`ElementGroup`); and `lower`,
which gives each step of a section its lowering."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from tensorforge.common.basic_types import Datatype
from tensorforge.plan import terms
from tensorforge.plan.element_group.engines import (
    ASYNC_N, DRAINED_SPLITS, MMA_WARPS, OPERATOR_WARPS, PART_UNITS,
    PRODUCER_SLOTS, PRODUCER_WARPS, RING_CHUNK, RING_SLOTS, SPLIT_ROWS,
    TCGEN05_ROWS, WARPGROUP_WARPS, async_plan, async_staging, block_rows,
    _halved, matrix_enabled, matrix_shape, nonzero_terms, _pitched,
    roles_asked, _round, split_of, _staged, step_refusal, tf32_operands)
from tensorforge.plan.element_group.lanes import (
    Lanes, blocked_output, _blocks_refusal)
from tensorforge.plan.element_group.model import (
    ASYNC_LOWERINGS, BF16X6_2, BF16X6_BLOCK, DEFAULT_ELEMENTS, ELEMENTS,
    MATRIX_LOWERINGS, MIN_ELEMENTS, POINTER_BYTES, SPLIT_PARTS, WARP_LANES,
    Buffer, GroupSection, Kind, Role, Stage, Step, accuracy_asked,
    slot_signature)
from tensorforge.plan.element_group.reading import LOWERING
from tensorforge.plan.element_group.slots import FFMA_SPLITS, SplitChoice


@dataclass(frozen=True)
class ElementGroup:
    """How a section takes the multi-element layout: E elements a block,
    one warp each, and the section as it runs (`GroupSection`, each step
    with its lowering) -- or, in the lanes form (`lanes`, a `Lanes`), E
    elements on the lanes of a warp and `lanes.warps` warps that all take
    them, each a share of the output; in its slot form (`Lanes.mapping`)
    each of the `lanes.warps` warps takes elements of its own, E all of
    them, several lanes an element."""

    elements: int
    section: GroupSection
    shared_bytes: int
    lanes: Optional['Lanes'] = None
    #: Why the section did not take the high-order tile the options asked
    #: for (`tile_plan`), for the kernel's comment (`tile_notes`); '' where
    #: it did or nobody asked.
    tile_note: str = ''
    #: The form `Options.multi_element` `auto` took the section in where a
    #: row of `FORM_CHOICES` named the tile, and why (`auto_plan`), for the
    #: kernel's comment; '' elsewhere.
    form_note: str = ''
    #: Why the lanes take none of the section by rows though there is a part
    #: for it (`planned`), for the kernel's comment (`row_notes`); ''
    #: elsewhere.
    row_note: str = ''

    @property
    def threads(self) -> int:
        """A warp's lanes: `WARP_LANES`, or in the lanes form the group's
        elements, a lane each (`lane_elements`) -- in its slot form the
        warp its lead wraps over (`SlotMapping.width`)."""
        if self.lanes is not None and self.lanes.mapping is not None:
            return self.lanes.mapping.width
        return self.elements if self.lanes is not None else WARP_LANES

    @property
    def producers(self) -> int:
        """The block's producer warps: one where the section's inputs come
        through a ring (`GroupSection.ring`), behind the element warps -- a
        warpgroup where it gives its registers to them, as `setmaxnreg`
        moves a warpgroup's (`GroupSection.registers`).  In the high-order
        tile's own layout on wgmma (`rowless`) every warp of the block: none
        is an element's, and each takes the group's trips as a producer's
        does (the batch loop's `producer_rows`)."""
        if rowless(self.section):
            return self.warps
        if self.section.roles:
            # The operator producer's warp and the mma role's warpgroup
            # behind the element warps (`roles_refusal`).
            return OPERATOR_WARPS + MMA_WARPS
        if not self.section.ring:
            return 0
        return WARPGROUP_WARPS if self.section.registers else PRODUCER_WARPS

    @property
    def warps(self) -> int:
        """The block's warps: one an element and the producer's, or the lanes
        form's shares -- in the high-order tile's layout on wgmma its
        consumer warpgroups and the producer's warps (`tile_warps`)."""
        if self.lanes is not None:
            return self.lanes.warps
        if rowless(self.section):
            return tile_warps(self.section.tile)
        return self.elements + self.producers

    @property
    def rows(self) -> int:
        """The block's rows that are an element's own, the batch loop's
        (`BatchLoop`'s `element_rows`): a warp an element, the producer's
        rows past them -- none in the high-order tile's layout on wgmma,
        whose rows are the engine's (`rowless`)."""
        return 0 if rowless(self.section) else self.elements


def _async_engine(step: Step, context, engine: Optional[str],
                  wide: bool = False) -> Optional[str]:
    """The asynchronous matrix engine an F32 operator step takes on the
    context's target, or None: where the choice is the target's
    (`Options.matrix_engine` `auto`, unless `engine` holds it), wgmma on
    sm_90a and tcgen05 on sm_100a (`Target.wgmma`, `Target.tcgen05`).  An
    instruction's N is at most `ASYNC_N`, so the step's rows are; and
    tcgen05's rows hold a group's columns of the step, so that the
    smallest group, `MIN_ELEMENTS` of them, has to fit `TCGEN05_ROWS`.
    The group's own size is the fill rule's (`engine_elements`).  `wide`:
    the high-order tile's, whose tcgen05 products split a step wider than
    an instruction (`multi_element.TCGEN05_N_MAX`) -- N to what tensor
    memory holds beside A's two slots (`tile_tmem`)."""
    choice = engine or context.get_user_options().matrix_engine
    if choice != 'auto':
        return None
    target = context.target
    if wide and step.rows[1] - step.rows[0] > ASYNC_N:
        # The high-order tile's: on wgmma its passes over N (`tile_passes`),
        # on tcgen05 its products cut at 256 where tensor memory holds D.
        return _wide_engine(step, target)
    if step.rows[1] - step.rows[0] > ASYNC_N:
        return None
    if target.wgmma():
        return 'wgmma'
    width = step.cols[1] - step.cols[0]
    if target.tcgen05() and MIN_ELEMENTS * width <= TCGEN05_ROWS:
        return 'tcgen05'
    return None


def _wide_engine(step: Step, target) -> Optional[str]:
    """The asynchronous engine a step wider than an instruction's N takes
    in the high-order tile (`_async_engine`'s `wide`): wgmma, its passes
    over N; tcgen05 where its group's columns fit the lanes and tensor
    memory holds D beside A's two slots (`tile_tmem`)."""
    if target.wgmma():
        # Its passes over N (`tile_passes`).
        return 'wgmma'
    width = step.cols[1] - step.cols[0]
    rows = -(-(step.rows[1] - step.rows[0]) // 16) * 16
    if (target.tcgen05() and MIN_ELEMENTS * width <= TCGEN05_ROWS
            and tile_tmem(rows, len(step.products)) is not None):
        return 'tcgen05'
    return None


def _lowering(step: Step, dtype, context, sm: int, matrix: bool,
              engine: Optional[str] = None, wide: bool = False) -> str:
    """A step's lowering on the context's target: an operator step on the
    matrix engines where they are on (`matrix`, `matrix_enabled`) and the
    target has them (sm_80 on) and its products share the step's columns --
    an element's rows, which the tiling takes whole -- its kind's FMA form
    elsewhere.  F32 goes to the target's asynchronous engine where it has
    one and the step fits it (`_async_engine`), to mma_sync elsewhere and
    where `engine` holds it there."""
    if step.kind is not Kind.OPERATOR:
        return LOWERING[step.kind]
    if (not matrix or not matrix_enabled(context) or sm < 80
            or any(p.cols != step.cols for p in step.products)):
        return LOWERING[step.kind]
    if dtype is not Datatype.F32:
        return 'dmma'
    return _async_engine(step, context, engine, wide) or 'mma_sync'


def lower(section: GroupSection, context, matrix: bool = True,
          split: bool = False, lanes: bool = False,
          engine: Optional[str] = None, streamed: bool = False,
          double: bool = True, ring: int = 0,
          registers: int = 0, halves: int = 0,
          prepared: bool = False, star: str = '',
          output: str = 'red', roles: str = '',
          tile: Optional['TileRows'] = None,
          wide: bool = False, form: str = '3xtf32',
          restart: int = 0) -> GroupSection:
    """The section with each step's lowering for the context's target --
    the FMA forms only, where `matrix` is off; the lanes form's `lane` for
    every step, where `lanes` is on -- and the stages those lowerings read,
    B in TF32 halves where `split` asks -- an asynchronous step's in the
    split `form`, the high-order tile's (`TileRows.split`, and `6xbf16/2`'s
    `restart`) -- B streamed
    through a ring where `streamed` does, the inputs a trip ahead in a
    second stage where the options take them there (`second_stages`) and
    `double` does not decline it, and A in TF32 halves in as many as
    `halves` of the buffers that can hold it so (`_halved`).  An `fma` step
    reads only its operators' nonzeros (`nonzero_terms`) where they carry
    their numbers and `Options.skip_known_zeros` is on, as the per-element
    products do.
    `engine` holds F32 to mma_sync where it says so (`_lowering`).  `ring`
    slots of a ring a producer warp fills the inputs through, in place of
    the second stage, where the section takes one (`producer_refusal`).
    `prepared`: an asynchronous step's B halves prepared at generation
    where its operators carry their numbers (`Stage.prepared`), streamed
    through the prepared ring of the options' slots and rows where
    `streamed` asks.  `star` `engine`: the star step folded into each
    asynchronous step that can take it (`fuse`).  `output` `bulk` or `box`:
    D added into the output by bulk reductions where a matrix step can
    (`output_refusal`).  `roles` `three`: the block in the three roles
    where the section takes them (`roles_refusal`).  `tile`: the high-order
    tile's rows (`TileRows`, `tile_plan`, which checks the section takes
    it) -- on tcgen05 in the three roles, on wgmma in its own layout with
    the inputs through a producer's ring of `ring` slots (`rowless`).
    The matrix tiling is NVIDIA's: elsewhere every step takes an FMA form,
    as below sm_80."""
    from tensorforge.common.target import sm_of
    sm = (sm_of(context)
          if getattr(context.target.hw, 'vendor', None) == 'nvidia' else 0)
    sparse = context.get_user_options().skip_known_zeros
    steps = []
    for s in section.steps:
        lowering = ('lane' if lanes
                    else _lowering(s, section.dtype, context, sm, matrix,
                                   engine, wide))
        steps.append(dataclasses.replace(
            s, lowering=lowering,
            terms=nonzero_terms(s) if sparse and lowering == 'fma'
            else None))
    if any(s.lowering in MATRIX_LOWERINGS for s in steps):
        # The matrix tiling's mixing steps block-wide, a thread a row of A.
        steps = [dataclasses.replace(s, lowering='mix')
                 if _mixes(s, section) else s for s in steps]
    staged = _staged(dataclasses.replace(section, steps=tuple(steps)), sm,
                     split, sparse, streamed=streamed, prepared=prepared,
                     form=form, restart=restart)
    if star == 'engine':
        staged = fuse(staged, wide)
    if output in ('bulk', 'box'):
        staged = dataclasses.replace(staged, steps=tuple(
            dataclasses.replace(s, output=output)
            if output_refusal(staged, s, context) is None else s
            for s in staged.steps))
    if any(st.prepared and st.streamed for st in staged.stages):
        options = context.get_user_options()
        staged = dataclasses.replace(
            staged, ring_slots=int(options.matrix_ring_slots),
            ring_rows=int(options.matrix_ring_rows))
        staged = _held(staged, context)
    pitched = _pitched(staged)
    if tile is not None and not lanes:
        tiled = dataclasses.replace(pitched, tile=tile, doubled=0)
        return _held(dataclasses.replace(_bulk_pitched(tiled),
                                         ring=int(ring or 1)), context)
    if roles and not lanes:
        roled = dataclasses.replace(pitched, roles=roles, doubled=0)
        if roles_refusal(roled, context) is None:
            return _held(roled, context)
    if ring and not lanes:
        ringed = _bulk_pitched(pitched)
        if producer_refusal(ringed, context) is None:
            return dataclasses.replace(
                ringed, ring=int(ring), doubled=0,
                registers=int(registers)
                if context.target.register_budgets() else 0)
    return _halved(dataclasses.replace(
        pitched, doubled=second_stages(staged, context)
        if double and not lanes else 0), halves)


def roles_refusal(section: GroupSection, context) -> Optional[str]:
    """Why the section cannot run in the three roles (`Options.
    matrix_roles`), or None where it can: one asynchronous step, on
    tcgen05 so far, with the star step folded into it (`matrix_star`
    `engine`) -- the element warps compute A into its ring -- and B
    streamed prepared through the operator ring (`matrix_ring`
    `prepared`), which the operator role fills; D added a cell at a time
    by the mma role, not by bulk reductions."""
    if roles_asked(context) == 'off':
        return 'the option is off'
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return f'{len(steps)} asynchronous steps; the roles take one'
    step = steps[0]
    if step.lowering != 'tcgen05':
        return (f'the step is {step.lowering}\'s; three roles are tcgen05\'s '
                f'(sm_100a) so far')
    if not folded(section, step):
        return ('the star step is not folded into the operator step '
                '(`matrix_star` `engine`): the element warps compute A '
                'into its ring')
    others = sorted({s.lowering for s in section.steps
                     if s.lowering not in ASYNC_LOWERINGS + ('fused',)})
    if others:
        return (f'steps of {", ".join(others)} beside the asynchronous one; '
                f'the roles take its folded star and it alone')
    if not all(st.prepared and st.streamed
               for st in _step_stages(section, step)):
        return ('B does not stream prepared (`matrix_ring` `prepared`): the '
                'operator role fills that ring')
    if step.output:
        return ('D is added by bulk reductions; the mma role adds it a cell '
                'at a time')
    return None


@dataclass(frozen=True)
class TileRows:
    """The high-order tile's rows (`Options.matrix_tile` `high`): the
    group's rows -- an element's quantities, element after element -- on
    the engine's rows densely, `per` whole elements a tile of `m` rows,
    `tiles` tiles, a tile's rows past its elements padding.  Row `r` of
    tile `t` is the group's row `used * t + r`: element `per * t + r //
    width`, quantity `r % width` -- an element's rows crossing warps where
    they fall so, each row the mixing's and the epilogue's own.

    On wgmma a tile is a consumer warpgroup's m64 (`Options.
    matrix_consumers` of them), and the block its own layout (`rowless`):
    the consumer warpgroups, each a role of its own, and the producer's
    warps behind them (`tile_warps`), no warp an element's.  On tcgen05 the
    one M of 128 rows, tensor memory's lanes, in the three roles
    (`GroupSection.roles`), `per` elements as many as hold."""

    engine: str
    #: An element's rows: the step's columns, its quantities.
    width: int
    per: int
    tiles: int
    #: What of B a block streams and multiplies (`Options.matrix_spans`,
    #: `tile_chunks`): `kept` spans, or `dense` whole widths.
    spans: str = 'kept'
    #: How the blocks of K are walked (`Options.matrix_groups`,
    #: `tile_groups`): one `loop` whose body dispatches on a block's width,
    #: each product of a block then of that width (`tile_chunks`), or
    #: `unrolled`.
    groups: str = 'unrolled'
    #: tcgen05's: the star role's bands of four warps, each covering
    #: tensor memory's 128 lanes, the blocks of A taken in turn; and D's
    #: slots in tensor memory, two where they fit beside A's ring
    #: (`TMEM_BUDGET`), the epilogue of a trip under the next one's products.
    bands: int = 0
    dslots: int = 1
    #: How the blocks take their tiles (`Options.tile_schedule`): `static`,
    #: or `clc` / `auto` where the target has cluster launch control --
    #: the input warp's lane 0 claims the next tile with try_cancel and
    #: hands it to every warp through a ring (`batch_loop.TileSchedule`).
    schedule: str = 'static'
    #: tcgen05's: the slots of A's ring in tensor memory (`STAR_SLOTS`'s
    #: four where they fit beside D, two at o12: `tile_tmem`) that the
    #: bands own alike -- three of the four at three bands.
    aslots: int = 4
    #: wgmma's passes over N (`Options.matrix_passes`, `tile_passes`): D a
    #: pass's rows at a time, every block's A computed again a pass.
    passes: int = 1
    #: I, the group operand the folded star step reads (`chunked_input`),
    #: in chunks of `chunk` rows of K, every element's a slot of a ring of
    #: `cslots` of its own (`Options.matrix_input_chunks`), streamed in the
    #: order the blocks of K read them, again a pass (`tile_input_rounds`);
    #: 0 where the input ring's slot holds I whole beside the trip's star
    #: matrices.
    chunk: int = 0
    cslots: int = 0
    #: How far apart the elements' chunks lie in a slot (`Options.
    #: matrix_input_stride`, `chunk_floats`): rows of K times I's columns
    #: (`packed`), or rounded up to an odd number of sixteen bytes (`odd`).
    stride: str = 'packed'
    #: How the epilogue adds D into the output (`tile_output`,
    #: `Options.matrix_output`): `red`, or on tcgen05 `bulk` or `box`.
    output: str = 'red'
    #: tcgen05's: which thread of the mma warp issues (`Options.
    #: matrix_issue`, `tile_issue`): the warp's first lane, each wait,
    #: product and commit under its predicate (`thread`), or the lane
    #: `elect.sync` picks, the trip in one branch of its own (`elect`).
    issue: str = 'thread'
    #: tcgen05's group loop: where its tables are (`Options.tile_tables`,
    #: `tile_tables`), global memory (`device`) or constant memory.
    tables: str = 'device'
    #: tcgen05's: how B's ring is numbered (`Options.matrix_slots`,
    #: `tile_slots`): its chunks' rounds counted over the trips (`round`), or
    #: by the trip as A's ring is, block `j` slot `j % slots` every trip, the
    #: group loop's body written out a slot of the rings' depth at a time.
    slots: str = 'round'
    #: Which lane of the input warp (tcgen05) or the producer's first warp
    #: (wgmma) issues the bulk copies of I (`Options.matrix_input_issue`,
    #: `tile_input_issue`): each element's lane its own (`lane`), or the
    #: lane `elect.sync` picks, every element's (`elect`); or, I in chunks,
    #: every lane its share of 16-byte asynchronous copies (`lanes`).
    inputs: str = 'lane'
    #: Where the elected lane's copies of I's chunks take the elements'
    #: pointers from (`Options.matrix_input_pointers`, `tile_input_pointers`):
    #: every lane loads them again each round (`round`), or each element's
    #: lane loads its own once a trip into a table in shared memory that
    #: every round reads (`trip`).
    pointers: str = 'round'
    #: Whether the input warp (tcgen05) or the producer (wgmma) asks L2 for
    #: the next trip's I a trip ahead (`Options.matrix_input_ahead`,
    #: `tile_input_ahead`): `off` or `l2`.
    ahead: str = 'off'
    #: tcgen05's: A's ring and B's (`two`), or one ring for both, B's of
    #: A's slots, a wait and a commit a block (`one`; `Options.
    #: matrix_handoffs`, `tile_handoffs`).
    handoffs: str = 'two'
    #: tcgen05's: how the mma warp waits for a slot (`Options.matrix_wait`):
    #: `try_wait` again (`try`), with a suspend-time hint (`suspend`), or
    #: `test_wait` in a spin (`test`).
    wait: str = 'try'
    #: How the products split F32 (`Options.matrix_split`, `tile_split`,
    #: `SPLITS`): `3xtf32`, or `6xbf16` -- A's three BF16 terms a block of
    #: 16 rows of K into tensor memory or shared memory, B's prepared so,
    #: the six products into D (`BF16X6_PLAN`) -- or `6xbf16/2`, the
    #: leading (0,0) into D big apart (`bf16x6_2_plan`).
    split: str = '3xtf32'
    #: `6xbf16/2`'s: the blocks of K D big lives between two drains
    #: (`Options.matrix_split_restart`, `tile_restart`), 0 for all of K;
    #: 1 for `6xbf16/block`, 0 for the other splits.
    restart: int = 0
    #: `6xbf16/block`'s: how D goes to the epilogue that drains it every
    #: block (`Options.matrix_drain`, `tile_drain`): `halves` -- two halves
    #: of N, an mbarrier pair each -- or `whole`; empty for the other
    #: splits.
    drain: str = ''

    @property
    def granule(self) -> int:
        """The rows of N a span is made of: the engine's N, a multiple of
        8 on wgmma and of 16 on tcgen05 at its M of 128 -- whose D column
        a span starts at, too."""
        return 16 if self.engine == 'tcgen05' else 8

    @property
    def descending(self) -> bool:
        """Whether B's pieces lay their tiles of N last first, each span
        running to its stage's last row (`tile_chunks`): on wgmma, so that
        every span's products start at the accumulators' first register --
        D's fragment gives a register the same column whatever N, but
        ptxas serializes the wgmmas of a chain whose accumulators start
        elsewhere (C7511).  On tcgen05 a span starts at its own column of
        tensor memory instead (`d_column`)."""
        return self.engine == 'wgmma'

    @property
    def m(self) -> int:
        """A tile's rows: the engine's M."""
        return TCGEN05_ROWS if self.engine == 'tcgen05' else 64

    @property
    def elements(self) -> int:
        return self.per * self.tiles

    @property
    def used(self) -> int:
        """A tile's rows its elements take."""
        return self.per * self.width

    def place(self, element: int, quantity: int) -> Tuple[int, int]:
        """`(tile, row)` of the group's element `element`, quantity
        `quantity`."""
        return element // self.per, (element % self.per) * self.width \
            + quantity


#: The producer's warps of the high-order tile on wgmma (`rowless`): the
#: first stages the trip's inputs into the input ring, a bulk copy a column
#: of an element a lane (`compute.multi_element`'s `_produce`), the second
#: fills the prepared operator ring.
TILE_PRODUCER_WARPS = 2


#: The rows of K a chunk of I takes where the options leave it to the tile
#: (`Options.matrix_input_chunks` `auto`): four blocks of K, as the
#: hand-written kernels stream it -- on tcgen05, and on wgmma where I whole
#: keeps fewer elements a trip (`tile_plan`).
TILE_CHUNK = 32

#: The slots of the ring I's chunks stream through (`TileRows.cslots`): two,
#: as the hand-written kernels' (ISTAGES).
TILE_CHUNK_SLOTS = 2


def star_operand(section: GroupSection) -> Optional[Buffer]:
    """The group operand the tile's folded star step reads (I of the
    volume), or None where the section has no such step."""
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return None
    mixes = star_mixes(section, steps[0])
    if not mixes:
        return None
    return section.buffer(mixes[0].products[0].first.tensor)


def chunked_input(section: GroupSection) -> Optional[Buffer]:
    """The input the high-order tile streams in chunks (`TileRows.chunk`),
    or None where the input ring holds every input whole."""
    if section.tile is None or not section.tile.chunk:
        return None
    return star_operand(section)


def chunks_asked(context) -> int:
    """The rows of K the options ask a chunk of I to take (`Options.
    matrix_input_chunks`): 0 for `auto`, `INPUT_CHUNKS_WHOLE` for `whole`,
    else the rows."""
    from tensorforge.common.options import parse_matrix_input_chunks
    return parse_matrix_input_chunks(getattr(
        context.get_user_options(), 'matrix_input_chunks', 0) or 0)


def input_chunk(section: GroupSection, context) -> int:
    """The rows of K a chunk of I takes in the tile of the lowered
    `section` (`TileRows.chunk`) where it takes chunks: the options'
    (`Options.matrix_input_chunks`), or `TILE_CHUNK` where I has more rows
    than that -- 0, I whole, where the options say so, where a bulk copy
    cannot take a column of it (`_bulk_source`), or where its rows do not
    start where the products' contraction does, which the blocks of K count
    from.  On wgmma `auto` takes them only where I whole keeps fewer
    elements a trip (`tile_plan`)."""
    from tensorforge.common.options import (INPUT_CHUNKS_WHOLE,
                                            parse_matrix_input_chunks)
    asked = parse_matrix_input_chunks(getattr(
        context.get_user_options(), 'matrix_input_chunks', 0) or 0)
    if asked == INPUT_CHUNKS_WHOLE:
        return 0
    buffer = star_operand(section)
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if buffer is None or not _bulk_source(buffer):
        return 0
    if steps[0].products[0].depth[0] != buffer.rows[0]:
        return 0
    if not asked and buffer.height <= TILE_CHUNK:
        return 0
    return asked or TILE_CHUNK


def input_stride_asked(context) -> str:
    """How far apart the options ask the elements' chunks of I to lie in a
    slot (`Options.matrix_input_stride`): `auto`, `packed` or `odd`."""
    return getattr(context.get_user_options(), 'matrix_input_stride',
                   'auto')


def tile_input_stride(chunk: int, context) -> str:
    """How far apart the tile's elements' chunks of I lie in a slot
    (`TileRows.stride`): as the options ask where I streams in chunks of
    `chunk` rows of K, `odd` for `auto` -- which a GB200 measured ahead of
    `packed` at every order, with the elected lane's copies 0.978, 0.906
    and 0.985 of its time at o8, o10 and o12, with every lane's 0.926 at o8
    (J7, Horizon 115998), and a GH200 at o10 and o12 with I in chunks,
    0.987 and 0.978, at o8 1.012, the bank conflicts gone there too, where
    wgmma's `auto` keeps I whole (Vista 1187910) -- `packed` where I is
    whole (`chunk` 0)."""
    if not chunk:
        return 'packed'
    asked = input_stride_asked(context)
    return 'odd' if asked == 'auto' else asked


def chunk_floats(tile: 'TileRows', width: int, size: int) -> int:
    """The elements an element's chunk of I takes in a slot of the tile's
    ring of them (`_InputChunks.per_element`): its rows of K times I's
    `width` columns -- `odd`, rounded up to an odd number of sixteen bytes
    of elements of `size` bytes, so that a warp's 16-byte reads of several
    elements' chunks fall on distinct banks."""
    floats = tile.chunk * width
    if tile.stride != 'odd':
        return floats
    unit = 16 // size
    units = -(-floats // unit)
    return (units + 1 - units % 2) * unit


def input_chunks(buffer: Buffer, rows: int) -> Tuple[Tuple[int, int], ...]:
    """I's chunks of `rows` rows of K (`TileRows.chunk`): `(lo, hi)` rows
    of the box each, the last as many as remain."""
    return tuple((lo, min(lo + rows, buffer.rows[1]))
                 for lo in range(buffer.rows[0], buffer.rows[1], rows))


def tile_input_rounds(section: GroupSection, step: Step) -> Tuple[int, ...]:
    """The chunks of I a trip streams, in the order the tile's blocks of K
    read them (`TileRows.chunk`): every chunk in turn; with wgmma's passes
    over N, each pass's again -- those of its blocks (`tile_pass_chunks`),
    a block whose B has no entry in the pass reading none."""
    tile = section.tile
    rows = block_rows(section)
    per = tile.chunk // rows
    chunks = tile_chunks(section, step)
    out: List[int] = []
    for first, count in tile_pass_chunks(section, step):
        seen: List[int] = []
        for chunk in chunks[first:first + count]:
            h = chunk[0][1] // rows // per
            if h not in seen:
                seen.append(h)
        out += seen
    return tuple(out)


def tile_input_reads(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int, bool, bool], ...]:
    """For each of the tile's chunks of B in turn (`tile_chunks`, a block
    of K of a pass each): the chunk of I its block reads, that chunk's
    round in the trip (`tile_input_rounds`), and whether the block is the
    pass's first and its last to read it -- the pass's blocks in the order
    of K, a chunk's consecutive."""
    rows = block_rows(section)
    per = section.tile.chunk // rows
    chunks = tile_chunks(section, step)
    out: List[Tuple[int, int, bool, bool]] = []
    at = 0
    for first, count in tile_pass_chunks(section, step):
        hs = [chunks[j][0][1] // rows // per
              for j in range(first, first + count)]
        if hs != sorted(hs):
            raise ValueError(f'{step.dest.alias}: a pass\'s blocks of K out '
                             f'of order')
        order = sorted(set(hs))
        for i, h in enumerate(hs):
            out.append((h, at + order.index(h), i == 0 or hs[i - 1] != h,
                        i + 1 == len(hs) or hs[i + 1] != h))
        at += len(order)
    return tuple(out)


def tile_asked(context) -> str:
    """The tile the options ask for (`Options.matrix_tile`)."""
    return getattr(context.get_user_options(), 'matrix_tile', 'off')


def split_asked(context) -> str:
    """How the options ask the tile to split F32 (`Options.matrix_split`):
    `auto`, `3xtf32`, `6xbf16`, `6xbf16/2` or `6xbf16/block` -- an old
    spelling the options were given as such, not parsed, refused as the
    parser refuses it (`options.refuse_renamed_split`)."""
    from tensorforge.common.options import refuse_renamed_split
    asked = getattr(context.get_user_options(), 'matrix_split', '3xtf32')
    refuse_renamed_split(asked)
    return asked


def split_chosen(context) -> bool:
    """Whether the options choose the tile's split themselves
    (`Options.matrix_split` asked for, or set apart from its default
    `3xtf32`), and not `auto` -- where they do not, the accuracy class
    asked for chooses it (`accuracy_split`)."""
    asked = split_asked(context)
    if asked == 'auto':
        return False
    getter = getattr(context, 'get_asked_options', None)
    return asked != '3xtf32' or (getter is not None
                                 and 'matrix_split' in getter().asked())


def ffma_split(section: GroupSection, context) -> Optional['SplitChoice']:
    """The first row of `FFMA_SPLITS` that names `section` on the context's
    target -- its signature, its element type, the target's architecture
    among the row's -- or None."""
    arch = str(getattr(context.target.hw, 'model', ''))
    signature = slot_signature(section)
    for entry in FFMA_SPLITS:
        if (entry.signature == signature and section.dtype in entry.dtypes
                and any(arch.startswith(a) for a in entry.archs)):
            return entry
    return None


def bf16x6_2_fits(section: GroupSection) -> bool:
    """Whether `6xbf16/2`'s D, D big and A's two slots fit tcgen05's tensor
    memory for `section` (`tile_tmem`): o4 to o8 at the volume, not o10 or
    o12 -- its N and its products by `slot_signature`."""
    _, _, operators, rows, _ = slot_signature(section)
    return tile_tmem(-(-rows // 16) * 16, operators,
                     parts=SPLIT_PARTS[BF16X6_2], big=True) is not None


def accuracy_split(context, section: Optional[GroupSection] = None) -> str:
    """The tile's split as the accuracy class asked for (`Options.accuracy`)
    chooses it where the options do not (`split_chosen`): under `better`
    `6xbf16/2`, drained every block (`SPLIT_RESTART`) the better class
    (`plan.terms.ACCURACY`), on every target -- where it does not fit (GB200's
    tensor memory at o10 and o12, `bf16x6_2_fits`) the tile declines and
    FFMA's forms take the section; under `ffma` where `FFMA_SPLITS` names
    the section on the target, which none does; 3xTF32 elsewhere --
    `relaxed`'s, and the split `ffma`'s `auto` declines (`auto_plan`),
    `ffma-strict`'s taking no split at all.  `6xbf16/block` and the other
    restarts are the options' to ask for (`matrix_split`,
    `matrix_split_restart`): their error, as small, has a larger sign (the
    tz2 model's beta at o8: -4.8e-8 and, every two blocks, -6.4e-8, against
    -2.6e-8 drained every block)."""
    asked = accuracy_asked(context)
    if asked == 'better':
        return BF16X6_2
    if asked == 'ffma' and section is not None:
        entry = ffma_split(section, context)
        if entry is not None:
            return entry.split
    return '3xtf32'


def tile_split(context, section: Optional[GroupSection] = None) -> str:
    """The split the high-order tile takes (`TileRows.split`, `SPLITS`):
    as the options ask (`split_chosen`), else as the accuracy class asked
    for chooses (`accuracy_split`) -- 3xTF32 under `relaxed` and for
    `auto`."""
    if split_chosen(context):
        return split_asked(context)
    return accuracy_split(context, section)


#: `Options.matrix_split_restart`'s `auto`: D big drained every block, the
#: one restart of the better class (`plan.terms.ACCURACY`).  The tz2 model
#: puts its error furthest below FFMA's (0.49 and 0.37 of it at o6 and o8;
#: every two blocks 0.74 and 0.53) and its sign least: the error along the
#: result, beta, -2.6e-8 at o8 on SeisSol's bulk kernels, every two blocks
#: -6.4e-8, every three -1e-7, never -2.2e-7.  Every two blocks is the
#: faster at o8 on GB200 -- the tile at 1.02x the 3xTF32 tile's time
#: against 1.31x drained every block (J-bf2c, Horizon 133918) -- and
#: relaxed's class.
SPLIT_RESTART = 1


def tile_restart(context, split: str) -> int:
    """The blocks of K `6xbf16/2`'s D big lives between two drains
    (`TileRows.restart`): as the options ask (`Options.
    matrix_split_restart`), `SPLIT_RESTART` for `auto`; 1 for
    `6xbf16/block`, whose D is drained every block whatever the option
    asks -- the restart is the split's (`BF16X6_BLOCK_PLAN`); 0 for the
    other splits, which have no D big."""
    if split == BF16X6_BLOCK:
        return 1
    if split != BF16X6_2:
        return 0
    asked = getattr(context.get_user_options(), 'matrix_split_restart',
                    'auto')
    return SPLIT_RESTART if asked == 'auto' else int(asked)


def tile_drain(context, split: str) -> str:
    """How `6xbf16/block` hands D to the epilogue that drains it every
    block (`TileRows.drain`): as the options ask (`Options.matrix_drain`),
    `halves` for `auto` -- the epilogue draining one half of N while the
    mma warp's products fill the other; empty for the other splits."""
    if split != BF16X6_BLOCK:
        return ''
    asked = getattr(context.get_user_options(), 'matrix_drain', 'auto')
    return 'halves' if asked == 'auto' else asked


def drain_halves(tile_n: int, drain: str) -> Tuple[Tuple[int, int, int],
                                                   ...]:
    """`6xbf16/block`'s parts of D's `tile_n` columns on tcgen05
    (`TileRows.drain`), each `(first, end, slot)` -- `slot` the drains'
    ring's (`multi_element._tile_tcgen05`): `halves` two, the first half of
    N rounded up to 16 columns, a slot each; `whole` one slot, D in parts
    of at most an instruction's N (256: o12's 368 columns in 256 and 112).
    A block's products go into each part apart, the first of them in a
    part writing it from nothing."""
    widest = 256   # tcgen05's N at most (`multi_element.TCGEN05_N_MAX`)
    if drain == 'halves':
        half = -(-tile_n // 32) * 16
        if half > widest:
            raise ValueError(f'a half of {half} columns, past an '
                             f'instruction\'s N')
        return ((0, half, 0), (half, tile_n, 1))
    return tuple((c, min(tile_n, c + widest), 0)
                 for c in range(0, tile_n, widest))


def spans_asked(context) -> str:
    """What of B the options ask the tile to stream (`Options.
    matrix_spans`): whole widths wherever known zeros are not skipped
    (`Options.skip_known_zeros`), as `kept_tiles` keeps every tile then."""
    options = context.get_user_options()
    if not getattr(options, 'skip_known_zeros', True):
        return 'dense'
    return getattr(options, 'matrix_spans', 'kept')


def schedule_asked(context) -> str:
    """How the options ask the tile's blocks to take their tiles
    (`Options.tile_schedule`)."""
    return getattr(context.get_user_options(), 'tile_schedule', 'static')


def tile_schedule(engine: str, context) -> str:
    """The schedule the tile takes: the options' where the target has
    cluster launch control (`Target.launch_control`: sm_100 on, so tcgen05's
    tile, whose input warp claims), else `static`."""
    asked = schedule_asked(context)
    if asked == 'static' or engine != 'tcgen05' \
            or not context.target.launch_control():
        return 'static'
    return asked


#: The registers a wgmma consumer thread gives D in the high-order tile
#: (`tile_passes`): N / 2 of them a pass -- o10's 224 rows 112, o12's 368
#: two passes of 92.
TILE_ACCUMULATORS = 128


def tile_passes(engine: str, rows: int, context, sets: int = 1,
                least: int = 1) -> int:
    """The tile's passes over a step's `rows` rows of N: the options'
    (`Options.matrix_passes`), or the fewest whose D a wgmma consumer
    thread holds in `TILE_ACCUMULATORS` registers -- `sets` sets of them,
    `6xbf16/2`'s three: D, D big and D big's total (o6 one pass, o8 two,
    o10 three, o12 five) -- each pass at most an instruction's 256 rows,
    and `least` of them (`BF16X6_TWO_PASS_ROWS`); one on tcgen05, whose D
    is tensor memory's."""
    asked = int(getattr(context.get_user_options(), 'matrix_passes', 0) or 0)
    if engine != 'wgmma':
        return 1
    if asked:
        return asked
    n = -(-rows // 8) * 8
    return max(-(-sets * n // (2 * TILE_ACCUMULATORS)), -(-n // ASYNC_N),
               least)


#: The rows of N past which wgmma's tile in `6xbf16` takes two passes at
#: least (`tile_passes`): a pass's D half the registers, room for a second
#: consumer warpgroup.  A GH200 ran the volume at o10 -- 220 rows -- in two
#: passes at 29.50 ns an element against one pass's 36.21, one warpgroup of
#: seven elements at 255 registers: 1.254 and 1.540 of the 3xTF32 tile's
#: time (J-bf2d, Vista 1219569).  o8's 120 rows keep one pass, unmeasured;
#: o12 takes two already.
BF16X6_TWO_PASS_ROWS = 128


def tile_pass_bounds(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int], ...]:
    """The tile's passes over N (`TileRows.passes`): `(lo, hi)` rows of the
    step's stages each, in the engine's granules, as even as they allow."""
    tile = section.tile
    width = _step_stages(section, step)[0].width
    passes = tile.passes if tile is not None else 1
    granule = tile.granule if tile is not None else 8
    units = -(-width // granule)
    return tuple((min(width, units * p // passes * granule),
                  min(width, units * (p + 1) // passes * granule))
                 for p in range(passes))


def groups_asked(context) -> str:
    """How the options ask the tile to walk its groups (`Options.
    matrix_groups`): `auto`, `loop` or `unrolled`."""
    return getattr(context.get_user_options(), 'matrix_groups', 'unrolled')


def issue_asked(context) -> str:
    """Which thread of the mma warp the options ask to issue (`Options.
    matrix_issue`): `auto`, `thread` or `elect`."""
    return getattr(context.get_user_options(), 'matrix_issue', 'auto')


def tile_issue(engine: str, context) -> str:
    """Which thread issues the tile's products on `engine` (`TileRows.
    issue`): as the options ask on tcgen05, whose products a thread issues,
    and for `auto` the lane elect.sync picks (J6b: with the tables in
    constant memory 0.95 to 1.02 of the first lane's time on a GB200); on
    wgmma the warpgroup's, `thread` as ever."""
    if engine != 'tcgen05':
        return 'thread'
    asked = issue_asked(context)
    return 'elect' if asked == 'auto' else asked


def slots_asked(context) -> str:
    """How the options ask the tile to number B's ring (`Options.
    matrix_slots`): `round` or `trip`."""
    return getattr(context.get_user_options(), 'matrix_slots', 'round')


def tile_slots(engine: str, context) -> str:
    """How the tile on `engine` numbers B's ring (`TileRows.slots`): as
    the options ask on tcgen05, `round` on wgmma, whose passes walk B's
    chunks again."""
    return slots_asked(context) if engine == 'tcgen05' else 'round'


def input_issue_asked(context) -> str:
    """Which lane the options ask to issue the tile's bulk copies of I
    (`Options.matrix_input_issue`): `auto`, `lane` or `elect`."""
    return getattr(context.get_user_options(), 'matrix_input_issue', 'auto')


def tile_input_issue(engine: str, context, chunk: Optional[int] = None
                     ) -> str:
    """Which lane issues the tile's bulk copies of I on `engine`
    (`TileRows.inputs`): as the options ask, on both engines -- tcgen05's
    input warp and wgmma's producer copy I alike -- every lane's 16-byte
    copies (`lanes`) where I streams in chunks (`chunk` rows of K a
    chunk), and where I is whole (`chunk` 0) the engine's own issue, as
    `auto`'s.  `auto`, on both engines the elected lane where I is
    whole: on tcgen05, which a GB200 measured faster than each element's
    lane (J5: o6 2.37 ns an element against 3.05), and on wgmma, which a
    GH200 measured ahead on SeisSol's premultiplied fluxes (below); where
    I streams in chunks on tcgen05 every lane's copies (J7, below), on
    wgmma each element's lane, which a GH200 measured ahead with I in
    chunks of 32 (J7, Vista 1187910: the elected lane's copies 1.088 to
    1.809 times its time at o8 to o12, every lane's 1.002 to 1.038)."""
    asked = input_issue_asked(context)
    if asked == 'lanes' and chunk == 0:
        # `lanes` declined where I is whole: the engine's own issue, as
        # `auto` takes it -- the elected lane, where on tcgen05 each
        # element's lane's copies ran 1.34x its time at o6 (J7, Horizon
        # 115998: 3.08 against 2.30 ns an element).
        asked = 'auto'
    if asked == 'auto' and engine == 'tcgen05' and chunk:
        # `auto` on tcgen05 where I streams in chunks: every lane's copies,
        # which a GB200 measured ahead of the elected lane's with the odd
        # stride (`tile_input_stride`), o8 4.43 against 5.25 ns an element,
        # o10 8.02 against 8.52, o12 25.50 against 26.37 (J7, Horizon
        # 115998) -- the pointers once a trip with the elected lane 24.96 at
        # o12, within what identical kernels moved there.
        return 'lanes'
    if asked == 'auto' and engine == 'wgmma' and chunk:
        # `auto` on wgmma where I streams in chunks: each element's lane,
        # as a GH200 measured it (J7, above).
        return 'lane'
    if asked == 'auto':
        # The elected lane where I is whole, on wgmma too: a GH200 measured
        # it ahead of each element's lane's copies on SeisSol's premultiplied
        # fluxes, I staged whole at o4 to o8 -- localFluxAll 4.8 % at o6 and
        # 2.1 % at o8, neighboringFlux 9.3, 20.7 and 2.7 % at o4, o6 and o8
        # (Vista 1189236) -- and behind on localFluxAll at o4 alone, 2.5 %,
        # where its written-out copies took 24 B of stack a thread and each
        # element's lane's none; there `auto` takes the slot form
        # (`FORM_CHOICES`).
        return 'elect'
    return asked


def input_pointers_asked(context) -> str:
    """Where the options ask the elected lane's copies of I's chunks to take
    the elements' pointers from (`Options.matrix_input_pointers`): `round`
    or `trip`."""
    return getattr(context.get_user_options(), 'matrix_input_pointers',
                   'round')


def tile_input_pointers(inputs: str, chunk: int, context) -> str:
    """Where the tile's copies of I take the elements' pointers from
    (`TileRows.pointers`): as the options ask where the elected lane copies
    I in chunks (`inputs` `elect`, `chunk` rows of K a chunk); `round`
    where each element's lane copies its own, its pointer in hand, and
    where I is whole, copied once a trip."""
    if inputs != 'elect' or not chunk:
        return 'round'
    return input_pointers_asked(context)


def input_ahead_asked(context) -> str:
    """Whether the options ask the tile to reach for the next trip's I a
    trip ahead (`Options.matrix_input_ahead`): `off` or `l2`."""
    return getattr(context.get_user_options(), 'matrix_input_ahead', 'off')


def tile_input_ahead(schedule: str, context) -> str:
    """Whether the tile reaches for the next trip's I a trip ahead
    (`TileRows.ahead`): as the options ask where the blocks stride over the
    batch, `off` where they take their tiles by claims (`TileRows.schedule`)
    -- the next tile a claim's answer, not a stride on."""
    return input_ahead_asked(context) if schedule == 'static' else 'off'


def handoffs_asked(context) -> str:
    """How the options ask the tile to hand a block's operands over
    (`Options.matrix_handoffs`): `two` or `one`."""
    return getattr(context.get_user_options(), 'matrix_handoffs', 'two')


def tile_handoffs(engine: str, context) -> str:
    """How the tile on `engine` hands a block's operands over
    (`TileRows.handoffs`): as the options ask on tcgen05, `two` on wgmma,
    whose warpgroups each fill their own A."""
    return handoffs_asked(context) if engine == 'tcgen05' else 'two'


def wait_asked(context) -> str:
    """How the options ask the mma warp to wait (`Options.matrix_wait`)."""
    return getattr(context.get_user_options(), 'matrix_wait', 'try')


def tile_wait(engine: str, context) -> str:
    """How the mma warp on `engine` waits (`TileRows.wait`): as the
    options ask on tcgen05, `try` on wgmma."""
    return wait_asked(context) if engine == 'tcgen05' else 'try'


def tile_depth(section: GroupSection) -> int:
    """How many blocks tcgen05's group loop writes out a trip of its body
    where both rings are numbered by the trip (`TileRows.slots` `trip`): a
    slot of A's ring and of B's each, their slots' least common multiple --
    so that each body's slots are numbers; else 1."""
    import math
    tile = section.tile
    if tile is None or tile.slots != 'trip' or tile.engine != 'tcgen05':
        return 1
    return math.lcm(tile.aslots, max(1, section.ring_slots))


def tables_asked(context) -> str:
    """Where the options ask the tile's group loop to read its tables
    (`Options.tile_tables`): `auto`, `device` or `constant`."""
    return getattr(context.get_user_options(), 'tile_tables', 'auto')


def tile_tables(engine: str, groups: str, context) -> str:
    """Where the tile's group loop on `engine` reads its tables
    (`TileRows.tables`): as the options ask on tcgen05's loop, and for
    `auto` constant memory, measured with the elected lane's issue
    (`tile_issue`); `device` where the blocks are written out, which read
    none, and on wgmma."""
    if engine != 'tcgen05' or groups != 'loop':
        return 'device'
    asked = tables_asked(context)
    return 'constant' if asked == 'auto' else asked


#: The rows of D an element up to which `auto` writes wgmma's blocks out
#: for two consumer warpgroups (`tile_groups`): o8's 120.  Past them -- o10
#: and o12 with I in chunks -- the blocks written out do not fit the 168
#: registers ptxas leaves a thread of ten warps (5.7 KB spilled at o10,
#: its products serialized, C7511; 3.5 KB at o12), where one warpgroup
#: holds them (252 and 233 registers, no spill).
TILE_UNROLLED_ROWS = 128


def tile_groups(engine: str, context, tiles: int = 1, rows: int = 0) -> str:
    """How the high-order tile on `engine` walks its groups
    (`TileRows.groups`): as the options ask, and for `auto` written out on
    wgmma -- a GH200 measured them faster than the loop at o6 to o12, one
    warpgroup at o10 and o12 -- but one loop for `tiles` consumer
    warpgroups past `TILE_UNROLLED_ROWS` of D's `rows`, and one loop on
    tcgen05, which a GB200 measured faster at o6 and o8."""
    asked = groups_asked(context)
    if asked != 'auto':
        return asked
    if engine != 'wgmma':
        return 'loop'
    return 'unrolled' if tiles == 1 or rows <= TILE_UNROLLED_ROWS else 'loop'


def kept_span(section: GroupSection, step: Step, product: int, k0: int,
              rows: int, granule: int) -> Optional[Tuple[int, int]]:
    """`(lo, hi)`: the rows of N of product `product`'s stage, from its
    grid's first (`Stage.n0`), that hold an entry of its operator inside
    the product's window at rows `k0` to `k0 + rows` of K -- from the first
    such row to the last, in whole `granule`s, within the stage's width --
    or None where none does; the whole width where the operator's pattern
    says nothing (`Tensor.nonzero_pattern`)."""
    p = step.products[product]
    stage = _step_stages(section, step)[product]
    pattern = getattr(p.first.tensor, 'nonzero_pattern', None)
    if pattern is None:
        return 0, stage.width
    (r0, r1), (d0, d1) = stage.window
    found = pattern.entries_in(
        (max(r0, stage.n0), d0 + k0),
        (min(r1, stage.n0 + stage.width), min(d1, d0 + k0 + rows)))
    if not found:
        return None
    first, last = found[0][0] - stage.n0, found[-1][0] - stage.n0
    hi = min(stage.width, -(-(last + 1) // granule) * granule)
    return first - first % granule, hi


def _tile_pieces(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """`tile_chunks`'s chunks, a block of K with no piece an empty one --
    and with passes over N (`TileRows.passes`), pass after pass, a block's
    pieces of the pass's rows, a block with none there no chunk of it."""
    tile = section.tile
    if tile is not None and tile.passes > 1:
        return tuple(c for p in range(tile.passes)
                     for c in _pass_pieces(section, step, p))
    stages = _step_stages(section, step)
    out = []
    for chunk in ring_chunks(section, step):
        pieces = []
        for p, k0, rows in chunk:
            span = ((0, stages[p].width) if tile is None
                    or tile.spans != 'kept'
                    else kept_span(section, step, p, k0, rows, tile.granule))
            if span is None:
                continue
            if not out and not pieces:
                span = (0, stages[p].width)
            if tile is not None and tile.descending:
                # On to the stage's last row, the first of the descending
                # order (`TileRows.descending`).
                span = (span[0], stages[p].width)
            pieces.append((p, k0, rows) + span)
        if pieces and tile is not None and tile.groups == 'loop':
            # One width a block, the dispatch's key: every product of it
            # the union of their spans, zeros where its own is narrower or
            # it has none.
            lo = min(piece[3] for piece in pieces)
            hi = max(piece[4] for piece in pieces)
            pieces = [(p, k0, rows, lo, hi) for p, k0, rows in chunk]
        out.append(tuple(pieces))
    return tuple(out)


def _pass_pieces(section: GroupSection, step: Step, pass_: int) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """Pass `pass_`'s chunks (`_tile_pieces`): each block's pieces cut to the
    pass's rows `[plo, phi)` (`tile_pass_bounds`) -- on wgmma on to `phi`,
    the pass's tiles laid last first -- the pass's first block's first
    piece whole over the pass, as it writes the pass's D first; a block
    with no piece in the pass none of it."""
    tile = section.tile
    plo, phi = tile_pass_bounds(section, step)[pass_]
    out = []
    for chunk in ring_chunks(section, step):
        pieces = []
        for p, k0, rows in chunk:
            span = (kept_span(section, step, p, k0, rows, tile.granule)
                    if tile.spans == 'kept' else (plo, phi))
            if span is None or span[1] <= plo or span[0] >= phi:
                continue
            span = (max(span[0], plo), min(span[1], phi))
            if not out and not pieces:
                span = (plo, phi)
            if tile.descending:
                span = (span[0], phi)
            pieces.append((p, k0, rows) + span)
        if not pieces:
            continue
        if tile.groups == 'loop':
            lo = min(piece[3] for piece in pieces)
            hi = max(piece[4] for piece in pieces)
            pieces = [(p, k0, rows, lo, hi) for p, k0, rows in chunk]
        out.append(tuple(pieces))
    return tuple(out)


def tile_pass_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int], ...]:
    """Where each pass's chunks start in `tile_chunks` and how many: one
    pass, all of them."""
    tile = section.tile
    if tile is None or tile.passes == 1:
        return ((0, len(tile_chunks(section, step))),)
    out, at = [], 0
    for p in range(tile.passes):
        count = len(_pass_pieces(section, step, p))
        out.append((at, count))
        at += count
    return tuple(out)


def tile_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """The chunks the high-order tile streams `step`'s B in
    (`ring_chunks`'s, a block of K of every product a chunk), each piece
    `(product, k0, rows, lo, hi)` -- the rows of N `lo` to `hi` of the
    product's stage: its kept span (`kept_span`) where the tile keeps them
    (`TileRows.spans`), its whole width where it does not; on wgmma the
    span on to the stage's last row, its tiles laid last first
    (`TileRows.descending`).  The first
    piece of the first block whole, as its product is the first to write D
    -- every column fresh from it on; a product with no entry in a block
    no piece of it.  A block with none at all, an inactive group, the tile
    refuses for now (`tile_refusal`): the volume's operators have none at
    a pass of the whole of N."""
    chunks = _tile_pieces(section, step)
    if not all(chunks):
        raise ValueError(f'{step.dest.alias}: a block of K with no entry of '
                         f'any product')
    return chunks


def rowless(section: GroupSection) -> bool:
    """Whether the block runs the high-order tile's own layout, no warp an
    element's (`TileRows`): wgmma's consumer warpgroups over dense rows and
    the producer's warps; tcgen05's star bands, epilogue warpgroup and
    input, operator and mma warps (`TILE_TCGEN05`)."""
    return section.tile is not None


def tile_warps(tile: TileRows) -> int:
    """The warps of the high-order tile's own layout: on wgmma a warpgroup a
    tile and the producer's (`TILE_PRODUCER_WARPS`); on tcgen05 the star
    role's bands of four, the epilogue warpgroup and a warp each of the
    input, operator and mma roles (`TILE_TCGEN05`)."""
    if tile.engine == 'tcgen05':
        return WARPGROUP_WARPS * (tile.bands + 1) + len(TILE_TCGEN05) - 2
    return WARPGROUP_WARPS * tile.tiles + TILE_PRODUCER_WARPS


#: The roles of the high-order tile's own layout on tcgen05, in the block's
#: order of warps: the star bands (4 x bands), the epilogue warpgroup -- both
#: on a warpgroup's boundary, each warp reaching its quarter of tensor
#: memory's lanes -- then the input warp (the trip's inputs into their ring,
#: a trip ahead), the operator warp (B's prepared ring) and the mma warp
#: (its first lane issues).
TILE_TCGEN05 = ('star', 'epilogue', 'input', 'operator', 'mma')

#: The star role's bands on tcgen05 (`TileRows.bands`,
#: `Options.matrix_bands`): two -- fewer warps of more registers each,
#: which a GB200 measured faster than three at o6 and o8.
TILE_BANDS = 2

#: The share of the elements a reduction a cell takes that `auto`'s bulk
#: reductions on tcgen05's tile must keep (`tile_plan`): a GB200 measured
#: them faster at o10's twelve elements than a reduction a cell at
#: fourteen (box 13.33 ns an element, bulk 13.28, against 17.11); o12's
#: five of fourteen it has not measured.
TILE_OUTPUT_KEEP = 0.75

#: Shared memory the tile's schedule takes past the static grid's
#: (`batch_loop.TileSchedule`): the tiles' ring of two slots, an id and a
#: pair of mbarriers each, and the claim, a 16-byte response and its
#: mbarrier on sixteen bytes.
SCHEDULE_BYTES = 2 * 4 + 2 * 2 * 8 + 32

#: The columns of tensor memory the high-order tile's plan may take: a
#: block's 512 on sm_100a -- one number, for the target to give later
#: (Rubin: 576).
TMEM_BUDGET = 512


def tile_dslots(tile_n: int, products: int, budget: int = TMEM_BUDGET,
                parts: int = 2) -> int:
    """D's slots in tensor memory for a step of N `tile_n` (rounded to 16):
    two where they fit beside A's ring of `STAR_SLOTS` slots, every part
    of every product a slot (`parts`: both TF32 halves, or three BF16
    terms, `PART_UNITS` columns each) -- o8: 2 x 128 + 192 = 448 of 512 --
    else one (o10: 2 x 224 + 192 = 640; o12: `tile_tmem`)."""
    ring = STAR_SLOTS['tcgen05'] * parts * PART_UNITS * products
    return 2 if 2 * tile_n + ring <= budget else 1


def tile_tmem(tile_n: int, products: int, budget: int = TMEM_BUDGET,
              parts: int = 2, big: bool = False,
              block: bool = False) -> Optional[Tuple[int, int]]:
    """`(D's slots, A's slots)` in tensor memory for a step of N `tile_n`
    (rounded to 16), the most of D's first: two of D where they fit beside
    A's four (`tile_dslots`), else one; A's four, else two -- o12: 368 + 4 x
    48 = 560 past 512, 368 + 96 = 464 -- or None where D alone and A's two
    do not fit, which only passes would make room for.  A slot every part
    of every product's block (`parts`): 3xTF32's 48 columns at the volume,
    6xBF16's 72, whose two slots of 16 rows of K hold the 32 rows of 3xTF32's
    four -- so two of D and two of A before one of D and four (o8: 2 x 128 +
    2 x 72 = 400).  With D big beside D (`big`, `6xbf16/2`: one slot of
    `tile_n` columns), two of D and four of A, one and four, or one and
    two: o4 2 x 32 + 32 + 4 x 72 = 384, o6 2 x 64 + 64 + 4 x 72 = 480, o8
    128 + 128 + 2 x 72 = 400, o10 none (224 + 224 + 144 = 592).
    `6xbf16/block` (`block`): one slot of D -- drained every block, its
    trips do not overlap in a second -- and four slots of A, else two: o8
    128 + 288 = 416, o10 224 + 288 = 512, o12 368 + 144 = 512."""
    slot = parts * PART_UNITS * products
    tries = ((2, STAR_SLOTS['tcgen05']), (1, STAR_SLOTS['tcgen05']), (1, 2))
    if block:
        for dslots, aslots in tries[1:]:
            if dslots * tile_n + aslots * slot <= budget:
                return dslots, aslots
        return None
    if big:
        for dslots, aslots in tries:
            if (dslots + 1) * tile_n + aslots * slot <= budget:
                return dslots, aslots
        return None
    if parts != SPLIT_PARTS['3xtf32']:
        tries = ((2, STAR_SLOTS['tcgen05']), (2, 2),
                 (1, STAR_SLOTS['tcgen05']), (1, 2))
    for dslots, aslots in tries:
        if dslots * tile_n + aslots * slot <= budget:
            if (dslots == 2 and aslots == STAR_SLOTS['tcgen05']
                    and tile_dslots(tile_n, products, budget, parts) != 2):
                continue
            return dslots, aslots
    return None


def scaled_product(section: GroupSection) -> Optional[str]:
    """The first scaled product of `section` (`Product.scalar`), by its
    destination, or None."""
    for p in section.products:
        if p.scalar is not None:
            return (f'{p.dest.tensor.alias} (+)= {p.scalar.tensor.alias} '
                    f'{p.first.tensor.alias} x {p.second.tensor.alias}')
    return None


def tile_refusal(section: GroupSection, context) -> Optional[str]:
    """Why the section cannot take the high-order tile -- asked for
    (`Options.matrix_tile` `high`) or named by `auto`'s table
    (`FORM_CHOICES`) -- or None where it can: an F32 section of one
    asynchronous step -- wgmma or tcgen05 -- with its star step folded in
    (`folded`), the only other steps that fold, and B streamed prepared
    (`Stage.prepared`, the operators carrying their numbers); D added a
    cell at a time, into no output in blocks of rows (`blocked_output`),
    not by bulk reductions (yet); on wgmma a tile holding
    a whole element, its columns at most 64."""
    if section.dtype is not Datatype.F32:
        split = ('3xTF32' if tile_split(context, section) == '3xtf32' else
                 '6xBF16')
        return (f'{section.dtype.name} sections have no asynchronous engine '
                f'(the tile is {split})')
    blocked = blocked_output(section)
    if blocked is not None:
        return blocked
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return (f'{len(steps)} steps on the asynchronous engines; the tile '
                f'takes one')
    step = steps[0]
    if not folded(section, step):
        why = fuse_refusal(section, step, wide=True)
        return (f'the star step is not folded into {step.dest.alias}\'s '
                f'products' + (f': {why}' if why else ''))
    others = sorted({s.lowering for s in section.steps
                     if s.lowering not in ASYNC_LOWERINGS + ('fused',)})
    if others:
        return (f'steps of {", ".join(others)} beside the asynchronous one; '
                f'the tile takes its folded star and it alone')
    stages = _step_stages(section, step)
    if not all(st.prepared and st.streamed for st in stages):
        return ('B does not stream prepared: '
                + (step_refusal(step) or 'its stages are not split'))
    if step.output == 'box' and step.lowering == 'wgmma':
        return ('D is added by bulk reductions of an element\'s box; the '
                'tile on wgmma adds it a row a reduction (`bulk`)')
    if step.output == 'bulk' and step.lowering == 'wgmma' \
            and section.tile is not None:
        for plo, phi in tile_pass_bounds(section, step):
            if not wgmma_bulk_geometry(section, step, plo, phi)[3]:
                return ('a warp\'s row of D past the warpgroup\'s slots of A, '
                        'which stage it for the bulk reductions')
    width = step.cols[1] - step.cols[0]
    if step.lowering == 'wgmma' and width > 64:
        return f'an element\'s {width} rows are past a warpgroup\'s 64'
    if section.tile is not None:
        empty = [i for i, chunk in enumerate(_tile_pieces(section, step))
                 if not chunk]
        if empty:
            return (f'block{"s" if len(empty) > 1 else ""} '
                    f'{", ".join(map(str, empty))} of K hold no entry of '
                    f'{step.dest.alias}\'s operators: an inactive group, '
                    f'which the tile does not skip yet')
    return None


def tile_lowered(section: GroupSection, context, tile, ring: int = 0,
                 operator_slots: int = 0, split: str = '3xtf32'):
    """The classified `section` lowered for the high-order tile `tile`
    (`lower`), the input ring's `ring` slots, and B's prepared ring's
    `operator_slots` where given (`GroupSection.ring_slots`; the options'
    else): what the plan sized (`tile_plan`) and the generator lowers
    again.  Its B in the tile's split (`TileRows.split`), or in `split`
    where no tile is given yet (the plan's probe)."""
    # The epilogue adds D by bulk reductions where the tile's plan chose
    # them (`tile_output`): tcgen05's a column or an element's box
    # (`multi_element._tile_output`), wgmma's a row of D
    # (`multi_element._wgmma_bulk`).
    output = 'red' if tile is None else tile.output
    # The target's asynchronous engine for the tile's step whatever
    # `Options.matrix_engine` says, as the tile implies the folded star and
    # the prepared ring: the tile is what was asked for.
    lowered = lower(section, context, split=True, engine='auto',
                    streamed=True, prepared=True, star='engine',
                    output=output, tile=tile, ring=ring, wide=True,
                    form=split if tile is None else tile.split,
                    restart=(tile_restart(context, split) if tile is None
                             else tile.restart))
    if operator_slots and lowered.ring_slots:
        lowered = _held(dataclasses.replace(lowered,
                                            ring_slots=operator_slots),
                        context)
    return lowered


def operator_slots_tried(context, split: str = '3xtf32',
                         engine: str = 'wgmma') -> Tuple[int, ...]:
    """B's prepared ring's slots the tile's search tries, the most first:
    the options' (`Options.matrix_ring_slots`) down to two -- at o10 four
    slots of B's chunks take 172 kB -- and on tcgen05 for 6xBF16, whose
    chunk of 16 rows of K is 1.5x 3xTF32's of eight, down to one (o12:
    103.5 kB), which its products give back as they complete (`RING_HOLDS`:
    wgmma's hold a slot for two chunks)."""
    asked = int(context.get_user_options().matrix_ring_slots)
    last = 0 if split != '3xtf32' and engine == 'tcgen05' else 1
    return tuple(range(asked, last, -1)) or (asked,)


def tile_plan(section: GroupSection, context, budget: int) -> Tuple[
        Optional['ElementGroup'], str]:
    """The high-order tile's group of `section` (`Options.matrix_tile`
    `high`), or None and why not.

    The tile's own search, not the table's halving: on wgmma the most
    consumer warpgroups the options give (`matrix_consumers`) and fewer,
    each `64 // w` whole elements (`TileRows`), the input ring's slots the
    deepest first (`PRODUCER_SLOTS`, then one); on tcgen05 as many elements
    as tensor memory's 128 lanes hold, `128 // w`, and one fewer at a time
    down to `MIN_ELEMENTS`.  The first that fits the block's shared memory
    and threads.  The products split as the options ask, else as the
    accuracy class asked for chooses (`tile_split`)."""
    split = tile_split(context, section)
    probe = tile_lowered(section, context, None, split=split)
    steps = [s for s in probe.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return None, (f'{len(steps)} steps on the asynchronous engines; the '
                      f'tile takes one')
    step = steps[0]
    engine = step.lowering
    width = step.cols[1] - step.cols[0]
    m = TCGEN05_ROWS if engine == 'tcgen05' else 64
    per = m // width
    # I in chunks through a ring of its own where it takes them, the input
    # ring a trip's star matrices alone (`TileRows.chunk`): whole blocks of
    # K of the split each -- 32 rows, two blocks of 6xBF16's 16; an asked
    # 8 or 24 rounded up to 16 or 32 there.
    chunk = _round(input_chunk(probe, context), SPLIT_ROWS[split])
    cslots = TILE_CHUNK_SLOTS if chunk else 0
    if engine == 'wgmma' and split == BF16X6_BLOCK:
        # wgmma's two register sets -- D and its total -- are step 11b's.
        return None, ('6xbf16/block is tcgen05\'s alone: on wgmma D and its '
                      'total in registers are not built')
    if split == BF16X6_BLOCK and tile_groups('tcgen05', context) != 'loop':
        # The term-by-term issue and the drain every block are the group
        # loop's (`multi_element._tcgen05_group_block`).
        return None, ('6xbf16/block is built in the group loop alone '
                      '(matrix_groups=loop)')
    if engine == 'wgmma':
        if chunk and chunks_asked(context) == 0:
            # `auto` on wgmma: I whole where it keeps as many elements a trip
            # as I in chunks -- every consumer warpgroup the options give,
            # or no fewer than the chunks' -- which a GH200 measured faster
            # there, o8 10.72 ns an element against the chunks' 11.92 at
            # their odd stride, 11.78 packed and 10.97 packed in the group
            # loop (J7, J7c: Vista 1187910, 1188323); in chunks where whole
            # keeps fewer.  At o10 and o12 whole fits seven elements on one
            # warpgroup, the chunks fourteen on two: a second warpgroup
            # issuing while the first waits on its products (the volume's
            # IPC 0.63 against 1.07 at o10) and B's bytes an element halved,
            # against spills at 168 registers -- the chunks at their odd
            # stride (`tile_input_stride`) 0.78 to 0.87 of whole's time
            # written out, the volume's and localFluxAll's (J7, J7g), packed
            # 0.78 to 0.88, and packed 0.90 to 0.98 of whole's time in the
            # group loop (J7c; `Options.matrix_input_chunks`).
            whole = _wgmma_tile_search(section, context, budget, step, width,
                                       per, (0, 0), split)
            most = max(1, per) * int(getattr(context.get_user_options(),
                                             'matrix_consumers', 2))
            if whole[0] is not None and whole[0].elements >= most:
                return whole
            chosen = _wgmma_tile_search(section, context, budget, step,
                                        width, per, (chunk, cslots), split)
            if whole[0] is not None and (
                    chosen[0] is None
                    or whole[0].elements >= chosen[0].elements):
                return whole
            return chosen
        return _wgmma_tile_search(section, context, budget, step, width, per,
                                  (chunk, cslots), split)
    if per < MIN_ELEMENTS:
        return None, (f'tensor memory\'s {TCGEN05_ROWS} lanes hold {per} '
                      f'elements of {width} rows, fewer than {MIN_ELEMENTS}')
    _, n16, _ = matrix_shape('tcgen05', 100)
    tile_n = -(-(step.rows[1] - step.rows[0]) // n16) * n16
    big = split == BF16X6_2
    found = tile_tmem(tile_n, len(step.products), parts=SPLIT_PARTS[split],
                      big=big, block=split == BF16X6_BLOCK)
    if found is None:
        if big:
            return None, (f'D\'s {tile_n} columns, D big\'s (6xbf16/2) and '
                          f'A\'s two slots past tensor memory\'s '
                          f'{TMEM_BUDGET}: passes over N are not built on '
                          f'tcgen05')
        return None, (f'D\'s {tile_n} columns and A\'s two slots past tensor '
                      f'memory\'s {TMEM_BUDGET}: the passes are not built')
    dslots, aslots = found
    output = tile_output('tcgen05', step.rows[1] - step.rows[0], context)
    if split in DRAINED_SPLITS and output == 'red':
        # D big's drains -- D's under 6xbf16/block -- go into the staged D of
        # the bulk epilogue (`multi_element._tile_drain`): a reduction a cell
        # stages none.
        if output_asked(context) == 'red':
            return None, (f'{split} drains '
                          f'{"D big" if big else "D every block"} into the '
                          f'staged D of the bulk epilogue, which '
                          f'matrix_output=red stages none of')
        output = 'bulk'
    chosen = _tcgen05_tile_choice(section, context, budget, width, per,
                                  (dslots, aslots), (chunk, cslots), output,
                                  split)
    last = input_chunks(star_operand(probe), chunk)[-1] if chunk else None
    if (chunk and chunks_asked(context) == 0 and chosen[0] is not None
            and last[1] - last[0] < SPLIT_ROWS[split]):
        # `auto` on tcgen05: I whole where its last chunk takes less than a
        # block of K -- a round of the chunks' ring for less than a step of
        # the engine's K, and the next trip's first chunk loading under that
        # round alone: a GB200 measured I whole 29 % faster at o6 (35 rows,
        # the last chunk's 3) and alike at o8 (its last 20; J4b), 6 % at
        # o10 asked for a reduction a cell (its last 5; J3b) -- and where
        # whole keeps the elements and the epilogue's form: not o10's bulk
        # reductions (whole leaving the staged D no room).
        whole = _tcgen05_tile_choice(section, context, budget, width, per,
                                     (dslots, aslots), (0, 0), output, split)
        if (whole[0] is not None
                and whole[0].elements >= chosen[0].elements
                and whole[0].section.tile.output
                == chosen[0].section.tile.output):
            return whole
    return chosen


def _tcgen05_tile_choice(section: GroupSection, context, budget: int,
                         width: int, per: int, slots: Tuple[int, int],
                         chunks: Tuple[int, int], output: str,
                         split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s group on tcgen05 for I's `chunks`: the search's with
    the epilogue's `output` -- or, `auto`'s bulk reductions keeping fewer
    than `TILE_OUTPUT_KEEP` of the elements a reduction a cell takes (their
    staged D takes shared memory), the reduction a cell's."""
    chosen = _tcgen05_tile_search(section, context, budget, width, per,
                                  slots, chunks, output, split)
    if (output != 'red' and output_asked(context) == 'auto'
            and split not in DRAINED_SPLITS):
        # `auto`'s bulk reductions where they keep `TILE_OUTPUT_KEEP` of the
        # elements a reduction a cell takes: their staged D takes shared
        # memory.  Not for `6xbf16/2`, whose D big drains into it, nor for
        # `6xbf16/block`, whose D does.
        red = _tcgen05_tile_search(section, context, budget, width, per,
                                   slots, chunks, 'red', split)
        if red[0] is not None and (
                chosen[0] is None or
                chosen[0].elements < TILE_OUTPUT_KEEP * red[0].elements):
            return red
    return chosen


def _wgmma_tile_search(section: GroupSection, context, budget: int,
                       step: Step, width: int, per: int,
                       chunks: Tuple[int, int],
                       split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s search on wgmma: the most consumer warpgroups the
    options give (`matrix_consumers`) and fewer, B's ring's slots and the
    input ring's the deepest first, I's `chunks` (`TileRows.chunk`,
    `cslots`) and the products' `split` given."""
    chunk, cslots = chunks
    hw = context.target.hw
    consumers = int(getattr(context.get_user_options(),
                            'matrix_consumers', 2))
    rows = step.rows[1] - step.rows[0]
    passes = tile_passes('wgmma', rows, context,
                         3 if split == BF16X6_2 else 1,
                         2 if split == '6xbf16' and rows > BF16X6_TWO_PASS_ROWS
                         else 1)
    lowered = tile = None
    for tiles in range(consumers, 0, -1):
        groups = tile_groups('wgmma', context, tiles,
                             step.rows[1] - step.rows[0])
        tile = TileRows('wgmma', width, max(1, per), tiles,
                        spans_asked(context), groups,
                        passes=passes, chunk=chunk, cslots=cslots,
                        stride=tile_input_stride(chunk, context),
                        output=tile_output('wgmma', step.rows[1]
                                           - step.rows[0], context),
                        issue=tile_issue('wgmma', context),
                        tables=tile_tables('wgmma', groups, context),
                        slots=tile_slots('wgmma', context),
                        handoffs=tile_handoffs('wgmma', context),
                        wait=tile_wait('wgmma', context),
                        inputs=tile_input_issue('wgmma', context, chunk),
                        pointers=tile_input_pointers(
                            tile_input_issue('wgmma', context, chunk),
                            chunk, context),
                        ahead=tile_input_ahead('static', context),
                        split=split, restart=tile_restart(context, split))
        for operators in operator_slots_tried(context, split, 'wgmma'):
            for slots in PRODUCER_SLOTS + (1,):
                lowered = tile_lowered(section, context, tile, slots,
                                       operators)
                why = tile_refusal(lowered, context)
                if why is not None:
                    return None, why
                need = shared_bytes(lowered, tile.elements)
                if (need <= budget and 32 * tile_warps(tile)
                        <= hw.max_threads_per_block):
                    return ElementGroup(tile.elements, lowered, need), ''
    return None, (f'no group of the tile fits: one warpgroup\'s '
                  f'{per} elements take '
                  f'{shared_bytes(lowered, tile.elements)} B of shared '
                  f'memory, more than the {budget} B a block has')


def _tcgen05_tile_search(section: GroupSection, context, budget: int,
                         width: int, per: int, slots: Tuple[int, int],
                         chunks: Tuple[int, int], output: str,
                         split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s search on tcgen05: as many elements as tensor
    memory's lanes hold and one fewer at a time, B's ring's slots and the
    input ring's the deepest first, D's and A's `slots` of tensor memory,
    I's `chunks` (`TileRows.chunk`, `cslots`), the epilogue's `output`
    (`tile_output`) and the products' `split` given."""
    dslots, aslots = slots
    chunk, cslots = chunks
    hw = context.target.hw
    lowered = None
    for elements in range(min(per, TCGEN05_ROWS // width), MIN_ELEMENTS - 1,
                          -1):
        # A band its own slots of A's ring (`multi_element._Fold`): no more
        # bands than slots, the slots a multiple of them.
        bands = min(int(getattr(context.get_user_options(), 'matrix_bands',
                                TILE_BANDS)), aslots)
        groups = tile_groups('tcgen05', context)
        handoffs = tile_handoffs('tcgen05', context)
        owned = bands * (aslots // bands)
        tile = TileRows('tcgen05', width, elements, 1, spans_asked(context),
                        groups, bands, dslots,
                        tile_schedule('tcgen05', context),
                        owned, chunk=chunk, cslots=cslots,
                        stride=tile_input_stride(chunk, context),
                        output=output, issue=tile_issue('tcgen05', context),
                        tables=tile_tables('tcgen05', groups, context),
                        slots=('trip' if handoffs == 'one'
                               else tile_slots('tcgen05', context)),
                        handoffs=handoffs, wait=tile_wait('tcgen05', context),
                        inputs=tile_input_issue('tcgen05', context, chunk),
                        pointers=tile_input_pointers(
                            tile_input_issue('tcgen05', context, chunk),
                            chunk, context),
                        ahead=tile_input_ahead(
                            tile_schedule('tcgen05', context), context),
                        split=split,
                        restart=tile_restart(context, split),
                        drain=tile_drain(context, split))
        # One ring for A and B (`TileRows.handoffs` `one`): B's of A's
        # slots, a block's slot of each alike.
        for operators in ((owned,) if handoffs == 'one'
                          else operator_slots_tried(context, split,
                                                    'tcgen05')):
            for ring in PRODUCER_SLOTS[1:] + (1,):
                lowered = tile_lowered(section, context, tile, ring,
                                       operators)
                why = tile_refusal(lowered, context)
                if why is not None:
                    return None, why
                need = shared_bytes(lowered, elements)
                if (need <= budget and 32 * tile_warps(tile)
                        <= hw.max_threads_per_block):
                    return ElementGroup(elements, lowered, need), ''
    return None, (f'no group of the tile fits: {MIN_ELEMENTS} elements take '
                  f'{shared_bytes(lowered, MIN_ELEMENTS)} B of shared memory, '
                  f'more than the {budget} B a block has')


def _tile_output_note(section: GroupSection) -> str:
    """How the tcgen05 tile's epilogue adds D into the output: a cell at a
    time, or staged in shared memory and added by bulk reductions -- a
    column, or an element's box, a reduction (`Step.output`)."""
    output = output_of(section)
    if output == 'bulk':
        return 'staged in shared memory, a bulk reduction a column'
    if output == 'box':
        return 'staged in shared memory, a bulk reduction an element'
    return 'a reduction a cell'


def tile_notes(group: 'ElementGroup', context) -> List[str]:
    """What the kernel's comment says of the high-order tile: its rows and
    warps where the section takes it -- asked for (`Options.matrix_tile`)
    or `auto`'s (`FORM_CHOICES`) -- and where the options ask for it and
    the section did not take it, why (`ElementGroup.tile_note`)."""
    asked = tile_asked(context)
    tile = group.section.tile
    if tile is None:
        if asked == 'off':
            return []
        return [f'matrix_tile={asked} declined: '
                f'{group.tile_note or "the plan took another layout"}']
    rows = (f'{tile.elements} elements, {tile.tiles} tile'
            f'{"s" if tile.tiles > 1 else ""} of {tile.per} on '
            f'{tile.used} of {tile.m} rows')
    if tile.engine == 'wgmma':
        c = WARPGROUP_WARPS * tile.tiles
        added = ('D added a row a bulk reduction, staged in its slots of A'
                 if output_of(group.section) == 'bulk' else
                 'D added a cell at a time')
        return [f'the high-order tile: {rows}; warps 0 to {c - 1} its '
                f'consumer warpgroups, each a tile -- A computed into its own '
                f'slots, the products, {added} -- sharing B\'s '
                f'prepared ring; warp {c} stages the inputs into a ring of '
                f'{group.section.ring} slot'
                f'{"s" if group.section.ring > 1 else ""}'
                f'{_chunks_note(group.section)}{_inputs_note(tile)}, warp '
                f'{c + 1} fills '
                f'B\'s ring', _spans_note(group.section)] + \
            _schedule_notes(group.section, context) + \
            _issue_notes(group.section, context) + \
            _pointers_notes(group.section, context) + \
            _ahead_notes(group.section, context)
    b = WARPGROUP_WARPS * tile.bands
    return [f'the high-order tile: {rows}; warps 0 to {b - 1} its star '
            f'bands, A into tensor memory; warps {b} to {b + 3} the epilogue, '
            f'D out of tensor memory under the next trip\'s products '
            f'({tile.dslots} slot{"s" if tile.dslots > 1 else ""} of D), '
            f'{_tile_output_note(group.section)}; '
            f'warp {b + 4} stages the inputs into a ring of '
            f'{group.section.ring} slot'
            f'{"s" if group.section.ring > 1 else ""}'
            f'{_chunks_note(group.section)}{_inputs_note(tile)}, warp '
            f'{b + 5} fills '
            f'B\'s ring{_slots_note(tile)}, warp {b + 6} issues'
            f'{_issue_note(tile)}',
            _spans_note(group.section)] + \
        _schedule_notes(group.section, context) + \
        _pointers_notes(group.section, context) + \
        _ahead_notes(group.section, context)


def _depth_note(section: GroupSection) -> str:
    """The kernel's word on how often the group loop writes its body out
    (`tile_depth`), where it is more than once."""
    depth = tile_depth(section)
    if depth == 1:
        return ''
    return f', its body {depth} times, a slot of the rings\' each'


def _slots_note(tile: TileRows) -> str:
    """The kernel's word on how B's ring is numbered (`TileRows.slots`),
    where it is by the trip, and on A's ring and B's as one
    (`TileRows.handoffs`)."""
    if tile.handoffs == 'one':
        return (', A\'s ring and B\'s one, block j its slot j modulo the '
                'slots every trip, a wait and a commit a block')
    if tile.slots != 'trip':
        return ''
    return ', block j its slot j modulo the slots every trip, as A\'s'


def _issue_note(tile: TileRows) -> str:
    """The kernel's word on which thread of the mma warp issues
    (`TileRows.issue`), where it is not the warp's first lane, and how it
    waits (`TileRows.wait`), where it does not try again."""
    out = ''
    if tile.issue == 'elect':
        out += (' -- the lane elect.sync picks, the trip in one branch of '
                'its own')
    if tile.wait == 'suspend':
        out += ', waiting by try_wait with a suspend-time hint'
    elif tile.wait == 'test':
        out += ', waiting by test_wait in a spin'
    return out


def _issue_notes(section: GroupSection, context) -> List[str]:
    """Why wgmma's tile declined tcgen05's levers of the issue the
    options ask for (`Options.matrix_issue`, `Options.tile_tables`): its
    products are the warpgroup's, and its loop's tables not their
    operands."""
    notes = []
    asked = issue_asked(context)
    if asked not in ('auto', section.tile.issue):
        notes.append(f'matrix_issue={asked} declined: '
                     f'{section.tile.engine}\'s products are the '
                     f'warpgroup\'s')
    tables = tables_asked(context)
    if tables not in ('auto', 'device'):
        notes.append(f'tile_tables={tables} declined: tcgen05\'s group '
                     f'loop\'s alone')
    slots = slots_asked(context)
    if slots != section.tile.slots:
        notes.append(f'matrix_slots={slots} declined: wgmma\'s passes walk '
                     f'B\'s chunks again')
    handoffs = handoffs_asked(context)
    if handoffs != section.tile.handoffs:
        notes.append(f'matrix_handoffs={handoffs} declined: wgmma\'s '
                     f'warpgroups each fill their own A')
    wait = wait_asked(context)
    if wait != section.tile.wait:
        notes.append(f'matrix_wait={wait} declined: tcgen05\'s mma warp\'s '
                     f'alone')
    return notes


def _chunks_note(section: GroupSection) -> str:
    """The kernel's word on how the tile stages I (`TileRows.chunk`): in
    chunks through a ring of their own, or nothing where it is whole."""
    chunked = chunked_input(section)
    if chunked is None:
        return ''
    tile = section.tile
    (step,) = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    rounds = len(tile_input_rounds(section, step))
    count = len(input_chunks(chunked, tile.chunk))
    again = (f', {rounds} a trip over the passes' if rounds != count else '')
    width = chunked.cols[1] - chunked.cols[0]
    size = section.dtype.size()
    apart = (f', an element\'s chunk {chunk_floats(tile, width, size) * size} '
             f'bytes from the next' if tile.stride == 'odd' else '')
    return (f' -- {chunked.tensor.alias} in {count} chunk'
            f'{"s" if count > 1 else ""} of {tile.chunk} rows of K through a '
            f'ring of {tile.cslots}{again}{apart}')


def _inputs_note(tile: TileRows) -> str:
    """The kernel's word on which lane issues the bulk copies of I
    (`TileRows.inputs`), where it is not each element's own, and on the
    next trip's I asked of L2 a trip ahead (`TileRows.ahead`)."""
    out = ''
    if tile.inputs == 'elect':
        out += ', every element\'s bulk copies by the lane elect.sync picks'
    if tile.pointers == 'trip':
        out += (', the elements\' pointers loaded once a trip into a table '
                'every round reads')
    if tile.inputs == 'lanes':
        out += ', I\'s chunks by every lane, 16 bytes a copy'
    if tile.ahead == 'l2':
        out += ', the next trip\'s I asked of L2 a trip ahead'
    return out


def _pointers_notes(section: GroupSection, context) -> List[str]:
    """Why the tile declined to take I's pointers once a trip
    (`Options.matrix_input_pointers`) -- each element's lane copies its
    own, every lane copies its element's share, or I is whole -- and why
    it declined every lane's copies of I (`Options.matrix_input_issue`
    `lanes`) and the chunks' odd stride (`Options.matrix_input_stride`):
    I is whole."""
    asked = input_pointers_asked(context)
    tile = section.tile
    out = []
    if asked != tile.pointers:
        why = ('I is whole, copied once a trip' if not tile.chunk else
               {'lane': 'each element\'s lane issues its own copies, its '
                        'pointer in hand',
                'lanes': 'every lane copies a share of its own element\'s '
                         'chunk, its pointer in hand'}[tile.inputs])
        out.append(f'matrix_input_pointers={asked} declined: {why}')
    if input_issue_asked(context) == 'lanes' and tile.inputs != 'lanes':
        whose = ('every element\'s bulk copies by the lane elect.sync picks'
                 if tile.inputs == 'elect' else
                 'each element\'s lane\'s bulk copies')
        out.append(f'matrix_input_issue=lanes declined: I is whole, {whose}')
    if input_stride_asked(context) not in ('auto', tile.stride):
        out.append(f'matrix_input_stride={input_stride_asked(context)} '
                   f'declined: I is whole')
    return out


def _ahead_notes(section: GroupSection, context) -> List[str]:
    """Why the tile declined to reach for the next trip's I a trip ahead
    (`Options.matrix_input_ahead`): its tiles go by claims."""
    asked = input_ahead_asked(context)
    if asked == section.tile.ahead:
        return []
    return [f'matrix_input_ahead={asked} declined: the tiles go by claims, '
            f'the next one no stride on']


def _schedule_notes(section: GroupSection, context) -> List[str]:
    """The kernel's word on how its blocks take their tiles
    (`TileRows.schedule`), where the options ask for more than the static
    grid."""
    asked = schedule_asked(context)
    if asked == 'static':
        return []
    tile = section.tile
    if tile.schedule == 'static':
        why = (f'no cluster launch control on {context.target.hw.model}'
               if not context.target.launch_control() else
               f'the tile on {tile.engine} claims no tiles')
        return [f'tile_schedule={asked} declined: {why}; the static grid']
    when = ('a block a tile' if tile.schedule == 'clc' else
            'a block a tile from two waves of the device on, the static grid '
            'below')
    return [f'the tiles by cluster launch control: {when}; a block done with '
            f'one cancels a block not yet started and takes its tile, the '
            f'input warp claiming the next while it stages the current one']


def _spans_note(section: GroupSection) -> str:
    """The kernel's word on what of B the high-order tile streams and
    multiplies (`tile_chunks`): the kept spans' share of the dense pieces'
    rows of N and their widths, or B dense."""
    (step,) = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if section.tile.spans != 'kept':
        return ('B dense, every product\'s whole width a block of K'
                + ('; the blocks one loop' + (
                    ', its tables in constant memory'
                    if section.tile.tables == 'constant' else '')
                   + _depth_note(section)
                   if section.tile.groups == 'loop' else ''))
    stages = _step_stages(section, step)
    chunks = tile_chunks(section, step)
    kept = sum(rows * (hi - lo) for chunk in chunks
               for _, _, rows, lo, hi in chunk)
    dense = sum(rows * stages[p].width for chunk in chunks
                for p, _, rows, _, _ in chunk)
    widths = sorted({hi - lo for chunk in chunks for *_, lo, hi in chunk})
    shown = (f'{len(widths)} widths from {widths[0]} to {widths[-1]}'
             if len(widths) > 1 else f'one width, {widths[0]}')
    walk = (f'; the {len(chunks)} blocks of K one loop, a dispatch on their '
            f'width' + (', its tables in constant memory'
                        if section.tile.tables == 'constant' else '')
            + _depth_note(section)
            if section.tile.groups == 'loop' else '')
    return (f'B in kept spans: {round(100 * kept / dense)} % of the dense '
            f'rows of N, {shown}' + (', each to the stage\'s last row, its '
                                     'tiles last first'
                                     if section.tile.descending else '')
            + walk)


def producer_refusal(section: GroupSection, context) -> Optional[str]:
    """Why a producer warp cannot fill the section's inputs through a ring,
    or None where it can (`Options.element_producer`).

    The producer copies an element's box of an input a column at a time,
    one bulk copy a column (`IRBuilder.copy_bulk` into a `RingSlot`), where
    the copy takes it (`bulk_input`), and a cell an asynchronous copy of
    its first warp otherwise -- of an input stored sparse, SeisSol's `star`
    under its GPU memory layout, the cells it stores, each from its place
    (`compute.multi_element._stored_cells`): the target has the bulk copy
    (sm_90 on), and at least one input takes it -- the producer is there
    for the large ones.  F32 only, as the matrix tiling's group is."""
    options = context.get_user_options()
    if not getattr(options, 'element_producer', False):
        return 'the option is off'
    if not context.target.bulk_copy_path():
        return 'no bulk copy on the target'
    if section.dtype is not Datatype.F32:
        return f'{section.dtype} inputs'
    if not section.inputs:
        return 'no inputs'
    if not any(bulk_input(b) for b in section.inputs):
        return 'no input a bulk copy takes'
    return None


def _bulk_pitched(section: GroupSection) -> GroupSection:
    """The section with each input a bulk copy may take (`bulk_input`)
    pitched for it: its columns on four floats in the group's buffer, the
    rows a copy moves (`bulk_rows`) to each -- a pitch the matrix tiling
    already gave it stays where it holds them."""
    inputs = []
    for buffer in section.inputs:
        rows = bulk_rows(buffer)
        if _bulk_source(buffer) and (buffer.pitch % 4 or buffer.pitch < rows):
            buffer = dataclasses.replace(buffer, stride=_round_up4(max(
                buffer.pitch, rows)))
        inputs.append(buffer)
    return dataclasses.replace(section, inputs=tuple(inputs))


def _round_up4(n: int) -> int:
    return -(-n // 4) * 4


def _bulk_source(buffer: Buffer) -> bool:
    """Whether the input's storage lets a bulk copy take a column of its
    box (`bulk_input`), whatever the group's buffer is pitched to."""
    tensor = buffer.tensor
    if not tensor.is_dense():
        return False
    lower = int(tensor.bbox.lower()[0])
    ld = int(tensor.bbox.sizes()[0])
    first = buffer.rows[0] - lower
    return ((getattr(tensor, 'alignment', 0) or 0) >= 16
            and first % 4 == 0 and ld % 4 == 0
            and first + bulk_rows(buffer) <= ld)


def bulk_input(buffer: Buffer) -> bool:
    """Whether a producer copies an input's box by bulk copies, a column
    each (`producer_refusal`), rather than a cell a copy: the operand
    promises 16 bytes (`alignment`, as `Symbol.linear_align_bytes` reads
    it), a column's first row and the columns' stride in its storage -- the
    bounding box's rows -- are on four floats, the box's rows rounded to
    four stay inside the column, and the pitched buffer's columns are on
    four floats and hold them."""
    rows = bulk_rows(buffer)
    return (_bulk_source(buffer) and buffer.pitch % 4 == 0
            and buffer.pitch >= rows)


def bulk_rows(buffer: Buffer) -> int:
    """The rows a bulk copy of one of the box's columns moves: its rows
    rounded to four floats, 16 bytes (`bulk_input`)."""
    return -(-buffer.height // 4) * 4


def second_stages(section: GroupSection, context) -> int:
    """How many of the section's inputs, in the order a trip stages them,
    `pir.wrap` may copy a trip ahead into a second stage, which the group
    then holds twice: the first `Options.move_distance` -- the transfers it
    moves -- where the options ask for the move and for its second stage
    (`enable_wrap_loads`, `enable_multibuffer`), the copies are the
    hardware's (`async_staging`), and the barrier placement runs
    (`enable_sync_block_opt`): an instruction's own barrier ahead of the
    staging stops the move.  At most that many: an input the pass leaves
    where it is keeps its room unused."""
    options = context.get_user_options()
    if not (options.enable_wrap_loads and options.enable_multibuffer
            and options.enable_sync_block_opt and async_staging(context)):
        return 0
    return min(int(options.move_distance), len(section.inputs))


def _mixes(step: Step, section: GroupSection) -> bool:
    """Whether a mixing step takes the `mix` form (`compute.multi_element.
    _mix`): one product, over the step's window, of a group operand's
    buffer and an element's small operand's, assigned to an intermediate --
    the star step the matrix tiling reads its A from -- whose columns a
    block's warp holds a thread each of."""
    if step.kind is not Kind.MIXING or len(step.products) != 1:
        return False
    p = step.products[0]
    if ((p.rows, p.cols) != (step.rows, step.cols) or not step.assigns
            or not step.dest.is_tmp):
        return False
    try:
        small = section.buffer(p.second.tensor)
        section.buffer(p.first.tensor)
    except KeyError:
        return False
    return small.role is Role.SMALL and p.cols[1] - p.cols[0] <= WARP_LANES


def tiled(section: GroupSection) -> bool:
    """Whether a step of the section is lowered on the matrix engines."""
    return any(s.lowering in MATRIX_LOWERINGS for s in section.steps)


def asynchronous(section: GroupSection) -> bool:
    """Whether a step of the section is lowered on an asynchronous matrix
    engine (`ASYNC_LOWERINGS`)."""
    return any(s.lowering in ASYNC_LOWERINGS for s in section.steps)


def streamed(section: GroupSection) -> bool:
    """Whether the section streams B through its steps' rings."""
    return any(st.streamed for st in section.stages)


#: The rows of K a block of the folded star step holds of every product
#: (`GroupSection.star`): one step of the engines' K -- what a slot of A's
#: ring holds, and a chunk of B's prepared ring.
STAR_ROWS = 8

#: The share of a folded star step's contraction past which `Options.
#: matrix_star_sums` `auto` keeps the tile's sums inline (`star_sums`): the
#: rows of K computed past the contraction, to the end of its last block of
#: `STAR_ROWS`, more than this share of it.  Inline, a warp's sums of such a
#: row are branched around, the branch alike in the warp; named computes them
#: and selects zero.  The volume at o6 contracts 35 rows, five past them in
#: its five blocks, and named lost there (J6b: a GB200 1.02 to 1.04 of
#: inline's time, a GH200 1.10); from o8 on -- 4 of 88 rows past, 3 of 168,
#: 2 of 288 -- and in the fluxes, none past, it won (0.78 to 0.93, a GH200's
#: o12 even).
STAR_SUMS_PAST = 0.1

#: `STAR_SUMS_PAST` for `6xbf16` on wgmma, its blocks of 16 rows: a GH200
#: ran the volume's sums named at o8 -- 12 rows of 84 past -- at 0.965 of
#: inline's time, the spill's requests to local memory down from 22.3M to
#: 22K a launch, and at o6 -- 13 of 35 past -- at 1.015 (J-bf2d, Vista
#: 1219569): a fifth, where 3xTF32's tenth keeps o8's 6xBF16 inline.
STAR_SUMS_PAST_BF16X6 = 0.2

#: The slots of A's ring of the folded star step, by engine: tcgen05's in
#: tensor memory, a block of K of every product each, both halves -- the
#: star step a few blocks ahead of the products; wgmma's in shared memory,
#: a warpgroup's tile of rows of a block each, the next block written while
#: the engine multiplies this one.
STAR_SLOTS = {'tcgen05': 4, 'wgmma': 2}


def star_sums_asked(context) -> str:
    """How the options ask the folded star step to write its sums
    (`Options.matrix_star_sums`): `auto`, `inline` or `named`."""
    return getattr(context.get_user_options(), 'matrix_star_sums', 'auto')


def star_rows(step: Step, block: int = STAR_ROWS) -> Tuple[int, int]:
    """The rows of K a folded star step `step` contracts -- from its first
    product's start to the last one's end -- and those it computes past
    them, to the end of its last block of `block` rows (`block_rows`)."""
    rows = (max(p.depth[1] for p in step.products)
            - step.products[0].depth[0])
    return rows, -rows % block


def sums_spill_inline(section: GroupSection) -> bool:
    """Whether the folded star step's sums written inline spill
    (`star_sums`): on tcgen05's tile in blocks of more than `STAR_ROWS` rows
    of K -- 6xBF16's 16 (`block_rows`), a thread computing its row of the
    whole block (`_star_block`), 48 sums of the volume's three products.
    Inline, every sum is a branch region of its own, and ptxas passes their
    values through the stack: J-bf2 (Horizon 133806) at o6 and o8 a stack
    of 424 to 432 bytes and 1.1 to 1.4 KB of spill stores; at o8 3.3e8
    requests to local memory a launch, three quarters of the star bands'
    samples on the long scoreboard and two fifths of all samples in
    mbarrier waits, a quarter the epilogue warps' -- 3.2 and 5.9 times
    3xTF32's time at o6 and o8; named at o10 and o12 no stack, 0.95 and
    1.08 of it.  3xTF32's blocks of eight spill 16 and 24 bytes inline at
    o6 and o8.  wgmma's star quads hold four rows (`_star_quad`), but
    beside `6xbf16/2`'s three sets of accumulators a pass its sums inline
    spill too: at o6 280 bytes of stack against named's 40, and 6.68 ns an
    element against 4.48 (J-bf2d, Vista 1219569)."""
    tile = getattr(section, 'tile', None)
    return (tile is not None and block_rows(section) > STAR_ROWS
            and (tile.engine == 'tcgen05' or tile.split == BF16X6_2))


def star_sums(section: GroupSection, step: Step, context) -> str:
    """How the folded star step `step` writes its sums (`Options.
    matrix_star_sums`): as the options ask; for `auto` in the high-order
    tile `named` -- whatever the rows past where its sums would spill
    inline (`sums_spill_inline`: tcgen05's 6xBF16, wgmma's 6xbf16/2),
    elsewhere unless the rows it computes past its contraction are more
    than `STAR_SUMS_PAST` of it -- `STAR_SUMS_PAST_BF16X6` in `6xbf16` --
    `inline` there -- and outside the tile `inline`, which no job has
    measured against `named`.  The rows past it to the end of the split's
    last block (`block_rows`): wgmma's 6xBF16 of 16 leave o6's 35 rows 13
    past, inline, and o8's 84 rows 12, named."""
    asked = star_sums_asked(context)
    if asked != 'auto':
        return asked
    if section.tile is None:
        return 'inline'
    if sums_spill_inline(section):
        return 'named'
    rows, past = star_rows(step, block_rows(section))
    return 'inline' if past > _sums_share(section) * rows else 'named'


def _sums_share(section: GroupSection) -> float:
    """The share of the contraction past which `star_sums`' `auto` keeps
    the sums inline: `STAR_SUMS_PAST_BF16X6` in `6xbf16`, `STAR_SUMS_PAST`
    else."""
    return (STAR_SUMS_PAST_BF16X6 if split_of(section) == '6xbf16'
            else STAR_SUMS_PAST)


def _star_sums_note(section: GroupSection, step: Step, context) -> str:
    """The kernel's word on how the tile's folded star step writes its sums
    (`star_sums`) and why."""
    if section.tile is None:
        return ''
    form = star_sums(section, step, context)
    rows, past = star_rows(step, block_rows(section))
    if star_sums_asked(context) != 'auto':
        return f'; its sums {form}, as asked'
    if sums_spill_inline(section):
        return (f'; its sums named: a block of {block_rows(section)} rows '
                f'of K, which inline spills (`matrix_star_sums` `auto`)')
    part = 'a fifth' if split_of(section) == '6xbf16' else 'a tenth'
    share = (f'more than {part} of them' if form == 'inline'
             else f'{part} of them or fewer')
    return (f'; its sums {form}: {past} rows of K past the {rows} it '
            f'contracts, {share} (`matrix_star_sums` `auto`)')


def star_mixes(section: GroupSection, step: Step) -> Optional[List[Step]]:
    """The star steps whose intermediates the products of `step` read as A,
    a step a product, in the products' order -- or None where some
    product's A is no intermediate one `mix` step alone writes."""
    out = []
    for p in step.products:
        t = p.second.tensor
        if not t.is_tmp:
            return None
        writers = [s for s in section.steps if s.dest is t]
        if len(writers) != 1 or writers[0].lowering not in ('mix', 'fused'):
            return None
        out.append(writers[0])
    return out


def fuse_refusal(section: GroupSection, step: Step,
                 wide: bool = False) -> Optional[str]:
    """Why the star step cannot be folded into `step` (`fuse`), or None:
    an asynchronous step whose products read as A the intermediates of one
    run of star steps -- one group operand over one window, each
    intermediate read by this step alone, as A -- over one contraction, the
    products' columns their star steps' own; B resident or streamed
    prepared (the converting ring's chunks are a product's, and the folded
    star walks K a block of every product at a time); on tcgen05, the
    tensor memory for D and A's ring -- `wide`, the high-order tile's, A's
    ring at two slots where four do not fit (`tile_tmem`)."""
    if step.lowering not in ASYNC_LOWERINGS:
        return f'{step.lowering} takes no folded star step'
    mixes = star_mixes(section, step)
    if mixes is None:
        return (f'an A of {step.dest.alias} is no intermediate a star step '
                f'alone writes')
    for p in step.products:
        t = p.second.tensor
        if any(sub.tensor is t for other in section.steps
               for q in other.products for sub in q.operands
               if not (other is step and q is p and sub is p.second)):
            return f'{t.alias} is read besides as the A of {step.dest.alias}'
    if len({(id(m.products[0].first.tensor), m.products[0].rows,
             m.products[0].depth) for m in mixes}) != 1:
        return 'the star steps read different group operands or windows'
    if len({p.depth for p in step.products}) != 1:
        return f'the contractions of {step.dest.alias}\'s products differ'
    for p, mix in zip(step.products, mixes):
        m = mix.products[0]
        if not (m.rows[0] <= p.depth[0] and p.depth[1] <= m.rows[1]
                and p.cols == m.cols):
            return (f'{p.second.tensor.alias} is read past what its star '
                    f'step writes')
    stages = _step_stages(section, step)
    if not all(st.split for st in stages):
        return ('B is read whole, in TF32, where its halves leave the group '
                'no room: the folded star takes B\'s halves')
    if any(st.streamed and not st.prepared for st in stages):
        return ('B streams through the converting ring, a product\'s '
                'chunks at a time, and the folded star walks K a block of '
                'every product at a time: it needs B resident or prepared '
                '(matrix_ring=prepared)')
    if step.lowering == 'tcgen05':
        _, n_, _ = matrix_shape('tcgen05', 100)
        n = _round(step.rows[1] - step.rows[0], n_)
        # A slot every part of every product's block (`tile_tmem`).
        columns = n + (2 if wide else STAR_SLOTS['tcgen05']) * \
            stages[0].parts * PART_UNITS * len(stages)
        if columns > 512:
            return (f'D and A\'s ring take {columns} columns of tensor '
                    f'memory, past its 512')
    return None


def fuse(section: GroupSection, wide: bool = False) -> GroupSection:
    """The section with its star steps folded into the asynchronous steps
    that can take them (`fuse_refusal`): those star steps lowered `fused`
    -- their work the operator step's -- and their intermediates held
    (`Buffer.held`), `star` `engine`; unchanged where none can."""
    folded: Set[int] = set()
    held: Set[int] = set()
    for step in section.steps:
        if fuse_refusal(section, step, wide) is not None:
            continue
        for mix in star_mixes(section, step):
            folded.add(id(mix))
            held.add(id(mix.dest))
    if not folded:
        return section
    steps = tuple(dataclasses.replace(s, lowering='fused')
                  if id(s) in folded else s for s in section.steps)
    return dataclasses.replace(
        section, steps=steps, star='engine',
        intermediates=tuple(dataclasses.replace(b, held=True)
                            if id(b.tensor) in held else b
                            for b in section.intermediates))


def folded(section: GroupSection, step: Step) -> bool:
    """Whether `step` computes its A itself, the star step folded into it
    (`GroupSection.star`)."""
    return (section.star == 'engine' and step.lowering in ASYNC_LOWERINGS
            and bool(star_mixes(section, step))
            and all(m.lowering == 'fused' for m in star_mixes(section, step)))


def star_volume(section: GroupSection, elements: int) -> int:
    """Elements of shared memory the folded star's A takes in a group of
    `elements`: wgmma's ring, `STAR_SLOTS` slots a warpgroup -- its tile of
    64 rows of a block of every product, every part (both halves, or the
    three BF16 terms, `PART_UNITS` words a row a part); tcgen05's is in
    tensor memory, and only its mbarriers take shared memory
    (`shared_bytes`)."""
    total = 0
    for step in section.steps:
        if step.lowering != 'wgmma' or not folded(section, step):
            continue
        # A warpgroup a tile of the high-order tile's (`rowless`), else
        # every warpgroup of the element warps.
        groups = (section.tile.tiles if rowless(section)
                  else max(1, elements // WARPGROUP_WARPS))
        parts = _step_stages(section, step)[0].parts
        total += (groups * STAR_SLOTS['wgmma'] * 64 * PART_UNITS * parts
                  * len(step.products))
    return total


def precision_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of the matrix engine the fill rule
    chose for an F32 section, where it is not the target's asynchronous one
    for the accuracy it keeps (`GroupSection.engine_note`), or of the
    reduced precision the options let it take (`tf32_operands`)."""
    notes = [section.engine_note] if section.engine_note else []
    if section.dtype is Datatype.F32 and tf32_operands(context):
        whole = sorted({p.first.tensor.alias for step in section.steps
                        if step.lowering in ASYNC_LOWERINGS
                        for p in step.products if p.kind is Kind.OPERATOR
                        and not section.stage(p.first.tensor,
                                              (p.rows, p.depth)).split})
        if whole:
            notes.append(f'{", ".join(whole)} read in TF32 alone, two of '
                         f'3xTF32\'s three products (about 2^-11 relative a '
                         f'product): Options.matrix_tf32_operands')
    return notes + split_notes(section, context)


def split_notes(section: GroupSection, context) -> List[str]:
    """The kernel's word on how its asynchronous products split F32 where
    the options ask for another split than 3xTF32 (`Options.matrix_split`),
    or the accuracy class asked for chooses one (`accuracy_split`): the
    high-order tile's in 6xBF16 -- its products, their order and their
    accuracy class (`plan.terms.ACCURACY`) -- or, where the tile does not
    hold the section and the options asked for the split, that the products
    here split in 3xTF32: only the tile takes another split."""
    asked = split_asked(context)
    if section.dtype is not Datatype.F32:
        return []
    chosen = split_chosen(context)
    want = asked if chosen else accuracy_split(context, section)
    if want in ('3xtf32', 'auto'):
        return []
    steps = [s for s in section.steps if s.lowering in MATRIX_LOWERINGS]
    if not steps:
        return []
    split = split_of(section)
    by = (f'matrix_split={asked}' if chosen else
          f'matrix_split={want} for accuracy={accuracy_asked(context)}')
    if split == want:
        stage = _step_stages(section, steps[0])[0]
        plan = async_plan(stage)
        vendor = getattr(context.target.hw, 'vendor', None)
        accuracy = terms.product_accuracy(plan, vendor)
        products = ' '.join(f'({i},{j})' for i, j in plan.products)
        if plan.count == 1 and plan.restart:
            # `6xbf16/block`: the restart is the split's, the option's no
            # concern of it; D handed to the drains as `TileRows.drain`
            # says.
            tile = section.tile
            parts = ('in two halves of N, an mbarrier pair each'
                     if tile is not None and tile.drain == 'halves'
                     else 'whole')
            into = (f'{products} into D, each over every member before the '
                    f'next, D from nothing every block and drained into its '
                    f'total every block {parts}, the total D '
                    f'(matrix_split_restart is 6xbf16/2\'s)')
        elif plan.count == 1:
            into = f'{products} into D'
        else:
            small = ' '.join(f'({i},{j})' for i, j in plan.sequence(1))
            lead = ' '.join(f'({i},{j})' for i, j in plan.sequence(0))
            period = plan.restarted(0)
            every = ('every block' if period == 1 else
                     f'every {period} blocks')
            into = (f'{small} into D, {lead} last into D big, '
                    + (f'drained into its total {every} of K' if period
                       else 'never drained')
                    + ', D the total and D big plus D')
        return [f'{by}: the tile\'s products in 6xBF16, A and '
                f'B in three BF16 terms each, {into}, a block of '
                f'{block_rows(section)} rows of K -- the accuracy class '
                f'{accuracy}']
    if not chosen:
        return []
    return [f'matrix_split={asked} asked: only the high-order tile splits so; '
            f'{", ".join(sorted({s.lowering for s in steps}))} here in 3xTF32']


def star_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its star step where the options
    ask for it folded (`Options.matrix_star` `engine`) or the high-order
    tile implies it (`tile_lowered`): which steps compute their A
    themselves, where it goes, or why a step does not (and takes the halves
    where they fit)."""
    if star_asked(context) != 'engine' and section.tile is None:
        return []
    notes = []
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        if folded(section, step):
            where = ('tensor memory' if step.lowering == 'tcgen05'
                     else 'shared memory, the canonical layout')
            parts = ('halves' if split_of(section) == '3xtf32'
                     else 'three BF16 terms')
            notes.append(f'the star step folded into {step.dest.alias}: A\'s '
                         f'{parts} into {where}, a block of '
                         f'{block_rows(section)} rows '
                         f'of every product at a time through a ring of '
                         f'{STAR_SLOTS[step.lowering]} slots'
                         f'{_star_sums_note(section, step, context)}')
            continue
        unfolded = dataclasses.replace(section, star='', steps=tuple(
            dataclasses.replace(s, lowering='mix') if s.lowering == 'fused'
            else s for s in section.steps))
        why = fuse_refusal(unfolded, step)
        if why is None:
            # A step that takes the fold, the fill rule's choice: the fold
            # does not leave the group room that the unfolded tiling does.
            why = ('the fold does not fit the group the fill rule chose, '
                   'which the unfolded tiling does')
        notes.append(f'matrix_star=engine declined for {step.dest.alias}: '
                     f'{why}; A in TF32 halves where they fit')
    return notes


def output_asked(context) -> str:
    """How the options ask a matrix step to add D into its output
    (`Options.matrix_output`): `auto`, `red`, `bulk` or `box` -- `auto`
    is `red` but on the high-order tile (`tile_output`)."""
    return context.get_user_options().matrix_output


def tile_output(engine: str, rows: int, context) -> str:
    """How the high-order tile's epilogue adds D into the output
    (`TileRows.output`): as the options ask (`Options.matrix_output`), and
    for `auto` on tcgen05 a column's bulk reductions (`bulk`) whatever an
    element's `rows` of D -- `tile_plan` weighing them against a reduction
    a cell; wgmma's a row of D a bulk reduction where `bulk` is asked
    (`multi_element._wgmma_bulk`), a cell at a time else."""
    if engine != 'tcgen05':
        # wgmma's a row of D a bulk reduction where asked, its box declined
        # and `auto` a reduction a cell until a GH200 measures them.
        return 'bulk' if output_asked(context) == 'bulk' else 'red'
    asked = output_asked(context)
    if asked != 'auto':
        return asked
    # A column's bulk reductions at every order, as a GB200 measured them
    # ahead of the element's box at o8 too (J7, Horizon 115998, ns an
    # element): 4.55 against 5.37 with the elected lane's copies, 3.83
    # against 4.43 with every lane's and the odd stride -- the box's stores
    # meeting in the same banks, 7.9 times the ideal wavefronts, bulk's
    # conflict-free -- where `tile_plan` weighs them against a reduction a
    # cell (`TILE_OUTPUT_KEEP`).
    return 'bulk'


def output_refusal(section: GroupSection, step: Step, context) -> Optional[str]:
    """Why a matrix step cannot add D into its output by bulk reductions
    (`Step.output`), or None: it adds -- a store would be a bulk copy, not
    built -- into an output of the element that no other step of the
    section writes (two steps' reductions into one region would land in an
    order of their own, and a check bit for bit would see it) nor reads (the
    kernel waits for the reductions to have read the staged columns, not
    for their writes to land), stored dense,
    on a target with the bulk copy (sm_90 on), its columns on sixteen bytes
    -- the operand promising them (`alignment`) and its column's rows a
    multiple of sixteen bytes -- and the step's columns at most a warp's
    lanes, a lane issuing each.  Not stored in blocks of rows
    (`blocked_output`)."""
    if step.lowering not in MATRIX_LOWERINGS:
        return f'{step.lowering} writes no D'
    tensor = step.dest
    if tensor.is_tmp:
        return f'D goes to the intermediate {tensor.alias}'
    blocked = _blocks_refusal(tensor)
    if blocked is not None:
        return blocked
    if step.assigns:
        return f'the step assigns {tensor.alias}'
    writers = sum(1 for s in section.steps if s.dest is tensor)
    if writers > 1:
        return (f'{writers} steps add into {tensor.alias}: their reductions '
                f'would land in an order of their own')
    if any(sub.tensor is tensor for s in section.steps for p in s.products
           for sub in p.operands):
        return (f'a step reads {tensor.alias}: the reductions\' writes land '
                f'behind the wait for their reads only')
    if not context.target.bulk_copy_path():
        return 'no bulk copy on the target'
    if not tensor.is_dense():
        return f'{tensor.alias} is stored sparse'
    size = section.dtype.size()
    align = int(getattr(tensor, 'alignment', 0) or 0)
    if align < 16:
        return (f'{tensor.alias} promises {align} bytes of alignment, the '
                f'bulk reduction 16')
    ld = int(tensor.bbox.sizes()[0])
    if (ld * size) % 16:
        return (f'a column of {tensor.alias} is {ld * size} bytes, not a '
                f'multiple of 16')
    if step.cols[1] - step.cols[0] > WARP_LANES:
        return (f'{step.cols[1] - step.cols[0]} columns, more than a warp\'s '
                f'lanes issue')
    return None


def output_geometry(section: GroupSection, step: Step) -> Tuple[int, int, int]:
    """`(lo, hi, stride)` of a step's D staged for its bulk reductions
    (`Step.output`): the rows of the output's column a reduction adds, from
    `lo` to `hi` in its storage (from the bounding box's first row), and the
    elements between two columns staged -- `bulk`: the step's rows rounded
    out to sixteen bytes, the stride an odd number of sixteen bytes, so that
    a warp's lanes, a column each, store on distinct banks; `box`: the whole
    column, the stride the output's own, so that an element's columns are
    one contiguous box."""
    tensor = step.dest
    unit = 16 // section.dtype.size()
    ld = int(tensor.bbox.sizes()[0])
    first = int(tensor.bbox.lower()[0])
    if step.output == 'box':
        return 0, ld, ld
    lo = (step.rows[0] - first) // unit * unit
    hi = min(ld, _round(step.rows[1] - first, unit))
    stride = _round(hi - lo, unit)
    if (stride // unit) % 2 == 0:
        stride += unit
    return lo, hi, stride


def wgmma_bulk_geometry(section: GroupSection, step: Step, plo: int,
                        phi: int) -> Tuple[int, int, int, int]:
    """`(lo, hi, stride, rows)` of a pass's D staged for the bulk
    reductions of wgmma's high-order tile (`Step.output` `bulk`,
    `compute.multi_element._wgmma_bulk`): the rows of the output's column a
    reduction of a row of D adds, `lo` to `hi` in its storage (from the
    bounding box's first row) -- the pass's rows `plo` to `phi` of the
    step's stages that are the step's, out to sixteen bytes; the elements
    between two staged rows, an odd number of sixteen bytes; and the rows of
    D a warp stages a round, the most of eight, four, two and one whose four
    warps' fit the warpgroup's slots of A (`STAR_SLOTS`, every part of every
    product `PART_UNITS` words a row), or 0."""
    tensor = step.dest
    unit = 16 // section.dtype.size()
    ld = int(tensor.bbox.sizes()[0])
    first = int(tensor.bbox.lower()[0])
    height = step.rows[1] - step.rows[0]
    lo = (step.rows[0] + plo - first) // unit * unit
    hi = min(ld, _round(step.rows[0] + min(phi, height) - first, unit))
    stride = _round(max(hi - lo, unit), unit)
    if (stride // unit) % 2 == 0:
        stride += unit
    parts = _step_stages(section, step)[0].parts
    room = (STAR_SLOTS['wgmma'] * parts * len(step.products) * 64
            * PART_UNITS)
    rows = next((r for r in (8, 4, 2, 1)
                 if WARPGROUP_WARPS * r * stride <= room), 0)
    return lo, hi, stride, rows


def output_volume(section: GroupSection, elements: int) -> int:
    """Elements of shared memory the steps' staged D takes for their bulk
    reductions in a group of `elements` (`Step.output`), past what tcgen05
    stages anyway (`shared_bytes`)."""
    total = 0
    for step in section.steps:
        if not step.output:
            continue
        if section.tile is not None and section.tile.engine == 'wgmma':
            # Staged in the warpgroups' slots of A (`wgmma_bulk_geometry`).
            continue
        _, _, stride = output_geometry(section, step)
        total += elements * (step.cols[1] - step.cols[0]) * stride
    return total


def output_of(section: GroupSection) -> str:
    """How the section's matrix steps add D into their output: `bulk` or
    `box` where one takes the bulk reductions (`Step.output`), `red`
    where none does."""
    return next((s.output for s in section.steps if s.output), 'red')


def _output_twins(section: GroupSection) -> Tuple[GroupSection, ...]:
    """The section, and where a step of it adds D by bulk reductions the
    same section adding it a cell at a time (`fill`)."""
    if not any(s.output for s in section.steps):
        return (section,)
    return (section, dataclasses.replace(section, steps=tuple(
        dataclasses.replace(s, output='') for s in section.steps)))


def output_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its matrix steps' output where
    the options ask for bulk reductions (`Options.matrix_output`): the rows
    each reduction adds and the +0.0 they add outside the step's windows, or
    why a step keeps its reduction a cell."""
    asked = output_asked(context)
    if asked == 'auto':
        # `red`, but on the high-order tile, whose plan chose
        # (`tile_output`).
        asked = section.tile.output if section.tile is not None else 'red'
    if asked == 'red':
        return []
    notes = []
    for step in section.steps:
        if step.lowering not in MATRIX_LOWERINGS or step.dest.is_tmp:
            continue
        if not step.output:
            why = ('the mma role adds D a cell at a time (`matrix_roles`)'
                   if section.roles else output_refusal(section, step,
                                                        context))
            if why is None:
                # A step that takes them, the fill rule's choice: the
                # group's size, or another of its lowering's choices.
                why = ('its staged columns do not fit beside the group '
                       'the fill rule chose -- its size and its lowering\'s '
                       'other choices kept')
            if section.tile is not None:
                why = (f'the high-order tile on {section.tile.engine} adds D '
                       f'a cell at a time' + (
                           ', or a row a reduction (`bulk`)'
                           if section.tile.engine == 'wgmma' else ''))
            notes.append(f'matrix_output={asked} declined for '
                         f'{step.dest.alias}: {why}; a reduction a cell')
            continue
        lo, hi, _ = output_geometry(section, step)
        first = int(step.dest.bbox.lower()[0])
        what = ('a bulk reduction a column of the element' if step.output ==
                'bulk' else 'one bulk reduction over the element\'s box')
        if section.tile is not None and section.tile.engine == 'wgmma':
            what = ('a bulk reduction a row of D -- a column of the element '
                    '-- a pass at a time, staged in the slots of A')
        notes.append(f'{step.dest.alias} += D by {what}, rows {first + lo} '
                     f'to {first + hi}: the rows the products\' windows leave '
                     f'out there receive exactly +0.0 (a -0.0 becomes +0.0)')
    return notes


def _step_stages(section: GroupSection, step: Step) -> List[Stage]:
    """The stages a matrix step reads, a product each, in its order."""
    return [section.stage(p.first.tensor, (p.rows, p.depth))
            for p in step.products]


def ring_volume(section: GroupSection) -> int:
    """Elements of the rings the section's streamed steps take: for each,
    `RING_SLOTS` slots of a chunk of its B, both halves where split -- or,
    where it streams prepared, the prepared ring's slots of its largest
    chunk (`ring_chunks`) and their pair of mbarriers each, eight bytes
    apiece in elements of the section's type."""
    total = 0
    for step in section.steps:
        if step.lowering not in MATRIX_LOWERINGS:
            continue
        stages = [st for st in _step_stages(section, step) if st.streamed]
        if not stages:
            continue
        if stages[0].prepared:
            total += section.ring_slots * max(
                chunk_volume(section, step, chunk)
                for chunk in (tile_chunks(section, step)
                              if section.tile is not None
                              else ring_chunks(section, step)))
            total += 2 * section.ring_slots * 8 // section.dtype.size()
            continue
        width = max(st.width for st in stages)
        halves = 2 if stages[0].split else 1
        total += RING_SLOTS * RING_CHUNK * width * halves
    return total


#: How many chunks of the prepared ring an engine's products hold a slot
#: for where the options leave it to them (`Options.matrix_ring_hold`,
#: `engines.RingSpec.hold`): wgmma's warps give a chunk's slot back behind
#: the wait that leaves the next chunk's products in flight and retires its
#: own (`multi_element._wgmma_ring`, `wait_group 1`); tcgen05 commits a
#: chunk's products onto its slot's empty side, which they arrive at once
#: complete.
RING_HOLDS = {'wgmma': 2, 'tcgen05': 1}


def ring_hold(section: GroupSection, step: Step) -> int:
    """How many chunks the products of `step` hold a slot of its prepared
    ring for (`engines.RingSpec.hold`): the section's, where the options
    asked and every ring takes it (`hold_refusal`), else the engine's
    own."""
    return section.ring_hold or RING_HOLDS[step.lowering]


def hold_refusal(section: GroupSection, hold: int) -> Optional[str]:
    """Why the prepared rings of the section's streamed steps cannot hold
    their slots for `hold` chunks (`Options.matrix_ring_hold`), or None:
    tcgen05 gives a slot back by the commit of its chunk's products, which
    arrive at once complete -- 1 alone, but in the three roles
    (`GroupSection.roles`), whose mma role may commit a chunk's slot behind
    later chunks' products (`multi_element._tcgen05_roles`); at most the
    ring's slots, a hold past them waiting for a round no slot is free for
    -- and on wgmma 2 where the star step is folded, whose A has two slots
    a warpgroup that the same wait gives back (`STAR_SLOTS`)."""
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        stages = _step_stages(section, step)
        if not (stages[0].prepared and stages[0].streamed):
            continue
        if step.lowering == 'tcgen05' and hold != 1 and not section.roles:
            return ('tcgen05 commits a chunk\'s products onto its slot\'s '
                    'empty side, which they arrive at once complete: a '
                    'hold of 1 alone, but in the three roles '
                    '(`matrix_roles`)')
        if hold > section.ring_slots:
            return (f'a hold of {hold} chunks is past the ring\'s '
                    f'{section.ring_slots} slots')
        if folded(section, step) and hold > STAR_SLOTS[step.lowering]:
            return (f'the folded star\'s A has {STAR_SLOTS[step.lowering]} '
                    f'slots a warpgroup, which the products\' wait gives '
                    f'back with B\'s')
    return None


def _held(section: GroupSection, context) -> GroupSection:
    """The section with the hold the options ask of its prepared rings
    (`Options.matrix_ring_hold`) where they take it (`hold_refusal`), each
    engine's own otherwise (`GroupSection.ring_hold` 0)."""
    hold = context.get_user_options().matrix_ring_hold
    if hold is None or not section.ring_slots:
        return section
    taken = int(hold) if hold_refusal(section, int(hold)) is None else 0
    return dataclasses.replace(section, ring_hold=taken)


def ring_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, int, int], ...], ...]:
    """The chunks a step streams its prepared B through the ring in, in the
    order its products read them: each a slot's worth, pieces `(product,
    k0, rows)` -- `rows` rows of K of the product's stage from `k0` on,
    each piece both halves, the upper ones' canonical layout over its rows
    and then the lower ones' (`_Piece`).  A product's depth in pieces of
    the ring's rows (`GroupSection.ring_rows`), a piece a chunk."""
    stages = _step_stages(section, step)
    if folded(section, step):
        # The folded star's order: a block of K of every product a chunk,
        # what a slot of A's ring holds too -- the split's (`block_rows`).
        depth = max(st.depth for st in stages)
        block = SPLIT_ROWS[stages[0].form]
        return tuple(tuple((p, k0, min(block, st.depth - k0))
                           for p, st in enumerate(stages) if k0 < st.depth)
                     for k0 in range(0, depth, block))
    rows = section.ring_rows or RING_CHUNK
    return tuple(((p, k0, min(rows, st.depth - k0)),)
                 for p, st in enumerate(stages)
                 for k0 in range(0, st.depth, rows))


def chunk_volume(section: GroupSection, step: Step, chunk) -> int:
    """Elements a chunk of a step's prepared ring holds: each piece's rows
    of its stage's width, every part (both halves, or the three BF16 terms
    two to a four-byte word)."""
    stages = _step_stages(section, step)
    # A piece of the high-order tile's names its rows of N (`tile_chunks`).
    return sum(stages[piece[0]].parts * piece[2]
               * ((piece[4] - piece[3]) if len(piece) > 3
                  else stages[piece[0]].width) * stages[piece[0]].size // 4
               for piece in chunk)


def prepared(section: GroupSection) -> bool:
    """Whether a stage of the section is prepared at generation
    (`Stage.prepared`)."""
    return any(st.prepared for st in section.stages)


def star_asked(context) -> str:
    """Where the options ask the star step to put A for the asynchronous
    engines (`Options.matrix_star`): `buffer`, `halves` or `engine`."""
    return context.get_user_options().matrix_star


def ring_asked(context) -> bool:
    """Whether the options ask for the asynchronous engines' B prepared
    (`Options.matrix_ring` `prepared`)."""
    return context.get_user_options().matrix_ring == 'prepared'


def ring_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its asynchronous steps' B where the
    options ask for it prepared (`Options.matrix_ring`) or the high-order
    tile implies it (`tile_lowered`): the table each step's B comes from --
    the description's numbers, the operators' pointers not read for it --
    and its ring; or why a step keeps B converted by the element warps."""
    if not ring_asked(context) and section.tile is None:
        return []
    from tensorforge.common.target import sm_of
    sm = sm_of(context)
    notes = []
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        stages = _step_stages(section, step)
        operators = ', '.join(st.tensor.alias for st in stages)
        if not stages[0].prepared:
            why = step_refusal(step) or ('its B is not split into TF32 '
                                         'halves')
            notes.append(f'matrix_ring=prepared declined for {operators} '
                         f'into {step.dest.alias}: {why}; B converted by '
                         f'the element warps')
            continue
        name, numbers, _ = prepared_table(section, step, sm)
        where = (f'streamed through a ring of {section.ring_slots} slots, '
                 f'{len(ring_chunks(section, step))} chunks a trip'
                 if stages[0].streamed else 'copied once a block')
        if stages[0].streamed and section.ring_hold:
            where += (f', a slot held for {section.ring_hold} '
                      f'chunk{"s" if section.ring_hold > 1 else ""}')
        held = ('floats' if stages[0].form == '3xtf32'
                else 'words of two BF16 terms')
        notes.append(f'B of {operators} into {step.dest.alias} prepared from '
                     f'the description\'s numbers in {name} ({len(numbers)} '
                     f'{held}), {where}; the operators\' pointers are not '
                     f'read for it')
    hold = context.get_user_options().matrix_ring_hold
    why = (hold_refusal(section, int(hold))
           if hold is not None and section.ring_slots else None)
    if why is not None:
        notes.append(f'matrix_ring_hold={hold} declined: {why}; each ring '
                     f'holds its engine\'s own (wgmma {RING_HOLDS["wgmma"]}, '
                     f'tcgen05 {RING_HOLDS["tcgen05"]})')
    return notes


def prepared_table(section: GroupSection, step: Step, sm: int, form=None):
    """`(name, numbers, offsets)`: a step's B prepared at generation
    (`Stage.prepared`) as the table of the generated file its bulk copies
    read -- the description's numbers in the derived form `form`, by
    default the TF32 halves as `splitFloatTF32` splits them on the target
    (`forms.tf32_device_for`) -- and where each piece starts in it, by
    `(product, k0)`.

    Streamed, the ring's chunks one after another (`ring_chunks`); resident,
    each product's stage whole, as `MultiElementOperators._canonical` lays
    it out.  A piece (`forms.lay`): the first part of its rows of K in the
    canonical K-major layout over those rows (`forms.canonical_k_major`) --
    core matrices of eight rows of N by four of K, 128 bytes apart along K
    and `rows` x 32 along N -- then each further part the same way;
    `B(k, n)` the operator's `(n0 + n, k0' + k)` inside the product's
    window and zero outside it, past its contraction too (`Stage`).  Named
    after its numbers (`tables.module_table_name`): kernels of one
    file with the same B share it.

    A stage split in 6xBF16 (`Stage.form`): `forms.BF16_PACKED` by
    default, a part's terms in the layout of two-byte elements (eight a
    row of a core matrix) and paired into 32-bit words, the lower address
    in the low half (`table_type`: the words, unsigned) -- what the
    descriptors read, and what a bulk copy moves as it moves floats."""
    import numpy as np
    from tensorforge.common.matrix import forms
    from tensorforge.plan.tables import module_table_name
    stages = _step_stages(section, step)
    bf16 = stages[0].form != '3xtf32'
    if form is None:
        form = forms.BF16_PACKED if bf16 else forms.tf32_device_for(sm)
    if not all(st.prepared for st in stages):
        raise ValueError(f'{step.dest.alias}: a step whose B is not prepared')
    if stages[0].streamed:
        pieces = [piece for chunk in (tile_chunks(section, step)
                                      if section.tile is not None
                                      else ring_chunks(section, step))
                  for piece in chunk]
    else:
        pieces = [(p, 0, st.depth) for p, st in enumerate(stages)]
    parts, offsets, at = [], {}, 0
    for piece in pieces:
        p, k0, rows = piece[:3]
        stage = stages[p]
        # The rows of N it holds: the stage's width, or the high-order
        # tile's span of it (`tile_chunks`).
        lo, hi = piece[3:] or (0, stage.width)
        values = np.asarray(stage.tensor.get_values(), dtype=np.float64)
        (r0, r1), (d0, d1) = stage.window
        block = np.zeros((rows, hi - lo))
        for k in range(rows):
            col = d0 + k0 + k
            if col >= d1:
                continue
            for n in range(lo, hi):
                row = stage.n0 + n
                if r0 <= row < r1:
                    block[k, n - lo] = values[row, col]
        if section.tile is not None and section.tile.descending:
            # The span's tiles of N last first (`TileRows.descending`).
            block = block.reshape(rows, -1, 8)[:, ::-1, :].reshape(rows, -1)
        laid = forms.lay(form, block,
                         forms.canonical_k_major(rows, hi - lo, stage.size))
        if laid.dtype == np.uint16:
            # Two terms a word, the lower address in the low half: the
            # offsets and the copies count words.
            laid = (laid[0::2].astype(np.uint32)
                    | (laid[1::2].astype(np.uint32) << 16))
        offsets[(p, k0)] = at
        if len(piece) > 3:
            # The high-order tile's piece by itself: with passes over N a
            # block's piece of each pass (`tile_chunks`).
            offsets[tuple(piece)] = at
        at += laid.size
        parts.append(laid)
    whole = np.concatenate(parts)
    numbers = (tuple(int(v) for v in whole) if whole.dtype == np.uint32
               else tuple(float(v) for v in whole))
    return module_table_name('bk', form.stored, numbers), numbers, offsets


def table_type(section: GroupSection, step: Step):
    """The element of a step's prepared table (`prepared_table`) in the
    generated file: F32 for TF32 halves, U32 words of two BF16 terms for
    6xBF16 (`Stage.form`)."""
    if _step_stages(section, step)[0].form != '3xtf32':
        return Datatype.U32
    return Datatype.F32


def split(section: GroupSection) -> bool:
    """Whether the section's B stages hold TF32 halves."""
    return any(st.split for st in section.stages)


def halves(section: GroupSection) -> int:
    """How many of the section's buffers hold A in TF32 halves
    (`Buffer.halves`, `_halved`)."""
    return sum(b.halves for b in section.intermediates)


def shared_bytes(section: GroupSection, elements: int) -> int:
    """Shared memory a group of `elements` takes: the operators as staged
    -- their stages, the rings B streams through, and the terms of the
    steps that walk them -- each element's copy of every input and
    intermediate, both halves where one holds them (`Buffer.room`), its
    second copy of every input staged a trip ahead
    (`GroupSection.doubled`), and its entry in every pointer table."""
    size = section.dtype.size()
    operators = (sum(st.volume for st in section.stages)
                 + sum(s.terms.volume for s in section.steps
                       if s.terms is not None)
                 + ring_volume(section))
    per_element = sum(b.room for b in section.inputs
                      + section.intermediates
                      + section.inputs[:section.doubled])
    if section.ring:
        # Every slot holds the group's inputs; and a pair of mbarriers a
        # slot.
        per_element += (section.ring - 1) * sum(b.per_element
                                                for b in section.inputs)
        operators += 2 * section.ring * 8 // size
    chunked = chunked_input(section)
    if chunked is not None:
        # The high-order tile's I in chunks (`TileRows.chunk`): in a ring of
        # its own, none of the input ring's slots -- a chunk of every
        # element a slot, and a pair of mbarriers a slot.
        tile = section.tile
        per_element -= chunked.room + (section.ring - 1) * chunked.per_element
        per_element += tile.cslots * chunk_floats(
            tile, chunked.cols[1] - chunked.cols[0], size)
        operators += 2 * tile.cslots * 8 // size
    # The folded star's A: wgmma's ring in shared memory; tcgen05's in
    # tensor memory, a pair of mbarriers a slot here.
    operators += star_volume(section, elements)
    operators += sum(2 * (section.tile.aslots if section.tile is not None
                          else STAR_SLOTS['tcgen05']) * 8 // size
                     for s in section.steps
                     if s.lowering == 'tcgen05' and folded(section, s))
    if section.tile is not None and section.tile.engine == 'tcgen05':
        # The tile's D in its slots of tensor memory: a pair of mbarriers a
        # slot (`compute.multi_element._tile_tcgen05`) -- and D big's one
        # slot under `6xbf16/2`, its pair the drains' (`_tile_drain`); under
        # `6xbf16/block` a pair for each of D's parts drained
        # (`TileRows.drain`: two halves, or D whole).
        drained = (0 if section.tile.split not in DRAINED_SPLITS
                   else 2 if section.tile.drain == 'halves' else 1)
        operators += 2 * (section.tile.dslots + drained) * 8 // size
    if section.tile is not None and section.tile.schedule != 'static':
        # The tiles' ring -- its ids and a pair of mbarriers a slot -- and the
        # claim's response with its mbarrier (`batch_loop.TileSchedule`).
        operators += SCHEDULE_BYTES // size
    # tcgen05's D staged in shared memory for every element warp to write
    # (`compute.multi_element._tcgen05`): the widest step's rows of the
    # element, an odd number of floats apart -- for bulk reductions, the
    # columns of the output they add (`output_geometry`), past the others.
    # Not in the high-order tile, whose roles add D from tensor memory a
    # cell at a time.
    per_element += max(((s.cols[1] - s.cols[0]) * ((s.rows[1] - s.rows[0]) | 1)
                        for s in section.steps if s.lowering == 'tcgen05'
                        and not s.output and section.tile is None),
                       default=0)
    operators += output_volume(section, elements)
    # The high-order tile's pointers are computed where its epilogue needs
    # them (`compute.multi_element._group_pointer`): no table -- but I's,
    # where its chunks' copies take the elements' pointers once a trip
    # (`TileRows.pointers`).
    tables = (len(section.pointer_tables) if section.tile is None
              else int(section.tile.pointers == 'trip'))
    return (size * (operators + elements * per_element)
            + POINTER_BYTES * elements * tables)


def table_elements(section: GroupSection) -> int:
    """The table's size for the section: the entry of the smallest basis
    that holds the section's, of its precision."""
    fitting = [b for b, t in ELEMENTS
               if t is section.dtype and b >= section.basis]
    if not fitting:
        return DEFAULT_ELEMENTS
    return ELEMENTS[(min(fitting), section.dtype)]

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Several elements of the batch in one block, side by side: the
multi-element layout (`Options.multi_element`).

Every kernel TensorForge writes otherwise gives each element a
multiplication of its own: lanes over the element's rows, a block holding
as many multiplications as fit, each of them reading the batch-constant
operators by itself.  A matrix engine wants the other arrangement -- many
elements in one instruction's rows, the operator read once for all of
them -- and so does an operator too large to be read again for every
element.  The multi-element layout gives a block a *group* of E elements:
E warps, taking E consecutive elements on every trip of the batch loop
together (the loop's `Trip.ELEMENT_GROUP`), their operands side by side in
shared memory, the operators once for the block.

The layout takes a whole section or nothing, and nothing in it is a kernel
of its own: `classify` sorts the section's operands and products, and the
lowering (`compute.multi_element`) has one form per kind of product.

*Operands*, by what an element of the batch has of them (`Role`):

* `OPERATOR`: batch-constant (`Addressing.NONE`), staged once a block.
* `GROUP`: an element's own matrix over the basis (axis 0) and the
  quantities (axis 1) -- SeisSol's degrees of freedom.  Read ones are
  staged a trip; written ones are the section's outputs, written back per
  element, under its mask, read-modify-write where the description
  accumulates.
* `SMALL`: an element's own small matrix over quantities -- a star --
  staged a trip.
* `INTERMEDIATE`: a temporary between products, in a shared buffer of the
  group, element-outer, in the layout its consumer reads: plain rows for
  the FMA forms; the matrix engines' A ring follows.

*Products*, by their operands (`Kind`):

* `OPERATOR`: an operator times a group operand, `C = K x G`, contracting
  the basis: the matrix tiling on `MATRIX_MAC` (`mma_sync`, 3xTF32, for
  F32; `dmma` for F64), the group's rows -- an element's quantities,
  element after element -- along M, the operator's rows along N, the
  contraction along K; or the FMA form, a lane an output, where the matrix
  engines are off (`matrix_enabled`) -- over the operator's nonzeros alone
  where it carries its numbers (`Terms`).
* `MIXING`: a group operand times a small one, `C = G x S`, contracting
  the quantities: each element's rows mixed by its own operand, on the FMA
  units, a lane an output.

Products into one destination with nothing between them that reads it
are one `Step`, lowered together: the matrix tiling concatenates them
along K and keeps D in registers across them, the FMA forms sum them per
output.  The matrix tiling reads each product's operator as a `Stage` --
its window, zero elsewhere, padded to the instruction's tiles -- and
hands D to its consumer's buffer, or adds it into the output straight
from the accumulators: a tile's rows are several elements', so each warp
shares its element's pointer to the output with the block
(`pointer_tables`), and a lane adds each of its cells through its row's.
In F32 both operands can come in the TF32 halves its 3xTF32 products
multiply, split once rather than at every read where the group has the
room: B as staged (`Stage.split`), A as the star step writes it
(`Buffer.halves`) where the layout's switch takes that (`HALVES`, off).

The *lanes form* (`Options.multi_element_fma` `lanes`, `Lanes`) is the
other arrangement of the FMA units: a lane an element rather than an
output, a warp's lanes the group, and the block's warps each a share of
the one output -- its columns of a class, at its range of rows.  Nothing
is staged: each lane reads its own element through its own pointers, a
mixing step's entries are computed where a product reads them, an
operator step's column is held in registers while a product reads it, and
only the operators' nonzeros are multiplied by -- literals of the code, or
read from the operator's memory at addresses every lane shares
(`lane_literals`).  Every step's lowering is `lane`.  Its *slot form*
(`slots`, `SlotMapping`, `slots_plan`) lays a warp's lanes out by a lead
over (element, quantity) instead: a lane one column of its element, nine
lanes an element -- three elements a warp of 32 on CUDA, on RDNA and on
gfx125x, seven a wave of 64 on CDNA -- each warp its own, and a mixing
product's other columns brought by shuffles planned at generation
(`plan_exchange`).

The layout is written for CUDA on NVIDIA, HIP on AMD and DPC++ under SPMD
on Intel (`TARGETS`), and the forms say "warp" for what the target has:
the warp form's warp is 32 lanes everywhere -- half a wave on CDNA, a
sub-group of 32 on Intel, as the kernel states it -- and the lanes form's
is the target's own, a wave or a sub-group of its vector unit's width
(`lane_elements`).  Only the block's barriers reach across warps.  The
matrix tiling is NVIDIA's (`lower`).

`plan` decides whether and how a section takes the layout: every product
classified or none, E for the section, and each step's lowering -- the
fill rule (`fill`), static so far, each refusal with its reason.

`multi_element` is `auto` by default under CUDA on GH200 and GB200, and off
elsewhere.  `force` takes the layout wherever the rule finds a plan; `auto`
in the form measured to pay (`auto_plan`): on NVIDIA by a table
(`FORM_CHOICES`) and the slot form where no row of it names the section, on
Intel at F32 the lanes form, where its plan holds the output in one row range
(`AUTO_LANES`).
The parts, each building on those before it: `model`, what a section
computes; `engines`, the matrix engines' tiles; `rowpart`, what the slot
form's lanes take of it by rows; `turned`, results stored the other way
round; `order`, which phase runs when; `sums`, the terms of a sum in the
order the forms take; `reading`, from a kernel's descriptions to its section;
`alike`, what that does for each member of a family, written once;
`lanes`, the lanes form; `measured`, the tables of what was measured;
`series`, phases that are the trips of one loop; `slots`, the slot form;
`tile`, the high-order tile; `planning`, which of them a kernel takes.  A
constant is read where it is imported: to set one for a test, set it in every
part (`harness.element_group.every`).
"""

from tensorforge.plan.element_group.alike import written_once
from tensorforge.plan.element_group.engines import (
    ASYNC_N, BF16X6_BLOCK_PLAN, BF16X6_PLAN, DRAINED_SPLITS, HALF_READERS,
    MMA_WARPS, OPERATOR_WARPS, PART_UNITS, PRODUCER_SLOTS, PRODUCER_WARPS,
    RING_CHUNK, RING_SLOTS, SM_REGISTERS, SPLITS, SPLIT_ROWS, TCGEN05_ROWS,
    TF32_HALVES_BY_WHOLE, TILE_COSTS, TILE_LATENCY, TILE_REGISTERS, TILE_SLOTS,
    TILE_SPLIT, TILE_UNIT, WARPGROUP_WARPS, TileUnits, async_plan,
    async_staging, async_terms, bf16x6_2_plan, block_rows, engine_elements,
    halvable, kept_tiles, matrix_enabled, matrix_shape, nonzero_terms,
    prefer_mma_sync, register_budgets, split_of, step_refusal, tf32_operands,
    tf32_refusal, tile_units)
from tensorforge.plan.element_group.lanes import (
    FMA_FORMS, LANE_ANCHORS, LANE_CLASSES, LANE_COLUMNS, LANE_HOLDS,
    LANE_LITERALS, LANE_LITERAL_CAP, LANE_RANGES, LANE_REGISTERS, LANE_VALUES,
    LANE_WARPS, Lanes, blocked_output, copied_columns, copy_refusal, fma_form,
    lane_anchors, lane_columns, lane_elements, lane_grf, lane_holds,
    lane_literal_cap, lane_literals, lane_registers, lane_values, lanes_only,
    lanes_plan, phase_refusal)
from tensorforge.plan.element_group.measured import (
    AUTO_LANES, AUTO_READ_THEN_ADDED, AUTO_SLOTS, AUTO_SLOT_TARGETS,
    DISPATCH_CHOICES, FEW, FORMS, FORM_CHOICES, LANES_ONLY_CHOICES,
    LANES_ONLY_KINDS, MANY, MORE, NINE, SLOT_AHEAD, TILE_ARCHS, WORK_SPAN,
    DispatchChoice, FormChoice, LanesOnlyChoice)
from tensorforge.plan.element_group.model import (
    ASYNC_LOWERINGS, BF16X6_2, BF16X6_BLOCK, DEFAULT_ELEMENTS, ELEMENTS,
    HALVES, MATRIX, MATRIX_LOWERINGS, MIN_ELEMENTS, POINTER_BYTES,
    SHARED_RESERVE, SMALL_EXTENT, SPLIT_BYTES, SPLIT_PARTS, TARGETS, Alike,
    Buffer, Cones, Flag, GroupSection, Kind, Product, Role, Stage, Step, Terms,
    accuracy_asked, condition, mixed_projections, mixes_intermediate,
    operator_nonzeros, operator_numbers, operator_work, output_columns,
    read_then_added, separate_results, slot_signature, taken_up, unread,
    unstored, why_unread)
from tensorforge.plan.element_group.order import under_conditions
from tensorforge.plan.element_group.planning import (
    FORM_WORDS, SPLIT_NAMES, alike_notes, auto_plan, auto_takes,
    dispatch_choice, dispatch_rows, fill, form_accuracy, form_choice,
    held_off_sum, lanes_only_choice, lanes_only_decline, lanes_only_kind,
    lanes_only_nvidia, lanes_only_row, merge_refusal, plan, plan_form, planned,
    roles_notes, row_notes, slot_decline, split_plan, table_rows)
from tensorforge.plan.element_group.reading import (
    LOWERING, classify, known_number, own_number)
from tensorforge.plan.element_group.rowpart import (
    RowEntry, RowFactor, RowNumbers, RowPart, RowSum, Taken, split_results,
    split_rows, taken_rows)
from tensorforge.plan.element_group.series import Series, series_of
from tensorforge.plan.element_group.slots import (
    BROADCASTS, FFMA_SPLITS, SLOT_AHEAD_ROWS, SLOT_AREA_BLOCKS, SLOT_CARRY,
    SLOT_GH200_RULES, SLOT_LIGHT, SLOT_ORDER_BLOCKS, SLOT_ROWS, SLOT_SERIES,
    SLOT_TARGETS, SLOT_UNSTORED, SLOT_WARPS, Carry, Exchange, SlotArea,
    SlotAsk, SlotMapping, SlotPass, SplitChoice, at_once, plan_exchange,
    read_again, row_lanes, rows_in_turn, rows_read, slot_ahead, slot_areas,
    slot_asks, slot_budget, slot_carry, slot_code, slot_cover, slot_halves,
    slot_handed, slot_leaves, slot_lines, slot_needs, slot_one_round,
    slot_orders, slot_passes, slot_read, slot_registers, slot_rows,
    slot_series, slot_shuffles, slot_tails, slot_terms, slot_warps, slot_width,
    slot_widths, slots_plan, split_mapping, wrapped_mapping)
from tensorforge.plan.element_group.tile import (
    BF16X6_TWO_PASS_ROWS, RING_HOLDS, SCHEDULE_BYTES, SPLIT_RESTART, STAR_ROWS,
    STAR_SLOTS, STAR_SUMS_PAST_BF16X6, TILE_ACCUMULATORS, TILE_BANDS,
    TILE_CHUNK, TILE_CHUNK_SLOTS, TILE_OUTPUT_KEEP, TILE_PRODUCER_WARPS,
    TILE_TCGEN05, TILE_UNROLLED_ROWS, TMEM_BUDGET, ElementGroup, TileRows,
    accuracy_split, asynchronous, bf16x6_2_fits, bulk_input, bulk_rows,
    chunk_floats, chunk_volume, chunked_input, drain_halves, ffma_split,
    folded, fuse, fuse_refusal, groups_asked, halves, handoffs_asked,
    input_ahead_asked, input_chunks, input_issue_asked, issue_asked, kept_span,
    lower, operator_slots_tried, output_asked, output_geometry, output_notes,
    output_of, output_refusal, output_volume, precision_notes, prepared,
    prepared_table, producer_refusal, ring_asked, ring_chunks, ring_hold,
    ring_notes, ring_volume, rowless, scaled_product, schedule_asked,
    second_stages, shared_bytes, slots_asked, spans_asked, split, split_asked,
    split_chosen, split_notes, star_asked, star_mixes, star_notes, star_rows,
    star_sums, star_volume, streamed, sums_spill_inline, table_elements,
    table_type, tables_asked, tile_asked, tile_chunks, tile_depth, tile_drain,
    tile_dslots, tile_groups, tile_handoffs, tile_input_ahead,
    tile_input_issue, tile_input_reads, tile_input_rounds, tile_input_stride,
    tile_issue, tile_lowered, tile_notes, tile_output, tile_pass_bounds,
    tile_pass_chunks, tile_passes, tile_plan, tile_refusal, tile_restart,
    tile_schedule, tile_slots, tile_split, tile_tables, tile_tmem, tile_wait,
    tile_warps, tiled, wait_asked, wgmma_bulk_geometry)
from tensorforge.plan.element_group.turned import stored_as

__all__ = ['ASYNC_LOWERINGS', 'ASYNC_N', 'AUTO_LANES', 'AUTO_READ_THEN_ADDED',
           'AUTO_SLOTS', 'AUTO_SLOT_TARGETS', 'BF16X6_2', 'BF16X6_BLOCK',
           'BF16X6_BLOCK_PLAN', 'BF16X6_PLAN', 'BF16X6_TWO_PASS_ROWS',
           'BROADCASTS', 'DEFAULT_ELEMENTS', 'DISPATCH_CHOICES',
           'DRAINED_SPLITS', 'ELEMENTS', 'FEW', 'FFMA_SPLITS', 'FMA_FORMS',
           'FORMS', 'FORM_CHOICES', 'FORM_WORDS', 'HALF_READERS', 'HALVES',
           'LANES_ONLY_CHOICES', 'LANES_ONLY_KINDS', 'LANE_ANCHORS',
           'LANE_CLASSES', 'LANE_COLUMNS', 'LANE_HOLDS', 'LANE_LITERALS',
           'LANE_LITERAL_CAP', 'LANE_RANGES', 'LANE_REGISTERS', 'LANE_VALUES',
           'LANE_WARPS', 'LOWERING', 'MANY', 'MATRIX', 'MATRIX_LOWERINGS',
           'MIN_ELEMENTS', 'MMA_WARPS', 'MORE', 'NINE', 'OPERATOR_WARPS',
           'PART_UNITS', 'POINTER_BYTES', 'PRODUCER_SLOTS', 'PRODUCER_WARPS',
           'RING_CHUNK', 'RING_HOLDS', 'RING_SLOTS', 'SCHEDULE_BYTES',
           'SHARED_RESERVE', 'SLOT_AHEAD', 'SLOT_AHEAD_ROWS',
           'SLOT_AREA_BLOCKS', 'SLOT_CARRY', 'SLOT_GH200_RULES', 'SLOT_LIGHT',
           'SLOT_ORDER_BLOCKS', 'SLOT_ROWS', 'SLOT_SERIES', 'SLOT_TARGETS',
           'SLOT_UNSTORED', 'SLOT_WARPS', 'SMALL_EXTENT', 'SM_REGISTERS',
           'SPLITS', 'SPLIT_BYTES', 'SPLIT_NAMES', 'SPLIT_PARTS',
           'SPLIT_RESTART', 'SPLIT_ROWS', 'STAR_ROWS', 'STAR_SLOTS',
           'STAR_SUMS_PAST_BF16X6', 'TARGETS', 'TCGEN05_ROWS',
           'TF32_HALVES_BY_WHOLE', 'TILE_ACCUMULATORS', 'TILE_ARCHS',
           'TILE_BANDS', 'TILE_CHUNK', 'TILE_CHUNK_SLOTS', 'TILE_COSTS',
           'TILE_LATENCY', 'TILE_OUTPUT_KEEP', 'TILE_PRODUCER_WARPS',
           'TILE_REGISTERS', 'TILE_SLOTS', 'TILE_SPLIT', 'TILE_TCGEN05',
           'TILE_UNIT', 'TILE_UNROLLED_ROWS', 'TMEM_BUDGET', 'WARPGROUP_WARPS',
           'WORK_SPAN', 'Alike', 'Buffer', 'Carry', 'Cones', 'DispatchChoice',
           'ElementGroup', 'Exchange', 'Flag', 'FormChoice', 'GroupSection',
           'Kind', 'Lanes', 'LanesOnlyChoice', 'Product', 'Role', 'RowEntry',
           'RowFactor', 'RowNumbers', 'RowPart', 'RowSum', 'Series',
           'SlotArea', 'SlotAsk', 'SlotMapping', 'SlotPass', 'SplitChoice',
           'Stage', 'Step', 'Taken', 'Terms', 'TileRows', 'TileUnits',
           'accuracy_asked', 'accuracy_split', 'alike_notes', 'async_plan',
           'async_staging', 'async_terms', 'asynchronous', 'at_once',
           'auto_plan', 'auto_takes', 'bf16x6_2_fits', 'bf16x6_2_plan',
           'block_rows', 'blocked_output', 'bulk_input', 'bulk_rows',
           'chunk_floats', 'chunk_volume', 'chunked_input', 'classify',
           'condition', 'copied_columns', 'copy_refusal', 'dispatch_choice',
           'dispatch_rows', 'drain_halves', 'engine_elements', 'ffma_split',
           'fill', 'fma_form', 'folded', 'form_accuracy', 'form_choice',
           'fuse', 'fuse_refusal', 'groups_asked', 'halvable', 'halves',
           'handoffs_asked', 'held_off_sum', 'input_ahead_asked',
           'input_chunks', 'input_issue_asked', 'issue_asked', 'kept_span',
           'kept_tiles', 'known_number', 'lane_anchors', 'lane_columns',
           'lane_elements', 'lane_grf', 'lane_holds', 'lane_literal_cap',
           'lane_literals', 'lane_registers', 'lane_values', 'lanes_only',
           'lanes_only_choice', 'lanes_only_decline', 'lanes_only_kind',
           'lanes_only_nvidia', 'lanes_only_row', 'lanes_plan', 'lower',
           'matrix_enabled', 'matrix_shape', 'merge_refusal',
           'mixed_projections', 'mixes_intermediate', 'nonzero_terms',
           'operator_nonzeros', 'operator_numbers', 'operator_slots_tried',
           'operator_work', 'output_asked', 'output_columns',
           'output_geometry', 'output_notes', 'output_of', 'output_refusal',
           'output_volume', 'own_number', 'phase_refusal', 'plan',
           'plan_exchange', 'plan_form', 'planned', 'precision_notes',
           'prefer_mma_sync', 'prepared', 'prepared_table', 'producer_refusal',
           'read_again', 'read_then_added', 'register_budgets', 'ring_asked',
           'ring_chunks', 'ring_hold', 'ring_notes', 'ring_volume',
           'roles_notes', 'row_lanes', 'row_notes', 'rowless', 'rows_in_turn',
           'rows_read', 'scaled_product', 'schedule_asked', 'second_stages',
           'separate_results', 'series_of', 'shared_bytes', 'slot_ahead',
           'slot_areas', 'slot_asks', 'slot_budget', 'slot_carry', 'slot_code',
           'slot_cover', 'slot_decline', 'slot_halves', 'slot_handed',
           'slot_leaves', 'slot_lines', 'slot_needs', 'slot_one_round',
           'slot_orders', 'slot_passes', 'slot_read', 'slot_registers',
           'slot_rows', 'slot_series', 'slot_shuffles', 'slot_signature',
           'slot_tails', 'slot_terms', 'slot_warps', 'slot_width',
           'slot_widths', 'slots_asked', 'slots_plan', 'spans_asked', 'split',
           'split_asked', 'split_chosen', 'split_mapping', 'split_notes',
           'split_of', 'split_plan', 'split_results', 'split_rows',
           'star_asked', 'star_mixes', 'star_notes', 'star_rows', 'star_sums',
           'star_volume', 'step_refusal', 'stored_as', 'streamed',
           'sums_spill_inline', 'table_elements', 'table_rows', 'table_type',
           'tables_asked', 'taken_rows', 'taken_up', 'tf32_operands',
           'tf32_refusal', 'tile_asked', 'tile_chunks', 'tile_depth',
           'tile_drain', 'tile_dslots', 'tile_groups', 'tile_handoffs',
           'tile_input_ahead', 'tile_input_issue', 'tile_input_reads',
           'tile_input_rounds', 'tile_input_stride', 'tile_issue',
           'tile_lowered', 'tile_notes', 'tile_output', 'tile_pass_bounds',
           'tile_pass_chunks', 'tile_passes', 'tile_plan', 'tile_refusal',
           'tile_restart', 'tile_schedule', 'tile_slots', 'tile_split',
           'tile_tables', 'tile_tmem', 'tile_units', 'tile_wait', 'tile_warps',
           'tiled', 'under_conditions', 'unread', 'unstored', 'wait_asked',
           'wgmma_bulk_geometry', 'why_unread', 'wrapped_mapping',
           'written_once']

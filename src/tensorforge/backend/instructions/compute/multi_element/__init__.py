# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A section in the multi-element layout (`plan.element_group`),
lowered: a block is a group of E warps, one a multiplication and one an
element, and the batch loop hands it E consecutive elements a trip
(`Trip.ELEMENT_GROUP`).  Two instructions write the section:

* `MultiElementOperators`, ahead of the loop: the section's batch-constant
  operators, copied once into the block's shared memory by every thread of
  the block, as they are stored -- or only their nonzeros, packed, where a
  step walks those (`element_group.Terms`).
* `MultiElementSection`, the loop's body.  A trip:

  1. each warp copies its element's operands -- the group operands and the
     small ones the section reads -- into the group's buffers, element-outer
     (`element_group.Buffer`), through its own pointers, by asynchronous
     copies (`cp.async`) that `pir.wrap` takes a trip ahead where it can:
     the first `Options.move_distance` of them, into a second stage where
     `Options.enable_multibuffer` asks and the plan has the room
     (`element_group.second_stages`).  Or, where the plan has a ring
     (`GroupSection.ring`, `Options.element_producer`), a producer warp
     behind the element warps fills its slots trips ahead -- a bulk copy a
     column where the copy takes the box, a cell a copy otherwise --
     and the element warps, a role of their own, take each slot as its
     bytes land and give it back once done (`MultiElementSection._ring`);
  2. the section's steps run in order, each by its lowering (`LOWERINGS`),
     reading the staged operators and the group's buffers, writing an
     intermediate's buffer or the section's output;
  3. an FMA form writes an output per element, under the element's mask,
     as read-modify-write where the step accumulates; the matrix tiling
     writes it from the accumulators, a cell through its row's element's
     pointer, which each warp shares with the block in the trip
     (`_Trip.publish`), null where its element is masked.

The lowerings are the FMA forms, `fma` for an operator product and `rows`
for a mixing one -- the warp of an element computes that element's outputs
of the step, a lane an output, each product of the step adding only into
its own window of the destination -- and the matrix tiling of an operator
step (`mma_sync`, `dmma`; `_matrix`), which reads the same buffers: A from
the group operand's (by ldmatrix in F32, where the buffer is pitched for
it -- both TF32 halves where the star step wrote them,
`element_group.Buffer.halves`), B from the operator's stage, and D
reaching its consumer's buffer, or the output from the accumulators: one
reduction a cell (`red.global.add`), a store where the step assigns.
Where the operators' nonzeros are known, `fma` walks only those
(`_sparse`): a lane executes the nonzeros of its output's row, the rows
sorted so that a warp's lanes walk about as many each.

The lanes form (`element_group.Lanes`) is lowered by `_lanes` instead: a
lane its element, read and written through its own pointers -- 16 bytes of
a column at a time where that is one aligned access -- the warps of the
block each a share of the output, nothing staged and no barrier.  Every
step's lowering there is `lane`, and a column is evaluated backwards from
the output (`_LaneTrip`).  Its slot form (`element_group.SlotMapping`,
`_slots`) lays the lanes out by a lead instead: a lane one column of its
element, several lanes an element, each warp its own elements, and a
mixing product's other columns brought by shuffles (`_SlotTrip`).

The instructions place their barriers themselves, as every builder does:
the block's barrier after the operators' copy, one at the head of each trip
(the last trip's reads before this trip's writes -- the barrier the loop
ends a trip with is the multiplication's, a warp's), and one ahead of a step
that reads a buffer written since the last.  They are what a build without
the barrier optimization (`Options.enable_sync_block_opt`) keeps; with it,
the barrier placement (`pir.barriers`) derives them from the buffers'
accesses.  They are block barriers.  With the FMA forms a warp reads only
its own element's rows, but a buffer is the block's, and the matrix
engines' products read across warps.
The parts, each building on those before it: `access`, how an operand is
addressed and read; `roles`, what a warp of the block does; `rings`, what is
streamed; `operators`, what is staged ahead of the loop; `steps`, a trip and
its lowerings on the FMA units and the synchronous engine; `star`, the star
step folded into a tile; `wgmma` and `tcgen05`, the asynchronous engines;
`lanes`, the first form of the FMA units that stages nothing; `rowpart`, what
the second takes by rows ahead of its columns; `turns`, what it does for one
member of a family after the other, and `slots`, that form; `section`, the
loop's body.
"""

from tensorforge.backend.instructions.compute.multi_element.access import (
    UNROLL)
from tensorforge.backend.instructions.compute.multi_element.operators import (
    MultiElementOperators, MultiElementRelease, tmem_columns)
from tensorforge.backend.instructions.compute.multi_element.section import (
    LOWERINGS, MultiElementSection)

__all__ = ['LOWERINGS', 'UNROLL', 'MultiElementOperators',
           'MultiElementRelease', 'MultiElementSection', 'tmem_columns']

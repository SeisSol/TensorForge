# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Which arrangement computes a contraction.

The companion of :mod:`tensorforge.backend.placement`, and split along the
same seam.

*Legality* is what the operation and the target allow.  A matrix core owns the
lane-to-register mapping of its fragments, so an arrangement that has already
changed that mapping cannot hand it operands; an instruction whose tile does
not fit the thread count cannot be issued at all.  These are facts, and a
kernel that gets one wrong is wrong -- usually silently, since the generated
code still compiles and the numbers are merely not the ones asked for.

*Preference* is which of the legal arrangements is worth taking.  Matrix cores
against a broadcast chain against the plain nest is a throughput question with
a different answer per target and, eventually, per shape.  A kernel that gets
one wrong is slow.

The arrangements are four, and they are distinguished by *where the operand
that is not spread over the lanes comes from* -- which is the question every
one of them answers differently, and the only one that separates them:

* the nest reads it from memory, staged or in place;
* the broadcast chain moves it between lanes and multiplies;
* DPP does the same move as a modifier on the multiply itself;
* a matrix core takes both operands as fragments and does the move internally.

Vector width is deliberately not one of them.  Packing the lead dimension into
`float2`/`float4` is a change to how wide each of these steps is, not a
different arrangement, so it lives on the instruction as `lead_width` and each
arrangement says for itself whether it can be handed an operand at that width.
It is not asked here, because the answers differ and one of them is derived:
a matrix core reads the route from its operand's layout to its fragment's,
while a broadcast chain indexes the lanes and has been given no conversion at
all.  Staging into a scratch shared buffer is likewise not an arrangement:
where an operand is copied to is :mod:`placement`'s question, and the nest
reads the answer without knowing which of them asked.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, FrozenSet, Iterable, Optional, Protocol, Tuple

from tensorforge.backend.symbol import LeadIndex
from tensorforge.common.basic_types import Datatype

from .bitlayout import BitLayout, from_register_layout


class Strategy(Enum):
    """How the products of a contraction get emitted."""

    #: The generic loop nest.  Always legal, and the only arrangement that
    #: needs nothing of the target.
    GENERIC = 'generic'
    #: One of the operand's lanes broadcast to all of them, then a scalar FMA
    #: per product.  The broadcast is a real cross-lane instruction under SPMD
    #: -- `readlane`, `group_broadcast` -- and an element read out of the
    #: work-item's own vector under an explicit one, which is the whole
    #: difference in what it costs.
    BROADCAST = 'broadcast'
    #: The same arrangement with the broadcast folded into the multiply as an
    #: instruction modifier, so it is not an instruction of its own.
    DPP = 'dpp'
    #: A matrix core: both operands as fragments, the lane distribution fixed
    #: by the instruction rather than by the loop.
    MATRIX = 'matrix'


@dataclass(frozen=True)
class ComputeShape:
    """What the choice is made from.

    Deliberately without a writer, a symbol or a context: legality is a
    question about the shape and the target, and keeping it answerable from
    numbers is what lets it be asserted directly instead of inferred from
    generated text.
    """

    #: Lanes the lead dimension is spread over.
    threads: int
    #: Type the sum is kept in.  The role legality is asked about: a matrix
    #: instruction is selected by the accumulator it produces, and the operand
    #: types are what an emulated path then has to reach it from.
    accumulator: Datatype
    #: Whether the second operand is stored sparsely, which decides both how
    #: it is read and which arrangements can read it that way.
    sparse: bool
    #: Whether the lowering holds a whole wave per work-item.  Not a property
    #: of the hardware: the same target admits both, and what a cross-lane
    #: broadcast costs differs between them by more than its spelling.
    explicit_simd: bool

    #: Elements the leading dimension spans, and steps the contraction takes.
    #: 0 where the caller does not know them -- a count that reads an extent
    #: of 0 treats it as one tile rather than as nothing, so an unfilled pair
    #: narrows what a ranking can tell apart without making it wrong.
    lead: int = 0
    depth: int = 0

    #: Scalars the first operand occupies per logical element, from
    #: `Tensor.storage_parts`.  One for every operand a frontend describes;
    #: more where the generator decided to keep it *prepared* in memory, and
    #: then the staging is per part.
    #:
    #: On the shape rather than passed beside it because the plan and the
    #: emission have to agree about it, and the shape is already what they
    #: both answer from.
    a_parts: int = 1
    #: How the lead operand holds the elements a fragment covers, or `None`
    #: where the caller has not derived it.  A *layout*, not the width it is
    #: derived from: every arrangement's question about a packed operand is
    #: "can I take this distribution", which a number can only stand in for.
    #: See :func:`lead_layout`.
    lead_layout: Optional[BitLayout] = None
    #: Whether the lead operand is the same for every multiplication --
    #: batch-constant, `Addressing.NONE` -- so that the multiplications sharing
    #: a wave read the same rows of it.  What an arrangement needs before it
    #: may hand one multiplication's read to its neighbors (AMD's `blgp`).
    a_uniform: bool = False
    #: Whether the second operand sits in shared memory where an earlier
    #: operation stored it, as the frontend described it: what an arrangement
    #: reading other multiplications' elements of it reads them out of
    #: (`MatmulOperands.B_shard`).
    b_shared: bool = False
    #: Whether the lead operand lies in memory in its own order along one
    #: contraction axis, so that step `k + p` in the `p`-th multiplication's
    #: lanes is one shift of step `k` (`MatmulOperands.A_wave`).
    a_wave: bool = False
    #: Whether the lanes can read the second operand by the contraction, as
    #: every vendor path does.  A register image spread along another of its
    #: dimensions they cannot, and the nest computes such a product whatever
    #: the plan names (`MultilinearInstruction._lane_readable_by_reduction`).
    b_readable: bool = True


def lead_layout(threads: int, width: int) -> Optional[BitLayout]:
    """How the lead operand holds the `threads` elements a fragment covers.

    Derived where the plan is made, from the index the emitter will build.
    That is the whole of it: the distribution is derivable from the access --
    `layout_of` does exactly this and `LeadIndex.layout()` is what it reads --
    but every caller of `layout_of` sits inside the emission, so by the time
    a layout exists there the arrangement has been chosen and an operand in
    the wrong one can only be refused.  Asking `LeadIndex` here rather than
    writing a `LaneAxis` out by hand is what keeps the plan's reading and the
    emitter's the same reading.

    The index space is the *fragment's*, and it is worth saying because the
    two candidates differ by `width`: the lead dimension spans `threads *
    width` elements per slot, and a fragment covers `threads` of them, one
    per lane.  Those are the ones this describes -- at width `w` they sit in
    `threads / w` lanes, `w` to a register -- so the comparison against a
    fragment layout is between two statements about the same elements.
    """
    index = LeadIndex(0, block=threads, stride=1, width=width)
    return from_register_layout(index.layout(), (threads,), (width,))


def is_contraction(operands: int) -> bool:
    """Whether anything but the nest could compute this at all.

    One condition, and it is not a preference: every arrangement below names
    an `A` and a `B`, and a product of three or more operands has no such
    split, so only the nest walks it.

    The lead width is not a second condition here.  Refusing a packed operand
    for every arrangement on every target at once would be a refusal owned by
    none of them, and the reasons are not the same reason -- a matrix core
    cannot take a packed operand because the fragment wants those elements
    across the lanes, a broadcast chain because it indexes an element per lane
    and has been given no conversion.  A shared refusal also cannot lift for
    one target: the moment a route is emitted somewhere, the condition here
    would have to grow a vendor it does not know.  So each `strategies`
    answers for its own arrangements, and this asks only what is true of the
    operation itself.
    """
    return operands == 2


def legal_strategies(offered: Iterable[Strategy]) -> FrozenSet[Strategy]:
    """What may be emitted for this shape on this target.

    Whatever the target offers, and the nest -- which is always available and
    is why every other arrangement is free to decline.
    """
    return frozenset(offered) | {Strategy.GENERIC}


#: The order of a target without matrix paths: the nest, which is correct
#: and slow.
DEFAULT_ORDER: Tuple[Strategy, ...] = (Strategy.GENERIC,)


def choose_strategy(legal: FrozenSet[Strategy],
                    order: Tuple[Strategy, ...]) -> Strategy:
    """The first legal arrangement in the target's `order`
    (`MatrixPaths.ORDER`)."""
    for strategy in order:
        if strategy in legal:
            return strategy
    return Strategy.GENERIC


class MatrixPaths(Protocol):
    """What a target's matrix module answers (`paths.matrix_paths`).

    One module per vendor -- `primitives.nvidia`, `primitives.amd`,
    `primitives.intel` -- and every question the dispatch in
    `MultilinearInstruction` asks goes to the same one, so that what gets
    emitted and what gets reserved for it cannot be answered by two tables
    that then disagree.  So does the tuner's (`widths`), for the same reason:
    a width it offers is one the emitter then takes.

    One more answer is optional and so not a member: `row_caps(shape, n,
    ctx)`, what the matrix path does with a product's columns past its last
    whole tile (`compute.rowpack.RowCaps`, read by `Options.row_packing`);
    a module without it takes only `auto`.  Intel's answers.  Where the
    others decide it today, to be answered there later: NVIDIA's
    per-element `mma.sync` in `nvidia.matmul` (`TAIL_MAX`, `TAIL_MODES`),
    the multi-element tiles in `element_group.fill` (dense), AMD's stacked
    tiles in `amd.stacked.stacked_plan` (a DPP span, or `padded`), its
    lane-batched MFMA in `amd.tiling.boundary`.  And `surface_order(order,
    ctx)`: an operator copy's order (`prepared_order`) laid out as a 2D
    surface the matrix path reads by block messages, or None
    (`Tensor.storage_surface`, `MatmulOperands.A_block2d`); Intel's SPMD
    lowering answers (`Options.sycl_dpas_block2d`).  And `declines(span,
    shape, ctx)`: whether `matmul` is known to hand a span of its own plan
    over `shape` back to the nest, which then computes the whole product; no
    operand is stored in the plan's order there
    (`MultilinearInstruction._reads_prepared`).  AMD's answers.
    """

    #: The order the target takes the legal arrangements in.  Preference
    #: only: every entry is already legal by the time this is read.  The
    #: eventual producer of this order is a cost model with the instruction
    #: throughputs and the register pressure in hand; until there is one, a
    #: fixed order per target states the same claim in a form that can be
    #: replaced wholesale rather than unpicked from the dispatch.  The nest
    #: is last, since it is legal for every shape.
    ORDER: Tuple[Strategy, ...]
    #: Whether an order `prepared_order` states holds for every reader of the
    #: operand, so that one with other readers may be offered one.
    ORDERS_EVERY_READER: bool
    #: Whether `matmul` keeps the sum of products that add into one output in
    #: the instruction's accumulators from the first to the last
    #: (`MatmulOperands.chain`, `compute.dchain`).  A module that answers per
    #: build says so in `d_chains(ctx)` instead (`multilinear._keeps_chains`),
    #: and one where no chain should end in an output the kernel reads again
    #: states `D_CHAIN_READ_AFTER = False` (`dchain._read_after`); both
    #: optional.  What a chain keeps its sum in is `chain_tile`'s answer.
    D_CHAINS: bool
    #: Whether a product that adds into its output on its own is a chain of
    #: one too, read into the accumulators and written from them, rather
    #: than added through its epilogue (`dchain.link`).
    D_CHAIN_SINGLES: bool
    #: Whether a chain may span the trips of a merged run, the loop carrying
    #: its accumulators (`dchain.DChain.loop`, `AccumulatorChain.phase`).
    D_CHAIN_LOOPS: bool

    def strategies(self, shape: ComputeShape, ctx) -> FrozenSet[Strategy]:
        """The arrangements this target can emit for `shape`."""

    def plan(self, strategy: Strategy, shape: ComputeShape, n: int,
             ctx) -> Tuple['Span', ...]:
        """How `strategy` is laid out over the `n` columns of the output."""

    def matmul(self, writer, ops, ctx, span: 'Span') -> bool:
        """Emit one span of the plan, or decline and leave the body as it
        was."""

    def convergence(self, strategy: Strategy, shape: ComputeShape, n: int,
                    ctx) -> Any:
        """How far the threads have to run in step for `strategy` over
        `shape`, as a `Uniformity`, or None where it asks nothing.  Over the
        `n` columns `plan` lays out, since which instruction runs can depend
        on them.  Where the region around the product is entered together
        less far than that, the plan takes the next arrangement of `ORDER`
        (`MultilinearInstruction.confine`)."""

    def order_before_packing(self, shape: ComputeShape, ctx) -> bool:
        """Whether an operand this target offers an order is better stored
        in it than packed (`MultilinearInstruction.settle_storage`), which
        otherwise goes first."""

    def chain_tile(self, shape: ComputeShape, extents, ctx) -> Any:
        """What `matmul` keeps the sum of a chain of products in on this
        target (`MatmulOperands.chain`, `compute.dchain`): the tile it issues
        for `shape` -- its rows `m`, its columns `n`, the type `d` it
        accumulates in, a `mode` the members of one chain share -- and the
        rows `block` its tiles are walked in; or a string saying why this
        shape keeps no chain here.  `extents` is `(lead, columns, depth,
        start)` as the matrix paths see the operation
        (`MultilinearInstruction._matrix_extents`)."""

    def reads_shared(self, shape: ComputeShape, ctx) -> bool:
        """Whether `matmul` reads a second operand that an earlier operation
        stored in shared memory there, rather than out of a register image
        the operation stages it into (`MultilinearBuilder._make_load_op`):
        a path that reads it across the lanes of several multiplications
        reads it where they all can."""

    def prepared_order(self, shape, dtype, ctx, columns=0, lead=0, depth=0,
                       threads=32, corner=(0, 0), rows=None,
                       head=0) -> Any:
        """The order this target would read a two-dimensional A operand in,
        or None (`MultilinearInstruction._offer_order`).  `head` is where the
        contraction starts inside the shared operand's first block of
        `threads` steps, for an order that pairs the two."""

    def widths(self, threads: int, accumulator, ctx) -> Tuple[int, ...]:
        """The output columns one issue of the matrix instruction may cover
        for a contraction at `threads` lanes accumulating in `accumulator`,
        narrowest first: what `Options.matrix_columns` chooses among, and
        what `generators.tuning` offers it."""


# -- laying the arrangements out over the output --------------------------- #

@dataclass(frozen=True)
class Span:
    """One arrangement over a half-open range of the output's second index.

    A contraction does not have to be computed by a single arrangement, and on
    one target it already is not: a matrix core covers whole tiles and the
    columns left over go through a chain, because two or three of them are
    cheaper padded into a block and one is cheaper not.  That is a genuine
    choice with a cost behind it, and stating it as a span makes it one the
    caller can see -- rather than a handoff between two emitters, where the
    only way to find out what was decided is to read the generated code.

    The lead index is not divided.  Every arrangement here spreads it over the
    lanes, so a split along it would cut a wave in half; the second index is
    walked by the loop and cuts freely.
    """

    strategy: Strategy
    #: First column this arrangement computes.
    start: int
    #: One past the last.
    stop: int

    def __len__(self) -> int:
        return max(0, self.stop - self.start)


def whole(strategy: Strategy, n: int) -> Tuple[Span, ...]:
    """One arrangement over the whole output."""
    return (Span(strategy, 0, n),)


def covers(plan: Iterable[Span], n: int) -> bool:
    """Whether this plan computes every column exactly once.

    A gap is a column nobody writes and an overlap is one two arrangements
    both accumulate into; the second is the quieter of the two, since the
    stores still land and only the value is wrong.

    The nest is special-cased rather than ranged: `_nonleading_dim` walks the
    whole output and takes no bounds, so a plan may name it only as the whole
    plan.  Giving it a range is the change that would lift that.
    """
    spans = [span for span in plan]
    if not spans:
        return n == 0
    if any(span.strategy is Strategy.GENERIC for span in spans):
        if len(spans) != 1:
            return False
    if any(len(span) <= 0 for span in spans):
        return False
    if spans[0].start != 0 or spans[-1].stop != n:
        return False
    return all(a.stop == b.start for a, b in zip(spans, spans[1:]))

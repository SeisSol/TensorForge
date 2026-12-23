# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""AMD code generation for the multilinear kernel.

`multilinear.py` enters through what its dispatch asks of every vendor
module -- `strategies`, `plan`, `convergence`, `prepared_order` and
`matmul` -- and the tuner through `widths`, and nothing else.  The modules
below are layered in dependency order:

* `arch`     -- which family a target is
* `caps`     -- what its runtime defines
* `features` -- which LLVM subtarget features it has
* `catalog`  -- what a matrix instruction is
* `layouts`  -- where each element of its operands sits
* `reorder`  -- how to build a fragment from the nest's registers
* `relayout` -- which instruction turns one lane distribution into another
* `select`   -- which instruction width to use
* `emitters` -- how to write one instruction down
* `codegen`  -- the kernel
* `stacked`  -- a wave's multiplications stacked along a `k = 4` M
* `unused`   -- matrix paths kept for repair, with no call site

The split between `arch` and `caps` is the load-bearing one: a family
predicate standing in for a capability would let gfx900 emit a call to a
template that has only a declaration there.

Everything here is reachable through the call graph from the entry points
`multilinear.py` uses -- not merely covered by some test -- or is listed as
kept on purpose.  `tests/test_amd_reachability.py` keeps the property.
"""

from dataclasses import replace

from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.prepare import BF16_PARTS

from ... import bitlayout, broadcast, packing
from ...routes import lead_route as routes_lead_route
from ...strategy import Span, Strategy, whole

from .arch import amdarch, cdna2, gfx1250, gfx1251, rdna
from .caps import has_fmacdpp4, has_fmacdpp8, has_fmacdpp16
from .catalog import (DEFINED_SPLITS, DEFINED_TRANSPOSES, MANTISSA,
                      MATRIX_OPS, MFMA_TILES, emu_tile_for, emu_tiles,
                      NOT_MODELED, Call, Fragment, MatrixOp,
                      MfmaTile, lane_batched_ops, mfma_tile_for, ops_for,
                      usable_mfma_tiles)
from .features import FEATURE_TARGETS, has_feature, wave_size
from .layouts import (DOCUMENTED_BITS, FRAGMENT_BITS, Provenance, covers,
                      established, position, provenance)
from .reorder import (BANK, FED_BY, IDENTITY_DPP, ROW, Gather, Move,
                      Select, Exchange, a_exchange, accumulator_cost,
                      accumulator_gathers, broadcast_feeds_a,
                      fragment_cost, fragment_moves)
from .codegen import (PACK_BF16, accumulator_direct, hfma, matmul32,
                      matmulemu, matmuldpp, nothing_to_spread)
from .exchange_codegen import (exchange_op, exchange_ops, exchange_order,
                               matmul_exchange)
from .tiling import (EMULATION, EXCHANGE, Fit, Scheme, boundary,
                     candidates, choose, issues, offers, rank,
                     spare_products, widths)
from .emitters import fmadpp, fmadpp4, fmadpp8, fmadpp16, fmascalar
from .relayout import (BROADCAST, MOVDPP16, RELAYOUTS, RUNGS,
                       TRANSPOSE4X4, Relayout, find_relayout, reach,
                       takes)
from .select import (BroadcastForm, MATERIALIZE_FROM, broadcast_form,
                     dpp_move_instructions, dual_issue_fma_lanes,
                     packed_broadcast, packed_broadcast_pays,
                     packed_fma_lanes,
                     select_broadcast_form, select_fmadpp_step,
                     wanted_fmadpp_step)
from .unused import (mfma_emu_bf16_f32, mfma_emu_f16_f32, mfma_emu_int8,
                     wmma3atom)
from .stacked import emulated as stacked_emulated
from .stacked import instruction as stacked_instruction
from .stacked import (matmul_stacked, serves, stacked_chain_tile,
                      stacked_plan, stacked_reads_shared, stacks)

__all__ = [
    'amdarch', 'cdna2', 'gfx1250', 'gfx1251', 'rdna',
    'has_fmacdpp4', 'has_fmacdpp8', 'has_fmacdpp16',
    'FEATURE_TARGETS', 'has_feature', 'wave_size',
    'Call', 'Fragment', 'MatrixOp', 'MATRIX_OPS', 'MANTISSA',
    'DEFINED_SPLITS', 'emu_tile_for', 'matmulemu', 'EMULATION',
    'EXCHANGE', 'Scheme', 'Fit', 'exchange_op', 'exchange_ops',
    'matmul_exchange', 'emu_tiles', 'candidates', 'issues',
    'rank', 'spare_products', 'widths',
    'NOT_MODELED', 'ops_for',
    'MfmaTile', 'DEFINED_TRANSPOSES', 'MFMA_TILES', 'usable_mfma_tiles',
    'lane_batched_ops', 'mfma_tile_for',
    'DOCUMENTED_BITS', 'FRAGMENT_BITS', 'Provenance', 'covers', 'established',
    'position', 'provenance',
    'BANK', 'FED_BY', 'IDENTITY_DPP', 'ROW', 'Gather', 'Move', 'Select',
    'broadcast_feeds_a', 'Exchange', 'a_exchange',
    'accumulator_cost', 'accumulator_gathers',
    'fragment_cost', 'fragment_moves',
    'wanted_fmadpp_step', 'select_fmadpp_step',
    'BroadcastForm', 'MATERIALIZE_FROM', 'broadcast_form',
    'dpp_move_instructions', 'dual_issue_fma_lanes', 'packed_broadcast',
    'packed_fma_lanes', 'select_broadcast_form',
    'Relayout', 'RELAYOUTS', 'BROADCAST', 'MOVDPP16', 'TRANSPOSE4X4',
    'find_relayout',
    'fmadpp', 'fmadpp4', 'fmadpp8', 'fmadpp16', 'fmascalar',
    'hfma', 'matmul32', 'matmuldpp', 'matmul',
    'mfma_emu_int8', 'mfma_emu_bf16_f32', 'mfma_emu_f16_f32', 'wmma3atom',
]


#: Matrix cores where a tile fits; the DPP chain otherwise, which is why F64
#: lands there without the order naming a type.  The plain broadcast chain
#: sits behind it and is reached only for a shape DPP declines, because the
#: two differ by whether the replication costs an instruction -- which is a
#: reason to rank them, not to offer only one (`strategy.MatrixPaths.ORDER`).
ORDER = (Strategy.MATRIX, Strategy.DPP, Strategy.BROADCAST, Strategy.GENERIC)

#: An order `prepared_order` states is this operation's, so an operand with
#: other readers is not offered one.
ORDERS_EVERY_READER = False

#: A chain of products keeps its sum in the accumulators of the stacked
#: tiles (`MatrixPaths.D_CHAINS`, `stacked_chain_tile`), whose D layout is the
#: register image; no other path here keeps one.
D_CHAINS = True

#: But a product on its own keeps its epilogue (`MatrixPaths.
#: D_CHAIN_SINGLES`): its D layout is the register image already, so a
#: chain of one saves no move, and the old value read into the
#: accumulators before the issues is what the first of them waits for,
#: where the epilogue adds it after the last.  SeisSol's `neighboringFlux`,
#: one product into `Q`, on MI300A at order 6 in double precision: 9 %
#: slower chained, 242 VGPRs against 171 -- 9 to 30 % at orders 4 and 6 in
#: either precision.
D_CHAIN_SINGLES = False

#: And a chain can span the trips of a merged run: the stacked tiles open it
#: ahead of the loop, issue into the accumulators the loop carries, and close
#: it behind (`MatrixPaths.D_CHAIN_LOOPS`, `stacked._emit`) -- where asked
#: (`Options.mma_d_layout_loops`), since the trips' epilogues add through
#: atomics that wait for nothing, and the chain's read ahead of the loop is
#: waited for: SeisSol's `localFluxAll` on MI300A +6 to +14 % chained in
#: double precision, within -9 to +3 % in single.
D_CHAIN_LOOPS = True


def strategies(shape, ctx):
    """What this target can emit for this shape.

    The DPP chain always: a broadcast modifier on the multiply needs nothing
    of the shape, and where the widest form does not link, `select.py` falls
    to a narrower one rather than to nothing.

    A matrix core where any of the schemes in `tiling` serves the shape,
    which is a structural question and not a family or a type one.
    `mfma_f64_16x16x4f64` spends two of its lane bits on the contraction, so
    the data operand carries the leading dimension there and the lane-batched
    loop cannot feed it; `MatrixOp.lane_batched` states that as one equation.
    F64 therefore lands on DPP -- where `fmacdpp16(double&, ...)` serves it --
    while the scheme that could feed it is not deployed, rather than because a
    condition names the type.

    A sparse second operand is read by linear index, which no fragment layout
    accepts and which the broadcast chain has no lane to replicate; the DPP
    chain has a branch for it and takes it alone.

    A packed lead operand is taken by the DPP chain and by nothing else here.
    The DPP chain indexes the lanes through the accessors, and at width `w`
    those hand it vectors: `A` and `C` hold `w` rows a lane, and `B` holds `w`
    contraction steps a lane, so one row share replicates `w` steps and each
    feeds `w` rows (`codegen._matmuldpp_wide`).  A sparse `B` is read through
    its linear image, whose entries the rows there do not describe, so it
    stays with the nest.  The readlane chain has been given no such
    conversion.

    The matrix core answers through `takes`: an operand at width one already
    arrives spread one element per lane, and above one it reaches a fragment
    that wants the rows in lane order only through the trip that is priced
    and not yet emitted.  The lane-batched scheme does not want that order
    (`componentwise`), so it takes the packed operand as it is, one component
    at a time.

    F64 reaches a matrix core where `Options.amd_matrix_k4` stacks the
    multiplications of a wave along `mfma_f64_16x16x4f64`'s M (`stacked`),
    which asks the shape for a batch-constant operator; F32 at sixteen lanes
    then takes `mfma_f32_16x16x4f32` the same way rather than the
    lane-batched tile.  gfx125x, which has no lane-batched tile, reaches its
    WMMAs there alone.
    """
    if bitlayout.packed(shape.lead_layout):
        offered = set()
        if (not shape.sparse
                and offers(shape.threads, shape.accumulator, ctx)
                and (takes(lead_route(shape)) or componentwise(shape, ctx))):
            offered.add(Strategy.MATRIX)
        if not shape.sparse:
            offered.add(Strategy.DPP)
        return frozenset(offered)
    offered = {Strategy.DPP}
    if not shape.sparse:
        # The same chain the DPP one fuses its broadcast into, available here
        # through `readlane`.  It cannot read a sparse operand, which is the
        # one thing the DPP branch does that this does not.
        offered.add(Strategy.BROADCAST)
        if (offers(shape.threads, shape.accumulator, ctx)
                or stacks(shape, ctx)):
            offered.add(Strategy.MATRIX)
    return frozenset(offered)


def lead_route(shape):
    """`routes.lead_route` with this target's rungs.

    Kept as a name here for the same reason `reach` is: `strategies` is
    this target's, and the rungs are not theirs to pass.
    """
    return routes_lead_route(shape, RUNGS)


def componentwise(shape, ctx) -> bool:
    """Whether the matrix core takes a packed lead operand as it is.

    `lead_route` answers for a fragment that wants the rows in lane order,
    and for a packed operand that is a permutation between lane weights and
    a trip through memory.  The lane-batched scheme does not want that order.
    Its lanes are independent rows -- the instruction's N times its block
    count is the wave, and no product crosses from one lane's row to another's
    -- so which row a lane holds is the kernel's business.  At width `w` lane
    `t` holds rows `w * t + c`, and component `c` of every lane is a
    lane-batched problem of its own: one element per lane, as the B fragment
    takes it (`codegen.matmul32`).

    Only for that scheme: the exchange and the emulated ones spend lane bits
    on the contraction and do want the order.
    """
    if not bitlayout.packed(shape.lead_layout):
        return False
    fit = choose(shape.threads, shape.accumulator, ctx, lead=shape.lead,
                 depth=shape.depth)
    return fit is not None and fit.scheme is Scheme.LANE_BATCHED


#: Whether a batch-constant lead operand is read once for the multiplications
#: sharing a wave and handed between them by the MFMA's `blgp`
#: (`codegen.matmul32`).  A switch, because it changes the loop as well: the
#: multiplications of a wave then take the same trips (`convergence`).
B_DUPLICATION = True

#: The wave of every target with a lane-batched MFMA (CDNA).
_MFMA_WAVE = 64


def wave_mults(threads, a_uniform, width=1, dtype=Datatype.F32) -> int:
    """How many multiplications of a wave read one lead operand together.

    `blgp` has the patterns for two -- the lower half of the wave's B operand
    to the upper, or back -- and for four, one quarter to all.  So a lead
    operand every multiplication reads alike, at lead width one, over 32 or
    16 lanes: one read of a wave's worth of distinct elements serves two or
    four contraction steps, where otherwise each step reads the same elements
    into every multiplication.  One everywhere else, which is the plain
    arrangement -- and for F64, whose MFMA spends the field on negation
    (CDNA3).
    """
    if (not B_DUPLICATION or not a_uniform or width != 1 or threads <= 0
            or dtype != Datatype.F32):
        return 1
    mults = _MFMA_WAVE // threads if _MFMA_WAVE % threads == 0 else 1
    return mults if mults in (2, 4) else 1


def convergence(strategy, shape, n, ctx):
    """How far the threads have to run in step for `strategy` over `shape`.

    A matrix instruction is the wave's whatever its mask says.  An MFMA
    "ignores exec mask from MODE and forces it to 1 for all threads" (CDNA 3
    and 4 guides, 7.1, "Control Behavior"), so under a condition it writes
    its result into the registers of the lanes outside as well.  The compiler
    takes those registers for untouched: LLVM frees, inside a branch, what
    only the other side still reads (`SIOptimizeVGPRLiveRange`).  In AMD's
    emulator the multiplications an element's flag held back lost their
    pointers to the next element that way, wherever their wave held one that
    was not held back -- `rotateFaceDisplacement` in single precision, whose
    operands are all the element's.  So the multiplications of a wave take
    the same trips through the batch loop, and a flag or the end of the batch
    masks what they write (`BatchLoop._declare_row_element`).  One that fills
    the wave decides for all of its lanes, and the branch around the block
    skips the instruction.

    A WMMA is treated alike.  The CDNA 5 guide wants EXEC all ones for it
    (7.12).  Those of RDNA 3 and 4 do not say what it does to the lanes
    outside, only that the hardware does not skip one whose mask is zero, as
    it may an ordinary vector instruction (3.2.3 and 3.2.2.1).

    Some arrangements read their neighbors besides, and need them there:
    `blgp` hands a lead operand from one multiplication of the wave to the
    others (`wave_mults`), the stacked tiles multiply every multiplication's
    element by one operator fragment, which each of them read steps of
    (`stacks`), and the 16-wide tile spreads a block's output over the wave,
    whose columns each multiplication gathers back out of the others' lanes
    (`accumulator_direct`).  On MI300A, at sixteen lanes and a batch of two,
    its columns 8 to 15 came back zero, those held by the two
    multiplications that had left the loop.

    A product the nest computes, because no lane can read its second operand
    by the contraction (`ComputeShape.b_readable`), issues no matrix
    instruction and asks for nothing.  Over a lead operand the batch shares
    it asks all the same, which it does not need.
    """
    from tensorforge.backend.pir.core import Uniformity
    if strategy is not Strategy.MATRIX or shape.threads >= wave_size(ctx):
        return None
    if not (shape.b_readable or shape.a_uniform):
        return None
    return Uniformity.MULTGROUP


def wide_chain_takes(shape, ctx) -> bool:
    """Whether the DPP chain would take a span of this packed shape.

    `_matmuldpp_wide`'s own conditions, asked before any body exists: whole
    vectors of contraction, and the packed form paying where the fused one is
    switched off (`FUSED_WIDE`).  Asked through `packed_broadcast_pays`, which
    leaves the body unmarked.  The one condition the chain also has that a
    shape does not carry is where the contraction starts; an odd start still
    declines there.
    """
    width = 1 << bitlayout.unpacked(shape.lead_layout)[1]
    if shape.sparse or shape.depth % width:
        return False
    from . import codegen
    if codegen.FUSED_WIDE:
        return True
    step = select_fmadpp_step(shape.accumulator, shape.threads, ctx)
    slots = -(-shape.lead // (shape.threads * width))
    return packed_broadcast_pays(shape.accumulator, step, slots * width * width,
                                 width * shape.accumulator.size(), ctx)


def plan(strategy, shape, n, ctx):
    """How the chosen arrangement is laid out over the output.

    The matrix core covers whole tiles; what is left over is a cost question
    with a threshold behind it, and which threshold depends on which scheme
    `tiling` picked.  A tail of two or three columns is cheaper as
    one MFMA block with its spare lanes zeroed than as two or three passes of
    a broadcast chain, and a tail of one is not -- padding a block of four to
    compute one column spends three quarters of it on zeroes.

    So the tail is a second span rather than a handoff inside the emitter,
    and the boundary is stated once instead of computed twice.  Computing it
    twice is what makes the two arrangements overlap: `(n // block) * block`
    is the tail only when the block loop stopped there, and when it padded
    through to the end it points into a block already emitted -- both spans
    then write the same columns, the later store hiding it.
    """
    if strategy is not Strategy.MATRIX:
        return whole(strategy, n)
    if stacks(shape, ctx):
        return stacked_plan(shape, n, ctx)
    fit = choose(shape.threads, shape.accumulator, ctx,
                 columns=n, lead=shape.lead, depth=shape.depth)
    # Asked of the scheme that will run rather than of one of them.  Only the
    # lane-batched one draws a boundary at all, and the threshold behind it is
    # a measurement against its own block width.
    if componentwise(shape, ctx) and not wide_chain_takes(shape, ctx):
        # A packed lead operand whose tail the DPP chain would decline -- a
        # contraction that ends mid-vector, or no 64-bit move with the fused
        # form off -- goes to the matrix core whole, the last block padded.
        # A declined tail would take the matrix span down with it and send
        # the whole product to the nest: `local_flux`'s 9x9 products on
        # gfx942, and all of it on gfx90a (2100 B of scratch).  Where the
        # chain takes the tail the width-one boundary stands, which measured
        # one column cheaper there; at width two that is unmeasured.
        return whole(Strategy.MATRIX, n)
    edge = boundary(fit, n)
    if edge >= n:
        return whole(Strategy.MATRIX, n)
    if edge <= 0:
        # Fewer columns than one block, and too few to repay padding it: there
        # is no matrix span to name, not an empty one.
        return whole(Strategy.DPP, n)
    return (Span(Strategy.MATRIX, 0, edge),
            Span(Strategy.DPP, edge, n))


def declines(span, shape, ctx) -> bool:
    """Whether `matmul` is known to hand `span` of its plan over `shape` back
    to the nest (`MatrixPaths.declines`): the DPP chain, over a contraction it
    has nothing to spread of.

    The rest of the product goes with it.  Beside two blocks of the MFMA the
    chain computes the ninth column (`tiling.boundary`), and where it declines
    that one the nest computes all nine, out of the operand as it lies.
    """
    return span.strategy is Strategy.DPP and nothing_to_spread(shape.depth)


#: Whether a prepared lead operand is offered in k-quads (`prepared_order`).
K_QUADS = True


def quad_width(dtype) -> int:
    """Contraction steps one 16-byte read of a prepared operand holds."""
    return 16 // dtype.size()


def quad_order(shape, threads, width, window=None):
    """`Tensor.storage_order` for an operand read in k-quads.

    Lane `l`'s row in slot `s` holds steps `width * q .. width * q + width -
    1` side by side, and the lanes of one slot one after the other: cell `(r,
    k)` sits at `((k // width * slots + s) * threads + l) * width + k % width`
    for `r = s * threads + l`.  So one lane reads `width` steps of its row as
    one aligned vector, and a wave reads one contiguous run -- where the
    column-major operand gives it one scalar per step.  Rows past the end and
    steps past the end are padding (`-1`).

    Over `window` -- `((r0, rows), (c0, cols))`, the rows and steps one
    operation reads, from the box's corner -- rather than over the box: a lane
    reads the row of its own position, counted from where the operation's
    rows start, so that is where the order counts them from.  SeisSol's
    volume reads `kDivM` from row 1; laid over the box, every lane's quad is
    its neighbour's.  The cells outside are not stored, which the order may
    only do where they are known zero (`Tensor.storage_order`).
    """
    box_rows, box_cols = int(shape[0]), int(shape[1])
    (r0, rows), (c0, cols) = (window if window is not None
                              else ((0, box_rows), (0, box_cols)))
    slots = -(-rows // threads)
    order = []
    for q in range(-(-cols // width)):
        for s in range(slots):
            for lane in range(threads):
                r = s * threads + lane
                for c in range(width):
                    k = q * width + c
                    inside = (r < rows and k < cols and r0 + r < box_rows
                              and c0 + k < box_cols)
                    order.append((r0 + r) + box_rows * (c0 + k)
                                 if inside else -1)
    return order


class QuadOrder(tuple):
    """A k-quad order (`quad_order`), and how many scalars an element of it
    takes: one where the lane-batched MFMA reads the F32 values, three where
    the emulated one reads the BF16 terms (`prepare.split_bf16`), stored
    planar, a quad of each term one 16-byte read.
    `MultilinearInstruction._offer_order` sets both from here."""

    def __new__(cls, order, parts=1):
        self = super().__new__(cls, order)
        self.parts = int(parts)
        return self


def prepared_order(shape, dtype, ctx, columns=0, lead=0, depth=0,
                   threads=32, corner=(0, 0), rows=None, head=0):
    """The order this target would read a two-dimensional A operand in, or
    `None` (`multilinear._offer_order`).

    k-quads for the lane-batched MFMA (`quad_order`): its lanes are rows and
    each step reads one element of the lane's row, so four steps are one
    16-byte read.  F32 only, like the `blgp` it composes with.  Laid over the
    window the operation reads -- `lead` rows and `depth` steps from `corner`
    -- since it is read by slot, with no coordinate left to offset.

    Under the emulated scheme the same quads, of each of the three BF16 terms
    the instruction multiplies: the operand is split once on the host rather
    than in every step (`matmulemu`), and a quad of a term is the k-vector
    of four the BF16 instruction takes.  Not where the contraction starts
    inside a quad of the shared operand (`head`): the emulated tile declines
    such a window, and the direct one multiplies the floats.

    Under the exchange scheme the instruction's B fragments, one read each
    where the plan swaps and merges (`exchange_order`), whatever the type the
    scheme serves; `head` is where the contraction starts in the shared
    operand's first block, which decides the step a fragment lane holds.

    None where the stacked scheme is asked for and stacks at this lane count
    (`stacked.instruction`): it reads the operator by its own steps
    (`A_wave`), which a prepared buffer is not, and an operand stored in
    k-quads would hand the product back to the lane-batched tile -- but for
    the scheme's emulated F32 tile (`stacked.emulated`), which reads the
    operator split: k-quads of its three BF16 terms, planar, quad `q + p`
    in the lanes of quarter `p` (`stacked._emit_vectors`), where the
    contraction starts on a quad (`head`).

    Not split where the ninth column can go into a padded tile of its own
    (`mma_d_layout`, `amd_matrix_k4_pad`): there the operator is split in the
    kernel.  SeisSol's order-6 `localFluxAll` in single precision on the
    transpose route with the products chained read column 8 of `Q` wrong,
    0.099 in norm, with the operator split on the host, and right with it
    split in the kernel and on the shard route (MI300A) -- a cause not found,
    so the form that was never wrong is the one taken.
    """
    if len(shape) != 2:
        return None
    if stacked_instruction(threads, dtype, ctx):
        if (not stacked_emulated(ctx) or dtype != Datatype.F32 or head % 4
                or not lead or not depth):
            return None
        options = ctx.get_user_options()
        if (getattr(options, 'mma_d_layout', False)
                or getattr(options, 'amd_matrix_k4_pad', False)):
            return None
        r0, c0 = (int(x) for x in corner)
        window = ((r0, int(rows) if rows else lead), (c0, depth))
        return QuadOrder(quad_order(shape, threads, quad_width(dtype),
                                    window), parts=BF16_PARTS)
    r0, c0 = (int(x) for x in corner)
    if (r0 < 0 or c0 < 0 or not lead or not depth or r0 >= int(shape[0])
            or c0 + depth > int(shape[1])):
        return None
    # The rows the lanes read, every slot whole (`rows`), where the operation
    # does not read the whole box from its corner; the ones past the box are
    # padding.
    window = ((r0, int(rows) if rows else lead), (c0, depth))
    fit = choose(threads, dtype, ctx, columns=columns, lead=lead, depth=depth)
    if fit is None:
        return None
    if fit.scheme is Scheme.EXCHANGE:
        return exchange_order(fit.op, shape, threads, window, head)
    if not K_QUADS or dtype != Datatype.F32:
        return None
    width = quad_width(dtype)
    if fit.scheme is Scheme.EMULATED:
        if fit.terms != BF16_PARTS or fit.op.k != width or head % width:
            return None
        return QuadOrder(quad_order(shape, threads, width, window),
                         parts=fit.terms)
    if fit.scheme is not Scheme.LANE_BATCHED:
        return None
    return quad_order(shape, threads, width, window)


def chain_tile(shape, extents, ctx):
    """The tile a chain of products keeps its sum in here, or why there is
    none (`MatrixPaths.chain_tile`): the stacked scheme's
    (`stacked.stacked_chain_tile`)."""
    return stacked_chain_tile(shape, extents, ctx)


def reads_shared(shape, ctx) -> bool:
    """Whether the matrix path reads a second operand an earlier operation
    stored in shared memory there (`MatrixPaths.reads_shared`): the stacked
    scheme's `shard` route, whose fragments are other multiplications'
    elements (`stacked.stacked_reads_shared`)."""
    return stacked_reads_shared(shape, ctx)


def order_before_packing(shape, ctx) -> bool:
    """Whether a matrix span over `shape` runs the emulated scheme, whose
    operator is worth more stored split than packed: packed, it is read a
    value at a time and split in every step (`matmulemu`)."""
    fit = choose(shape.threads, shape.accumulator, ctx, lead=shape.lead,
                 depth=shape.depth)
    return fit is not None and fit.scheme is Scheme.EMULATED


def _quad_reader(ops, width):
    """`read(writer, i, q, mults)`: the quad of steps `width * q ..` of slot
    `i`, or -- `mults > 1` -- quad `q + p` in the lanes of the `p`-th
    multiplication of the wave, as `blgp` hands them on (`matmul32`).

    The values: an operand stored split (`QuadOrder.parts`) is its parts
    added back, smallest first, which is exact -- three BF16 terms are the
    value's 24 significant bits, and the first alone is the value to BF16's
    8.  Every reader that multiplies the floats reads through here: the
    lane-batched tile where the emulated stacked one declines a product (the
    shard route without the element in shared memory), the DPP chain beside
    the stacked tiles (`_quad_element`).  Read as one part, SeisSol's
    `neighboringFlux` and `localFluxAll` came out 2e-3 off in norm and the
    volume's ninth column 1.5e-3 (MI300A)."""
    from tensorforge.backend.pir.core import ScalarType
    threads, slots = ops.threads, ops.lead_slots
    stored = max(1, int(ops.a_parts or 1))
    ftype = ScalarType(ops.a)

    def read(writer, i, q, mults=1):
        shift = None
        if mults > 1:
            from tensorforge.backend.pir.core import INDEX
            p = writer.op('rem', INDEX, writer.thread_id('y'), mults, hint='m')
            shift = writer.op('mul', INDEX, p, slots, hint='r')
        if stored == 1:
            return ops.A_slot(writer, (q * slots + i) * threads * width,
                              shift=shift, width=width)
        got = ops.A_slot(writer, (q * slots + i) * threads * width,
                         parts=stored, shift=shift, width=width)
        if not got:
            return got
        values = []
        for c in range(width):
            terms = [writer.extract(part, c, ftype) for part in got]
            value = terms[-1]
            for term in reversed(terms[:-1]):
                value = writer.op('add', ftype, term, value, hint='aw')
            values.append(value)
        return writer.pack(ScalarType(ops.a, width), *values, hint='aq')
    return read


def _term_reader(ops, width, terms):
    """`read(writer, i, q)`: the `terms` BF16 k-vectors of quad `q` of slot
    `i` of an operand stored split (`QuadOrder.parts`), each packed from its
    16-byte read (`packBF16x4`), or `None` where the read declined."""
    from tensorforge.backend.pir.core import ScalarType
    threads, slots = ops.threads, ops.lead_slots
    termtype = ScalarType(Datatype.I16, width)

    def read(writer, i, q):
        got = ops.A_slot(writer, (q * slots + i) * threads * width,
                         parts=terms, width=width)
        if not got:
            return None
        return [writer.call(PACK_BF16, termtype, part, hint='bt')
                for part in got]
    return read


def _quad_element(ops, width):
    """`ops.A` for an operand stored in k-quads: the step out of its quad.

    Every path that reads `A` by coordinate reads it through this -- the DPP
    chain beside the MFMAs, the broadcast chain -- because the buffer is
    permuted and a coordinate address would read the wrong cell.  The value,
    where the operand is stored split (`_quad_reader`).
    """
    from tensorforge.backend.pir.core import ScalarType
    read = _quad_reader(ops, width)
    ftype = ScalarType(ops.a)

    def A(writer, var, i, k, part=0, parts=1):
        if var is not None or part or parts != 1:
            raise InternalError(
                'an operand stored in k-quads is read as a value of one part')
        return writer.extract(read(writer, i, k // width), k % width, ftype)
    return A


def _exchanged(ops, ctx) -> bool:
    """Whether a prepared `A` is stored as the exchange scheme's B fragments:
    the scheme `choose` takes here is the one `prepared_order` answered for."""
    fit = choose(ops.threads, ops.accumulator, ctx)
    return fit is not None and fit.scheme is Scheme.EXCHANGE


def _exchange_reader(ops):
    """`lead_slot(writer, index)` for an `A` stored in `exchange_order`: one
    fragment, each lane its own element."""
    def read(writer, index):
        return ops.A_slot(writer, index * ops.threads)
    return read


def matmul(writer, ops, ctx, span):
    """Emit one span of the plan."""
    exchanged = ops.A_slot is not None and _exchanged(ops, ctx)
    width = (quad_width(ops.a) if ops.A_slot is not None and not exchanged
             else 0)
    if width:
        ops = replace(ops, A=_quad_element(ops, width))
    if exchanged and span.strategy is not Strategy.MATRIX:
        raise InternalError(
            f'{span.strategy.value} cannot read an operand stored as the '
            f'exchange scheme\'s fragments; the scheme pads its columns and '
            f'takes every span')
    taken = _matmul(writer, ops, ctx, span, width, exchanged)
    if not taken and (width or exchanged):
        # Declining would hand the operation to the nest, which reads `A` by
        # coordinate out of a buffer stored in k-quads or as fragments.
        raise InternalError(
            f'{span.strategy.value} declined an operand stored in its own '
            f'order; no other path reads that order')
    return taken


def _matmul(writer, ops, ctx, span, width, exchanged=False):
    C, A, B = ops.C, ops.A, ops.B
    M, N, K, kx = ops.lead_slots, ops.n, ops.k, ops.kx
    threads, dtype, sparse = ops.threads, ops.accumulator, ops.sparse

    if span.strategy is Strategy.BROADCAST:
        return broadcast.matmul(writer, ops, ctx, span)
    if span.strategy is Strategy.MATRIX and (
            not width or stacked_emulated(ctx)) and serves(ops, ctx):
        if matmul_stacked(writer, ops, ctx, span):
            return True
        if ops.chain is not None:
            # A member of a chain adds into accumulators only the stacked
            # tiles hold; the DPP chain beside it would add nowhere.
            return False
        # Operands the scheme does not read (`stacked.matmul_stacked`): the
        # span goes where it would have gone without the option -- the
        # lane-batched tile where one serves the type (F32), the DPP chain
        # where none does (F64) -- where declining would send the whole
        # product to the nest.
        if not offers(threads, dtype, ctx):
            span = Span(Strategy.DPP, span.start, span.stop)
    if span.strategy is Strategy.MATRIX:
        fit = choose(threads, dtype, ctx, columns=N,
                     lead=ops.lead_slots * threads * ops.lead_width,
                     depth=K + kx)
        if ops.lead_width > 1 and (fit is None
                                   or fit.scheme is not Scheme.LANE_BATCHED):
            # Only the lane-batched scheme takes a packed lead operand; see
            # `componentwise`, which is what offered this span.
            return False
        if fit is None or (ops.a, ops.b) != (fit.reads, fit.reads):
            # The entry was selected by what it accumulates in; what it
            # multiplies is a separate property of the same entry, and an
            # emulated scheme reads a third thing again.  `Fit.reads` is the
            # one the chosen scheme expects, and where the operands do not
            # arrive as it, reaching the instruction is a further split that
            # none of these emitters performs.
            return False
        if fit.scheme is Scheme.EMULATED:
            stored = width and ops.a_parts == fit.terms
            if matmulemu(writer, C, A, B, M, N, K, kx, threads, dtype, sparse,
                         ctx, span.start, span.stop, fit.tile, fit.terms,
                         lead_terms=(_term_reader(ops, width, fit.terms)
                                     if stored else None),
                         lead_zero=ops.A_zero):
                return True
            if stored:
                return False
            # A window the BF16 quads do not meet (`matmulemu`, `kx`) goes to
            # the direct tile, the 4-wide one.
            fit = next((f for f in rank(candidates(Scheme.LANE_BATCHED,
                                                   threads, dtype, ctx),
                                        N, ops.lead_slots * threads, K + kx)
                        if accumulator_direct(f.op)), None)
            if fit is None:
                return False
        if fit.scheme is Scheme.EXCHANGE:
            # `shared` before `lead`: the instruction's A fragment is fed by
            # this dispatch's `B`, and its B fragment by `A`.
            return matmul_exchange(
                writer, C, B, A, M, N, K, kx, threads, dtype, sparse, ctx,
                span.start, span.stop,
                lead_slot=_exchange_reader(ops) if exchanged else None)
        # The multiplications of the wave are in step (`convergence`), so
        # one may read for the others; a lead operand that turns out not to
        # be addressable is still read per step by each.
        mults = (wave_mults(threads, ops.a_uniform, ops.lead_width, dtype)
                 if ops.lockstep else 1)
        lead_quad = _quad_reader(ops, width) if width else None
        lead_wave = ops.A_wave if mults > 1 and not width else None
        return matmul32(writer, C, A, B, M, N, K, kx, threads, dtype, sparse,
                        ctx, span.start, span.stop, width=ops.lead_width,
                        tile=fit.tile, lead_wave=lead_wave,
                        lead_quad=lead_quad, quad=width,
                        mults=(mults if lead_wave is not None
                               or lead_quad is not None else 1),
                        lead_zero=ops.A_zero)
    # Beside the MFMAs of a wave of 64, whose reads it shares; the WMMAs of a
    # wave of 32 read two steps a lane, which are no reads of the chain's.
    mults = wave_mults(threads, ops.a_uniform, ops.lead_width, dtype)
    if (mults > 1 and ops.lockstep and ops.A_wave is not None
            and not ops.a_shared and wave_size(ctx) == _MFMA_WAVE):
        A = _wave_lead(ops, ctx, mults)
    if sparse is None:
        A = _known_zero_steps(A, ops.A_zero, threads)
    return matmuldpp(writer, span.start, C, A, B, M, N, K, kx, threads, dtype,
                     sparse, ctx, span.stop, width=ops.lead_width,
                     a_resident=ops.a_resident, a_vector=bool(width))


def _known_zero_steps(A, zero, threads):
    """`A` less the steps the description says are zero (`A_zero`).

    For the DPP chain, which runs beside the matrix instructions or in their
    place -- every F64 contraction, while `tiling.EXCHANGE` is off.  A step of
    slot `i` is one value a lane, the slot's `threads` rows at step `k`, and
    the wave issues it together: it goes only where every one of those rows
    reads a zero, and then with its read, its broadcast and its products.
    Handing back nothing is how a declined read already leaves a step out
    (`_load_a`, `_a_on_demand`).  `k` is `A`'s own step, counted from the
    first the contraction walks, as `A_zero` counts it and as the matrix
    path asks it too (`matmul32`'s `zero`) -- at any `kx`.

    Not for a sparse `B`: `_scalar_chain` pairs its products with `B`'s
    stored entries by position, `M` of them an entry, and a step left out
    of one slot would move every later product onto the wrong entry.
    """
    if zero is None:
        return A

    def read(writer, var, i, k, *rest):
        if (var is None and not rest
                and zero(i * threads, (i + 1) * threads, k, k + 1)):
            return None
        return A(writer, var, i, k, *rest)
    return read


def _wave_lead(ops, ctx, mults):
    """`ops.A` for a chain beside `blgp` MFMAs, read the way they read it.

    The MFMAs of a wave take step `k + q` from the lanes of its `q`-th
    multiplication (`codegen.matmul32`), which read it through `A_wave`.  A
    chain reading `A(i, k)` itself reads the same elements at other addresses,
    so the two share no load -- `local_flux`'s ninth column on gfx942 at
    b = 80: 480 more global loads than without `blgp`.  Here the chain reads
    through `A_wave` too, the same load as the MFMAs', and takes step `k + q`
    out of the `q`-th multiplication's lanes with `tensorforge::broadcast`:
    `bpermute` on CDNA, one LDS-pipe instruction per step and no memory.  At
    b = 80 that is 7522 instructions and 548 B of scratch against 12585 and
    6712 for the chain's own loads (11251 and 6064 without `blgp`).

    Not from shared memory (`ops.a_shared`), where the chain's own read is an
    LDS instruction as well and two steps come in one `ds_read2`: at b = 56,
    112 reads and 448 moves against 340 reads, and 216 VGPRs against 172.

    Only where the batch loop runs the wave in step (`ops.lockstep`), as the
    MFMAs need it anyway: the lanes read belong to other multiplications.  A
    step whose group runs past the contraction reads itself.
    """
    from tensorforge.backend.pir.core import ScalarType
    lexic = ctx.target.lexic
    ftype = ScalarType(ops.a)

    def A(writer, var, i, k, *rest):
        g = k - k % mults
        if var is not None or rest or g + mults > ops.k:
            return ops.A(writer, var, i, k, *rest)
        lead = ops.A_wave(writer, i, g, mults)
        if lead is None or lead is False:
            return ops.A(writer, var, i, k)
        text = lexic.broadcast('{0}', k % mults, _MFMA_WAVE, ops.threads)
        return writer.rawexpr(text, lead, type_=ftype, hint='bc', pure=True,
                              movable=True, crosslane=True)
    return A

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""How many lanes a section's lead dimension is spread over.

One number with more leverage than it looks like.  A register array is sized
`extent / lanes` along the distributed axis, so the lane count scales *every*
register array in the section at once -- where a placement decision only says
which arrays exist.  Order 6 in double on gfx90a is the case that shows it: the
stiffness operator needs 148 register slots per lane at 32 lanes and 74 at 64,
which at 8 bytes a slot is the difference between 296 and 148 VGPRs.

It is per section and not per operation.  The descriptors of a section share
one register image, so a lane count one of them needs is a lane count all of
them must have -- which is also why changing it means rebuilding the section
rather than revising one operand.

Stated as a value rather than computed in place so that it can be *chosen*:
`deduce` returns the geometry the descriptors ask for, and an explicit config
overrides it. That is the whole point -- "build this section with 64 lanes
instead" has to be expressible, and a search over configurations cannot start
from a constant.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from tensorforge.backend.instructions.memory import vectorize
from tensorforge.backend.pir.allocate import SHARED_ALIGN_BYTES
from tensorforge.backend.pir.arms import WEIGHTS
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.common.operation import Function
from tensorforge.common.threads import MultLayout
from tensorforge.plan.descriptions import (BarrierDescription,
                                           BatchReductionDescr,
                                           ElementwiseDescr,
                                           MultilinearDescr,
                                           OperationDescription,
                                           ReductionDescr,
                                           RegionDescription, RepeatDescr)

#: The default ceiling on lanes per multiplication, and *not* a hardware fact:
#: it bites only where the wave is wider, which today is AMD alone (NVIDIA and
#: Intel report 32 and 16, so the minimum is a no-op there).
#:
#: It is also not arbitrary. Running gfx90a at the full wave halves the
#: per-lane register footprint and has measured *slower* on some kernels, so
#: the ceiling encodes a result rather than an oversight. Named here so that
#: it can say so, and so that the other answer can be asked for (`ceiling`).
DEFAULT_LANE_CEILING = 32


@dataclass(frozen=True)
class LaneConfig:
    """The lane geometry one section is built with."""

    #: Lanes the lead dimension is distributed over.
    num_threads: int
    #: Of those, how many do useful work; the rest are masked off at the edges.
    num_active_threads: int
    #: Lead-dimension elements one lane covers, where an unvectorized lane
    #: covers one.
    lead_width: int
    #: Whether no lane reads what another one computes (`a_lane_a_point`):
    #: a multiplication's lanes are a run of the block's threads then,
    #: wherever the waves end (`MultLayout.apart`).
    apart: bool = False


def asked(descr: OperationDescription,
          context: Context) -> Tuple[int, int, int]:
    """What one descriptor asks of its section: lanes, how many of them do
    useful work, and lead-dimension elements per lane.

    A contraction spreads its destination's lead axis over the lanes.  An
    elementwise operation and a reduction run at the vector unit's width --
    the first strides by whatever count it is given (`deduce`), the second
    exchanges across it.  A barrier or a region holds no data and asks for
    32, which every target's vector unit covers.
    """
    if isinstance(descr, MultilinearDescr):
        return _contraction(descr, context)
    vul = context.target.hw.vec_unit_length
    if isinstance(descr, ElementwiseDescr):
        if not descr.dest.bbox.rank():
            # one value, computed on every lane: it asks the section for
            # nothing
            return 1, 1, 1
        return vul, vul, 1
    if isinstance(descr, ReductionDescr):
        return vul, vul, 1
    if isinstance(descr, BatchReductionDescr):
        # The exchange is behind the batch loop, over whole waves.
        return (vul, vul, 1) if descr.var.bbox.rank() else (1, 1, 1)
    if isinstance(descr, (BarrierDescription, RegionDescription)):
        return 32, 32, 1
    raise InternalError(f'{type(descr)} asks for no lane geometry.')


def _lead_extent(descr: MultilinearDescr) -> int:
    """The destination's lead extent, which the lanes cover.

    A destination without axes has nothing to spread over the lanes; the
    scalar branch computes it on every lane, which asks for none.  `int`,
    because a bounding box measures itself in numpy counts, and this one
    travels through `LaneConfig` into `LaunchConfig.active_threads`, where
    `json.dumps` in the kernel metadata refuses it (as it does the shared
    memory size, see `MemRegion`).
    """
    return int(descr.dest.bbox.sizes()[0]) if descr.dest.bbox.rank() else 1


def _lead_matrices(descr: MultilinearDescr) -> list:
    """The matrices one lead-dimension vector is read and written through.

    The destination, and an operand whose *axis 0* carries the destination's
    lead index.  An operand indexed only by the other axes -- `B` in
    `C[m,n] += A[m,k] B[k,n]` -- is splatted, not loaded wide, so it proves
    nothing about the vector's address.  Minimizing over every matrix would
    hold `local_flux` at width one: its 9x9 flux solver claims no alignment.
    """
    out = [descr.dest]
    for op, target in zip(descr.ops, list(descr.target or [])):
        if target and target[0] == 0:
            out.append(op)
    return out


def _lead_alignment(descr: MultilinearDescr) -> int:
    """What the lead matrices prove about a wide access's base, in bytes.

    Legal only where *every* matrix indexed by the lead dimension proves the
    alignment: they are all read and written through the same wide cast, so
    the weakest of them decides.  A temporary is the generator's own shared
    buffer, which the allocator starts on `SHARED_ALIGN_BYTES`, so it states
    that rather than the zero of an absent claim.  The column stride is not
    this function's question: an odd lead keeps the wide path and has its
    remainder peeled and guarded (`test_store_exactness`), so it is not a
    reason to narrow the width.

    A matrix stored in blocks of rows proves nothing: two rows of a vector
    may lie in two blocks (`Tensor.row_blocks`), and its stores take one
    element at a time (`Symbol._row_blocks`).
    """
    out = []
    for m in _lead_matrices(descr):
        tensor = m.tensor
        if getattr(tensor, 'row_blocks', None) is not None:
            return 0
        out.append(max(getattr(tensor, 'alignment', 0) or 0, SHARED_ALIGN_BYTES)
                   if getattr(tensor, 'is_tmp', False)
                   else (getattr(tensor, 'alignment', 0) or 0))
    return min(out) if out else 0


def _contraction(descr: MultilinearDescr,
                 context: Context) -> Tuple[int, int, int]:
    """A contraction's lanes and width, from one `vectorize.lead_pair`.

    Wide where the target vectorizes the lead dimension and the lead matrices
    prove the alignment; the extent still has to be covered, since the loop
    bound is in elements and the lane count is what it is divided by.
    Otherwise the extent rounded up to a power of two, capped at 32.
    """
    extent = _lead_extent(descr)
    if vectorize.lead_vectorize_supported(context):
        threads, width = vectorize.lead_pair(
            extent, context.fp_type.size(), _lead_alignment(descr),
            blocking=context.get_user_options().lead_blocking)
        if width > 1:
            return threads, extent, width
    threads = context.align(num=extent)
    for cap in (32, 16, 8, 4, 2, 1):
        if extent <= cap:
            threads = cap
    return threads, extent, 1


def deduce(descr_list: List[OperationDescription],
           context: Context,
           ceiling: Optional[int] = DEFAULT_LANE_CEILING) -> LaneConfig:
    """The lane geometry a descriptor list asks for.

    A maximum over the lane counts and a *minimum* over the widths, and the
    asymmetry is not an oversight: one register image is shared across the
    section, so a width one descriptor cannot take is a width none may take,
    while a lane count one descriptor needs is one they must all have.

    `ceiling` caps the result. `None` means the hardware's wave width, which is
    the largest value that is meaningful -- a barrier inside a batch loop is
    only simd-uniform, so a section wider than a wave would need a group
    barrier where it may not have one.

    An elementwise descriptor asks for lanes only where nothing else does.  It
    runs at whatever count it is given -- its loop strides by it, and the
    layout is the lead axis spread cyclically either way -- so letting it raise
    the section's count, or waive the ceiling, would buy nothing and hand the
    contraction beside it more lanes than a wave.  Nor does what an element
    adds to a result of the launch: a number of it is one lane's, however
    many there are.
    """
    num_threads = 0
    num_active = 0
    pointwise = (0, 0)
    widths = []
    for descr in descr_list:
        threads, active, width = asked(descr, context)
        widths.append(width)
        if isinstance(descr, (ElementwiseDescr, BatchReductionDescr)):
            pointwise = (max(threads, pointwise[0]), max(active, pointwise[1]))
            continue
        num_threads = max(threads, num_threads)
        num_active = max(active, num_active)
    if num_threads == 0:
        num_threads, num_active = pointwise

    # Deliberately *not* also clamped to the wave width.  Clamping would be a
    # large change: the Intel targets report a 16-wide vector unit, so a
    # ceiling of 16 would take the kernels that refuse to generate -- a group
    # barrier inside a simd-uniform loop -- to generating.  That is a lead
    # worth following on its own and not a side effect to take in passing.
    hw = context.target.hw
    wave = hw.vec_unit_length
    if (0 < num_threads < wave
            and any(getattr(d, 'guarded', lambda: False)() for d in descr_list)
            and not context.target.sync_mult(num_threads)):
        # A guard decides per multiplication, so a barrier inside it may only
        # wait for the threads of one.  Where a multiplication narrower than
        # the wave has no rendezvous of its own -- SYCL under SPMD, whose
        # narrowest barrier is the whole sub-group -- the barrier waits for
        # the neighbor sharing the sub-group, which may not take the branch:
        # `verify` would refuse yateto's `conditional` kernels for exactly
        # that on oneapi.  At the full wave the barrier is the
        # multiplication's own.
        num_threads = wave

    cap = wave if ceiling is None else ceiling
    if wave == 1:
        # A wave of one lane is a target whose sub-group size is not known when
        # the code is generated (`generic`): a lane cannot read another's values
        # there, so one lane holds a whole multiplication, whatever the ceiling.
        cap = 1
    num_threads = min(cap, num_threads)

    return LaneConfig(num_threads=num_threads,
                      num_active_threads=num_active,
                      lead_width=min(widths) if widths else 1)


#: The waves of a block that gives each point a lane (`a_lane_a_point`), at
#: most, and those that an SM is to hold of such blocks at once, for which
#: `ptxas` sizes the registers (`Options.min_blocks_per_sm`): 128 a thread,
#: where a block that has the SM to itself takes up to 255.  Each lane waits
#: for what it has computed itself, and what fills that time is threads.
#:
#: The slip rate of a rate-and-state fault and a longer law behind a function
#: of somebody's own, orders 4 to 7, in such blocks and the batch in one
#: round (`in_small_blocks`), over the time in blocks of three to seventeen
#: waves that loop over it, geometric means on GH200 (Vista 1295597):
#:
#:     faces                 1,024   4,096  16,384  65,536
#:     rate and state  F32    1.01    1.04     .91     .86
#:                     F64    1.00     .99     .85     .83
#:     the longer one  F32    1.00     .99     .99    1.00
#:                     F64     .92     .84     .72     .64
#:
#: At 65,536 the round alone gives .88, .90, 1.02 and .80, blocks of four
#: waves, four an SM, .88, .86, 1.01 and .80, and such of sixteen, one an SM,
#: .87, .83, 1.34 and .62.  An RTX A5000 takes .91 to .93 of the time for the
#: first law from 16,384 faces on, .99 for the second, both in F32, and with
#: fewer faces .99 to 1.02.
#:
#: Two such blocks an SM hold 1,848 faces of order 6 on GH200, one of
#: seventeen waves 2,112: at 2,048 faces the first round is over and the two
#: laws take 1.23 and 1.41 of the time in F64, at 3,072 .81 and .90 (Vista
#: 1296009, twelve batches from 512 to 32,768 faces).
APART_WAVES = 8
APART_HELD = 16


def in_small_blocks(target) -> bool:
    """Whether the blocks that give each point a lane are of `APART_WAVES`
    waves at most, of which an SM holds `APART_HELD`, and the grid has one for
    all that the batch fills: where that was measured."""
    return target.backend == 'cuda'


def a_lane_a_point(descr_list: List[OperationDescription],
                   context: Context) -> Optional[LaneConfig]:
    """A lane for each of the rows a section computes
    (`Options.lane_a_point`), or None where lanes hand each other values, or
    the target fills its waves another way.

    Pointwise operations run at the vector unit's width (`asked`): of 32
    lanes 20 hold none of 12 rows, and ten hold two of 42, for which the
    others wait -- in a loop that each lane leaves for itself
    (`RepeatDescr`) as often as the last of them goes round.  Where every
    lane computes its rows from rows of its own, nothing asks for a wave: it
    takes the lanes of whatever multiplications come next.  On GH200 the slip
    rate of a rate-and-state fault takes .48 to .56 of the time of whole
    waves so in single precision and .37 to .57 in double (12, 25, 33 and 42
    points; the same with 16), .97 to 1.08 of that of a kernel written by hand
    (Vista 1292681).

    Not of operations that memory takes longer for than a lane does
    (`_dear`): whole waves read several rows at once.  And not where the
    builders place the barriers themselves (`Options.enable_sync_block_opt`),
    in what is a loop to one lane and none to its neighbor."""
    ops = [op for descr in descr_list for op in descr.operations()]
    options = context.get_user_options()
    rows = max((int(op.writes().bbox.size(0)) for op in ops
                if op.writes() is not None and op.writes().bbox.rank()),
               default=0)
    if (not options.lane_a_point or not options.enable_sync_block_opt
            or not context.target.fills_waves_in_order()
            or not 0 < rows <= context.target.hw.max_threads_per_block
            or not _dear(descr_list) or not _of_their_own(ops)):
        return None
    return LaneConfig(num_threads=rows, num_active_threads=rows,
                      lead_width=1, apart=True)


def _dear(descr_list: List[OperationDescription]) -> bool:
    """Whether a lane has much to do for a row: a loop that it leaves for
    itself, or a function that is a dozen instructions (`arms.WEIGHTS`), as
    one of somebody's own is taken to be."""
    return any(isinstance(descr, RepeatDescr) or any(
        isinstance(op, ElementwiseDescr) and (
            op.op in WEIGHTS or isinstance(op.op, Function))
        for op in descr.operations()) for descr in descr_list)


def _pointwise(op: OperationDescription) -> Optional[list]:
    """The operands of `op`, each with the axes of the result that it is read
    along, or None where a cell of the result is made of several of one."""
    if isinstance(op, ElementwiseDescr):
        return [*((view, op.target_of(n)) for n, view in enumerate(op.srcs)),
                (op.alpha, ())]
    if (isinstance(op, MultilinearDescr) and op.target
            and all(axis >= 0 for axes in op.target for axis in axes)
            and all(list(p) == sorted(p) for p in op.permute or ())):
        return list(zip(op.ops, op.target))
    return None


def _of_their_own(descr_list: List[OperationDescription]) -> bool:
    """Whether the operations are pointwise, and a row that one of them writes
    is the same lane's wherever one reads or writes it."""
    written = {id(op.writes().tensor) for op in descr_list
               if op.writes() is not None}
    begins = {}
    for op in descr_list:
        views = _pointwise(op)
        if views is None:
            return False
        views += [(op.dest, range(op.dest.bbox.rank())),
                  *((view, ()) for view in op.condition_reads())]
        for view, axes in views:
            tensor = getattr(view, 'tensor', None)
            if id(tensor) not in written:
                continue
            axes = list(axes)
            if not axes or axes[0] != 0 or 0 in axes[1:]:
                return False
            begin = (int(view.storage_box().lower()[0])
                     - int(op.dest.bbox.lower()[0]))
            if begins.setdefault(id(tensor), begin) != begin:
                return False
    return True


def candidates(descr_list: List[OperationDescription],
               context: Context) -> List[LaneConfig]:
    """The lane geometries worth building this section at, widest first.

    Two from the ceiling: what the descriptors ask for under the default
    ceiling, and the same at the wave width.  They coincide wherever the
    ceiling does not bind, which is every target whose wave is 32 or narrower.

    Deduplicated by lane count rather than by config, since two ceilings that
    land on the same width give the same kernel and building it twice buys a
    tie.

    And the widths a multiplication may take at all, without which a 32-wide
    wave has nothing to search: the *divisors of the lead extent*, because
    those cover the rows with no padding, and the powers of two, because those
    are what `narrower` offers and what the measurements were taken at.  A
    width is offered only where its group fits a block -- `lcm(wave, width)`
    threads, `MultLayout` -- so 35 lanes over 56 rows is not a candidate (1120
    threads) while 28 is (224).

    Measured on GB200 (package 4), this is the difference between a search
    with something to choose and none: the winner was 8 lanes at b = 20..56
    and 16 lanes with a lead width of 2 at b = 80, 120, against a default of
    32 -- up to a factor of three between geometries of one case.

    An elementwise descriptor waives all of it, as in `narrower`: its
    iteration space is the vector unit's.
    """
    seen = {}
    for ceiling in (None, DEFAULT_LANE_CEILING):
        config = deduce(descr_list, context, ceiling=ceiling)
        seen.setdefault(config.num_threads, config)
    if any(isinstance(d, ElementwiseDescr) for d in descr_list):
        return [seen[k] for k in sorted(seen, reverse=True)]

    base = deduce(descr_list, context)
    hw = context.target.hw
    wave, block = hw.vec_unit_length, hw.max_threads_per_block
    rows = base.num_active_threads or base.num_threads
    widths = {d for d in range(MIN_LANES // 2, 2 * wave + 1) if rows % d == 0}
    width = MIN_LANES
    while width <= base.num_threads:
        widths.add(width)
        width *= 2
    for want in sorted(widths, reverse=True):
        if want in seen or want <= 0:
            continue
        if MultLayout(want, wave).group_threads > block:
            continue
        seen[want] = LaneConfig(num_threads=want,
                                num_active_threads=base.num_active_threads,
                                lead_width=base.lead_width)
    return [seen[k] for k in sorted(seen, reverse=True)]


#: The narrowest lane count `narrower` offers.  Below it a lane holds so many
#: rows that the register images of every corpus kernel measured spill.
MIN_LANES = 8


def narrower(descr_list: List[OperationDescription],
             context: Context,
             floor: int = MIN_LANES) -> List[LaneConfig]:
    """The lane geometries below the deduced one, widest first.

    Powers of two only, halving from the deduced count down to `floor`, with
    the same row count and width: a narrower section covers the lead
    dimension with more rows per lane and pads the last ones.  Not the
    divisors of the row count -- 56 rows over 7 or 28 lanes would leave lanes
    idle in every warp, while a power of two packs whole multiplications into
    it; 56 over 8 lanes is 7 rows with no padding at all, and 63 over 8 is 8
    rows with one row padded.

    Candidates, not a choice.  Measured on sm_120 at the deduced count, 16 and
    8 lanes, the narrower build ranged from 10 % faster (`local_flux` at 8,
    no padding) to five times slower (`chain_five` at 16, spilling), and
    among those that did not spill from -5 % to +9 % with nothing in padding
    or rows per lane that predicted the sign.  `peak_pressure` separates the
    spilling ones, since it counts register slots rather than whole arrays
    -- on sm_120 every build that spilled more than a few registers was above
    about 85 % of the 255 -- but it says nothing about the sign among the
    rest.  So these are for a search that builds and times, which
    `Options.lanes_per_mult` makes expressible, and the pressure is at most a
    filter in front of it.

    None for a section with an elementwise descriptor: its iteration space is
    the vector unit's, as in `deduce`.
    """
    if any(isinstance(d, ElementwiseDescr) for d in descr_list):
        return []
    base = deduce(descr_list, context)
    out = []
    n = base.num_threads // 2
    while n >= floor:
        out.append(LaneConfig(num_threads=n,
                              num_active_threads=base.num_active_threads,
                              lead_width=base.lead_width))
        n //= 2
    return out


def requested(descr_list: List[OperationDescription],
              context: Context) -> Optional[LaneConfig]:
    """The geometry `Options.lanes_per_mult` asks for, or `None`.

    `None` where it is unset, or where the count is not one of `narrower`'s:
    a wider count than the deduction, or one that is not a power of two, is
    not taken rather than forced, so that one setting can be passed to a whole
    corpus and change only the sections it applies to.  The target's default
    count is never wider than the deduction: it caps the lanes and does not
    add any.
    """
    want = context.get_user_options().lanes_per_mult
    if not want:
        return None
    base = deduce(descr_list, context)
    if want == base.num_threads:
        return base
    if (want > base.num_threads
            and 'lanes_per_mult' not in context.get_user_options().delta()):
        # A count the target gives by default (`Preferences.lanes_per_mult`)
        # is a ceiling: a section that deduces fewer lanes keeps them.
        return None
    hit = next((c for c in narrower(descr_list, context, floor=1)
                if c.num_threads == want), None)
    if hit is not None:
        return hit
    # A width that is neither the deduced one nor a halving of it, but that
    # the hardware can still hold: `lcm(wave, width)` threads are the smallest
    # group of whole waves holding whole multiplications, and a block has to
    # fit one (`MultLayout`).  Above that there is no arrangement, and asking
    # for one is not taken rather than forced -- the same answer a wider count
    # gets.
    hw = context.target.hw
    layout = MultLayout(want, hw.vec_unit_length)
    if layout.group_threads > hw.max_threads_per_block:
        return None
    return LaneConfig(num_threads=want,
                      num_active_threads=base.num_active_threads,
                      lead_width=base.lead_width)


def search(descr_factory, context: Context,
           options: Optional[List[LaneConfig]] = None, *, generate):
    """Build the kernel at each candidate geometry and keep the tightest.

    `descr_factory` returns a fresh descriptor list per attempt.  A list would
    also work -- generating twice from one is idempotent -- but a factory says
    that this builds repeatedly, which a caller passing a list it still holds
    a reference to should know.  `generate` builds one, as `tuning` does
    (`Generator.trial`): the generator settles its geometry with this module,
    so this module does not name it.

    Three keys, in order, and the order is the point: what is known exactly
    decides before what is modeled, and neither decides where both are
    silent.

    First, blocks resident per SM under shared memory and threads per block.
    Those are not estimates -- one is what was allocated, the other is the
    launch geometry -- so where they differ they are a fact and outrank the
    model.  Over the corpus they differ once, on the kernel that runs out of
    registers, and they agree with the model there.  They also explain why the
    two are worth separating: the lane count moves `mults_per_block` as well,
    so every contested case changes its shared memory per block at the same
    time as its registers, and a single number would have hidden which of the
    two moved.

    Second, peak register footprint per lane: the *maximum* over the kernel's
    bodies, since a budget is per kernel and the widest body has to fit.

    Third, the geometry the descriptors asked for.  A tie means the model sees
    no difference, and changing the configuration for no modeled reason is
    exactly where "the wider one measured slower" would bite -- so a tie keeps
    what the generator would have done anyway.  Six of the corpus's fourteen
    contested cases on gfx90a are ties.

    Ranking only, and deliberately.  Measured against `hipcc` over the corpus
    on gfx90a and gfx942, the model picks the same configuration the compiler
    gives fewer registers to in 7 of 8 decided cases, and in 3 of 3 of the
    cases where the choice changes occupancy at all -- there by a factor of
    two each time. What it cannot do is say whether a configuration *fits*:
    registers per model byte spread over a factor of 72, so there is no
    threshold in it, only an order.

    A candidate that does not build is not a candidate.  It is skipped and its
    entry records the exception, because building at a given width is not a
    given: on Intel the two candidates are 32 and the 16-wide vector unit, and
    the wider one leaves a barrier in a batch loop at group scope, which
    `verify` refuses -- so on that target the configuration that fails is the
    *default* one, and a search that propagated the failure would be unusable
    exactly where it has something to offer.

    If nothing builds, the first exception is re-raised: an empty result and a
    kernel that cannot be generated are different situations, and the caller
    needs the second one to look like one.

    Returns `(config, results)` where `results` maps lane count to the peak
    figure -- or to the exception for a candidate that did not build -- so a
    caller can see how close the decision was and what it passed over.
    """
    options = options or candidates(descr_factory(), context)
    default = deduce(descr_factory(), context)
    if len(options) == 1:
        return options[0], {options[0].num_threads: None}

    scores = {}
    blocks = {}
    work = {}
    failed = []
    for config in options:
        try:
            gen = generate(descr_factory(), context, config)
        except Exception as exc:
            scores[config.num_threads] = exc
            failed.append(exc)
            continue
        scores[config.num_threads] = gen.metrics.peak_pressure
        blocks[config.num_threads] = gen.resident_blocks
        work[config.num_threads] = gen.metrics.emitted_work

    # A build that measured nothing is not a build that measured zero: it has
    # no bodies the flag reached, and picking it for scoring lowest would be
    # picking it for having said nothing.
    scored = {k: v for k, v in scores.items()
              if isinstance(v, int) and v}
    if not scored:
        if len(failed) == len(options):
            raise failed[0]
        built = [c for c in options
                 if not isinstance(scores.get(c.num_threads), Exception)]
        return built[0], scores
    def rank(width):
        # Blocks per SM first, because it is a fact; then the arithmetic the
        # build wrote out, because that is what a geometry changes and what
        # the register model cannot see -- a packed FMA covers two elements
        # per operation and a matrix instruction a tile; then the modeled
        # pressure; then the deduction, so a tie changes nothing.
        #
        # Measured on GB200 (package 4): at b = 80 and 120 every candidate had
        # the same blocks per SM and the *lowest* pressure was the scalar
        # default, which the measurement put 29-40 % behind the width-2 build
        # -- the one that issues half the operations.
        return (-(blocks.get(width) or 0), work.get(width) or 0,
                scored[width], width != default.num_threads)

    best = min(scored, key=rank)
    return next(c for c in options if c.num_threads == best), scores

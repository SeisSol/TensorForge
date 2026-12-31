# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""The target a kernel is generated for: a device, and the language it is
written in for that device.

Three parts, and they answer different questions:

* `hw`, the device's row of `hw_descr_db.yml`: the wave, the register files,
  shared memory, the instruction cache.  What the silicon has.
* `lexic`, the spelling: how a statement the generator has decided on is
  written in CUDA, HIP, SYCL, ESIMD or OpenMP.  It answers no question about
  *what* to emit.
* the target itself, for every question whose answer decides what is
  emitted -- whether there is a packed FMA, an asynchronous copy, a prefetch,
  a nontemporal access or a native atomic, how far a cross-lane exchange
  reaches, whether a rendezvous narrower than the block exists.  Those turn
  on the device and the language together, so neither part can answer them
  alone: HIP compiles for NVIDIA as well, one Intel device runs two
  lowerings, and an intrinsic that exists on the silicon is no use where the
  language has no way to name it.

The capabilities below are asked once per question and computed from `hw`
and `backend` when asked, so a test may stand a part in for a row the table
does not have.
"""

import struct
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple, Union

from tensorforge.backend.placement import VendorPolicy
from tensorforge.common.basic_types import Datatype
from tensorforge.common.vm.hw_descr import HwDecription, hw_descr_factory
from tensorforge.common.vm.lexic import (EXPLICIT_SIMD_BACKENDS, Lexic,
                                         lexic_factory)
from tensorforge.common.vm.lexic.sycl_lexic import smallest_sub_group

#: Names a backend is also known by.
_ALIASES = {'hipsycl': 'acpp', 'dpcpp': 'oneapi'}

#: The SYCL lowerings: AdaptiveCpp, DPC++ under SPMD, and DPC++ with an
#: explicit vector per work-item.
SYCL_BACKENDS = ('acpp', 'oneapi', 'esimd')

#: The backends that are not developed any further, each with what a user who
#: asks for it is told (`Generator._warn_experimental`).
#:
#: The explicit vector was held against 188 of SeisSol's kernels on a Max
#: 1550, each of them right by its text (SNG2 581478).  With the compiler of
#: the driver 9 came out wrong, the elastic volume of orders 4 and 6 among
#: them, and 4 ended in an error; with IGC 2.42.6 10 came out wrong.  Of the
#: sub-group's kernels none did with that one.  Over about 105 of them the
#: explicit vector took 1.37 and 1.56 times as long as the sub-group in the
#: mean, and was the faster one for a third.
EXPERIMENTAL_BACKENDS = {
    'esimd': 'the lowering to an explicit vector is experimental and not '
             'developed any further. On a Max 1550 it gave wrong numbers in '
             'some kernels, and most ran slower than with the backend '
             '`oneapi`.',
}

#: The sub-group sizes an SPMD kernel may require on Xe: SIMD16 and SIMD32.
XE_SUB_GROUPS = (16, 32)

#: The types `__ldcg` and `__stcg` are declared over, as the CUDA lowering
#: spells them.
#:
#: A list and not a rule, because the underlying set is a list too -- CUDA
#: declares the pair one overload at a time -- and because the answer depends
#: on the *spelling* a datatype gets there, not on the datatype.  `tf32` is
#: `uint32_t` on that target, so it takes the `unsigned int` overload and
#: belongs here; on Intel the same member is a class type and would not.
#:
#: Absent, each for its own reason.  `F128` has no overload at any
#: architecture, and a hinted access to one is the compile error this set
#: exists to prevent.  `BOOL` has none either, and `const bool*` converts to
#: no other pointer type, so it would fail the same way the day something
#: loads one.  `F16` and `BF16` are spelled `half` and `bfloat16`, which
#: nothing in `include/` declares for CUDA -- so a kernel carrying them fails
#: earlier than this, and claiming an overload for a type that has no
#: declaration would be a guess.  When that spelling arrives and resolves to
#: `__half`/`__nv_bfloat16`, `cuda_fp16.hpp` and `cuda_bf16.hpp` do declare
#: the pair, and this is the line that changes.
CUDA_CACHE_HINT_TYPES = frozenset({
    Datatype.F32,
    Datatype.F64,
    Datatype.I8,
    Datatype.I16,
    Datatype.I32,
    Datatype.I64,
    Datatype.U32,
    Datatype.TF32,
})

#: Intel parts whose LSC has the prefetch the ESIMD API lowers to.
#:
#: A list because the API's own documentation is one -- "DG2, PVC only" --
#: and there is no feature query to derive it from.  An earlier Xe part
#: compiles the call and has no instruction under it.
ESIMD_PREFETCH_ARCHS = frozenset({'pvc', 'dg2'})

#: AMD parts with `global_load_lds`, the direct global -> LDS load that an
#: asynchronous copy lowers to there.
AMD_GLOBAL_LOAD_LDS = frozenset({'gfx90a', 'gfx940', 'gfx941', 'gfx942',
                                 'gfx950'})

#: AMD parts with `global_load_async_to_lds`, gfx12.5's asynchronous copy into
#: the LDS: each lane to an address of its own, counted in `asynccnt`.
AMD_ASYNC_LDS = frozenset({'gfx1250', 'gfx1251'})

#: AMD parts with gfx12.5's tensor data mover (`tensor_load_to_lds`): a 2D
#: tile into the LDS by one wave, counted in `tensorcnt`.
AMD_TENSOR_DATA_MOVER = frozenset({'gfx1250', 'gfx1251'})


#: The compute capability to select against when the caller has no target.
#:
#: `nvidia.matmul` takes an `sm`, derived from the context by `sm_of`; this
#: is the floor for a caller that genuinely has no target to name.
#:
#: 75 rather than 80 because that is where `mma.sync` first exists at all, and
#: because being the *floor* it should exclude rather than include.  Every F32
#: entry of `nvidia.INSTRS` is sm_80, so a caller with no context selects
#: nothing for F32 and falls through to the generic nest -- which is the safe
#: direction.  At 80 it would instead emit sm_80 PTX for a target that may not
#: run it.
BASELINE_SM = 75


def sm_of(ctx) -> int:
    """The target's compute capability times ten, or the floor.

    `hw_descr().model` is the arch string the context was built with
    (`'sm_120'`).  Anything that does not parse as one -- a non-NVIDIA model
    reaching here, or a name shape this does not know -- yields the floor
    rather than a guess, so an unrecognized target declines instructions
    instead of being credited with them.
    """
    try:
        model = str(ctx.target.hw.model)
    except AttributeError:
        return BASELINE_SM
    if not model.startswith('sm_'):
        return BASELINE_SM
    digits = ''.join(c for c in model[3:] if c.isdigit())
    return int(digits) if digits else BASELINE_SM


@dataclass(frozen=True)
class Preferences:
    """What was measured to be the better choice where every choice is
    correct, per vendor (`PREFERENCES`) and adjusted for the lowering
    (`Target.prefs`).

    Each field names what reads it, and the reader says what the choice
    trades; the rows say which way a vendor went and on what evidence.  A
    measurement of one kernel on one device overrides these
    (`generators.preferences`).
    """

    #: Threads a block holds where it stages nothing in shared memory
    #: (`RegmaxBlockPolicy.get_num_mults_per_block`).
    unstaged_block_threads: int = 256
    #: Whether a lead width above one keeps the multiplications a block holds
    #: -- the block gets smaller -- rather than its threads
    #: (`RegmaxBlockPolicy`).
    widening_keeps_mults: bool = True
    #: Where operands are read from and results kept (`backend.placement`).
    #: A vendor without a row reads everything in place, which is correct and
    #: slow.
    placement: VendorPolicy = field(default_factory=VendorPolicy)
    #: The defaults of the options of the same names (`common.options`):
    #: `enable_move_loads` and `enable_wrap_loads`,
    move_loads: bool = True
    wrap_loads: bool = True
    #: `lanes_per_mult`, 0 for the deduced count,
    lanes_per_mult: int = 0
    #: `pin_loads`, 0 for none or `'auto'`,
    pin_loads: Union[int, str] = 0
    #: `inline_pir_values`, everywhere, nowhere or `'auto'`,
    inline_pir_values: Union[bool, str] = True
    #: and the rest under their own names.
    preload_globals: bool = False
    pack_reads: str = 'held'
    preload_shards: bool = False
    stream_shards: float = 0.0
    stage_members: bool = False
    split_member_copies: bool = False
    split_predicated_load: bool = False
    convert_lane_guards: bool = False
    write_out_picks: bool = False
    inline_constants: int = 64
    argument_constants: bool = False
    short_literals: bool = False
    ell_gather: int = 3
    amd_fused_transpose: bool = False
    reassociate_products: bool = False
    fma_interleave: bool = False
    fma_interleave_group: int = 0
    spmd_block_runs: bool = False
    #: What the autotuner turns (`generators.tuning`): the matrix path,
    tune_matrix_path: bool = False
    #: staging the batch-constant operands,
    tune_preload_globals: bool = False
    #: several elements of the batch in one multiplication
    #: (`Options.stack_elements`), under the compiled scorer,
    tune_stack: bool = False
    #: lane counts down to the vector unit rather than to `lanes.MIN_LANES`,
    lanes_down_to_wave: bool = False
    #: and a lead width of two only where a lane holds one pair per column.
    one_pair_per_lane: bool = False
    #: How the autotuner judges registers: against the fitted allocation
    #: rather than the modeled bytes (`tuning._over_budget`),
    budget_by_fit: bool = False
    #: and by the waves the allocation leaves a SIMD
    #: (`tuning._register_blocks`).
    rank_by_register_waves: bool = False
    #: Registers per lane the target's compiler allocates as a function of
    #: the modeled bytes, fitted over builds that did not spill:
    #: `(intercept, slope)` on bytes / 4 (`tuning.register_estimate`).
    register_fit: Optional[Tuple[float, float]] = None
    #: The fewest registers per lane the compiler allocated for each four
    #: modeled bytes: below the fit, the bound under which the registers
    #: cannot be what limits the blocks a CU holds
    #: (`Generator._shard_budget`).  Only where `rank_by_register_waves`
    #: counts waves from registers at all.
    register_floor: Optional[float] = None


#: One row per vendor.
PREFERENCES = {
    'nvidia': Preferences(
        # Four warps, one per scheduler of an SM (four since Volta), so that
        # an SM holds several independent blocks rather than one large one.
        # Through the generator on sm_120: `local_flux` -6.0 %, `chain_three`,
        # `square_notrans` and `wide_cascade` within the noise (+0.1 to
        # +1.5 %).  So on GB200, over SeisSol's kernels at o2 to o8: 256
        # threads take 1.01 to 1.07 of the time (Horizon 157362), 32 take
        # 0.99 at the smallest and the largest launches and 1.03 to 1.05 at
        # 2048 to 16384 elements, up to 1.5 in the light kernels (157282).
        # The multi-element slot form has blocks of its own
        # (`element_group.SLOT_WARPS_ARCH`).
        unstaged_block_threads=128,
        # Shared memory is for what the lanes hand each other, here as on
        # AMD: a buffer every lane reads only what it wrote is kept in its
        # registers.  SeisSol's damage step at order 6 in double: 50928 SASS
        # instructions to 43288 on sm_86, 66664 to 54656 on sm_90 and
        # 154256 to 128984 on sm_120, a third to a half fewer bytes spilled,
        # and a multiplication's arena from 5184 elements to 4208 -- three
        # multiplications to a block instead of two on sm_86 and sm_120.  At
        # order 4 in single the same within 0.2 %.  Of the kernels of
        # elastic and viscoelastic at orders 4 and 6, those it changes are
        # up to 5 % shorter, but for viscoelastic `fsgKernel` at order 6, 1 %
        # longer; `fsgKernel` at order 6, at 255 registers already, spills up
        # to 56 B more.
        placement=VendorPolicy(preload_operands_into_registers=True,
                               keep_own=True),
        # A 32-bit immediate fits the instruction: a chain of four 9x9
        # operators on sm_120 had 768 instructions instead of 888 by value.
        inline_constants=4096,
        argument_constants=True,
        # A DFMA holds the upper half of a double alone, and every other
        # number costs it 1.3 moves (`pir.immediates`).  Over 38 of SeisSol's
        # kernels of order 4 to 8 on GB200, elastic and acoustic, the sums
        # scaled took 0.87 of the time as they were (geometric mean): 0.33 in
        # the merged local flux integral at order 7, 0.35 in the volume
        # integral at order 8, and 1.04 at most, at order 4 (Horizon 150340).
        short_literals=True,
        # A gather is a shared-memory read at a per-lane address or a
        # `SHFL.IDX`, the instructions a broadcast takes, so fewer steps are
        # fewer instructions.  As many as the generator unrolls
        # (`k_unroll_max`), since the gather is unrolled: at order 8 on
        # sm_120, `rT` and `fMrT` -- 20 and 36 nonzeros a row against a
        # reduction of 120, rolled -- gathered took `neighboringFlux` from
        # 98 to 42 ns an element and `localFlux` from 90 to 42.
        ell_gather=64,
        # A load under a predicate is three instructions, and such loads wait
        # for one another (`Options.pack_reads`).
        pack_reads='vector',
        tune_matrix_path=True,
        # ptxas held to the body's order where it would spill, by the
        # estimate or -- under `autotune=lanes` -- by ptxas's own report
        # (`Options.pin_loads`).  Over 36 SeisSol kernels on GB200 (elastic
        # and viscoelastic, orders 4 to 6, both precisions), as the loss
        # against the faster of the unpinned build and one pinned every 32
        # loads (mean / worst): never pinned 26.0 / 278 %, by the estimate
        # 1.5 / 24 %, by ptxas 0.1 / 3 %.  The lanes rule with the pin in it
        # ran those kernels 27.5 % faster than the default in geometric mean
        # (worst +11 %, elastic order-6 `derivative` in single), without it
        # 16.5 % (worst +42 %): the viscoelastic time derivatives 54 to 74 %.
        # On sm_120 the rule picked the faster build of all 13 kernels
        # measured.
        pin_loads='auto',
        # Every value named where the body needs close to the whole register
        # file (`Options.inline_pir_values`), which has taken the place of
        # those fences in a body for one element.
        inline_pir_values='auto',
        # ptxas sm_100a, 52 builds, residuals within 40.
        register_fit=(51.0, 1.05)),
    'amd': Preferences(
        # The smaller block is measured to lose: `local_flux` at lead width
        # two on gfx1150 took 242 ns an element at 128 threads (four mults)
        # against 153 at 256 (eight), and 256 was the fastest arrangement of
        # the kernel at either width.  The halved block NVIDIA prefers made
        # `chain_three` 3.6 % and `wide_cascade` 4.1 % slower there.
        widening_keeps_mults=False,
        # Reading what one lane stored across the lanes is a scalar read
        # where the multiplication is the wave (`v_readlane_b32`), and a DPP
        # move where it is half of one.  SeisSol's damage step at order 4 in
        # single: 13045 instructions to 12709 on gfx942, 19085 to 18631 on
        # gfx1250, and the scratch shrinks.  On sm_86 it took the operands
        # NVIDIA stages through shared memory -- one element of each lane,
        # read by every lane -- into 620 shuffles, and 13760 SASS
        # instructions to 17712.
        #
        # Shared memory is for what the lanes hand each other: a buffer every
        # lane reads only what it wrote is kept in its registers.  The damage
        # step's arena halves on gfx942, gfx1250 and gfx1251 (512 elements a
        # multiplication to 256) at the same length of code.
        placement=VendorPolicy(preload_operands_into_registers=True,
                               atomic_accumulation=True,
                               broadcast_without_staging=True,
                               read_across=True,
                               keep_own=True),
        preload_globals=True,
        # What does not fit whole goes in a shard at a time, and what a
        # merged run walks a member a trip: on the MI300A SeisSol's order-8
        # `volume` 22 % faster in double precision, its merged `localFluxAll`
        # 27 % and at order 6 33 % (12 % in single), nothing slower.
        preload_shards=True,
        # What does not fit for the whole loop, a product at a time through
        # a quarter of the shards' budget -- only where the operators are more
        # than a block's shared memory (`Generator._operators_past_block`).
        # On the MI300A SeisSol's order-8 kernels 12.6 % faster in single
        # precision (derivative 27 %, the volume 4 % slower) and 7.8 % in
        # double (derivative 10 %, volume 17 %); order 6 unchanged.
        stream_shards=0.25,
        stage_members=True,
        # A trip's member copy split around what the trip computes before it
        # reads the copy: on the MI300A SeisSol's `localFluxAll` 2.7 % faster
        # at order 6 in single precision, 0.6 % in double, 1.0 % at order 8
        # in single and 0.6 % slower in double (two runs alike to 0.3 %).
        split_member_copies=True,
        # A gather from a register image goes through `ds_bpermute`, where
        # the broadcast it replaces is fused into the FMA (`fmac_dpp`):
        # `neighboringFlux` on gfx1150 gathered at up to 8 and 32 nonzeros
        # was 3 to 5 % faster at order 4 and 6 to 10 % slower at order 8.
        ell_gather=3,
        # A stack fills the lane-batched tiles one element leaves half
        # empty: over SeisSol's F32 kernels on gfx942 the static model and
        # clang put it 22 to 39 % ahead per configuration (geomean), and
        # 23 % behind over the corpus, whose products are mostly square --
        # an answer per kernel, and one that takes the compiler's registers
        # to give (`tuning.simple_space`).  A model and a compiler; nothing
        # has timed it on a CDNA part.  On sm_86 the model sees nothing to
        # gain.
        tune_stack=True,
        # hipcc spilled every gfx942 build that needed two pairs -- 16 lanes
        # at 35 and 56 rows, 32 at 80 and 120: 512 registers and 2 to 8 KB of
        # scratch, where the model saw 200 -- and none that needed one.
        one_pair_per_lane=True,
        budget_by_fit=True,
        rank_by_register_waves=True,
        # hipcc gfx942, 29 builds, residuals within 38 -- no intercept worth
        # the name.
        register_fit=(0.0, 1.26),
        # hipcc gfx942 (ROCm 7.14) over SeisSol's elastic kernels at order 6
        # in both precisions and order 8 in double, ten builds: 0.75 to 1.43
        # registers per modeled four bytes.  The fit above came from single
        # precision and overshoots double by up to 113 registers -- `volume`
        # at order 6, 279 for 166 -- so it cannot say that registers bind;
        # this can, where even it leaves fewer blocks than shared memory
        # would.
        register_floor=0.74,
        # The 4x4 quad transpose of the lane-batched MFMA path with the
        # shuffle fused into the selection (`Options.amd_fused_transpose`,
        # read on gfx9 alone), and the operator product ahead of the small
        # product it feeds (`Options.reassociate_products`).  Over 48
        # SeisSol kernels on MI300A (elastic and viscoelastic, orders 4 to
        # 6, both precisions), in geometric mean over those whose code each
        # changes: the transpose -3.0 % (21 kernels), the reassociation
        # -6.4 % (18), both -6.1 % (30); the worst of both +4.5 % (elastic
        # order-6 `neighboringFlux` in single), the transpose alone +9.4 %
        # (the same at order 4, -6.1 % with both).  Checked against NumPy as
        # before.
        amd_fused_transpose=True,
        reassociate_products=True),
    'intel': Preferences(
        # The sub-group broadcast is cheap enough here that an operand whose
        # lane axis is not where a reader expects it can be read in place.
        placement=VendorPolicy(preload_operands_into_registers=True,
                               broadcast_without_staging=True),
        # A transfer moved up its statements, or ahead across the back edge,
        # holds its registers over what it is moved past, and under SPMD a
        # sub-group of 32 lanes holds half of what one of 16 does: IGC spilled
        # more than 2 kB for 13 of the 16 SeisSol elastic kernels at orders 4
        # and 6, up to 44 kB, in 256-GRF mode.  Without either, the Max 1550
        # ran all
        # sixteen 23 % faster in geometric mean at a batch of 262144 (25 % at
        # 65536); wrap off alone 15 %, move off alone 10 %;
        # `neighboringFlux` at order 6 in double 3.8x, its spill 25 to 5 kB.
        # Slower only `localFluxAll` at order 4 in single, by 4 %.  The
        # explicit vector and AdaptiveCpp are not measured and keep both
        # (`_explicit_simd`, `ONEAPI_ONLY`).
        move_loads=False,
        wrap_loads=False,
        # Sixteen lanes a multiplication, a sub-group of 16: SIMD16, where a
        # lane has twice the register file one of 32 has.  Over the sixteen
        # SeisSol elastic kernels above, 0.76x the time of 32 lanes in
        # geometric mean at a batch of 262144 (0.68x at 65536), IGC's spill
        # 142 kB to 72 kB and eight of them none at all; `volume` at order 6
        # in double 0.60x, `neighboringFlux` 0.62x.  Slower at 16 one of the
        # sixteen, `neighboringFlux` at order 6 in single, by 13 %: 11.5 kB of
        # spill at 16 lanes and none at 32.  `localFluxAll` at order 4 in
        # single spills 12.5 kB at 16 and none at 32 and still runs 4 %
        # faster.  The explicit vector and AdaptiveCpp are not measured and
        # keep the deduction (`_explicit_simd`, `ONEAPI_ONLY`).
        lanes_per_mult=16,
        # All three for IGC's optimizer and not for the hardware: a lane
        # guard it carries backwards into the lanes a broadcast reads
        # (`Options.split_predicated_load`, `Options.convert_lane_guards`),
        # and one in a loop it leaves as it is, past which it sends the
        # lanes the guard leaves out (`Options.write_out_picks`; under the
        # explicit vector the lanes are one).
        split_predicated_load=True,
        convert_lane_guards=True,
        write_out_picks=True,
        # The nest's accumulation in the order the nest writes it: IGC keeps
        # the order of the text, and inlined into one expression an
        # accumulator's FMAs ran back to back, each waiting for the one
        # before (`Options.fma_interleave`) -- in groups of eight outputs
        # where a lane holds fewer than four slots, so that a body near the
        # GRF's edge keeps IGC's retry (`Options.fma_interleave_group`).
        # Over 51 SeisSol kernels (elastic orders 3 to 8, viscoelastic 4 to
        # 6) on the Max 1550 (IGC 2.41.5, a batch of 262144) 0.85x the time
        # in geometric mean and 0.70x summed, every result bit-identical;
        # order 8 0.51x summed.  Slower by more than 5 % the order-5 sparse
        # `volume` (+11 %), the order-8 sparse `volume` and the
        # viscoelastic order-4 sparse `fluxLocalAll` (+7 %).  The explicit
        # vector and AdaptiveCpp are not measured (`_explicit_simd`,
        # `ONEAPI_ONLY`).
        fma_interleave=True,
        fma_interleave_group=8,
        # A run of a multiplication's reads as one sub-group block read
        # (`Options.spmd_block_runs`).  Over 41 SeisSol kernels (elastic
        # orders 5 to 8, viscoelastic 5 and 6, both precisions; the 15 the
        # remat stop was fitted on, its holdout and `neighboringFlux`) on
        # the Max 1550 (IGC 2.41.5, SNG2 562717) 0.95x the time in
        # geometric mean at a batch of 262144 and at 4096, every result
        # bit-identical; the viscoelastic order-6 `fluxLocalAll` 0.63x in
        # single and 0.76x in double, the order-8 single `volume` 0.84x;
        # order 5 unchanged.  Slower the viscoelastic order-6 double
        # `volumeExt` (+5 %) and `derivative` (+2 %).  The explicit vector
        # reads its runs as one message already, and AdaptiveCpp states no
        # sub-group (`ONEAPI_ONLY`).
        spmd_block_runs=True,
        # A packed operand's rows in whole blocks of the lanes, read by every
        # lane, but on the DPAS path (`Options.pack_reads`, whose text has the
        # numbers).  The explicit vector and AdaptiveCpp are not measured
        # (`_explicit_simd`, `ONEAPI_ONLY`).
        pack_reads='auto',
        tune_preload_globals=True,
        lanes_down_to_wave=True),
}


#: The preferences of Intel's row measured under DPC++'s SPMD lowering
#: (`oneapi`) alone, on the Max 1550: the moves and wraps that spill there, the
#: sixteen lanes, the accumulation in the nest's order and how packed operands
#: are read.  Any other lowering of the device -- AdaptiveCpp's, the explicit
#: vector -- keeps the plain defaults (`Target.prefs`).
ONEAPI_ONLY = ('move_loads', 'wrap_loads', 'lanes_per_mult', 'fma_interleave',
               'fma_interleave_group', 'spmd_block_runs', 'pack_reads')


def _explicit_simd(prefs: Preferences) -> Preferences:
    """A row as the explicit-vector lowering changes it.

    The broadcast without staging needs a value whose distribution over the
    lanes is known; the SPMD lowering carries that in the index expression,
    and the explicit-vector one carries it in the type -- where a value read
    once and used across the whole vector has no distribution to give.  So
    the answer is not available there, whatever the hardware could do.

    Every work-item holds its own copy of an operator, so staging it once per
    block is 1.71x over the twenty elastic kernels on pvc -- the default
    rather than a knob, and the lane counts are the vector's width, which the
    tuner leaves alone (`tuning.simple_space`).
    """
    return replace(prefs,
                   placement=replace(prefs.placement,
                                     broadcast_without_staging=False),
                   preload_globals=True, tune_preload_globals=False,
                   lanes_down_to_wave=False,
                   move_loads=True, wrap_loads=True, lanes_per_mult=0,
                   fma_interleave=False, fma_interleave_group=0,
                   spmd_block_runs=False, pack_reads='held',
                   write_out_picks=False)


class Target:
    """One device and one lowering for it."""

    def __init__(self, arch: str, backend: str):
        backend = _ALIASES.get(backend, backend)
        #: The lowering, as asked: `esimd` stays apart from `oneapi`, whose
        #: device it runs on.
        self.backend: str = backend
        #: Whether the lowering is an explicit vector per work-item.
        self.explicit_simd: bool = backend in EXPLICIT_SIMD_BACKENDS
        #: What the device has.
        self.hw: HwDecription = hw_descr_factory(arch, backend)
        #: How a decided statement is written.
        self.lexic: Lexic = lexic_factory(
            backend=backend, underlying_hardware=self.hw.vendor,
            sub_groups=self.pinned_sub_groups)

    def headers(self) -> List[str]:
        """The headers a translation unit with this target's kernels
        includes."""
        return ['tensorforge_aux.h'] + self.lexic.get_headers()

    @property
    def prefs(self) -> Preferences:
        """This target's row of `PREFERENCES`, with what the lowering cannot
        express removed (`_explicit_simd`).  What was measured on Intel under
        DPC++'s SPMD lowering alone (`ONEAPI_ONLY`) holds for `oneapi` alone:
        AdaptiveCpp's lowering of the same device keeps the defaults."""
        prefs = PREFERENCES.get(self.hw.vendor, Preferences())
        if self.explicit_simd:
            return _explicit_simd(prefs)
        if self.hw.vendor == 'intel' and self.backend != 'oneapi':
            plain = Preferences()
            return replace(prefs, **{name: getattr(plain, name)
                                     for name in ONEAPI_ONLY})
        return prefs

    @property
    def sycl(self) -> bool:
        return self.backend in SYCL_BACKENDS

    @property
    def relaxed_vectors(self) -> bool:
        """Whether a wide access can be written so that it is legal at element
        alignment (`Lexic.get_fptype(relaxed=True)`).  Not under SYCL's SPMD
        lowering: `sycl::vec` brings its own alignment, so the width of an
        access there has to come from an alignment its address proves.  The
        explicit vector reads a `simd` at element alignment."""
        return not self.sycl or self.explicit_simd

    @property
    def widest_access(self) -> int:
        """The bytes a lane reads or writes of global memory in one access: 32
        on NVIDIA from sm_100 on (`ld.global.v8.f32`, PTX ISA 8.8), 16
        elsewhere."""
        level = self.hw.sm_level() if self.hw.vendor == 'nvidia' else None
        return 32 if level is not None and level >= 100 else 16

    # -- arithmetic --------------------------------------------------------- #

    def packed_fma_width(self, datatype: Datatype) -> int:
        """Elements one FMA instruction covers: 2 where one instruction does
        two FMAs, so that a lead width of two halves the arithmetic instead of
        only regrouping it, and 1 elsewhere.

        NVIDIA from sm_100 to sm_11x, FP32 only (`FFMA2`, through
        `__ffma2_rn`; `cuda.h` forms the pairs on exactly these).  sm_120
        declares the intrinsic and lowers it to two FFMA, and no NVIDIA part
        has a packed FP64 FMA.  AMD as LLVM records it
        (`primitives.amd.select.packed_fma_lanes`): `v_pk_fma_f32` on CDNA2
        and later and on gfx1250/gfx1251, `v_pk_fma_f64` on gfx1251 alone, and
        none on RDNA 3 and 3.5.  A width of two elsewhere is two scalar FMAs
        and the padding the pair costs.
        """
        if self.hw.vendor == 'nvidia':
            level = self.hw.sm_level()
            return 2 if (datatype == Datatype.F32 and level is not None
                         and 100 <= level < 120) else 1
        if self.hw.vendor == 'amd' and self.hw.gfx_level() is not None:
            from tensorforge.backend.instructions.compute.primitives.amd \
                import select
            return select.packed_fma_lanes_at(datatype, self.hw.gfx_level())
        return 1

    def holds_number(self, datatype: Datatype, value: float) -> bool:
        """Whether a multiply-add of `datatype` holds the number `value`
        itself, rather than reading it from a register
        (`pir.immediates`).

        NVIDIA's instructions hold 32 bits: every F32 number, and of a double
        the upper half -- a number whose lower half is zero.  AMD's literal is
        32 bits as well, and a double's upper half where the instruction takes
        one: `v_fmac_f64` from gfx90a on, `v_fma_f64` from gfx10 on, neither
        ahead of them (clang 18).  Intel's `mad` takes no immediate of 32 bits.
        """
        if self.hw.vendor not in ('nvidia', 'amd'):
            return False
        if datatype != Datatype.F64:
            return datatype == Datatype.F32
        level = self.hw.gfx_level()
        if level is not None and level < 0x90a:
            return False
        bits, = struct.unpack('<Q', struct.pack('<d', value))
        return bits % 2 ** 32 == 0

    def lead_vectors(self) -> bool:
        """Whether the lowering spells arithmetic on a lane's vector of lead
        elements, which a lead width above one needs.

        CUDA and HIP can: `VectorT`/`VectorRelaxedT` carry arithmetic, and the
        naturally-aligned and element-aligned spellings convert to each other
        -- on HIP as GNU vector types, on CUDA through the operators and
        conversion `cuda.h` gives its `VectorStruct`.

        SYCL cannot, and for two separate reasons.  `sycl::vec` has no
        element-aligned twin, so a relaxed cast has nowhere to go; and it does
        not define `operator*` between two `vec`s the way a GNU vector does,
        so the product does not compile even where the cast would.  The ESIMD
        emitter is further out still -- its whole model puts the lane axis in
        the type, so a per-lane width is a second axis it has no spelling for
        yet.
        """
        return self.backend in ('cuda', 'hip')

    # -- cross-lane --------------------------------------------------------- #

    def reads_first_lane(self) -> bool:
        """Whether the target can tell its compiler that a value is the same
        on every lane of a wave (`Lexic.first_lane`).

        An AMD wave holds such a value once, in a scalar register, and
        computes with it on the scalar unit: an element index from it is a
        scalar loop counter, and an address from it a base the vector loads
        take as it is.  The compiler proves it of what derives from the block
        and the grid, and not of the row of the block, `threadIdx.y` -- the
        same on every lane of a wave wherever a multiplication is a whole
        number of waves, which the compiler cannot see without the width of
        the block.  `readfirstlane` reads the first active lane's copy, which
        is every lane's where they hold it alike.
        """
        return self.hw.vendor == 'amd' and self.backend == 'hip'

    def fills_waves_in_order(self) -> bool:
        """Whether a wave takes the threads of a block by their number, the
        next row of the block behind the last thread of one.  A sub-group of
        SYCL may end with the row."""
        return self.backend in ('cuda', 'hip')

    def sync_mult(self, num_threads: int) -> bool:
        """Whether a rendezvous of exactly the `num_threads` threads of one
        multiplication exists, narrower than the whole block.

        Asked before the thread-block policy sizes a block, because the answer
        decides how many multiplications may share one.  A target that says
        False gets one multiplication per block whenever a multiplication is
        wider than a wave: the block barrier is then the multiplication's own
        barrier, and the loop around it is block-uniform, so there is a legal
        spelling.  Say True without a spelling in `Lexic.sync_mult` and the
        policy packs several multiplications into a block that cannot
        separate them.

        `num_threads` is part of the question rather than decoration on it.
        Every sub-block rendezvous counts participants, and every one of them
        counts in a unit -- threads, waves, sub-groups -- that a width not
        divisible by the wave cannot express.

        CUDA: below a wave the multiplication is a run of lanes inside one,
        and `__syncwarp` takes the mask of exactly those lanes.  Above it the
        multiplication is a whole number of waves and `barrier.sync id, count`
        meets exactly `count` threads -- but the count must be a multiple of
        the warp size, so a width that leaves a partial wave has no spelling
        and falls back to the group.  That covers the widths `MultLayout`
        interleaves as well: their group is driven in lockstep and the block
        is sized to it, so the block barrier is the group's
        (`SyncThreads.participants`).

        HIP: within a wave free, since the lanes of a wave are in lockstep
        and the rendezvous has already happened -- the reason `sync_simd` is
        None there.  Across waves it needs a barrier object of its own: GFX12
        splits `s_barrier` into signal and wait but leaves only the workgroup
        barrier visible to the shader, and the objects a block may assign to a
        subset of its waves, 1 through 16, arrive with gfx12.5
        (`HwDecription.named_barriers`).  There a multiplication of whole
        waves meets on an object of its own.  The objects need a prologue,
        which the kernel then opens with (`HipLexic.named_barrier_prologue`):
        every wave sets its multiplication's count in waves (`s_barrier_init`),
        the block meets once at its own barrier so that no wave signals an
        object whose count has not landed, and every wave joins its
        multiplication's object -- a wave waits on the one it joined and on
        no other.  The rendezvous is then a signal of the object and a wait
        (`HipLexic.sync_mult`).  A width that leaves a partial wave has no
        count of waves to give and falls back to the group, as on CUDA.

        SYCL under ESIMD: one work-item *is* the vector, so a multiplication
        of any width is held by a single work-item, executed in order, with no
        second party to wait for.  The rendezvous costs nothing and is exact.

        SYCL under SPMD has no mask.  `sycl::group_barrier` takes a group
        object, the narrowest one is the sub-group, and a multiplication
        occupying *part* of a sub-group cannot be met on its own -- the named
        barriers Xe has are reachable from ESIMD and exactly there they are
        not needed.  But the sub-group is not the hardware wave where the
        kernel states it (`pinned_sub_groups`) and states it as the
        multiplication's own width: there the sub-group *is* the
        multiplication and its barrier meets exactly the threads that have to
        meet.  Asking the wave instead would cost every 32-lane kernel on a
        16-wide PVC its block: the cap would fall to one multiplication per
        work-group -- 32 work-items where the thread budget allows 256 -- and
        `elastic-o6s:derivative` runs that way at 30.2 ns an element against
        12.7 at sixteen lanes, where the multiplication happens to equal the
        wave and no cap applies.

        The other lowerings have no sub-block rendezvous.
        """
        wave = self.hw.vec_unit_length
        if self.backend == 'cuda':
            if num_threads < wave:
                return wave % num_threads == 0
            return num_threads % wave == 0
        if self.backend == 'hip':
            if num_threads <= wave:
                return wave % num_threads == 0
            return bool(self.hw.named_barriers) and num_threads % wave == 0
        if self.sycl:
            if self.explicit_simd:
                return True
            sizes = self.pinned_sub_groups
            return (sizes is not None
                    and smallest_sub_group(sizes, num_threads) == num_threads)
        return False

    def separable_mults(self, num_threads: int) -> Optional[int]:
        """How many multiplications of `num_threads` one block can hold
        apart with the rendezvous `sync_mult` grants, or None for any number.

        A count where the rendezvous is a resource each multiplication takes
        one of.  CUDA above a wave: `barrier.sync id, count` with the id the
        multiplication's own, `threadIdx.y + 1` (`CudaLexic.sync_mult`), and
        a CTA has sixteen barriers of which `__syncthreads()` takes the first.
        A sixteenth multiplication would ask for barrier 16, which does not
        exist.  Below a wave each multiplication is a mask of the warp's lanes
        and nothing runs out.

        HIP on gfx12.5 above a wave: an object a multiplication, the object
        at `threadIdx.y` of an array the kernel declares, and sixteen of
        them.  All sixteen are the multiplications', unlike CUDA's: the
        block's own barrier is not one of them (ID -1 against 1 to 16).
        What the count leaves out is occupancy.  A block is given its objects
        in fours out of 64 a WGP, so blocks of sixteen objects are four to a
        WGP and blocks of four sixteen -- which binds only where blocks are
        small, since four blocks of sixteen two-wave multiplications are 128
        waves already.
        """
        if (num_threads <= self.hw.vec_unit_length
                or not self.sync_mult(num_threads)):
            return None
        if self.backend == 'cuda':
            return self.lexic.NAMED_BARRIERS - 1
        if self.backend == 'hip':
            return self.hw.named_barriers
        return None

    def exchange_reach(self, num_threads: int) -> int:
        """How many lanes one cross-lane exchange reaches -- a shuffle, a
        broadcast, a reduction -- for a multiplication of `num_threads`.

        The wave by default.  Under ESIMD the multiplication is one
        work-item's vector, so an exchange reaches all of it.  Under SPMD with
        the sub-group stated, the one the multiplication is put in -- 32 lanes
        for a 32-lane multiplication on a device whose vector unit is 16.
        """
        if self.sycl:
            if self.explicit_simd:
                return num_threads
            sizes = self.pinned_sub_groups
            if sizes is not None:
                size = smallest_sub_group(sizes, num_threads)
                if size is not None:
                    return size
        return self.hw.vec_unit_length

    @property
    def pinned_sub_groups(self) -> Optional[Tuple[int, ...]]:
        """The sub-group sizes a kernel states, or None where the device
        picks its own.

        DPC++ under SPMD on an Intel device states it
        (`reqd_sub_group_size`), and states the multiplication's own width
        where one of these fits: the lane search puts 32 lanes on a
        multiplication -- the ceiling is deliberately not the 16-wide vector
        unit (`lanes.deduce`) -- so at a fixed 16 a multiplication would span
        two sub-groups.  Elsewhere -- AdaptiveCpp, a plug-in -- the device
        decides.
        """
        if (self.hw.vendor == 'intel' and self.backend == 'oneapi'):
            return XE_SUB_GROUPS
        return None

    def sub_group_width(self, lanes: int) -> Optional[int]:
        """The sub-group a SYCL kernel of `lanes` lanes is laid out against,
        or None outside SYCL.

        The smallest size that holds one multiplication whole where there is
        one, and the widest otherwise -- the multiplication then spans
        several sub-groups, and its broadcast sources have to be replicated
        into each (`Temporaries._lead_axes`).
        """
        if not self.sycl:
            return None
        if not lanes:
            return XE_SUB_GROUPS[-1]
        return (smallest_sub_group(XE_SUB_GROUPS, lanes)
                or next((s for s in XE_SUB_GROUPS if s >= lanes),
                        XE_SUB_GROUPS[-1]))

    def folds_broadcast(self) -> bool:
        """Whether a broadcast of one lane's element is an operand, not a
        value.

        On Intel it is a region: `r20.3<0;1,0>` reads one element of a
        register and spreads it over the instruction's lanes, so the broadcast
        occupies no register of its own -- the order-6 derivative's simd32
        build has 8033 such regions and not one message that is not a spill.
        `sycl::group_broadcast` of a fixed lane becomes exactly that.  Not
        under an explicit vector, where a broadcast is a `simd` operation that
        produces a vector of its own, and not where the exchange is an
        instruction (`__shfl_sync` writes a register, and an AMD DPP chain
        writes one per step).

        Read by `pir.pressure` through `_record_pressure`: counted as values,
        the broadcasts would be 1944 of the 3400 bytes a lane that the order-6
        derivative is judged by, which is 57 % of a figure compared against a
        register file.
        """
        return self.sycl and not self.explicit_simd

    def lanes_share_register_file(self) -> bool:
        """Whether the lanes of a sub-group share one thread's register file.

        Intel under SPMD: one hardware thread holds the whole sub-group, so
        what has to fit the file is a lane's footprint times the sub-group
        (`tuning._over_budget`).  Under the explicit vector the work-item is
        the thread and its footprint is already the whole vector.
        """
        return self.hw.vendor == 'intel' and not self.explicit_simd

    # -- memory ------------------------------------------------------------- #

    def nontemporal(self, datatype: Datatype, length: int = 1) -> bool:
        """Whether a nontemporal access of `length` x `datatype` can be
        spelled here.

        What a caller needs to know is whether the hint *exists* for this
        type, not whether something could be written: a target without one
        emits the access plainly, which costs a cache policy and nothing else.

        CUDA: `__ldcg`/`__stcg` are an overload set and not a generic
        (`CUDA_CACHE_HINT_TYPES`).  A type outside it does not get a slower
        load, it gets `no instance of overloaded function "__ldcg" matches the
        argument list` -- at every architecture, since the overload set is a
        property of the header and not of the target.  `length > 1` is
        refused: a wide value is spelled `tensorforge::VectorT<T, N>`, a
        struct of `cuda.h`, and the overloads are declared over `floatN` --
        same size, same alignment, no conversion between them.

        HIP on AMD: `__builtin_nontemporal_load` and `_store` take any scalar
        or vector operand, so there is no type to turn away.  HIP compiles for
        NVIDIA as well, where neither builtin is declared.

        Nothing else spells one.
        """
        if self.backend == 'cuda':
            return length == 1 and datatype in CUDA_CACHE_HINT_TYPES
        if self.backend == 'hip':
            return self.hw.vendor == 'amd'
        return False

    def buffer_resources(self) -> bool:
        """Whether global memory can be read and written through a buffer
        resource (`pir.buffers`, `Options.buffer_transfers`): HIP on AMD,
        which spells the resource and the accesses through `hip.h`.  HIP
        compiles for NVIDIA as well, where neither exists."""
        return self.backend == 'hip' and self.hw.vendor == 'amd'

    def native_atomic(self, op, datatype: Datatype, length: int = 1) -> bool:
        """Whether an atomic update of `length` x `datatype` is one
        instruction.

        Not "can it be spelled": every target can spell it, and one that has
        no instruction gets a compare-and-swap loop -- slower than the
        read-modify-write the atomic was chosen to replace.  So the honest
        answer to give the placement policy is about the instruction
        (`backend.atomics`), and a target without one says False and is
        accumulated into normally.  Addition only: `op` is None for it.

        No under the explicit-SIMD lowering, whatever the hardware can do.
        `atomic_ref` binds one reference to one element, and under ESIMD the
        value a store carries is a `simd<T, N>` with a mask beside it -- there
        is no scalar to bind.  The instruction there is
        `esimd::atomic_update<atomic_op::fadd>`, which is a different emitter;
        until it exists, refusing is what keeps an ESIMD kernel from being
        handed an `atomic_ref<simd<float, 16>>` that does not compile.
        """
        if self.explicit_simd:
            return False
        from tensorforge.backend import atomics
        return op is None and atomics.native_add(self, datatype, length)

    def async_copy_path(self) -> bool:
        """Whether the device has an asynchronous global -> shared path:
        `cp.async` from sm_80 on, `global_load_lds` on CDNA2 and CDNA3, and
        `global_load_async_to_lds` on gfx1250 and gfx1251 (`async_lds`)."""
        if self.hw.vendor == 'nvidia':
            level = self.hw.sm_level()
            return level is not None and level >= 80
        if self.hw.vendor == 'amd':
            return (str(self.hw.model) in AMD_GLOBAL_LOAD_LDS
                    or self.async_lds())
        return False

    def async_lds(self) -> bool:
        """Whether the asynchronous copy into the LDS is gfx12.5's
        (`global_load_async_to_lds`): each lane names an address of its own
        in the LDS, which CDNA's LDS-DMA takes once a wave, and the copies
        count on `asynccnt`, which counts nothing else and which neither the
        compiler nor a block barrier waits for."""
        return self.hw.vendor == 'amd' and str(self.hw.model) in AMD_ASYNC_LDS

    def copy_async_sizes(self) -> Tuple[int, ...]:
        """Bytes per thread an asynchronous copy moves at once, or () where
        there is no such copy here.

        CUDA's `__pipeline_memcpy_async` takes 4, 8 and 16.  HIP on AMD
        lowers to `global_load_lds`, which takes 1, 2 and 4 on gfx90a and
        gfx94x (gfx950 adds 12 and 16), and on gfx1250 and gfx1251 to
        `global_load_async_to_lds`, which takes 1, 4, 8 and 16 (`_b8`,
        `_b32`, `_b64`, `_b128`); on NVIDIA HIP spells the CUDA one.  Every
        copy of a body has to be one of these, or the whole body goes
        synchronous (`pir.emit`).
        """
        if not self.async_copy_path():
            return ()
        if self.backend == 'cuda':
            return (4, 8, 16)
        if self.backend == 'hip':
            if self.async_lds():
                return (1, 4, 8, 16)
            return (1, 2, 4) if self.hw.vendor == 'amd' else (4, 8, 16)
        return ()

    def bulk_copy_path(self) -> bool:
        """Whether a window may go into shared memory as one bulk copy by the
        tensor memory accelerator (`cp.async.bulk`, completing on an
        mbarrier): CUDA from sm_90 on.  HIP on an NVIDIA part spells only the
        `cp.async` of `copy_async_sizes`, and nothing here spells AMD's."""
        if self.backend != 'cuda' or self.hw.vendor != 'nvidia':
            return False
        level = self.hw.sm_level()
        return level is not None and level >= 90

    def tensor_maps(self) -> bool:
        """Whether a box of a tensor may go into shared memory through a
        tensor map, by the tensor memory accelerator (`cp.async.bulk.
        tensor`, engine `tma`): CUDA from sm_90 on, as the bulk copy -- the
        consumer Blackwell parts included, which have the accelerator
        without wgmma or tcgen05.  The map is a kernel parameter the
        launcher encodes through the driver (`kernel_params.
        TensorMapParam`)."""
        return self.bulk_copy_path()

    def arch_specific(self) -> bool:
        """Whether the target is an NVIDIA part's arch-specific one
        (`sm_90a`, `sm_100a`): the instructions only that target has may be
        written for it, and the build is for it alone (`toolchain.Nvcc`)."""
        model = str(self.hw.model)
        return (self.hw.vendor == 'nvidia' and model.startswith('sm_')
                and model.endswith('a'))

    def family_specific(self) -> bool:
        """Whether the target is an NVIDIA family's family-specific one
        (`sm_100f`): the instructions every part of the family has may be
        written for it, and the build is for all of them (`toolchain.Nvcc`)
        -- `compute_100f` runs on 10.0, 10.3 and 10.7.  Its row of the table
        is what the family's least member has."""
        model = str(self.hw.model)
        return (self.hw.vendor == 'nvidia' and model.startswith('sm_')
                and model.endswith('f'))

    def register_budgets(self) -> bool:
        """Whether a warpgroup may move registers to or from the block's
        pool as it runs (`setmaxnreg`, engine op `REGISTER_BUDGET`): CUDA on
        the arch- and family-specific targets of sm_90 on -- sm_90a,
        sm_100a, sm_100f, sm_120a; the plain targets' PTX has none of it.
        The kernel's registers a thread are then fixed at its entry
        (`__maxnreg__`), which is what the budgets are drawn from."""
        level = self.hw.sm_level() if self.hw.vendor == 'nvidia' else None
        return (self.backend == 'cuda' and level is not None and level >= 90
                and (self.arch_specific() or self.family_specific()))

    def wgmma(self) -> bool:
        """Whether a product may go to wgmma, the asynchronous matrix engine
        of a warpgroup (`engines.MATRIX_ENGINES['wgmma']`): CUDA on sm_90a
        alone.  Plain sm_90 has none of it in its PTX, and Blackwell's
        sm_100a has tcgen05 in its place."""
        return (self.backend == 'cuda' and self.arch_specific()
                and self.hw.sm_level() == 90)

    def tcgen05(self) -> bool:
        """Whether a product may go to tcgen05, the 5th generation tensor
        core with tensor memory (`engines.MATRIX_ENGINES['tcgen05']`): CUDA
        on the arch- and family-specific targets of a part with tensor
        memory (`hw.tmem_columns`) -- sm_100a, sm_103a, sm_107a, sm_110a and
        sm_100f, sm_103f, sm_107f, sm_110f.  A plain target has none of it in
        its PTX, and sm_120 and sm_121 have none at all."""
        return (self.backend == 'cuda'
                and (self.arch_specific() or self.family_specific())
                and getattr(self.hw, 'tmem_columns', None) is not None)

    def tmem_columns(self, exclusive: bool = False) -> Optional[int]:
        """The columns of tensor memory one block may allocate here, or None
        without tcgen05 (`tcgen05`): a power of two up to `hw.tmem_columns`,
        512 -- and with `exclusive`, any multiple of 32 up to what an
        exclusive allocation reaches, 576 on sm_107a and sm_107f
        (`hw.tmem_exclusive_columns`), and elsewhere no further than the
        plain one: sm_100f's family has sm_100 in it.  What a planner budgets
        against; nothing allocates exclusively yet, and an exclusive
        allocation is its SM's only one (`hw_descr_db.yml`, sm_107)."""
        if not self.tcgen05():
            return None
        wider = getattr(self.hw, 'tmem_exclusive_columns', None)
        if exclusive and wider is not None:
            return wider
        return self.hw.tmem_columns

    def tensor_copies(self) -> bool:
        """Whether a window may go into the LDS as one tile by gfx12.5's
        tensor data mover (`tensor_load_to_lds`, engine `tdm`): HIP on
        gfx1250 and gfx1251, whose copy is counted in `tensorcnt` -- which
        counts nothing else and which neither the compiler nor a block
        barrier waits for."""
        return (self.backend == 'hip' and self.hw.vendor == 'amd'
                and str(self.hw.model) in AMD_TENSOR_DATA_MOVER)

    def one_wait_counter(self, engine: Optional[str] = None) -> bool:
        """Whether loads into registers and asynchronous copies through
        `engine` retire through one counter, so that a wait for either counts
        both: AMD's `vmcnt`.  Not gfx12.5's copy into the LDS (`async_lds`),
        which counts on `asynccnt` alone -- a load into a register between
        two copies goes to `loadcnt` -- nor its tensor copy (`tdm`), on
        `tensorcnt`.  NVIDIA scoreboards register loads in hardware and
        counts copies in groups of its own."""
        if engine == 'tdm':
            return False
        return self.hw.vendor == 'amd' and engine != 'async_lds'

    def async_staging(self, options=None, threads: Optional[int] = None,
                      elem_bytes: Optional[int] = None) -> bool:
        """Whether the staging transfers into shared memory are issued as
        asynchronous copies where they can be.

        NVIDIA always.  AMD's LDS-DMA (`copy_async_sizes`) where
        `Options.amd_async_copies` asks for it, on a device that has one, for
        elements of four bytes, and for a multiplication of `threads` lanes
        that is a whole number of waves: the instruction writes lane t's
        bytes t places past one base the whole wave shares (`engines.
        lane_linear`), and a wave holding parts of two multiplications holds
        two windows.  Four bytes because that is the lane's own dword the
        instruction writes; what a narrower copy writes where is not
        something TF has measured.

        gfx1250's copy into the LDS (`async_lds`) asks neither: each lane
        writes where its own address says.  Elements of four or eight
        bytes, whose copies a lane moves in one of the sizes it takes.
        """
        if self.hw.vendor == 'nvidia':
            return True
        if (self.hw.vendor != 'amd' or self.backend != 'hip'
                or not getattr(options, 'amd_async_copies', False)
                or not self.async_copy_path()):
            return False
        if self.async_lds():
            return elem_bytes in (4, 8)
        return (elem_bytes == 4 and threads is not None
                and threads % self.hw.vec_unit_length == 0)

    def prefetch(self) -> bool:
        """Whether a data prefetch reaches an instruction here.

        A hint and nothing else: it moves no value and releases no token, and
        the emitter drops it on a target that has none -- so a False costs a
        cache policy and not a kernel.

        CUDA: `prefetch.global.L1` and `.L2`, PTX ISA 2.0, sm_50 and up.
        Everything the table has a row for is above that, so the check states
        what the helpers in `cuda.h` are allowed to assume rather than a gate
        anything is expected to fail; the inline PTX there carries no
        architecture guard of its own, and a target below the line would
        reach `ptxas` and fail there.

        HIP: gfx12 and up, where `hasPrefetch` in LLVM's subtarget is
        `GFX12Insts`.  `__builtin_prefetch` is accepted at every AMD target
        and selects no instruction below gfx12, so a False there does not
        avert an error, it avoids carrying a statement that reaches nothing.
        HIP on NVIDIA would be an NVPTX question and not this one.

        SYCL: `multi_ptr::prefetch` is core SYCL 2020, declared for every
        global-space pointer, and an implementation with nothing behind it
        still has to accept the call -- so under SPMD the answer does not
        consult the device at all.  Under ESIMD `esimd::prefetch` is a thin
        wrapper over an LSC message that two Intel generations have
        (`ESIMD_PREFETCH_ARCHS`).

        OpenCL: `prefetch` is an OpenCL C 1.0 builtin, so every conforming
        device has it, and the specification says only that it does not
        change what the kernel computes.
        """
        if self.backend == 'cuda':
            level = self.hw.sm_level()
            return level is not None and level >= 50
        if self.backend == 'hip':
            if self.hw.vendor != 'amd':
                return False
            level = self.hw.gfx_level()
            return level is not None and level >= 0x1200
        if self.sycl:
            if self.explicit_simd:
                return str(self.hw.model) in ESIMD_PREFETCH_ARCHS
            return True
        return self.backend == 'opencl'

    def prefetch_line_bytes(self) -> int:
        """How much one prefetch statement covers, in bytes.

        A cache line where the instruction names one address: a longer run is
        that many statements apart.  `prefetch.global.L2` asks for the
        128-byte line holding the address, and the AMD parts HIP prefetches on
        have the same line.  ESIMD asks with one message for a run of up to 31
        lines -- a gather, one lane per line, and one lane spare for a run
        that does not start on a line (`prefetchHinted` in `isycl.h`).
        """
        if self.backend in ('cuda', 'hip'):
            return 128
        if self.explicit_simd:
            return 31 * 64
        return 64

    # -- launch ------------------------------------------------------------- #

    def bounds_grid(self) -> bool:
        """Whether a grid-stride launch is sized to the device or to the
        batch.

        True: the launcher asks how many blocks the device holds and the grid
        is the smaller of that and the batch, so each block loops over its
        share.  False: the grid covers the batch in one round,
        `ceil(elements / mults_per_block)` blocks, and every block runs its
        loop once.  A cooperative launch is bounded either way -- it has to be
        resident at once.

        False under SYCL.  On a Data Center GPU Max 1550 a work-group that
        loops over more than one round of the batch is slow, whatever the
        occupancy: the SeisSol elastic kernels at a batch of 262144 ran as
        slowly at 2 rounds as at 32, and twice as fast (geomean, up to 7x) at
        1, with VTune counting the same occupancy either way.  Bounded by
        `max_compute_units` they looped over one round per XVE.
        """
        return not self.sycl

    def launch_control(self) -> bool:
        """Whether `clusterlaunchcontrol` exists here: sm_100 and above.

        The instruction is PTX ISA 8.6, and the CCCL wrappers gate it on
        `__CUDA_ARCH__ >= 1000`, so a lower target does not fail to compile --
        it fails to *link*, against a stub named
        `__cuda_ptx_clusterlaunchcontrol_try_cancel_is_not_supported_before_SM_100__`.
        Which is a decent error to read and a bad one to reach from a switch,
        so the question is answered here.  Verified on an sm_120 part: the
        plain target assembles it, no `sm_120a` needed.
        """
        import re
        if self.hw.vendor != 'nvidia':
            return False
        # The architecture-specific targets too: sm_100a, sm_103f.
        found = re.fullmatch(r'sm_(\d+)[af]?', str(self.hw.model))
        return found is not None and int(found.group(1)) >= 100

    def min_blocks_bound(self) -> bool:
        """Whether a kernel's launch bounds may name a minimum of resident
        blocks (`Options.min_blocks_per_sm`), which `ptxas` sizes the
        registers for."""
        return self.hw.vendor == 'nvidia'

    def waves_per_eu_bound(self) -> bool:
        """Whether a kernel's launch bounds may name a minimum of waves a SIMD
        holds at once (`Options.amd_waves_per_eu`): HIP's reading of the
        second argument, which hipcc sizes the registers for."""
        return self.hw.vendor == 'amd' and self.backend == 'hip'

    def grid_barrier(self) -> bool:
        """Whether a barrier across the whole grid can be spelled: not under
        SYCL, whose lexic has no `sync_grid`."""
        return not self.sycl

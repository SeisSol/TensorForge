# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Broadcast width selection, and whether the broadcast is an instruction.

Two questions about the same operand.  How *wide* a broadcast reaches is
`select_fmadpp_step`: strategy first, then narrowed to what the runtime
defines, and the split is the point -- a performance tweak to the first must
not be able to turn into a link error.

What *form* it takes is `broadcast_form`, and it is a question the width does
not answer.  A DPP modifier replicates a lane for free, in the sense that it
costs no instruction of its own -- but it costs the multiply the right to be
one of two: an instruction carries a modifier or packed operands, and a VOPD
pair carries neither.  So a fused broadcast buys its move by halving the FMA
rate, and where the same replicated value feeds several products, buying the
move once outright is cheaper.  Which of those wins is a count over the reuse,
and what the alternative looks like differs per target: packed math wants the
products paired in registers, dual issue wants them independent and scalar.
"""

from enum import Enum

from tensorforge.common.basic_types import Datatype
from .arch import amdarch, cdna2, gfx1250, gfx1251, rdna, gfx906
from .caps import has_fmacdpp4, has_fmacdpp8, has_fmacdpp16
from .features import carries, has_feature


def wanted_fmadpp_step(datatype, threads, ctx):
    """The widest broadcast the *hardware strategy* wants -- performance only.

    Deliberately says nothing about whether the target defines it; see
    `select_fmadpp_step`.  Keeping the two apart is what stops a performance
    tweak from silently becoming a link error -- on gfx900, a call to a
    template that has only a declaration there.
    """
    step = 1
    if threads >= 4 and datatype == Datatype.F32 and gfx906(ctx):
        step = 4
    if threads >= 8 and datatype == Datatype.F32 and (rdna(ctx) or gfx1251(ctx) or gfx1250(ctx)):
        step = 8
    if threads >= 16 and datatype == Datatype.F32 and (rdna(ctx) or gfx1251(ctx) or gfx1250(ctx)):
        step = 16
    if threads >= 16 and (cdna2(ctx) or gfx1251(ctx)) and datatype in (Datatype.F32, Datatype.F64):
        step = 16
    return step


def select_fmadpp_step(datatype, threads, ctx):
    """What we can actually emit: the strategy, narrowed to what links.

    Falls to the next *narrower* width the target defines.  Narrower is always
    correct -- it just costs more broadcasts -- so an unavailable instruction
    degrades performance instead of breaking the build.
    """
    wanted = wanted_fmadpp_step(datatype, threads, ctx)
    available = {
        1: lambda: True,                       # plain FMA, always there
        4: lambda: has_fmacdpp4(ctx),
        8: lambda: has_fmacdpp8(ctx),
        16: lambda: has_fmacdpp16(ctx, datatype),
    }
    return next(s for s in (wanted, 8, 4, 1) if s <= wanted and available[s]())


def fused_callee(step, datatype, ctx) -> str:
    """The function of `hip.h` that computes one fused product, `c += a' * b`
    with `a'` from one lane of every `step`.

    `fmacdpp{step}`, inline assembly, except in a kernel of gfx125x that is
    asked for WMMAs (`Options.amd_matrix_k4`): that has `fmadpp16`, the same
    product in an instruction the compiler writes, for two reasons.

    A WMMA of sixteen-bit terms (`Options.amd_matrix_k4_emulate`) runs beside
    the vector instructions behind it, and the hardware does not see that one
    of them reads what it writes, or writes what it reads: four others have to
    stand between, eight on gfx1251 (AMD "CDNA5" instruction set architecture,
    5.7.2 and 7.12.1; LLVM,
    `GCNHazardRecognizer::checkWMMACoexecutionHazards`).  The compiler sees to
    that, and does not look into assembly.

    And an operand of assembly is one of the first 256 vector registers, where
    a wave of gfx125x has up to 1,024 (LLVM,
    `SITargetLowering::getRegForInlineAsmConstraint`).  Such a kernel holds
    more: tiles, their operands and the chain's accumulators together.
    SeisSol's order-6 `derivative` spilled 90 registers at 422 in use, and
    none with `fmadpp16`.

    Without the first reason single precision alone.  In double precision the
    order-6 `volume` took 474 registers that way and 316 with the assembly.
    Nor elsewhere: the instruction is twelve bytes long and the assembly's
    eight, a third more code for a kernel that is chain throughout.
    """
    opts = ctx.get_user_options() if hasattr(ctx, 'get_user_options') else None
    if (step == 16 and getattr(opts, 'amd_matrix_k4', False)
            and (datatype == Datatype.F32
                 or getattr(opts, 'amd_matrix_k4_emulate', False))
            and (gfx1250(ctx) or gfx1251(ctx))):
        return 'tensorforge::fmadpp16'
    return f'tensorforge::fmacdpp{step}'


class BroadcastForm(Enum):
    """How a replicated operand reaches the multiply."""

    #: The broadcast as a modifier on the FMA: `fmacdpp{step}<row>`.  Costs no
    #: instruction and forfeits the doubling, so it is one issue per product.
    FUSED = 'fused'
    #: One move, then ordinary scalar FMAs the target pairs by itself.  What
    #: VOPD wants: the products stay independent and nothing is packed.
    MOVED = 'moved'
    #: One move, then FMAs over packed operands.  What VOP3P wants: the
    #: accumulator and the multiplicand have to sit in register pairs, which
    #: is a constraint on the *caller*, not on the move.
    PACKED = 'packed'


def packed_fma_lanes(datatype, ctx) -> int:
    """Products one packed FMA covers on this target."""
    return packed_fma_lanes_at(datatype, amdarch(ctx))


def packed_fma_lanes_at(datatype, arch: int) -> int:
    """Products one packed FMA covers on the architecture numbered `arch`.

    Two rows per type rather than one, because AMDGPU.td names the same
    arithmetic twice: CDNA carries `packed-fp32-ops` and gfx125x gates its
    packed math on the target, leaving the `single-sgpr` refinement as the
    only record that mentions it.  Reading both is what keeps this from
    claiming gfx1250 has no `v_pk_fma_f32` -- and from claiming RDNA 3 has
    one, which is the mistake in the other direction.
    """
    if datatype == Datatype.F32:
        return 2 if (carries(arch, 'packed-fp32-ops')
                     or carries(arch, 'packed-fp32-single-sgpr-ops')) else 1
    if datatype == Datatype.F64:
        return 2 if carries(arch, 'packed-fp64-single-sgpr-ops') else 1
    return 1


def dual_issue_fma_lanes(datatype, ctx) -> int:
    """Products one VOPD pair covers.

    FP32 only: `v_dual_fmac_f32` has no 64-bit counterpart, so an FP64 chain
    reaches the doubling through packed math or not at all.
    """
    if datatype == Datatype.F32 and has_feature(ctx, 'vopd'):
        return 2
    return 1


def dpp_move_instructions(nbytes, ctx) -> int:
    """DPP moves it takes to replicate `nbytes` of one lane across its row.

    64 bits at a time where the target has both a 64-bit DPP unit
    (`dpp-64bit`) and a 64-bit move for it to modify -- `v_mov_b64`, which
    LLVM derives from `gfx940-insts` and `gfx1250-insts`: gfx942, gfx950 and
    gfx1251.  gfx90a has the unit and no move, its DPP64 serving `v_fmac_f64`
    alone; gfx1250 has the move and no unit.  Both take two 32-bit moves for a
    pair, which is what LLVM legalizes `mov_dpp` on an `i64` into there.
    """
    wide = (has_feature(ctx, 'dpp-64bit')
            and (has_feature(ctx, 'gfx940-insts')
                 or has_feature(ctx, 'gfx1250-insts')))
    unit = 8 if wide else 4
    return -(-nbytes // unit)


def packed_broadcast(datatype, step, products, moved_bytes, ctx) -> bool:
    """Whether one move of `moved_bytes` and packed FMAs beat fused ones.

    `products` is how many multiplies the moved value feeds, all of them in
    pairs one `v_pk_fma_f32` retires together -- two columns of one lead slot,
    or the two rows a lane holds at lead width two.  Fused, each product is an
    issue of its own; packed, the move costs `dpp_move_instructions` and the
    products half as many.  The same count in slots and in instructions, so
    unlike `broadcast_form` there is no tie region to argue over: a column
    pair over two lead slots is 3 against 4 where a 64-bit move exists and 4
    against 4 where it does not, and only the first is taken.

    FP32 only.  The LLVM of ROCm 7.2 has no `v_pk_fma_f64` on any target, so
    a pair of doubles would be two moves and four scalar FMAs against four
    fused ones.  And only at the row-share width, the one broadcast the
    runtime materializes (`movdpp16`).
    """
    if not packed_broadcast_pays(datatype, step, products, moved_bytes, ctx):
        return False
    # Told to the body, as `select_broadcast_form` does: the moved values and
    # the paired accumulators live in registers until their last product.
    ctx.materialized_broadcast = True
    return True


def packed_broadcast_pays(datatype, step, products, moved_bytes, ctx) -> bool:
    """`packed_broadcast`'s answer without telling the body anything.

    For a caller that asks before any body exists -- a plan deciding whether
    the DPP chain would take a span at all -- and that must not leave the
    body marked as holding moved values it never emits.
    """
    if getattr(ctx, 'force_fused_broadcast', False):
        return False
    if datatype != Datatype.F32 or step < 16:
        return False
    if packed_fma_lanes(datatype, ctx) < 2:
        return False
    moves = dpp_move_instructions(moved_bytes, ctx)
    return moves + -(-products // 2) < products


#: Products sharing one broadcast, from which a materialized move is taken.
#:
#: Two counts, and the move has to win the first without losing the second by
#: more.  In *issue slots* a fused product cannot pair, so `n` of them cost
#: `n`, against the move plus the paired products, `1 + ceil(n/2)`: equal at 2
#: and at 3, and the move ahead from 4.  In *instructions* the move is always
#: one more, `1 + n` against `n`, whatever `n` is.
#:
#: So below 4 the move buys no slot and still costs the instruction, which is
#: the losing side of both counts -- and the instruction is not free.  The
#: kernels this generator is aimed at are already short of instruction cache
#: at order 6, so an arrangement that trades code size for nothing is exactly
#: what that budget cannot afford.  From 4 the trade is real: one instruction
#: for one slot per broadcast, improving as `n` grows.
#:
#: Three things the slot count does not hold argue for going lower -- a
#: DPP-modified FMA carries a throughput tax of its own on several parts, it
#: gives up the chance to co-issue with unrelated VALU work, and it pays the
#: wait states when its source register was just written, which materializing
#: pays once at the move instead of once per product.  None of them is
#: measured here, and in the tie region they would have to be worth a 50%
#: larger inner loop for nothing back.  A measurement is what moves this
#: number.
#:
#: The one taken so far is about the other side of the trade, registers.
#: `local_flux` at 16 lanes on gfx1150 sits exactly at 4: 828 moves, 196 of
#: some 8800 FMAs paired, and 5.6 KB of scratch -- 46 times the runtime, where
#: the fused form was 8 % faster than the default.  So the number stays and
#: the body decides: `_fused_if_over_budget` builds again fused when the
#: materialized form does not fit the target's register budget.
MATERIALIZE_FROM = 4


def moved_on_cdna(ctx) -> bool:
    """Whether the move pays without a partner to pair the FMAs with
    (`Options.amd_moved_broadcast`).

    On CDNA the fused product is inline assembly (`DMADPP16`, `FMADPP16`):
    LLVM fuses no DPP into an FMA there, so the modifier is to be had only as
    text, which carries its own wait in front -- the hazard recognizer does
    not look into it -- and into which nothing can be scheduled.  That is a
    cost the issue count above does not see.  The move is a builtin LLVM
    schedules and guards, and the FMAs behind it are ordinary ones the loads
    and waits can be placed between: four steps of three 56x56 by 56x9
    products, one move per product and row feeding four lead slots, ran 30 %
    faster on MI300A in double precision and 19 % in single.  gfx90a, gfx942
    and gfx950, where the fused form is the same text; measured on gfx942.
    """
    opts = ctx.get_user_options() if hasattr(ctx, 'get_user_options') else None
    if not getattr(opts, 'amd_moved_broadcast', False):
        return False
    return cdna2(ctx) and not gfx1251(ctx)


def broadcast_form(datatype, step, reuse, ctx) -> BroadcastForm:
    """Which form the broadcast of `reuse` products should take.

    `reuse` is how many multiplies read the same replicated value -- the lead
    slots one column of the chain accumulates into.  It is what the whole
    decision turns on: at one product a move is pure overhead, and the more
    products share it the less of the move each carries.

    `step` is the broadcast width, and it bounds the answer from the other
    side: the runtime materializes a row share (`movdpp16`) and nothing else,
    so a quad-permute broadcast has no move to be taken out of it and stays
    fused however often it is reused.  Adding the quad-permute move is what
    would lift that, and it belongs with the instruction rather than here.
    """
    if step < 16 or reuse < MATERIALIZE_FROM:
        return BroadcastForm.FUSED
    if packed_fma_lanes(datatype, ctx) > 1:
        return BroadcastForm.PACKED
    if dual_issue_fma_lanes(datatype, ctx) > 1 or moved_on_cdna(ctx):
        return BroadcastForm.MOVED
    # Nothing here retires two of these at once, so the modifier is free after
    # all and a move would be an instruction spent on nothing -- in the issue
    # count; what the assembly of the fused form costs besides is
    # `moved_on_cdna`'s.
    return BroadcastForm.FUSED


def select_broadcast_form(datatype, step, reuse, ctx,
                          can_pack: bool) -> BroadcastForm:
    """The form, narrowed to what the caller can emit.

    The same split `select_fmadpp_step` makes, for the same reason: what is
    fastest and what this generator can currently write down are two questions,
    and answering them together is how a preference turns into a wrong kernel.

    `can_pack` is whether the caller holds its products in register pairs.
    Where it does not, packed math is unreachable and the move is still worth
    taking on a target that dual-issues -- one move and independent scalar
    FMAs is a complete arrangement, not a degraded one.  Where nothing pairs
    the FMAs either, the modifier costs nothing and the move goes back.
    """
    if getattr(ctx, 'force_fused_broadcast', False):
        # The body this is part of did not fit with a materialized broadcast
        # and is being built again; see `_fused_if_over_budget`.
        return BroadcastForm.FUSED
    form = broadcast_form(datatype, step, reuse, ctx)
    if form is BroadcastForm.PACKED and not can_pack:
        form = (BroadcastForm.MOVED if (dual_issue_fma_lanes(datatype, ctx) > 1
                                        or moved_on_cdna(ctx))
                else BroadcastForm.FUSED)
    if form is not BroadcastForm.FUSED:
        # Told to the body, which is the only place the cost can be weighed:
        # the moved values live in registers until their last product.
        ctx.materialized_broadcast = True
    return form

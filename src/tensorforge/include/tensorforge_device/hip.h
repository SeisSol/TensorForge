// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_HIP_H_
#define SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_HIP_H_

#include <hip/hip_runtime.h>

#include <hip/hip_cooperative_groups.h>

#include <type_traits>
#include <utility>

#include "base.h"
#include "hip_wave.h"

namespace tensorforge {

#ifdef __gfx900__
static constexpr int AsmVersion = 9000;
#elif defined(__gfx906__)
static constexpr int AsmVersion = 9006;
#elif defined(__gfx908__)
static constexpr int AsmVersion = 9008;
#elif defined(__gfx90a__)
static constexpr int AsmVersion = 9010;
#elif defined(__gfx942__)
static constexpr int AsmVersion = 9402;
#elif defined(__gfx950__)
static constexpr int AsmVersion = 9500;
#elif defined(__GFX10__)
static constexpr int AsmVersion = 10000;
#elif defined(__GFX11__)
static constexpr int AsmVersion = 11000;
#elif defined(__GFX12__)
static constexpr int AsmVersion = 12000;
#elif defined(__GFX13__)
static constexpr int AsmVersion = 13000;
#else
static constexpr int AsmVersion = 0;
#endif

template <typename T> union IntType {
  static_assert(sizeof(T) % sizeof(int) == 0, "");
  T value;
  int ints[sizeof(T) / sizeof(int)];
  static constexpr std::size_t IntCount = sizeof(T) / sizeof(int);
};

template <typename T>
__device__ __forceinline__ auto readlane(T value, int lane) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_readlane(it.ints[i], lane);
  }
  return ot.value;
}

/// Does a type reach the DPP builtins in one piece?
///
/// `llvm.amdgcn.update.dpp` is declared over `llvm_any_ty` and
/// `llvm.amdgcn.mov.dpp` over `llvm_anyint_ty`, so both take a 64-bit operand
/// and the backend decides what to emit --- one `v_mov_b64_dpp` where the
/// target has DPP64, two 32-bit moves where it does not.  Splitting here would
/// take that choice away and cost a `double` twice the DPP moves on every
/// CDNA 2 and later part.
///
/// Scalars only, and at most 8 bytes.  A vector or a struct would also be
/// accepted by `llvm_any_ty`, but what the backend does when legalizing one
/// through a DPP intrinsic is a different question from the one the
/// signature answers, and the split path below is a known answer.
template <typename T>
inline constexpr bool DppNative = std::is_arithmetic_v<T> && sizeof(T) <= 8;

/// Whole 64-bit units: a `double`, a float pair, a four-float vector as two.
///
/// A move is only a bit pattern, so what goes through `mov_dpp` does not have
/// to be a scalar to be moved in one piece -- only the question above, what
/// the backend makes of a vector *operand*, is avoided by handing it `long
/// long`s.  One `v_mov_b64_dpp` per unit where the target moves 64 bits
/// (gfx942, gfx950, gfx1251), two 32-bit moves where it does not, the
/// backend's choice either way.  Splitting a pair into `int`s here would take
/// that choice away: `movdpp16` on a `VectorT<float, 2>` would be two moves
/// everywhere.
template <typename T>
inline constexpr bool DppWide =
    std::is_trivially_copyable_v<T> && sizeof(T) % 8 == 0;

template <int Dpp1, int Dpp2, int Dpp3, bool Dpp4, typename T>
__device__ __forceinline__ auto dpp(T value) -> T {
  if constexpr (DppWide<T>) {
    // `mov_dpp` is `anyint`, not `any`: the bit pattern goes through as an
    // integer and comes back, which is a bitcast rather than a conversion.
    union {
      T value;
      long long bits[sizeof(T) / 8];
    } cast{value};
#pragma unroll
    for (int i = 0; i < int(sizeof(T) / 8); ++i) {
      cast.bits[i] =
          __builtin_amdgcn_mov_dpp(cast.bits[i], Dpp1, Dpp2, Dpp3, Dpp4);
    }
    return cast.value;
  } else {
    IntType<T> it;
    IntType<T> ot;

    it.value = value;
#pragma unroll
    for (int i = 0; i < IntType<T>::IntCount; ++i) {
      ot.ints[i] = __builtin_amdgcn_mov_dpp(it.ints[i], Dpp1, Dpp2, Dpp3, Dpp4);
    }
    return ot.value;
  }
}

template <int Dpp1, int Dpp2, int Dpp3, bool Dpp4, typename T>
__device__ __forceinline__ auto dppUpdate(T value, T prev) -> T {
  if constexpr (DppNative<T>) {
    // `update_dpp` is `any`, so the value goes through as itself and a
    // `double` needs no bitcast at all.
    return __builtin_amdgcn_update_dpp(prev, value, Dpp1, Dpp2, Dpp3, Dpp4);
  } else {
    IntType<T> it;
    IntType<T> pt;
    IntType<T> ot;

    it.value = value;
    pt.value = prev;
#pragma unroll
    for (int i = 0; i < IntType<T>::IntCount; ++i) {
      ot.ints[i] = __builtin_amdgcn_update_dpp(pt.ints[i], it.ints[i], Dpp1,
                                               Dpp2, Dpp3, Dpp4);
    }
    return ot.value;
  }
}

/// A DPP8 permutation: lane `8g + p` reads lane `8g + ((Sel >> 3p) & 7)`.
/// gfx10 and later; a VALU modifier like the DPP16 forms, so it needs neither
/// the LDS crossbar that `ds_swizzle` goes through nor a wait on it.
template <unsigned Sel, typename T>
__device__ __forceinline__ auto dpp8(T value) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_mov_dpp8(it.ints[i], Sel);
  }
  return ot.value;
}

/// The DPP8 selector of `broadcast<8, Subblock, Lane>`: lane `p` of a group
/// reads `Lane * Subblock + p % Subblock`, the formula of the `bpermute`
/// fallback below restricted to one group of eight.
template <std::size_t Subblock, std::size_t Lane>
constexpr unsigned dpp8Broadcast() {
  unsigned sel = 0;
  for (unsigned p = 0; p < 8; ++p) {
    sel |= ((Lane * Subblock + p % Subblock) & 7u) << (3 * p);
  }
  return sel;
}

template <int MaskAnd, int MaskOr, int MaskXor, typename T>
__device__ __forceinline__ auto swizzle(T value) -> T {
  IntType<T> it;
  IntType<T> ot;

  constexpr int CompleteMask = MaskAnd | (MaskOr << 5) | (MaskXor << 10);

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_ds_swizzle(it.ints[i], CompleteMask);
  }
  return ot.value;
}

template <int Block, int Subblock, int Lane, typename T>
__device__ __forceinline__ auto swizzle_bcst(T value) -> T {

  constexpr int MaskAnd = (Subblock - 1) | (0x1f & ~(Block - 1));
  constexpr int MaskOr = (Lane * Subblock) & 0x1f;
  constexpr int MaskXor = 0;

  return swizzle<MaskAnd, MaskOr, MaskXor>(value);
}

template <typename T>
__device__ __forceinline__ auto bpermute(T value, int lane) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_ds_bpermute(4 * lane, it.ints[i]);
  }
  return ot.value;
}

template <bool fi, bool bctrl, typename T>
__device__ __forceinline__ auto permlanex16(T value, uint64_t p) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] =
        __builtin_amdgcn_permlanex16(0, it.ints[i], static_cast<uint32_t>(p),
                                     static_cast<uint32_t>(p >> 32), fi, bctrl);
  }
  return ot.value;
}

template <typename T>
__device__ __forceinline__ T broadcast_warp(T value, int lane) {
  return readlane(value, lane);
}

/// Whether this lane's bit is set in `Mask`, a lane pattern known at compile
/// time -- read as a constant mask in scalar registers rather than as a
/// comparison of the lane id: `__builtin_amdgcn_inverse_ballot` lowers to the
/// mask itself, which a select takes as its condition, where the lane id costs
/// two `v_mbcnt` and every pattern a shift or an `and` and a `v_cmp`.  The
/// pattern is given for 64 lanes; a wave of 32 reads its low half.  Where the
/// compiler has no such builtin, the comparison it replaces.  clang has each
/// builtin only where the wave has its width, so each is asked about apart.
template <std::uint64_t Mask> __device__ __forceinline__ bool laneIn() {
  if constexpr (WaveSize == 32) {
#if __has_builtin(__builtin_amdgcn_inverse_ballot_w32)
    return __builtin_amdgcn_inverse_ballot_w32(
        static_cast<std::uint32_t>(Mask & 0xffffffffULL));
#else
    return (Mask >> __lane_id()) & 1ULL;
#endif
  } else {
#if __has_builtin(__builtin_amdgcn_inverse_ballot_w64)
    return __builtin_amdgcn_inverse_ballot_w64(Mask);
#else
    return (Mask >> __lane_id()) & 1ULL;
#endif
  }
}

/// Lane `Lane * Subblock + p % Subblock` of every `Block` consecutive lanes,
/// read by lane `p` of them.  Within one wave: the instructions that move a
/// value between lanes end there, and the generator refuses a multiplication
/// wider than the wave (`primitives.amd.codegen`).  Which instruction depends
/// on the block -- `readlane` where it is the whole wave, the DPP, swizzle and
/// permute forms for a row or a half of 32 lanes, which work alike in a wave
/// of either width -- and on what the architecture has.
template <std::size_t Block, std::size_t Subblock, std::size_t Lane, typename T>
__device__ __forceinline__ T broadcast(T value) {
  static_assert(Block % Subblock == 0, "");
  static_assert(Lane * Subblock < Block, "");
  static_assert(Block <= WaveSize, "a broadcast reaches the lanes of one wave");
  if constexpr (Block == Subblock) {
    return value;
  } else if constexpr (Block == WaveSize && Subblock == 1) {
    // One lane for the whole wave: a scalar read and a scalar operand.
    return broadcast_warp(value, Lane);
  } else if constexpr (Block == 32 && Subblock == 16 && AsmVersion >= 10000) {
    constexpr uint64_t LaneBcst = 0xfedcba9876543210_u64;
    // The lanes of the other row of sixteen in each 32: lanes 16 to 31 where
    // the broadcast reads row 0, lanes 0 to 15 where it reads row 1.
    constexpr uint64_t OtherRow =
        Lane == 0 ? 0xffff0000ffff0000ULL : 0x0000ffff0000ffffULL;
    // Every lane makes the move, and those of the other row take it.  The
    // rule holds for this whole header: a lane exchange never stands in an
    // arm of a condition.  It would run in the lanes that take the arm and
    // read others that are switched off there, and the compiler guarantees
    // what a register holds only for lanes that run -- one it has spilled
    // comes back from memory for those alone.
    const T moved = permlanex16<true, false>(value, LaneBcst);
    return laneIn<OtherRow>() ? moved : value;
  } else if constexpr (Block == 16 && Subblock == 1 && AsmVersion >= 9010) {
    // `row_newbcast` on CDNA 2 and 3, `row_share` from gfx10 on: the same
    // encoding, and both give every lane of a 16-lane row lane `Lane`'s value.
    return dpp<0x150 + Lane, 0xf, 0xf, true>(value);
  } else if constexpr (Block == 8 && AsmVersion >= 10000) {
    return dpp8<dpp8Broadcast<Subblock, Lane>()>(value);
  } else if constexpr (Block == 16 && Subblock == 8 && false) {
    // TODO: row mask
    return dpp<0x128, 0xf, 0xf, true>(value);
  } else if constexpr (Block == 8 && Subblock == 4 && false) {
    // TODO: row mask
    return dpp<0x124 + Lane * 8, 0xf, 0xf, true>(value);
  } else if constexpr (Block == 4 && Subblock == 1) {
    return dpp<(Lane << 6) | (Lane << 4) | (Lane << 2) | (Lane << 0), 0xf, 0xf,
               true>(value);
  } else if constexpr (Block == 4 && Subblock == 2) {
    return dpp<((Lane + 1) << 6) | (Lane << 4) | ((Lane + 1) << 2) |
                   (Lane << 0),
               0xf, 0xf, true>(value);
  } else if constexpr (Block == 2 && Subblock == 1) {
    return dpp<((Lane + 2) << 6) | ((Lane + 2) << 4) | (Lane << 2) |
                   (Lane << 0),
               0xf, 0xf, true>(value);
  } else if constexpr (Block < 64) {
    return swizzle_bcst<Block, Subblock, Lane>(value);
  } else {
    const auto blockoffset =
        Block == WaveSize ? 0 : (__lane_id() / Block) * Block;
    const auto subblockvar = __lane_id() % Subblock;
    return bpermute(value, Lane * Subblock + subblockvar + blockoffset);
  }
  return value;
}

/// Lane `lane` of every `Block` consecutive lanes, read by each lane of them
/// with a `lane` of its own: a gather, where `broadcast` hands one lane's
/// value to all.  `ds_bpermute` goes through the LDS crossbar and takes any
/// pattern; DPP and the permlanes take only fixed ones.
template <std::size_t Block, typename T>
__device__ __forceinline__ T gather(T value, int lane) {
  static_assert(Block <= WaveSize, "a gather reaches the lanes of one wave");
  if constexpr (Block == WaveSize) {
    return bpermute(value, lane);
  } else {
    return bpermute(value, (__lane_id() / Block) * Block + lane);
  }
}

/*
#ifdef __gfx950__
template <typename T>
__device__ __forceinline__ auto permlane32(T value) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_permlane32_swap(it.ints[i], CompleteMask);
  }
  return ot.value;
}

template <typename T>
__device__ __forceinline__ auto permlane16(T value) -> T {
  IntType<T> it;
  IntType<T> ot;

  it.value = value;
#pragma unroll
  for (int i = 0; i < IntType<T>::IntCount; ++i) {
    ot.ints[i] = __builtin_amdgcn_permlane16_swap(it.ints[i], CompleteMask);
  }
  return ot.value;
}
#else
template <typename T>
__device__ __forceinline__ auto permlane32(T value) -> T {
  const auto blockvar = __lane_id() / 32;
  const auto subblockvar = __lane_id() % 32;
  return bpermute(value, subblockvar + (1 - blockvar) * 32);
}

template <typename T>
__device__ __forceinline__ auto permlane16(T value) -> T {
  constexpr auto Block = 32;
  constexpr auto AndMask = 0x1f;
  constexpr auto OrMask = 0x0;
  constexpr auto XorMask = Block - 1;
  return swizzle<AndMask, OrMask, XorMask>(value);
}
#endif
*/

/// Exchange the two halves of every `Block`-sized group of lanes.
///
/// Lane `i` reads lane `i ^ (Block / 2)`: one bit of the lane index toggled,
/// bit `log2(Block) - 1`.  That is the butterfly step, and it is what makes
/// the primitive compose --- a sequence of `swap`s is a permutation of the
/// lane index bits, which is how a register reordering into a matrix fragment
/// gets built.
///
/// Toggling one bit and reading the *mirror* lane, `i ^ (Block - 1)`, are both
/// defensible readings of the name, and a butterfly reduction cannot tell them
/// apart: each group is already uniform there, so any lane of the neighboring
/// group answers.
///
/// Anything that needs an exact permutation can.  One bit toggled is the
/// useful one -- mirroring flips every low bit at once, which does not compose
/// into an arbitrary bit permutation -- so that is what this is, for every
/// `Block`.
template <std::size_t Block, typename T>
__device__ __forceinline__ T swap(T value) {
  static_assert(Block <= WaveSize, "a swap reaches the lanes of one wave");
  if constexpr (Block == 1) {
    return value;
  } else if constexpr (Block == 64) {
    const auto blockvar = __lane_id() / 32;
    const auto subblockvar = __lane_id() % 32;
    return bpermute(value, subblockvar + (1 - blockvar) * 32);
  } else if constexpr (Block == 32 || Block == 8) {
    constexpr auto AndMask = 0x1f;
    constexpr auto OrMask = 0x0;
    constexpr auto XorMask = Block / 2;
    return swizzle<AndMask, OrMask, XorMask>(value);
  } else if constexpr (Block == 16) {
    return dpp<0x128, 0xf, 0xf, true>(value);
  } else if constexpr (Block == 4) {
    return dpp<0b01001110, 0xf, 0xf, true>(value);
  } else if constexpr (Block == 2) {
    return dpp<0b10110001, 0xf, 0xf, true>(value);
  }
  return value;
}

#ifdef __GFX9__
#define CMVCC ", vcc"
#define CMFI ""
#else
#define CMVCC ""
#define CMFI " fi:1 "
#endif

// FMAC_DPP inline assembly.  LLVM folds no DPP move into a MAC or FMAC
// (`GCNDPPCombine`: "this discards MAC/FMA instructions for now"), and an
// untied FMA takes DPP only as VOP3 from gfx11 on, so the fused form is only
// to be had as assembly -- which the hazard recognizer does not look into.
// On gfx9 a DPP instruction reads its first source two wait states after a
// VALU write of it at the earliest, and a reload of a value spilled to an AGPR
// (`v_accvgpr_read`) right in front of one read the old register: SeisSol's
// F64 `gpu_derivative` on gfx942 computed 315 of 1872 values wrong at order 6.
// So each of these waits by itself on gfx9.  The generator does not call
// them there: it writes a run of them as one block with one wait in front
// (`amd.dpp_block`), into which nothing can be scheduled.
//
// The recognizer does not see what such a block writes either, and an MFMA
// reads a VGPR two wait states after a VALU write of it at the earliest: an
// accumulator of a block fed straight into the MFMA behind it made SeisSol's
// elastic F32 `derivative` at order 5 wrong in its largest number by 7 % on
// MI300A and 15 % on MI210.  So each waits behind itself too (`DPPDONE`).  A
// block of the generator's waits behind itself only in a kernel that issues
// an MFMA (`Options.amd_dpp_waits`); a call here cannot tell, and waits.
#ifdef __GFX9__
#define DPPWAIT "s_nop 1\n\t"
#define DPPDONE "\n\ts_nop 1"
#else
#define DPPWAIT ""
#define DPPDONE ""
#endif

// Nor does it keep assembly away from the result of a matrix instruction,
// which a VALU instruction reads or overwrites 5 wait states behind
// `mfma_f32_4x4x1f32` at the earliest on gfx90a, and 4 on gfx950.  An MI300A
// waits by itself, at any distance (1e9 reads without a mismatch), so gfx942
// keeps to the wait above.  For a block that takes its operands from one and
// opens with one instruction that touches no vector register.
#if defined(__gfx90a__) || defined(__gfx950__)
#define MFMAWAIT "s_nop 3\n\t"
#else
#define MFMAWAIT DPPWAIT
#endif

#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) ||          \
    defined(__GFX13__)
#define ROW_BCST16 "row_share"
#else
#define ROW_BCST16 "row_newbcast"
#endif

#define ISTRINGIFY(x) #x
#define STR(x) ISTRINGIFY(x)
#define FMADPP4(pos, c, a, b)                                                  \
  __asm(DPPWAIT                                                                \
        "v_fmac_f32_dpp %0, %1, %2 quad_perm:[" STR(pos) "," STR(pos) "," STR( \
            pos) "," STR(pos) "] row_mask:0xf bank_mask:0xf bound_ctrl:1" CMFI \
            DPPDONE                                                            \
        : "+v"(c)                                                              \
        : "v"(a), "v"(b)                                                       \
        :)
#define FMADPP16(pos, c, a, b)                                                 \
  __asm(DPPWAIT                                                                \
        "v_fmac_f32_dpp %0, %1, %2 " ROW_BCST16                                \
        ":" STR(pos) " row_mask:0xf bank_mask:0xf bound_ctrl:1" CMFI DPPDONE   \
        : "+v"(c)                                                              \
        : "v"(a), "v"(b)                                                       \
        :)
// DPP8: every lane of a group of eight reads lane `pos` of that group.  No row
// or bank mask and no bound control -- DPP8 has neither -- and gfx10 on only.
#define FMADPP8(pos, c, a, b)                                                        \
  __asm(                                                                             \
      "v_fmac_f32_dpp %0, %1, %2 dpp8:[" STR(pos) "," STR(pos) "," STR(pos) "," STR( \
          pos) "," STR(pos) "," STR(pos) "," STR(pos) "," STR(pos) "]" CMFI          \
      : "+v"(c)                                                                      \
      : "v"(a), "v"(b)                                                               \
      :)
#define DMADPP16(pos, c, a, b)                                                 \
  __asm(DPPWAIT                                                                \
        "v_fmac_f64_dpp %0, %1, %2 " ROW_BCST16                                \
        ":" STR(pos) " row_mask:0xf bank_mask:0xf bound_ctrl:1" CMFI DPPDONE   \
        : "+v"(c)                                                              \
        : "v"(a), "v"(b)                                                       \
        :)

// format:
// c: accumulator
// a: DPP-broadcasted register
// b: multiplicand (vector reg)

template <int Row>
__device__ __forceinline__ void fmacdpp4(float &c, float a, float b);

template <int Row>
__device__ __forceinline__ void fmacdpp8(float &c, float a, float b);

template <int Row>
__device__ __forceinline__ void fmacdpp16(float &c, float a, float b);

template <int Row>
__device__ __forceinline__ void fmacdpp16(double &c, double a, double b);

/// Pins `v` to this point of the instruction stream: an empty `asm volatile`
/// that reads and writes it.  No instruction is emitted; what it buys is
/// order.  Pure arithmetic carries no chain through instruction selection,
/// so a long accumulator chain may be linearized with every FMA after every
/// input it reads -- for a moved broadcast, all of a body's DPP moves first
/// and each of them live until its FMA: 252 register pairs and 740 VGPRs on
/// gfx1251 (`local_flux`, lead width two) where 161 do.  A scheduling barrier
/// between the rows does not help, because the order is already set when the
/// machine scheduler sees it; pinning the accumulators at the end of a row
/// makes that row's FMAs precede the next row's moves.
template <typename T> __device__ __forceinline__ void pin(T &v) {
  asm volatile("" : "+v"(v));
}

/// Zero, as a value the compiler cannot see through: an empty `asm volatile`
/// that writes it, in a scalar register.  No instruction; what it buys is an
/// anchor.  Added into an address, it makes the address the loop iteration's
/// that forms it -- an `asm volatile` is a side effect, which LICM neither
/// hoists nor merges -- so that the compiler forms it there instead of taking
/// it out of the loop and holding it across: the multi-element lanes form's
/// reads of an element's rows and of an operator's numbers, the same in every
/// column (`element_group.lane_anchors`).
__device__ __forceinline__ int opaqueZero() {
  int zero = 0;
  asm volatile("" : "+s"(zero));
  return zero;
}

/// `x` as an empty `asm volatile` hands it back, read and written in vector
/// registers: no instruction, and the arithmetic that makes `x` stays ahead
/// of it.  A value used only under a later guard -- the multi-element lanes
/// form's column, written back under each lane's mask -- has LLVM's
/// InstCombine sink all the arithmetic it takes into that guard's block,
/// behind every load of the block before it, and the column's reads are then
/// every row at once (`Lexic.opaque_value`).
template <typename T> __device__ __forceinline__ T opaque(T x) {
  asm volatile("" : "+v"(x));
  return x;
}

/// Zero, as `opaqueZero` hands it over, and after `x`: the empty `asm volatile`
/// reads `x`, so that an address formed of it is formed after the arithmetic
/// that makes `x`.  The multi-element lanes form reads each tile of an
/// element's rows at such an anchor, of the arithmetic of the tile before
/// (`Lexic.chained_zero`): instruction selection otherwise puts every read of a
/// walk ahead of its FMAs, and none of the scheduler's fences moves them back.
template <typename T> __device__ __forceinline__ int opaqueZeroAfter(T x) {
  int zero = 0;
  asm volatile("" : "+s"(zero) : "v"(x));
  return zero;
}

/// The row share as an instruction of its own: every lane of a 16-lane row
/// gets lane `Row`'s value.  Any trivially copyable value -- `dpp` moves it
/// in 64-bit units where the target can, so a float pair or a `double` is one
/// `v_mov_b64_dpp` on gfx942, gfx950 and gfx1251.  A builtin rather than
/// inline assembly, which the optimizer cannot see into.
template <int Row, typename T> __device__ __forceinline__ T movdpp16(T a) {
  return dpp<0x150 + Row, 0xf, 0xf, true>(a);
}

/// `movdpp16`, kept an instruction of its own.  From gfx10 on LLVM folds a
/// DPP move into the VALU instruction that reads it -- which is the fused
/// form again, and a DPP-modified FMA cannot be one half of a VOPD pair.
/// Pinning the moved value leaves the FMAs that read it plain.
template <int Row, typename T> __device__ __forceinline__ T movdpp16Kept(T a) {
  T r = movdpp16<Row>(a);
  pin(r);
  return r;
}

/// `fmacdpp16` in an instruction the compiler sees, for the kernels in which
/// it has to (`primitives.amd.select.fused_callee`): one `v_fma_f32` or
/// `v_fma_f64` that carries the row share, a VOP3 instruction of gfx11 and
/// later.
///
/// LLVM folds a DPP move into that instruction and not into `v_fmac`, which
/// it takes for every plain sum.  A source modifier makes it take the first.
/// So both factors change their sign, which changes no bit of their product:
/// `b` in the instruction, `a` ahead of the move, once for all its rows.  The
/// pin keeps each product next to its move: a sum that is stored under a
/// guard alone would sink into that branch and leave its moves, which are
/// convergent, where they are, and the fold does not reach across blocks
/// (`execMayBeModifiedBeforeAnyUse`).  Where it does not happen, the move
/// stays an instruction and the numbers are the same.
template <int Row, typename T>
__device__ __forceinline__ void fmadpp16(T &c, T a, T b) {
  if constexpr (std::is_same_v<T, double>) {
    c = __builtin_fma(movdpp16<Row>(-a), -b, c);
  } else {
    c = __builtin_fmaf(movdpp16<Row>(-a), -b, c);
  }
  pin(c);
}

#if !defined(__gfx900__)
constexpr bool HasFmacDpp4 = true;

template <>
__device__ __forceinline__ void fmacdpp4<0>(float &c, float a, float b) {
  FMADPP4(0, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp4<1>(float &c, float a, float b) {
  FMADPP4(1, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp4<2>(float &c, float a, float b) {
  FMADPP4(2, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp4<3>(float &c, float a, float b) {
  FMADPP4(3, c, a, b);
}
#else
constexpr bool HasFmacDpp4 = false;
#endif

#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) ||          \
    defined(__GFX13__)
constexpr bool HasFmacDpp8 = true;

template <>
__device__ __forceinline__ void fmacdpp8<0>(float &c, float a, float b) {
  FMADPP8(0, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<1>(float &c, float a, float b) {
  FMADPP8(1, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<2>(float &c, float a, float b) {
  FMADPP8(2, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<3>(float &c, float a, float b) {
  FMADPP8(3, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<4>(float &c, float a, float b) {
  FMADPP8(4, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<5>(float &c, float a, float b) {
  FMADPP8(5, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<6>(float &c, float a, float b) {
  FMADPP8(6, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp8<7>(float &c, float a, float b) {
  FMADPP8(7, c, a, b);
}
#else
constexpr bool HasFmacDpp8 = false;
#endif

#if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) ||       \
    defined(__gfx942__) || defined(__gfx950__) || defined(__GFX10__) ||        \
    defined(__GFX11__) || defined(__GFX12__) || defined(__GFX13__)
constexpr bool HasFmacDpp16 = true;

template <>
__device__ __forceinline__ void fmacdpp16<0>(float &c, float a, float b) {
  FMADPP16(0x0, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<1>(float &c, float a, float b) {
  FMADPP16(0x1, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<2>(float &c, float a, float b) {
  FMADPP16(0x2, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<3>(float &c, float a, float b) {
  FMADPP16(0x3, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<4>(float &c, float a, float b) {
  FMADPP16(0x4, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<5>(float &c, float a, float b) {
  FMADPP16(0x5, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<6>(float &c, float a, float b) {
  FMADPP16(0x6, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<7>(float &c, float a, float b) {
  FMADPP16(0x7, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<8>(float &c, float a, float b) {
  FMADPP16(0x8, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<9>(float &c, float a, float b) {
  FMADPP16(0x9, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<10>(float &c, float a, float b) {
  FMADPP16(0xa, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<11>(float &c, float a, float b) {
  FMADPP16(0xb, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<12>(float &c, float a, float b) {
  FMADPP16(0xc, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<13>(float &c, float a, float b) {
  FMADPP16(0xd, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<14>(float &c, float a, float b) {
  FMADPP16(0xe, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<15>(float &c, float a, float b) {
  FMADPP16(0xf, c, a, b);
}

template <int row>
__device__ __forceinline__ void fmacdpp16(double &c, double a, double b);

template <>
__device__ __forceinline__ void fmacdpp16<0>(double &c, double a, double b) {
  DMADPP16(0x0, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<1>(double &c, double a, double b) {
  DMADPP16(0x1, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<2>(double &c, double a, double b) {
  DMADPP16(0x2, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<3>(double &c, double a, double b) {
  DMADPP16(0x3, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<4>(double &c, double a, double b) {
  DMADPP16(0x4, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<5>(double &c, double a, double b) {
  DMADPP16(0x5, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<6>(double &c, double a, double b) {
  DMADPP16(0x6, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<7>(double &c, double a, double b) {
  DMADPP16(0x7, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<8>(double &c, double a, double b) {
  DMADPP16(0x8, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<9>(double &c, double a, double b) {
  DMADPP16(0x9, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<10>(double &c, double a, double b) {
  DMADPP16(0xa, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<11>(double &c, double a, double b) {
  DMADPP16(0xb, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<12>(double &c, double a, double b) {
  DMADPP16(0xc, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<13>(double &c, double a, double b) {
  DMADPP16(0xd, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<14>(double &c, double a, double b) {
  DMADPP16(0xe, c, a, b);
}
template <>
__device__ __forceinline__ void fmacdpp16<15>(double &c, double a, double b) {
  DMADPP16(0xf, c, a, b);
}

#else
constexpr bool HasFmacDpp16 = false;
#endif

template <int Row>
__device__ __forceinline__ void fmacdpp16(float2 &c, float2 a, float2 b) {
  const auto aa = movdpp16<Row>(a);
  c += aa * b;
}

template <typename T, std::size_t End = 4>
__device__ __forceinline__ void fma4h(T &c, T a, T b) {
  if constexpr (HasFmacDpp4 && std::is_same_v<T, float>) {
    if constexpr (End >= 0) {
      fmacdpp4<0>(c, a, b);
    }
    if constexpr (End >= 1) {
      fmacdpp4<1>(c, a, b);
    }
    if constexpr (End >= 2) {
      fmacdpp4<2>(c, a, b);
    }
    if constexpr (End >= 3) {
      fmacdpp4<3>(c, a, b);
    }
  } else {
    if constexpr (End >= 0) {
      const T aa =
          dpp<(0 << 6) | (0 << 4) | (0 << 2) | (0 << 0), 0xf, 0xf, true>(a);
      c += aa * b;
    }
    if constexpr (End >= 1) {
      const T aa =
          dpp<(1 << 6) | (1 << 4) | (1 << 2) | (1 << 0), 0xf, 0xf, true>(a);
      c += aa * b;
    }
    if constexpr (End >= 2) {
      const T aa =
          dpp<(2 << 6) | (2 << 4) | (2 << 2) | (2 << 0), 0xf, 0xf, true>(a);
      c += aa * b;
    }
    if constexpr (End >= 3) {
      const T aa =
          dpp<(3 << 6) | (3 << 4) | (3 << 2) | (3 << 0), 0xf, 0xf, true>(a);
      c += aa * b;
    }
  }
}

template <typename T, std::size_t End = 16>
__device__ __forceinline__ void fma16h(T &c, T a, T b) {
  if constexpr (HasFmacDpp16) {
    if constexpr (End >= 0) {
      fmacdpp16<0>(c, a, b);
    }
    if constexpr (End >= 1) {
      fmacdpp16<1>(c, a, b);
    }
    if constexpr (End >= 2) {
      fmacdpp16<2>(c, a, b);
    }
    if constexpr (End >= 3) {
      fmacdpp16<3>(c, a, b);
    }
    if constexpr (End >= 4) {
      fmacdpp16<4>(c, a, b);
    }
    if constexpr (End >= 5) {
      fmacdpp16<5>(c, a, b);
    }
    if constexpr (End >= 6) {
      fmacdpp16<6>(c, a, b);
    }
    if constexpr (End >= 7) {
      fmacdpp16<7>(c, a, b);
    }
    if constexpr (End >= 8) {
      fmacdpp16<8>(c, a, b);
    }
    if constexpr (End >= 9) {
      fmacdpp16<9>(c, a, b);
    }
    if constexpr (End >= 10) {
      fmacdpp16<10>(c, a, b);
    }
    if constexpr (End >= 11) {
      fmacdpp16<11>(c, a, b);
    }
    if constexpr (End >= 12) {
      fmacdpp16<12>(c, a, b);
    }
    if constexpr (End >= 13) {
      fmacdpp16<13>(c, a, b);
    }
    if constexpr (End >= 14) {
      fmacdpp16<14>(c, a, b);
    }
    if constexpr (End >= 15) {
      fmacdpp16<15>(c, a, b);
    }
  } else if constexpr (HasFmacDpp4 && std::is_same_v<T, float>) {
    if constexpr (End >= 0) {
      const T aa = dpp<0x118, 0xc, 0xf, true>(a);
      {
        const T aaa = dpp<0x114, 0xa, 0xf, true>(a);
        fma4h<T, End>(c, aaa, b);
      }
      if constexpr (End >= 4) {
        const T aaa = dpp<0x104, 0x5, 0xf, true>(a);
        fma4h<T, End - 4>(c, aaa, b);
      }
    }
    if constexpr (End >= 8) {
      const T aa = dpp<0x108, 0x3, 0xf, true>(a);
      {
        const T aaa = dpp<0x114, 0xa, 0xf, true>(a);
        fma4h<T, End - 8>(c, aaa, b);
      }
      if constexpr (End >= 4) {
        const T aaa = dpp<0x104, 0x5, 0xf, true>(a);
        fma4h<T, End - 12>(c, aaa, b);
      }
    }
  } else {
    const auto blockbase = (__lane_id() / 16) * 16;
    const auto subblockpos = __lane_id() % 4;
    if constexpr (End >= 0) {
      const auto aa = bpermute(a, blockbase + subblockpos);
      fma4h<T, End>(c, aa, b);
    }
    if constexpr (End >= 4) {
      const auto aa = bpermute(a, blockbase + subblockpos + 4);
      fma4h<T, End - 4>(c, aa, b);
    }
    if constexpr (End >= 8) {
      const auto aa = bpermute(a, blockbase + subblockpos + 8);
      fma4h<T, End - 8>(c, aa, b);
    }
    if constexpr (End >= 12) {
      const auto aa = bpermute(a, blockbase + subblockpos + 12);
      fma4h<T, End - 12>(c, aa, b);
    }
  }
}

// Bits at 0, Subblock, 2*Subblock, ... below Block: the lanes that share a
// reduction with lane 0 of a block.  64-bit, because a wavefront is.
template <std::size_t Block, std::size_t Subblock>
constexpr unsigned long long groupMask() {
  unsigned long long mask = 0;
  for (std::size_t k = 0; k < Block; k += Subblock) {
    mask |= 1ull << k;
  }
  return mask;
}

template <typename Op, std::size_t Block, std::size_t Subblock>
__device__ __forceinline__ bool ballotReduction(bool value) {
  const auto ballot = __ballot(value ? 1 : 0);
  // The ballot has a bit per lane of the wave, and a lane's is its place in
  // the wave rather than in its multiplication: two multiplications of 32
  // lanes in a wave of 64 both count `threadIdx.x` from 0.
  const auto lane = static_cast<unsigned>(__lane_id());
  const auto thread = (lane / Block) * Block;
  const auto subthread = Subblock == 1 ? 0 : (lane % Subblock);

  // Every lane of the group, and in 64 bits.  A single lane,
  // `(1 << subthread) << thread`, would reduce the And test to "is my own bit
  // set" and return this lane's input unchanged, and an `int` overflows from
  // lane 31 of a wavefront's 64 on.
  const auto mask = groupMask<Block, Subblock>() << (thread + subthread);

  if constexpr (Op::Op == Operation::And) {
    return (mask & ballot) == mask;
  }
  if constexpr (Op::Op == Operation::Or) {
    return (mask & ballot) != 0;
  }
  if constexpr (Op::Op == Operation::Xor) {
    return (__popc((mask & ballot)) & 1) == 0;
  }
}

template <typename Op, std::size_t Block, std::size_t Subblock, typename T>
__device__ __forceinline__ T reduction(const T &value) {
  if constexpr (Block == Subblock) {
    return value;
  } else if constexpr (std::is_same_v<T, bool> && Op::Op == Operation::And &&
                       Block == WaveSize && Subblock == 1) {
    return __all(value ? 1 : 0) != 0;
  } else if constexpr (std::is_same_v<T, bool> && Op::Op == Operation::Or &&
                       Block == WaveSize && Subblock == 1) {
    return __any(value ? 1 : 0) != 0;
  } else if constexpr (std::is_same_v<T, bool>) {
    return ballotReduction<Op, Block, Subblock>(value);
  } else {
    // `swap<N>` exchanges the two halves of an N-sized group.  Once each
    // Subblock-sized group holds a uniform value, exchanging across
    // `2*Subblock` pairs each group with its neighbor, which is the butterfly
    // step -- so the width has to grow with the recursion; `swap<Block>` would
    // repeat the same full-width exchange at every level.
    //
    // This reads any lane of the neighboring group, and the group is uniform,
    // so it cannot tell which lane it got, nor one map of `swap` from another.
    //
    // A branch of its own: a `bool` moves through no lane instruction, which
    // take whole 32-bit words, and has its answer in the ballot above.
    const auto other = swap<(Subblock << 1)>(value);
    const auto result = Op::applyOperation(value, other);
    // Argument order is <Op, Block, Subblock, T>: passing `T` where `Block`
    // is declared does not compile once this branch is reached.
    return reduction<Op, Block, (Subblock << 1), T>(result);
  }
}

constexpr std::size_t GlobalMemspace = 1;
constexpr std::size_t ConstantMemspace = 4;

// The attribute has to sit on a typedef *inside* a class template, not on an
// alias template.  On an alias template with a dependent element type GCC
// drops it -- with a `-Wattributes` warning, not an error -- and `VectorT<T,
// N>` silently becomes plain `T`: size 4, alignment 4, and a
// `*(VectorT<float,4>*)&buf[i] = v` that moves one element instead of four.
// Clang applies it, so hipcc does not see this; `target_lexic` spells the
// same type for a host target, which does not apply it.
template <typename T, std::size_t N> struct VectorOf {
  //: Naturally aligned: `N * sizeof(T)`.  This is the type a wide access uses
  //: when the base *proves* that much alignment.
  typedef T type __attribute__((__vector_size__(N * sizeof(T))));
  //: Same width, element alignment only.  For a base that proves less than
  //: the full width: the compiler then splits the access instead of emitting
  //: one the hardware requires to be aligned, which is a slower correct
  //: access rather than an undefined fast one.
  typedef T relaxed
      __attribute__((__vector_size__(N * sizeof(T)), __aligned__(sizeof(T))));
};

template <typename T, std::size_t N>
using VectorT = typename VectorOf<T, N>::type;

/// An operand passed by value (`Residence.ARGUMENT`): its numbers, not their
/// address.  A struct so that the array stays a value -- an array parameter
/// decays to a pointer -- and so that it lives where kernel arguments live,
/// the kernarg segment in the constant address space, where a uniform read is
/// a scalar load.  It indexes like the pointer a batch-constant operand in
/// memory is, which is all the body asks of it.  `from` is the launcher's: it
/// copies the host array the caller passed.
template <typename T, std::size_t N> struct ValueArray {
  T v[N];
  __device__ __forceinline__ const T &operator[](std::size_t i) const {
    return v[i];
  }
  static ValueArray from(const T *values) {
    ValueArray out{};
    for (std::size_t i = 0; i < N; ++i) {
      out.v[i] = values[i];
    }
    return out;
  }
};

template <typename T, std::size_t N>
using VectorRelaxedT = typename VectorOf<T, N>::relaxed;

template <typename T, std::size_t Space>
using SpacePtr = __attribute__((address_space(Space))) T *;

template <typename T, std::size_t Space>
using SpacePtrRestrict = __attribute__((address_space(Space))) T *__restrict;

template <typename T>
__device__ __forceinline__ void transpose4x4b32(T &w1, T &w2, T &w3, T &w4,
                                                T v1, T v2, T v3, T v4);

template <typename T>
__device__ __forceinline__ void
transpose16x16b32(T &w1, T &w2, T &w3, T &w4, T &w5, T &w6, T &w7, T &w8, T &w9,
                  T &w10, T &w11, T &w12, T &w13, T &w14, T &w15, T &w16) {

  T v1, v2, v3, v4;
  T v5, v6, v7, v8;
  T v9, v10, v11, v12;
  T v13, v14, v15, v16;

  // transpose 4x4

  transpose4x4b32(v1, v2, v3, v4, w1, w2, w3, w4);
  transpose4x4b32(v5, v6, v7, v8, w5, w6, w7, w8);
  transpose4x4b32(v9, v10, v11, v12, w9, w10, w11, w12);
  transpose4x4b32(v13, v14, v15, v16, w13, w14, w15, w16);

  // from here on: DPP and row control suffice

  // transpose 8x8

  // Banks 1 and 3 are lanes 4-7 and 12-15, and in an 8x8 butterfly those read
  // four lanes *back* -- `row_ror:4`, since a rotate right moves a value to
  // the higher lane: lane `l` reads lane `(l - n) % 16` under `row_ror:n`
  // (measured on gfx942: lane 4 reads lane 0, lane 0 reads lane 12).  Banks
  // 0 and 2 read four forward, `row_ror:12`.  The other way round, lane 4
  // reads lane 8 where it wants lane 0 and half the tile holds another row's
  // data -- which is what this did until it ran on an MI300A, written against
  // a model that had the rotation backwards.  `transpose16x2` has no such
  // choice: `row_ror:8` is its own inverse over sixteen lanes, so both
  // directions are the same control.
  const T u1 = dppUpdate<0x124, 0b1111, 0b1010, true>(v5, v1);
  const T u2 = dppUpdate<0x124, 0b1111, 0b1010, true>(v6, v2);
  const T u3 = dppUpdate<0x124, 0b1111, 0b1010, true>(v7, v3);
  const T u4 = dppUpdate<0x124, 0b1111, 0b1010, true>(v8, v4);

  const T u5 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v1, v5);
  const T u6 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v2, v6);
  const T u7 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v3, v7);
  const T u8 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v4, v8);

  const T u9 = dppUpdate<0x124, 0b1111, 0b1010, true>(v13, v9);
  const T u10 = dppUpdate<0x124, 0b1111, 0b1010, true>(v14, v10);
  const T u11 = dppUpdate<0x124, 0b1111, 0b1010, true>(v15, v11);
  const T u12 = dppUpdate<0x124, 0b1111, 0b1010, true>(v16, v12);

  const T u13 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v9, v13);
  const T u14 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v10, v14);
  const T u15 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v11, v15);
  const T u16 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v12, v16);

  // transpose 16x16

  w1 = dppUpdate<0x128, 0b1111, 0b1100, true>(u9, u1);
  w2 = dppUpdate<0x128, 0b1111, 0b1100, true>(u10, u2);
  w3 = dppUpdate<0x128, 0b1111, 0b1100, true>(u11, u3);
  w4 = dppUpdate<0x128, 0b1111, 0b1100, true>(u12, u4);
  w5 = dppUpdate<0x128, 0b1111, 0b1100, true>(u13, u5);
  w6 = dppUpdate<0x128, 0b1111, 0b1100, true>(u14, u6);
  w7 = dppUpdate<0x128, 0b1111, 0b1100, true>(u15, u7);
  w8 = dppUpdate<0x128, 0b1111, 0b1100, true>(u16, u8);

  w9 = dppUpdate<0x128, 0b1111, 0b0011, true>(u1, u9);
  w10 = dppUpdate<0x128, 0b1111, 0b0011, true>(u2, u10);
  w11 = dppUpdate<0x128, 0b1111, 0b0011, true>(u3, u11);
  w12 = dppUpdate<0x128, 0b1111, 0b0011, true>(u4, u12);
  w13 = dppUpdate<0x128, 0b1111, 0b0011, true>(u5, u13);
  w14 = dppUpdate<0x128, 0b1111, 0b0011, true>(u6, u14);
  w15 = dppUpdate<0x128, 0b1111, 0b0011, true>(u7, u15);
  w16 = dppUpdate<0x128, 0b1111, 0b0011, true>(u8, u16);
}

template <typename T>
__device__ __forceinline__ void transpose16x2(T &w1, T &w2, T v1, T v2) {
  w1 = dppUpdate<0x128, 0b1111, 0b1100, true>(v2, v1);
  w2 = dppUpdate<0x128, 0b1111, 0b0011, true>(v1, v2);
}

template <typename T>
__device__ __forceinline__ void transpose16x4(T &w1, T &w2, T &w3, T &w4, T v1,
                                              T v2, T v3, T v4) {
  // Same pair, same directions as the 8x8 stage of `transpose16x16b32`:
  // banks 1 and 3 read back, banks 0 and 2 read forward.
  const T u1 = dppUpdate<0x124, 0b1111, 0b1010, true>(v2, v1);
  const T u2 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v1, v2);
  const T u3 = dppUpdate<0x124, 0b1111, 0b1010, true>(v4, v3);
  const T u4 = dppUpdate<0x12c, 0b1111, 0b0101, true>(v3, v4);

  transpose16x2(w1, w3, u1, u3);
  transpose16x2(w2, w4, u2, u4);
}

#define CM4STR(p1, p2, p3, p4, c, a, b)                                        \
  "v_cndmask_b32_dpp " c ", " a ", " b CMVCC                                   \
  " quad_perm:[" STR(p1) "," STR(p2) "," STR(p3) "," STR(                      \
      p4) "] row_mask:0xf bank_mask:0xf bound_ctrl:1" CMFI
#define CMRSTR(cnt, c, a, b)                                                   \
  "v_cndmask_b32_dpp " c ", " a ", " b CMVCC                                   \
  " row_ror:" STR(cnt) " row_mask:0xf bank_mask:0xf bound_ctrl:1" CMFI
// The same selection in the VOP3 form, which takes DPP from gfx11 on and names
// its mask: an SGPR of its own rather than VCC.
#define CM4STR3(p1, p2, p3, p4, c, a, b, m)                                    \
  "v_cndmask_b32_e64_dpp " c ", " a ", " b ", " m                              \
  " quad_perm:[" STR(p1) "," STR(p2) "," STR(p3) "," STR(                      \
      p4) "] row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1"

/// One region of a register, selected by lane rather than by mask.
///
/// `dppUpdate` carries a region in a row mask and a bank mask, which express a
/// product and stop at four lanes.  A region finer than a bank -- one lane out
/// of every four, say, which is what transposing a 4x4 needs -- is outside
/// them, and this is what serves it: a ternary on the lane id, which lowers to
/// `v_cndmask_b32` with the mask in VCC.
///
/// `transpose4x4b32` below writes exactly this by hand, four times, and the
/// assembly it keeps in a comment fuses it with the shuffle as
/// `v_cndmask_b32_dpp`.  The region is a constant, so the select reads it as
/// one (`laneIn`): a mask in scalar registers rather than a comparison of the
/// lane id.
template <std::uint64_t Mask, typename T>
__device__ __forceinline__ T laneMerge(T value, T into) {
  return laneIn<Mask>() ? value : into;
}

template <typename T>
__device__ __forceinline__ void transpose4x4b32(T &w1, T &w2, T &w3, T &w4,
                                                T v1, T v2, T v3, T v4) {

  const uint64_t mask1a = 0x5555555555555555ULL;
  const uint64_t mask1b = 0xaaaaaaaaaaaaaaaaULL;
  const uint64_t mask2a = 0x3333333333333333ULL;
  const uint64_t mask2b = 0xccccccccccccccccULL;

  // T u1, u2, u3, u4;

  // 11 12 13 14
  // 21 22 23 24
  // 31 32 33 34
  // 41 42 43 44

  // 11 21 13 23 (DPP for row 2)
  // 12 22 14 24 (DPP for row 1)
  // 31 41 33 43 (DPP for row 4)
  // 32 42 34 44 (DPP for row 3)

  // 11 21 31 41 (DPP for row 3)
  // 12 22 32 42 (DPP for row 4)
  // 13 23 33 43 (DPP for row 1)
  // 14 24 34 44 (DPP for row 2)

  // clang-format off

  /*
  __asm("s_mov_b64 vcc, %[mask] \n\t"
  CM4STR(0, 0, 2, 2, "%[u1]", "%[v2]", "%[v1]") "\n\t"
  CM4STR(0, 0, 2, 2, "%[u3]", "%[v4]", "%[v3]")
  : [u1] "=&v" (u1), [u3] "=&v" (u3)
  : [mask] "s" (mask1a), [v1] "v" (v1), [v2] "v" (v2), [v3] "v" (v3), [v4] "v" (v4)
  : "vcc");
  __asm("s_mov_b64 vcc, %[mask] \n\t"
  CM4STR(1, 1, 3, 3, "%[u2]", "%[v1]", "%[v2]") "\n\t"
  CM4STR(1, 1, 3, 3, "%[u4]", "%[v3]", "%[v4]")
  : [u2] "=&v" (u2), [u4] "=&v" (u4)
  : [mask] "s" (mask1b), [v1] "v" (v1), [v2] "v" (v2), [v3] "v" (v3), [v4] "v" (v4)
  : "vcc");
  __asm("s_mov_b64 vcc, %[mask] \n\t"
  CM4STR(0, 1, 0, 1, "%[w1]", "%[u3]", "%[u1]") "\n\t"
  CM4STR(0, 1, 0, 1, "%[w2]", "%[u4]", "%[u2]")
  : [w1] "=&v" (w1), [w2] "=&v" (w2)
  : [mask] "s" (mask2a), [u1] "v" (u1), [u2] "v" (u2), [u3] "v" (u3), [u4] "v" (u4)
  : "vcc");
  __asm("s_mov_b64 vcc, %[mask] \n\t"
  CM4STR(2, 3, 2, 3, "%[w3]", "%[u1]", "%[u3]") "\n\t"
  CM4STR(2, 3, 2, 3, "%[w4]", "%[u2]", "%[u4]")
  : [w3] "=&v" (w3), [w4] "=&v" (w4)
  : [mask] "s" (mask2b), [u1] "v" (u1), [u2] "v" (u2), [u3] "v" (u3), [u4] "v" (u4)
  : "vcc");
  */

  // clang-format on

  // code w/o inline assembly (doesn't combine cndmask and dpp)

  const auto vv2 = dpp<0xa0, 0xf, 0xf, true>(v2);
  const auto vv4 = dpp<0xa0, 0xf, 0xf, true>(v4);
  const auto vv1 = dpp<0xf5, 0xf, 0xf, true>(v1);
  const auto vv3 = dpp<0xf5, 0xf, 0xf, true>(v3);

  // Even lanes, odd lanes, and the lower and upper halves of each quad: as
  // constant masks (`laneIn`), as the assembly above has them.
  const auto u1 = laneIn<0x5555555555555555ULL>() ? v1 : vv2;
  const auto u2 = laneIn<0xaaaaaaaaaaaaaaaaULL>() ? v2 : vv1;
  const auto u3 = laneIn<0x5555555555555555ULL>() ? v3 : vv4;
  const auto u4 = laneIn<0xaaaaaaaaaaaaaaaaULL>() ? v4 : vv3;

  const auto uu1 = dpp<0xee, 0xf, 0xf, true>(u1);
  const auto uu2 = dpp<0xee, 0xf, 0xf, true>(u2);
  const auto uu3 = dpp<0x44, 0xf, 0xf, true>(u3);
  const auto uu4 = dpp<0x44, 0xf, 0xf, true>(u4);

  w1 = laneIn<0x3333333333333333ULL>() ? u1 : uu3;
  w2 = laneIn<0x3333333333333333ULL>() ? u2 : uu4;
  w3 = laneIn<0xccccccccccccccccULL>() ? u3 : uu1;
  w4 = laneIn<0xccccccccccccccccULL>() ? u4 : uu2;
}

#if defined(__gfx1250__) || defined(__gfx1251__)
/// A word a lane: all ones in the lanes of `Mask`, zero in the others.
template <std::uint64_t Mask>
__device__ __forceinline__ std::uint32_t laneWord() {
  return laneIn<Mask>() ? ~0U : 0U;
}

/// A DPP move and a selection in one instruction, `v_bitop3_b32` with DPP:
/// `own` in the lanes whose `word` is all ones (`laneWord`) and what `other`
/// holds in the lane `Ctrl` names in the others, or the other way around
/// (`Keep` false).
///
/// LLVM folds a move into the VOP3 instruction that reads it, but not into a
/// `v_cndmask_b32`: `GCNDPPCombine` takes that one's 32-bit form, which names
/// no mask, and gives up.  The bitwise selection has no 32-bit form.
template <int Ctrl, bool Keep, typename T>
__device__ __forceinline__ T dppSelect(T other, T own, std::uint32_t word) {
  static_assert(sizeof(T) == 4, "a 32-bit lane exchange");
  // The instruction's table is its result for these three words.
  constexpr std::uint32_t Other = 0xf0, Own = 0xcc, Word = 0xaa;
  constexpr std::uint32_t Table =
      Keep ? (Own & Word) | (Other & ~Word) : (Other & Word) | (Own & ~Word);
  const T moved = dpp<Ctrl, 0xf, 0xf, true>(other);
  return __builtin_bit_cast(
      T, __builtin_amdgcn_bitop3_b32(__builtin_bit_cast(std::uint32_t, moved),
                                     __builtin_bit_cast(std::uint32_t, own),
                                     word, Table));
}
#endif

/// `transpose4x4b32` with the shuffle and the selection fused: eight
/// `v_cndmask_b32_dpp` with the lane mask in VCC, against eight DPP moves and
/// eight selects (`Options.amd_fused_transpose`).
///
/// The assembly kept in the comment above, which gave a wrong value now and
/// then.  The likely reason is the gfx9 hazard the fused FMAs have
/// (`DPPWAIT`): a DPP instruction reads its first source two wait states
/// after a VALU write of it at the earliest, the hazard recognizer does not
/// look into assembly, and each block had one instruction in front of its
/// first DPP read -- the `s_mov_b64` -- while the four blocks, not
/// `volatile`, were free to be reordered, so that the third could follow the
/// first and read `u3` right behind the write.  Here the four are one block
/// behind one wait.
///
/// On gfx11 and gfx12 the selection takes DPP in its VOP3 form too, which
/// names its mask (`CM4STR3`): the four masks are four SGPRs the compiler
/// fills -- once, ahead of a loop -- and the block writes none, so nothing
/// waits on the SALU inside it.  RDNA's DPP reads no stale source, and gfx11
/// needs no wait at all.  gfx12 does where an SGPR the SALU just wrote is read
/// as a VALU mask (clang puts `s_wait_alu 0xfffe` between the two in the
/// builtin form), and the hazard recognizer does not look into the block, so
/// the block opens with that wait there.  Wave32 masks: HIP builds no wave64
/// on gfx10 and later (`WaveSize`).  gfx10 has no VOP3 DPP and keeps the
/// builtin form above, as does every other target.
///
/// gfx125x has it in builtins (`dppSelect`), two words a wave for the four
/// masks.  A block of assembly takes its operands from the first 256 vector
/// registers of a wave (LLVM,
/// `SITargetLowering::getRegForInlineAsmConstraint`), which has 1,024 there.
template <typename T>
__device__ __forceinline__ void transpose4x4b32Fused(T &w1, T &w2, T &w3, T &w4,
                                                     T v1, T v2, T v3, T v4) {
#ifdef __GFX9__
  static_assert(sizeof(T) == 4, "a 32-bit lane exchange");
  const uint64_t mask1a = 0x5555555555555555ULL;
  const uint64_t mask1b = 0xaaaaaaaaaaaaaaaaULL;
  const uint64_t mask2a = 0x3333333333333333ULL;
  const uint64_t mask2b = 0xccccccccccccccccULL;
  T u1, u2, u3, u4;
  // One block, one wait: the wait covers a VALU write of `v1`..`v4` in
  // front of it, or a matrix instruction's -- they are its columns where a
  // tile is written back -- and inside the block every DPP read stands two
  // instructions or more behind the write of its register -- `u4`, the
  // closest, behind the `s_mov_b64` and `w1`.  VCC is the only mask a
  // `v_cndmask_b32_dpp` takes on gfx9, so each of the four masks is a move.
  // clang-format off
  asm(MFMAWAIT
      "s_mov_b64 vcc, %[m1a] \n\t"
      CM4STR(0, 0, 2, 2, "%[u1]", "%[v2]", "%[v1]") "\n\t"
      CM4STR(0, 0, 2, 2, "%[u3]", "%[v4]", "%[v3]") "\n\t"
      "s_mov_b64 vcc, %[m1b] \n\t"
      CM4STR(1, 1, 3, 3, "%[u2]", "%[v1]", "%[v2]") "\n\t"
      CM4STR(1, 1, 3, 3, "%[u4]", "%[v3]", "%[v4]") "\n\t"
      "s_mov_b64 vcc, %[m2a] \n\t"
      CM4STR(0, 1, 0, 1, "%[w1]", "%[u3]", "%[u1]") "\n\t"
      CM4STR(0, 1, 0, 1, "%[w2]", "%[u4]", "%[u2]") "\n\t"
      "s_mov_b64 vcc, %[m2b] \n\t"
      CM4STR(2, 3, 2, 3, "%[w3]", "%[u1]", "%[u3]") "\n\t"
      CM4STR(2, 3, 2, 3, "%[w4]", "%[u2]", "%[u4]")
      DPPDONE
      : [u1] "=&v" (u1), [u2] "=&v" (u2), [u3] "=&v" (u3), [u4] "=&v" (u4),
        [w1] "=&v" (w1), [w2] "=&v" (w2), [w3] "=&v" (w3), [w4] "=&v" (w4)
      : [m1a] "s" (mask1a), [m1b] "s" (mask1b), [m2a] "s" (mask2a), [m2b] "s" (mask2b),
        [v1] "v" (v1), [v2] "v" (v2), [v3] "v" (v3), [v4] "v" (v4)
      : "vcc");
  // clang-format on
#elif defined(__gfx1250__) || defined(__gfx1251__)
  const std::uint32_t even = laneWord<0x5555555555555555ULL>();
  const std::uint32_t low = laneWord<0x3333333333333333ULL>();
  const T u1 = dppSelect<0xa0, true>(v2, v1, even);
  const T u2 = dppSelect<0xf5, false>(v1, v2, even);
  const T u3 = dppSelect<0xa0, true>(v4, v3, even);
  const T u4 = dppSelect<0xf5, false>(v3, v4, even);
  w1 = dppSelect<0x44, true>(u3, u1, low);
  w2 = dppSelect<0x44, true>(u4, u2, low);
  w3 = dppSelect<0xee, false>(u1, u3, low);
  w4 = dppSelect<0xee, false>(u2, u4, low);
#elif defined(__GFX11__) || defined(__GFX12__)
  static_assert(sizeof(T) == 4, "a 32-bit lane exchange");
  static_assert(WaveSize == 32, "wave32 masks");
  const uint32_t mask1a = 0x55555555U;
  const uint32_t mask1b = 0xaaaaaaaaU;
  const uint32_t mask2a = 0x33333333U;
  const uint32_t mask2b = 0xccccccccU;
  T u1, u2, u3, u4;
  // clang-format off
  asm(
#ifdef __GFX12__
      "s_wait_alu 0xfffe \n\t"
#endif
      CM4STR3(0, 0, 2, 2, "%[u1]", "%[v2]", "%[v1]", "%[m1a]") "\n\t"
      CM4STR3(0, 0, 2, 2, "%[u3]", "%[v4]", "%[v3]", "%[m1a]") "\n\t"
      CM4STR3(1, 1, 3, 3, "%[u2]", "%[v1]", "%[v2]", "%[m1b]") "\n\t"
      CM4STR3(1, 1, 3, 3, "%[u4]", "%[v3]", "%[v4]", "%[m1b]") "\n\t"
      CM4STR3(0, 1, 0, 1, "%[w1]", "%[u3]", "%[u1]", "%[m2a]") "\n\t"
      CM4STR3(0, 1, 0, 1, "%[w2]", "%[u4]", "%[u2]", "%[m2a]") "\n\t"
      CM4STR3(2, 3, 2, 3, "%[w3]", "%[u1]", "%[u3]", "%[m2b]") "\n\t"
      CM4STR3(2, 3, 2, 3, "%[w4]", "%[u2]", "%[u4]", "%[m2b]")
      : [u1] "=&v" (u1), [u2] "=&v" (u2), [u3] "=&v" (u3), [u4] "=&v" (u4),
        [w1] "=&v" (w1), [w2] "=&v" (w2), [w3] "=&v" (w3), [w4] "=&v" (w4)
      : [m1a] "s" (mask1a), [m1b] "s" (mask1b), [m2a] "s" (mask2a), [m2b] "s" (mask2b),
        [v1] "v" (v1), [v2] "v" (v2), [v3] "v" (v3), [v4] "v" (v4));
  // clang-format on
#else
  transpose4x4b32(w1, w2, w3, w4, v1, v2, v3, v4);
#endif
}

// A selection fused with a rotation of the row, in the VOP3 form (`CM4STR3`):
// lane `l` of `c` is lane `l - cnt` of `a`, or `b`'s own where the mask is set.
#define CMRSTR3(cnt, c, a, b, m)                                               \
  "v_cndmask_b32_e64_dpp " c ", " a ", " b ", " m                              \
  " row_ror:" STR(cnt) " row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1"

/// Registers `a` and `b` trade the bit of their number that tells them apart
/// for the bit of weight `Distance`, 4 or 8, of the lane's: where the lane has
/// it set, `a` takes what `b` holds `Distance` lanes back, and where not, `b`
/// takes what `a` holds `Distance` lanes ahead.  One of the later stages of
/// `transpose16x16b32`.
///
/// `Fused` writes each rotation with its selection as one instruction on RDNA,
/// as `transpose4x4b32Fused` does and behind the same wait.  The masked moves
/// that stand for them elsewhere overwrite their own source, which costs a
/// pair a copy -- on gfx125x too, whose waves have more registers than an
/// operand of inline assembly can name.
template <int Distance, bool Fused, typename T>
__device__ __forceinline__ void tradeBanks(T &a, T &b) {
  static_assert(Distance == 4 || Distance == 8, "a bank of a row, or two");
  static_assert(sizeof(T) == 4, "a 32-bit lane exchange");
#if (defined(__GFX11__) || defined(__GFX12__)) && !defined(__gfx1250__) &&     \
    !defined(__gfx1251__)
  if constexpr (Fused) {
    static_assert(WaveSize == 32, "wave32 masks");
    const uint32_t clear = Distance == 4 ? 0x0f0f0f0fU : 0x00ff00ffU;
    const uint32_t set = ~clear;
    T x, y;
    // clang-format off
    if constexpr (Distance == 4) {
      asm(
#ifdef __GFX12__
          "s_wait_alu 0xfffe \n\t"
#endif
          CMRSTR3(4, "%[x]", "%[b]", "%[a]", "%[clear]") "\n\t"
          CMRSTR3(12, "%[y]", "%[a]", "%[b]", "%[set]")
          : [x] "=&v" (x), [y] "=&v" (y)
          : [clear] "s" (clear), [set] "s" (set), [a] "v" (a), [b] "v" (b));
    } else {
      asm(
#ifdef __GFX12__
          "s_wait_alu 0xfffe \n\t"
#endif
          CMRSTR3(8, "%[x]", "%[b]", "%[a]", "%[clear]") "\n\t"
          CMRSTR3(8, "%[y]", "%[a]", "%[b]", "%[set]")
          : [x] "=&v" (x), [y] "=&v" (y)
          : [clear] "s" (clear), [set] "s" (set), [a] "v" (a), [b] "v" (b));
    }
    // clang-format on
    a = x;
    b = y;
    return;
  }
#endif
  constexpr int Banks = Distance == 4 ? 0b1010 : 0b1100;
  const T x = dppUpdate<0x120 + Distance, 0b1111, Banks, true>(b, a);
  const T y = dppUpdate<0x130 - Distance, 0b1111, 0b1111 & ~Banks, true>(a, b);
  a = x;
  b = y;
}

/// The same trade for the bit of weight 16, between the two rows of a wave of
/// 32: lanes 16 to 31 of `a` against lanes 0 to 15 of `b`.  gfx125x has that
/// as an instruction, which RDNA writes as a move of each and two selections.
/// The moves stand ahead of the selections: under a selection's condition they
/// would run on its lanes alone, and the others would hand them nothing.
template <typename T> __device__ __forceinline__ void tradeRows(T &a, T &b) {
  // The host pass, which knows no architecture, parses the kernels too.
#ifdef __HIP_DEVICE_COMPILE__
  static_assert(WaveSize == 32, "the two rows of a wave of 32");
#endif
  static_assert(sizeof(T) == 4, "a 32-bit lane exchange");
#if __has_builtin(__builtin_amdgcn_permlane16_swap)
  const auto swapped = __builtin_amdgcn_permlane16_swap(
      __builtin_bit_cast(unsigned, a), __builtin_bit_cast(unsigned, b), true,
      false);
  const unsigned x = swapped[0];
  const unsigned y = swapped[1];
  a = __builtin_bit_cast(T, x);
  b = __builtin_bit_cast(T, y);
#else
  constexpr uint64_t SameLane = 0xfedcba9876543210_u64;
  const T x = permlanex16<true, false>(b, SameLane);
  const T y = permlanex16<true, false>(a, SameLane);
  a = laneIn<0x0000ffffULL>() ? a : x;
  b = laneIn<0x0000ffffULL>() ? y : b;
#endif
}

/// Eight columns of a per-element operand handed to the lanes a stacked WMMA
/// wants them in (`primitives.amd.stacked`).
///
/// A wave of 32 holds two multiplications of sixteen lanes, and `v0` to `v7`
/// hold a column each: lane `16 e + l` step `l` of its own element `e`.  The
/// instruction wants column `j` of element `e` in lane ``16 q + 8 e + j``, in
/// either half `q` of the wave, which multiplies steps of its own: `w<i>`
/// there is step ``2 Run (i / Run) + Run q + i % Run``.  `Run` is how many
/// steps in a row a lane holds, two for the native WMMAs and four for the BF16
/// ones.
///
/// Every step of it trades a bit of the register's number for one of the
/// lane's: the 4x4 transposes two at a time, then a bank of four, the rows of
/// sixteen and a bank of eight.  For eight registers that takes 36
/// instructions on gfx125x with the transposes `Fused`, and eight copies,
/// which issue in pairs; a `double` goes as two words.
template <int Run, bool Fused, typename T>
__device__ __forceinline__ void
stackColumns(T &w0, T &w1, T &w2, T &w3, T &w4, T &w5, T &w6, T &w7, T v0, T v1,
             T v2, T v3, T v4, T v5, T v6, T v7) {
  static_assert(Run == 2 || Run == 4, "runs of two or four steps");
  // The registers that trade with the rows and the banks of eight are `Run`
  // apart; the others number the lane's runs.
  constexpr int Far = Run;
  constexpr int Near = 6 - Run;
  IntType<T> in[8] = {{v0}, {v1}, {v2}, {v3}, {v4}, {v5}, {v6}, {v7}};
  IntType<T> out[8];
#pragma unroll
  for (int i = 0; i < int(IntType<T>::IntCount); ++i) {
    int r[8];
    if constexpr (Fused) {
      transpose4x4b32Fused(r[0], r[1], r[2], r[3], in[0].ints[i], in[1].ints[i],
                           in[2].ints[i], in[3].ints[i]);
      transpose4x4b32Fused(r[4], r[5], r[6], r[7], in[4].ints[i], in[5].ints[i],
                           in[6].ints[i], in[7].ints[i]);
    } else {
      transpose4x4b32(r[0], r[1], r[2], r[3], in[0].ints[i], in[1].ints[i],
                      in[2].ints[i], in[3].ints[i]);
      transpose4x4b32(r[4], r[5], r[6], r[7], in[4].ints[i], in[5].ints[i],
                      in[6].ints[i], in[7].ints[i]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      tradeBanks<4, Fused>(r[j], r[j + 4]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = j % 2 + j / 2 * Near;
      tradeRows(r[k], r[k + Far]);
      tradeBanks<8, Fused>(r[k], r[k + Far]);
      out[j].ints[i] = r[k];
      out[j + 4].ints[i] = r[k + Far];
    }
  }
  w0 = out[0].value;
  w1 = out[1].value;
  w2 = out[2].value;
  w3 = out[3].value;
  w4 = out[4].value;
  w5 = out[5].value;
  w6 = out[6].value;
  w7 = out[7].value;
}

// Buffer resources (`pir.buffers`, `Options.buffer_transfers`).
//
// A buffer instruction addresses global memory through a resource -- a base,
// a size in bytes and a word of flags, in four scalar registers -- and a
// 32-bit offset a lane.  An access at or past the size reads zero and writes
// or adds nothing, which is what a guard becomes here: the offset of a lane
// the predicate holds off is moved 2^31 further, past every size a resource
// is given.  Added rather than selected, so that the constant part of an
// offset still folds into the instruction (`offset:`) and the accesses under
// one guard share one `v_cndmask`.
//
// Raw resources (stride 0): the size counts bytes, and nothing is swizzled.
// The flags up to gfx12 are composable_kernel's
// (`CK_BUFFER_RESOURCE_3RD_DWORD`): a 32-bit data format, and from gfx10 on
// the raw range check (`OOB_SELECT` 3).  gfx1250's and gfx1251's resource has
// a layout of its own, whose flags are four bits (`bufferResource`).  Run on
// gfx1150; on AMD's emulator (rocjitsu 0.3) the loads and stores of 4, 8 and
// 16 bytes, inside, across and past the end and held off by a guard, are
// right for gfx90a, gfx942, gfx950, gfx1100, gfx1151, gfx1201 and gfx1250.
//
// Behind the platform: the resource type is AMDGPU's, and the host pass of
// an AMD compile knows it as well.  And behind the compiler: the clang 18 of
// ROCm 6.2 has neither the type nor the builtin that makes one, and has to
// read this header for the kernels that use none of it.
#if defined(__HIP_PLATFORM_AMD__) &&                                           \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc)

using BufferResource = __amdgpu_buffer_rsrc_t;

/// What a guard adds to the offset of a lane it holds off: past every size a
/// resource is given, which is less than 2 GiB.
constexpr std::uint32_t BufferOutOfRange = 0x80000000u;

/// The resource over the `bytes` bytes from `base`.  The base is the wave's:
/// one that differs between the lanes is read a lane at a time, in a loop
/// the compiler builds around every access through the resource.  A
/// template over the pointer, which is in the global space or in the
/// constant one.
template <typename Pointer>
__device__ __forceinline__ BufferResource bufferResource(Pointer base,
                                                         std::int32_t bytes) {
#if defined(__GFX9__)
  constexpr std::int32_t Flags = 0x00020000;
#elif defined(__GFX10__)
  constexpr std::int32_t Flags = 0x31014000;
#elif defined(__GFX11__)
  constexpr std::int32_t Flags = 0x31004000;
#elif defined(__gfx1250__) || defined(__gfx1251__)
  // The top four bits of the resource (AMD "CDNA 5" ISA guide, 9.6), which
  // LLVM takes from the lowest four here: linear, a range check of all the
  // bytes an access moves, a buffer.
  constexpr std::int32_t Flags = 0;
#elif defined(__GFX12__)
  constexpr std::int32_t Flags = 0x31004000;
#else
  // The host pass parses this and runs none of it; a device compile for an
  // architecture without a word stops here.
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Pointer) == 0,
                "no buffer resource flags for this architecture");
#endif
  constexpr std::int32_t Flags = 0;
#endif
  return __builtin_amdgcn_make_buffer_rsrc((void *)base, 0, bytes, Flags);
}

/// What `N` elements of `T` are as a value: the element, or a vector of them.
template <typename T, std::size_t N>
using BufferValue = std::conditional_t<N == 1, T, VectorT<T, N>>;

/// The byte offset of element `index`, past the resource where `keep` is
/// false.
template <typename T>
__device__ __forceinline__ std::uint32_t bufferOffset(std::int32_t index,
                                                      bool keep) {
  return static_cast<std::uint32_t>(index) *
             static_cast<std::uint32_t>(sizeof(T)) +
         (keep ? 0u : BufferOutOfRange);
}

/// The cache policies of a nontemporal buffer access, the last operand of its
/// builtin (LLVM's `IntrinsicsAMDGPU.td`, "cachepolicy"): the bits clang 24
/// gives `__builtin_nontemporal_load` and `_store` in global memory on the same
/// target, so that an access asks the caches for the same whichever way it
/// goes.
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) ||       \
    defined(__gfx950__)
constexpr std::int32_t NontemporalLoad = 2;  // nt
constexpr std::int32_t NontemporalStore = 2; // nt
#elif defined(__GFX9__)
constexpr std::int32_t NontemporalLoad = 3;  // glc slc
constexpr std::int32_t NontemporalStore = 3; // glc slc
#elif defined(__GFX10__)
constexpr std::int32_t NontemporalLoad = 2;  // slc
constexpr std::int32_t NontemporalStore = 3; // glc slc
#elif defined(__GFX11__)
constexpr std::int32_t NontemporalLoad = 6;  // slc dlc
constexpr std::int32_t NontemporalStore = 7; // glc slc dlc
#else
constexpr std::int32_t NontemporalLoad = 1;  // th:TH_LOAD_NT
constexpr std::int32_t NontemporalStore = 1; // th:TH_STORE_NT
#endif

/// The policy of an access: one of these, or none.
template <bool Nontemporal, bool Store>
constexpr std::int32_t BufferPolicy =
    !Nontemporal ? 0 : (Store ? NontemporalStore : NontemporalLoad);

/// `N` elements of `T` from element `index` of `resource`, or zero where
/// `keep` is false.  The words come back as integers, and are reinterpreted:
/// assigned, they would be converted.
template <typename T, std::size_t N = 1, bool Nontemporal = false>
__device__ __forceinline__ BufferValue<T, N>
bufferLoad(BufferResource resource, std::int32_t index, bool keep = true) {
  using V = BufferValue<T, N>;
  constexpr std::int32_t Policy = BufferPolicy<Nontemporal, false>;
  const std::uint32_t offset = bufferOffset<T>(index, keep);
  if constexpr (sizeof(V) == 4) {
    return __builtin_bit_cast(
        V, __builtin_amdgcn_raw_buffer_load_b32(resource, offset, 0, Policy));
  } else if constexpr (sizeof(V) == 8) {
    return __builtin_bit_cast(
        V, __builtin_amdgcn_raw_buffer_load_b64(resource, offset, 0, Policy));
  } else {
    static_assert(sizeof(V) == 16, "a buffer access moves 4, 8 or 16 bytes");
    return __builtin_bit_cast(
        V, __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, Policy));
  }
}

/// `value` into `N` elements of `T` from element `index` of `resource`, or
/// nowhere where `keep` is false.  A number of another type converts to `T`
/// first, as an assignment converts it.
template <typename T, std::size_t N = 1, bool Nontemporal = false>
__device__ __forceinline__ void
bufferStore(BufferResource resource, std::int32_t index,
            BufferValue<T, N> value, bool keep = true) {
  using V = BufferValue<T, N>;
  constexpr std::int32_t Policy = BufferPolicy<Nontemporal, true>;
  const std::uint32_t offset = bufferOffset<T>(index, keep);
  if constexpr (sizeof(V) == 4) {
    __builtin_amdgcn_raw_buffer_store_b32(
        __builtin_bit_cast(std::uint32_t, value), resource, offset, 0, Policy);
  } else if constexpr (sizeof(V) == 8) {
    using Words = std::uint32_t __attribute__((ext_vector_type(2)));
    __builtin_amdgcn_raw_buffer_store_b64(__builtin_bit_cast(Words, value),
                                          resource, offset, 0, Policy);
  } else {
    static_assert(sizeof(V) == 16, "a buffer access moves 4, 8 or 16 bytes");
    using Words = std::uint32_t __attribute__((ext_vector_type(4)));
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(Words, value),
                                           resource, offset, 0, Policy);
  }
}

/// LLVM's intrinsics of the buffer engine's atomic adds, by their names: the
/// builtins for them (`__builtin_amdgcn_raw_ptr_buffer_atomic_fadd_f32` and
/// `_f64`) are clang 24's, and clang 19 and 21 know the intrinsics alone.
/// The value, the resource, a lane's offset, the wave's, the policy.
extern "C" {
__device__ float tensorforgeBufferAddF32(
    float, BufferResource, std::int32_t, std::int32_t,
    std::int32_t) __asm("llvm.amdgcn.raw.ptr.buffer.atomic.fadd.f32");
__device__ double tensorforgeBufferAddF64(
    double, BufferResource, std::int32_t, std::int32_t,
    std::int32_t) __asm("llvm.amdgcn.raw.ptr.buffer.atomic.fadd.f64");
}

/// `value` added to element `index` of `resource` in one atomic step, or to
/// nothing where `keep` is false: `buffer_atomic_add_f32` or `_f64`, which
/// hands nothing back since nothing reads the result.  Past the end of the
/// resource it is dropped whole (AMD "CDNA 5" ISA guide, 9.4.1).  For the
/// targets that have the instruction (`pir.buffers`, `ADDS`).
///
/// From gfx12 on the policy says how far the sum has to be seen: by the
/// device (`SCOPE_DEV`, 2 in bits 3 and 4), which is what clang writes for a
/// relaxed atomic add of agent scope to global memory.  At its default, the
/// work-group's, the add may take place in the work-group's own cache (same
/// guide, 4.1.1), and of two work-groups that add to one element one would
/// lose its part.  Before gfx12 an atomic takes place in the L2 without a
/// word.
template <typename T, std::size_t N = 1>
__device__ __forceinline__ void bufferAdd(BufferResource resource,
                                          std::int32_t index, T value,
                                          bool keep = true) {
  static_assert(N == 1, "the buffer engine adds one number a lane");
#if defined(__GFX9__) || defined(__GFX10__) || defined(__GFX11__)
  constexpr std::int32_t Policy = 0;
#else
  constexpr std::int32_t Policy = 2 << 3;
#endif
  const std::uint32_t offset = bufferOffset<T>(index, keep);
  if constexpr (std::is_same_v<T, float>) {
    (void)tensorforgeBufferAddF32(value, resource, offset, 0, Policy);
  } else {
    static_assert(std::is_same_v<T, double>,
                  "the buffer engine adds a float or a double here");
    (void)tensorforgeBufferAddF64(value, resource, offset, 0, Policy);
  }
}

/// The LDS-DMA through `resource` (`pir.buffers`, its LDS form): element
/// `index` of it into the LDS, `buffer_load_dword ... lds` -- the wave's one
/// base in M0, the address of its first lane's `lds`, and lane t's element t
/// places past it, counted in `vmcnt` as the global form is.  An element past
/// the resource reads zero, and is written: zero.  No guard -- a lane a guard
/// held off by its offset would write zero into its place, where the branch
/// around the copy writes nothing.  gfx90a, gfx94x and gfx950; a device
/// compile for another architecture stops where a kernel asks for one.
template <typename T, typename LdsPointer>
__device__ __forceinline__ void
bufferLoadLds(BufferResource resource, LdsPointer lds, std::int32_t index) {
#if __has_builtin(__builtin_amdgcn_raw_ptr_buffer_load_lds)
  // Four bytes, as an immediate: clang takes no `sizeof` of a template's
  // parameter for one.
  static_assert(sizeof(T) == 4, "the LDS-DMA moves a lane's four bytes here");
  __builtin_amdgcn_raw_ptr_buffer_load_lds(
      resource, (__attribute__((address_space(3))) void *)(lds), 4,
      static_cast<std::int32_t>(bufferOffset<T>(index, true)), 0, 0, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(T) == 0,
                "no buffer load into the LDS on this architecture");
#endif
}

#endif // __HIP_PLATFORM_AMD__, buffer resources

// Tensor copies (`pir.tensors`, `Options.amd_tensor_copies`).
//
// gfx1250's tensor data mover copies a tile of global memory into the LDS in
// one instruction a wave, `tensor_load_to_lds`, which reads a descriptor from
// scalar registers: group 0 (four words) the addresses, group 1 (eight words)
// the element size and the tile's extents; groups 2 and 3 hold a third to
// fifth dimension and are zero for a tile of at most two.  The copy counts in
// the wave's `tensorcnt`, which nothing else counts and which neither the
// compiler nor a block barrier waits for: TensorForge writes each wait
// (`__builtin_amdgcn_s_wait_tensorcnt`), and a barrier behind it shows the
// tile to the other waves.
//
// The layout is the one three implementations agree on, written here from
// their descriptions:
//  - LLVM's AMDGPU dialect lowering, `AMDGPUMakeDmaBaseLowering` and
//    `AMDGPULowerDescriptor` in mlir/lib/Conversion/AMDGPUToROCDL/
//    AMDGPUToROCDL.cpp (llvm-project 965d54395147), with the words its test
//    expects of a 2D tile in mlir/test/Conversion/AMDGPUToROCDL/gfx1250.mlir
//    (llvm-project 155462f440ff);
//  - Triton's AMD backend, `createTDMDescriptor` and `fillTDMDescriptor` in
//    third_party/amd/lib/TritonAMDGPUToLLVM/TDMUtility.cpp (triton
//    fbd70d9e44ca);
//  - composable_kernel, `TDM_GROUP0` and `TDM_GROUP1` in include/ck_tile/
//    core/arch/amd_tdm_descriptor.hpp (rocm-libraries 550b283cbd21).
// Extents, the pitch and the tile count elements of the data size; the
// addresses count bytes.  No gfx1250 has run it.
//
//   group 0  word 0, bits 1:0    1: a descriptor that copies (0 copies none)
//            word 1              the LDS byte address
//            word 2              the global byte address, bits 31:0
//            word 3, bits 24:0   the global byte address, bits 56:32
//                    bits 31:30  2, the descriptor's type
//   group 1  word 0, bits 17:16  the data size, log2 of its bytes -- the
//                                workgroup mask (15:0), the atomic barrier,
//                                iteration, padding and early timeout
//                                (18-21) and the padding's fields all zero
//            word 1, bits 31:16  the extent of a row, bits 15:0
//            word 2, bits 15:0   the extent of a row, bits 31:16
//                    bits 31:16  the extent of the rows, bits 15:0
//            word 3, bits 15:0   the extent of the rows, bits 31:16
//                    bits 31:16  the tile's row
//            word 4, bits 15:0   the tile's rows; bits 31:16, a third, zero
//            word 5              the pitch of the rows, bits 31:0
//            word 6, bits 15:0   the pitch, bits 47:32; bits 31:16 zero
//            word 7              zero
//
// The extents bound what the copy reads; they are the tile's own here, so
// that nothing of it lies past them.

/// The words of the descriptor of a tile of `rows` rows of `cols` elements
/// of `1 << sizeLog2` bytes, from the global byte address `global`, its rows
/// `pitch` elements apart, to the LDS byte address `lds`, row after row.
struct TensorDescriptorWords {
  std::uint32_t group0[4];
  std::uint32_t group1[8];
};

__host__ __device__ constexpr TensorDescriptorWords
tensorDescriptorWords(std::uint32_t lds, std::uint64_t global,
                      std::uint32_t rows, std::uint32_t cols,
                      std::uint64_t pitch, std::uint32_t sizeLog2) {
  return TensorDescriptorWords{
      {1u, lds, static_cast<std::uint32_t>(global),
       (static_cast<std::uint32_t>(global >> 32) & 0x1FFFFFFu) | (2u << 30)},
      {(sizeLog2 & 3u) << 16, (cols & 0xFFFFu) << 16,
       (cols >> 16) | ((rows & 0xFFFFu) << 16),
       (rows >> 16) | ((cols & 0xFFFFu) << 16), rows & 0xFFFFu,
       static_cast<std::uint32_t>(pitch),
       static_cast<std::uint32_t>(pitch >> 32) & 0xFFFFu, 0u}};
}

#if defined(__HIP_PLATFORM_AMD__)

using TensorGroup0 = std::uint32_t __attribute__((ext_vector_type(4)));
using TensorGroup1 = std::uint32_t __attribute__((ext_vector_type(8)));

/// A tile's descriptor, as the instruction reads it: the wave's.
struct TensorDescriptor {
  TensorGroup0 group0;
  TensorGroup1 group1;
};

/// The descriptor of a tile of `rows` rows of `cols` elements of `T`, from
/// `global` -- its rows `pitch` elements apart -- to `lds`, row after row.
/// Templates over the pointers, which are in any of the spaces a kernel
/// names them in.  Its words are the wave's, and read from the first lane
/// they are in scalar registers whatever the compiler makes of them -- as
/// composable_kernel reads them.
template <typename T, typename LdsPointer, typename GlobalPointer>
__device__ __forceinline__ TensorDescriptor
tensorDescriptor(LdsPointer lds, GlobalPointer global, std::uint32_t rows,
                 std::uint32_t cols, std::uint64_t pitch) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                    sizeof(T) == 8,
                "a tensor copy moves elements of 1, 2, 4 or 8 bytes");
  constexpr std::uint32_t sizeLog2 = sizeof(T) == 8   ? 3u
                                     : sizeof(T) == 4 ? 2u
                                     : sizeof(T) == 2 ? 1u
                                                      : 0u;
  // The LDS byte address is the pointer's offset in the LDS: the generic
  // pointer in the LDS's address space.
  const std::uint32_t local =
      static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(
          (__attribute__((address_space(3))) const void *)(lds)));
  const std::uint64_t remote =
      reinterpret_cast<std::uintptr_t>((const void *)(global));
  const TensorDescriptorWords words =
      tensorDescriptorWords(local, remote, rows, cols, pitch, sizeLog2);
  TensorDescriptor d;
  for (int i = 0; i < 4; ++i) {
    d.group0[i] = __builtin_amdgcn_readfirstlane(words.group0[i]);
  }
  for (int i = 0; i < 8; ++i) {
    d.group1[i] = __builtin_amdgcn_readfirstlane(words.group1[i]);
  }
  return d;
}

/// The copy through `d`, by the wave that reaches it: the generator puts it
/// under the predicate of the first wave of the lanes it is for.  A fence of
/// the compiler alone ahead of it, which emits nothing: clang 22 declares
/// the copy to touch no memory a program names, so a read of the window
/// ahead of it would otherwise be free to move behind it -- its wait has the
/// other fence (`pir.engines.TENSOR_FENCE`).  A template, so that a device
/// compile for an architecture without the copy stops where a kernel asks
/// for one.
template <typename Descriptor>
__device__ __forceinline__ void tensorLoad(const Descriptor &d) {
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
#if __has_builtin(__builtin_amdgcn_tensor_load_to_lds_d2)
  // clang 22: the two groups of a tile of at most two dimensions.
  using Words4 = int __attribute__((ext_vector_type(4)));
  using Words8 = int __attribute__((ext_vector_type(8)));
  __builtin_amdgcn_tensor_load_to_lds_d2(__builtin_bit_cast(Words4, d.group0),
                                         __builtin_bit_cast(Words8, d.group1),
                                         0);
#elif __has_builtin(__builtin_amdgcn_tensor_load_to_lds)
  // clang 23: one form for every rank, five groups -- the first of unsigned
  // words, the others of signed ones -- the last three zero for this tile.
  using Words4 = int __attribute__((ext_vector_type(4)));
  using Words8 = int __attribute__((ext_vector_type(8)));
  __builtin_amdgcn_tensor_load_to_lds(d.group0,
                                      __builtin_bit_cast(Words8, d.group1),
                                      Words4{}, Words4{}, Words8{}, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Descriptor) == 0,
                "no tensor data mover on this architecture "
                "(Target.tensor_copies)");
#endif
}

#endif // __HIP_PLATFORM_AMD__

__device__ __forceinline__ std::tuple<short, short, short>
splitFloatBF16(float input) {
  const auto i1 = static_cast<__bf16>(input);
  const auto i1r = input - static_cast<float>(i1);
  const auto i2 = static_cast<__bf16>(i1r);
  const auto i2r = i1r - static_cast<float>(i2);
  const auto i3 = static_cast<__bf16>(i2r);
  const auto r1 = *reinterpret_cast<const short *>(&i1);
  const auto r2 = *reinterpret_cast<const short *>(&i2);
  const auto r3 = *reinterpret_cast<const short *>(&i3);
  return {r1, r2, r3};
}

__device__ __forceinline__
    std::tuple<VectorT<short, 4>, VectorT<short, 4>, VectorT<short, 4>>
    splitFloatx4BF16(float i1, float i2, float i3, float i4) {
  const auto [i1p0, i1p1, i1p2] = splitFloatBF16(i1);
  const auto [i2p0, i2p1, i2p2] = splitFloatBF16(i2);
  const auto [i3p0, i3p1, i3p2] = splitFloatBF16(i3);
  const auto [i4p0, i4p1, i4p2] = splitFloatBF16(i4);
  return {VectorT<short, 4>{i1p0, i2p0, i3p0, i4p0},
          VectorT<short, 4>{i1p1, i2p1, i3p1, i4p1},
          VectorT<short, 4>{i1p2, i2p2, i3p2, i4p2}};
}

/// The same split with its results as parameters, which is what a generated
/// kernel can be handed.
///
/// A structured binding needs the emitter to write a declaration whose shape
/// the IR cannot model -- three names bound at once, from a call it would
/// otherwise treat as one value.  Out-parameters keep each term a value the
/// generator declared, so a layout can be attached to it and a pass can see
/// which instruction consumed it.  The same arrangement `splitFloatTF32` uses
/// in `cuda.h` and `isycl.h`, for the same reason.
///
/// Three terms, because BF16 keeps 8 significand bits against FP32's 24 and
/// three of them cover it exactly.  A caller taking fewer is reducing the
/// split and `tensorforge::split` is where that is counted.
__device__ __forceinline__ void splitFloatx4BF16(VectorT<std::int16_t, 4> &t0,
                                                 VectorT<std::int16_t, 4> &t1,
                                                 VectorT<std::int16_t, 4> &t2,
                                                 float i1, float i2, float i3,
                                                 float i4) {
  const auto [p0, p1, p2] = splitFloatx4BF16(i1, i2, i3, i4);
  t0 = p0;
  t1 = p1;
  t2 = p2;
}

/// Four BF16 values stored as floats -- the terms `prepare.split_bf16` writes,
/// each a float with its low sixteen bits zero -- as the k-vector an emulated
/// MFMA multiplies: the upper half of each, two to a register.  Two `v_perm`
/// and nothing converted, which is what storing the operand split buys over
/// `splitFloatx4BF16`.
__device__ __forceinline__ VectorT<std::int16_t, 4>
packBF16x4(VectorT<float, 4> terms) {
  // The whole vector at once: an element read through a lambda's captured
  // reference came back as element 0 four times (hipcc, ROCm 7.14, gfx942).
  const auto bits = __builtin_bit_cast(VectorT<unsigned, 4>, terms);
  // byte selectors 2, 3 of the second source and 6, 7 of the first: the upper
  // halves, the lower element in the lower half
  const unsigned low = __builtin_amdgcn_perm(bits[1], bits[0], 0x07060302u);
  const unsigned high = __builtin_amdgcn_perm(bits[3], bits[2], 0x07060302u);
  return __builtin_bit_cast(VectorT<std::int16_t, 4>,
                            VectorT<unsigned, 2>{low, high});
}

/// `Count` floats as three BF16 terms each, a vector of `T` a term: the
/// k-vectors of the matrix instructions whose lanes hold more than a quad of
/// steps.  Each term rounded to nearest even and the remainder carried, as
/// `splitFloatBF16` does: the three sum to the value exactly.
///
/// Two floats at a time, because `v_cvt_pk_bf16_f32` (gfx950, gfx125x) rounds
/// two.  Taken one at a time, the compiler rounds each float for its remainder
/// and both once more for the pair the term's vector is made of.
template <typename T, int Count>
__device__ __forceinline__ void
splitFloatsBF16(VectorT<T, Count> &t0, VectorT<T, Count> &t1,
                VectorT<T, Count> &t2, const float (&in)[Count]) {
  static_assert(Count % 2 == 0, "the split takes pairs");
  using Floats = VectorT<float, 2>;
  using Rounded = VectorT<__bf16, 2>;
#pragma unroll
  for (int e = 0; e < Count; e += 2) {
    const Floats r0{in[e], in[e + 1]};
    const Rounded a = __builtin_convertvector(r0, Rounded);
    const Floats r1 = r0 - __builtin_convertvector(a, Floats);
    const Rounded b = __builtin_convertvector(r1, Rounded);
    const Floats r2 = r1 - __builtin_convertvector(b, Floats);
    const Rounded c = __builtin_convertvector(r2, Rounded);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      t0[e + h] = __builtin_bit_cast(VectorT<T, 2>, a)[h];
      t1[e + h] = __builtin_bit_cast(VectorT<T, 2>, b)[h];
      t2[e + h] = __builtin_bit_cast(VectorT<T, 2>, c)[h];
    }
  }
}

/// Eight floats, in the vectors gfx950's BF16 matrix instructions take
/// (`mfma_f32_16x16x32_bf16`, `mfma_f32_32x32x16_bf16`): `__bf16` ones --
/// LLVM's `V8y` --, where gfx90a's `_1k` ones take `short` vectors
/// (`splitFloatx4BF16`) ...
__device__ __forceinline__ void
splitFloatx8BF16(VectorT<__bf16, 8> &t0, VectorT<__bf16, 8> &t1,
                 VectorT<__bf16, 8> &t2, float i0, float i1, float i2, float i3,
                 float i4, float i5, float i6, float i7) {
  splitFloatsBF16<__bf16, 8>(t0, t1, t2, {i0, i1, i2, i3, i4, i5, i6, i7});
}

/// ... and in the `short` ones of RDNA 4's WMMA
/// (`wmma_f32_16x16x16_bf16_w32_gfx12`).
__device__ __forceinline__ void
splitFloatx8BF16(VectorT<std::int16_t, 8> &t0, VectorT<std::int16_t, 8> &t1,
                 VectorT<std::int16_t, 8> &t2, float i0, float i1, float i2,
                 float i3, float i4, float i5, float i6, float i7) {
  splitFloatsBF16<std::int16_t, 8>(t0, t1, t2,
                                   {i0, i1, i2, i3, i4, i5, i6, i7});
}

/// Sixteen, in the vectors of gfx125x's WMMA (`wmma_f32_16x16x32_bf16`) ...
__device__ __forceinline__ void
splitFloatx16BF16(VectorT<__bf16, 16> &t0, VectorT<__bf16, 16> &t1,
                  VectorT<__bf16, 16> &t2, float i0, float i1, float i2,
                  float i3, float i4, float i5, float i6, float i7, float i8,
                  float i9, float i10, float i11, float i12, float i13,
                  float i14, float i15) {
  splitFloatsBF16<__bf16, 16>(
      t0, t1, t2,
      {i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15});
}

/// ... and of RDNA 3's (`wmma_f32_16x16x16_bf16_w32`).
__device__ __forceinline__ void
splitFloatx16BF16(VectorT<std::int16_t, 16> &t0, VectorT<std::int16_t, 16> &t1,
                  VectorT<std::int16_t, 16> &t2, float i0, float i1, float i2,
                  float i3, float i4, float i5, float i6, float i7, float i8,
                  float i9, float i10, float i11, float i12, float i13,
                  float i14, float i15) {
  splitFloatsBF16<std::int16_t, 16>(
      t0, t1, t2,
      {i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15});
}

/// Two quads of BF16 values stored as floats -- the terms `prepare.split_bf16`
/// writes, read as two 16-byte k-quads (`amd.quad_order`) -- as the k-vector
/// of eight gfx950's BF16 matrix instructions take, or with `short` elements
/// RDNA 4's: the upper half of each, two to a register, `lo`'s first.  Four
/// `v_perm`, nothing converted.
template <typename T = __bf16>
__device__ __forceinline__ VectorT<T, 8> packBF16x8(VectorT<float, 4> lo,
                                                    VectorT<float, 4> hi) {
  const auto a = __builtin_bit_cast(VectorT<unsigned, 4>, lo);
  const auto b = __builtin_bit_cast(VectorT<unsigned, 4>, hi);
  return __builtin_bit_cast(
      VectorT<T, 8>,
      VectorT<unsigned, 4>{__builtin_amdgcn_perm(a[1], a[0], 0x07060302u),
                           __builtin_amdgcn_perm(a[3], a[2], 0x07060302u),
                           __builtin_amdgcn_perm(b[1], b[0], 0x07060302u),
                           __builtin_amdgcn_perm(b[3], b[2], 0x07060302u)});
}

/// Four quads as the k-vector of sixteen gfx125x's BF16 WMMA takes, or with
/// `short` elements RDNA 3's.
template <typename T = __bf16>
__device__ __forceinline__ VectorT<T, 16>
packBF16x16(VectorT<float, 4> q0, VectorT<float, 4> q1, VectorT<float, 4> q2,
            VectorT<float, 4> q3) {
  const auto lo =
      __builtin_bit_cast(VectorT<unsigned, 4>, packBF16x8<T>(q0, q1));
  const auto hi =
      __builtin_bit_cast(VectorT<unsigned, 4>, packBF16x8<T>(q2, q3));
  return __builtin_bit_cast(VectorT<T, 16>,
                            VectorT<unsigned, 8>{lo[0], lo[1], lo[2], lo[3],
                                                 hi[0], hi[1], hi[2], hi[3]});
}

__device__ __forceinline__ std::tuple<_Float16, _Float16>
splitFloatF16(float input) {
  const auto i1 = static_cast<_Float16>(input);
  const auto i1r = input - static_cast<float>(i1);
  const auto i2 = static_cast<_Float16>(i1r);
  return {i1, i2};
}

__device__
    __forceinline__ std::tuple<VectorT<_Float16, 4>, VectorT<_Float16, 4>>
    splitFloatx4F16(float i1, float i2, float i3, float i4) {
  const auto [i1p0, i1p1] = splitFloatF16(i1);
  const auto [i2p0, i2p1] = splitFloatF16(i2);
  const auto [i3p0, i3p1] = splitFloatF16(i3);
  const auto [i4p0, i4p1] = splitFloatF16(i4);
  return {VectorT<_Float16, 4>{i1p0, i2p0, i3p0, i4p0},
          VectorT<_Float16, 4>{i1p1, i2p1, i3p1, i4p1}};
}

// -- named barriers (gfx1250, gfx1251) ---------------------------------------
//
// The barrier objects a work-group may assign to a subset of its waves, 1 to
// 16 beside its own barrier (CDNA 5 ISA, 5.6), one for each multiplication of
// the block that is wider than a wave (`HipLexic.sync_mult`).  The kernel
// declares them, an array of `__amdgpu_named_workgroup_barrier_t` in shared
// memory: LLVM numbers the elements from 1, takes no LDS for them, and asks
// the dispatch for as many as the array holds, in fours.
//
// Templates over the barrier's type, so that this header names no AMDGPU
// type where nothing calls them.  Called on another target, they stop the
// compile: clang accepts the builtins from gfx12 on and emits them for
// gfx1200, where the dispatch allocates no object and each is a no-op -- a
// rendezvous that lets everyone through, which is worse than none.

/// What a kernel opens with, every wave of the block alike: the count of the
/// object of the wave's multiplication, in waves; the block's own barrier, so
/// that no wave signals an object whose count has not landed; and the wave's
/// membership, which is what a wait listens to -- a wave waits on the object
/// it joined last, and on no other.  Every wave of a multiplication sets the
/// same count, before anyone may signal, which makes the repetition harmless
/// and spares a branch to pick one.
template <unsigned Waves, typename Barrier>
__device__ __forceinline__ void joinNamedBarrier(Barrier *barrier) {
#if defined(__gfx1250__) || defined(__gfx1251__)
  __builtin_amdgcn_s_barrier_init(barrier, Waves);
  __syncthreads();
  __builtin_amdgcn_s_barrier_join(barrier);
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Barrier) == 0,
                "named barriers exist on gfx1250 and gfx1251 only");
#endif
}

/// The rendezvous of one multiplication: a signal of its object and a wait
/// on the joined one.  The fences are `__syncthreads()`'s, at the work-group
/// scope: the barrier intrinsics order no memory themselves, and the stores
/// ahead of the signal are what another wave of the multiplication reads
/// behind the wait.  Without a count: the prologue set it, and a signal that
/// set it again would only repeat it.
template <typename Barrier>
__device__ __forceinline__ void syncNamedBarrier(Barrier *barrier) {
#if defined(__gfx1250__) || defined(__gfx1251__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier_signal_var(barrier, 0);
  __builtin_amdgcn_s_barrier_wait(1);
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Barrier) == 0,
                "named barriers exist on gfx1250 and gfx1251 only");
#endif
}

/// The first half of `syncNamedBarrier`: the release fence and the signal,
/// without the wait (`pir.engines`, `ARRIVE`).  A wave that only produces
/// what the others read arrives here and goes on; the waves that wait meet
/// at `syncNamedBarrier`, whose signal is their own arrival -- the object
/// counts every wave of the multiplication either way.
template <typename Barrier>
__device__ __forceinline__ void arriveNamedBarrier(Barrier *barrier) {
#if defined(__gfx1250__) || defined(__gfx1251__)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier_signal_var(barrier, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Barrier) == 0,
                "named barriers exist on gfx1250 and gfx1251 only");
#endif
}

/// What a kernel in roles opens with (`pir.roles`): the objects of the
/// roles, `barriers`, one a role, each given its role's count of waves
/// `Waves` -- every wave sets every count, before anyone may signal, as
/// `joinNamedBarrier` sets its multiplication's -- then the block's own
/// barrier, then each wave's membership of its own role's object, `role`.
/// A wave waits on the object it joined last and on no other, so a kernel in
/// roles takes no multiplication's objects.  A role's rendezvous is then
/// `syncNamedBarrier(&barriers[role])`, of the role's waves alone.
template <unsigned... Waves, typename Barrier>
__device__ __forceinline__ void joinRoleBarriers(Barrier *barriers,
                                                 unsigned role) {
#if defined(__gfx1250__) || defined(__gfx1251__)
  unsigned object = 0;
  ((__builtin_amdgcn_s_barrier_init(&barriers[object++], Waves)), ...);
  __syncthreads();
  __builtin_amdgcn_s_barrier_join(&barriers[role]);
#elif defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(Barrier) == 0,
                "named barriers exist on gfx1250 and gfx1251 only");
#endif
}

#if defined(__HIP_PLATFORM_AMD__)

// -- rings of LDS counters (AMD) ----------------------------------------------
//
// A ring's barrier (`IRBuilder.mbarrier_ring`, `engines.RingSpec` of kind
// `lds_arrive`): one 64-bit word in the LDS, the arrivals a phase counts in
// its low half and the arrivals so far in its high half.  The leader sets the
// count once, and a block barrier behind it shows the word to every wave
// (`ldsRingInit`); an arrival adds one to the high half, a release at the
// work-group's scope of what the arriving thread wrote ahead of it
// (`ldsRingArrive`); a wait for the phase of parity `parity` polls, an
// acquire, until the phases completed so far -- the arrivals over the count
// -- have the other parity, asleep between the polls (`ldsRingWait`).  The
// parity protocol of an mbarrier (`cuda.h`, `mbarrierWait`): a wait for the
// parity before the first phase returns at once, which is how a producer's
// first round finds the slots free.
//
// No transaction count: a producer waits for its own copies -- the tensor
// data mover's on `tensorcnt`, the asynchronous loads into the LDS on
// `asynccnt` -- ahead of its arrival.  gfx1250's own LDS barrier
// (DS_ATOMIC_BARRIER_ARRIVE, which the tensor data mover can arrive on as a
// copy completes) is the later form: the width of its phase field is
// configurable, and where that is set the CDNA 5 ISA guide does not say,
// which the wait has to decode.  Written from the ISA's atomics and
// `s_sleep`; compiled for gfx1250 and for CDNA, run on no device.

/// Set the barrier at `barrier` up for `count` arrivals a phase.
__device__ __forceinline__ void ldsRingInit(std::uint64_t *barrier,
                                            std::uint32_t count) {
  *barrier = count;
}

/// One arrival at the barrier at `barrier`, by the thread `issue` picks.
__device__ __forceinline__ void ldsRingArrive(std::uint64_t *barrier,
                                              bool issue) {
  if (issue) {
    __hip_atomic_fetch_add(barrier, std::uint64_t(1) << 32, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_WORKGROUP);
  }
}

/// Wait until the phase of parity `parity` of the barrier at `barrier` has
/// completed: what the arrivals of that phase wrote ahead of them is visible
/// behind this.
__device__ __forceinline__ void ldsRingWait(std::uint64_t *barrier,
                                            std::uint32_t parity) {
  while (true) {
    const std::uint64_t word = __hip_atomic_load(barrier, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_WORKGROUP);
    const std::uint32_t phases = static_cast<std::uint32_t>(word >> 32) /
                                 static_cast<std::uint32_t>(word);
    if ((phases & 1u) != (parity & 1u)) {
      break;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}

#endif // __HIP_PLATFORM_AMD__

} // namespace tensorforge
#endif // SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_HIP_H_

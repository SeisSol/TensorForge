// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_CUDA_MMA_H_
#define SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_CUDA_MMA_H_

// The operands of `mma.sync` and `wgmma`: the terms a value is multiplied
// in.  Apart from `cuda.h`, which includes this, because a SYCL kernel that
// AdaptiveCpp compiles for an NVIDIA device issues the same instructions and
// takes nothing else from there (`SyclLexic.get_headers`).  That compiler
// builds the file as CUDA; where it compiles for a device chosen when the
// kernels run, there is no such instruction, and nothing here either.
#if defined(__CUDACC__)

#include <cstdint>

namespace tensorforge {

/// The 19-bit E8M10 the tensor cores multiply, as its bit pattern.
///
/// A typedef and not a wrapper struct, and the reason is the constraint
/// letter: the halves go straight into `mma.sync` as `"r"` operands, which
/// binds a 32-bit *register* and not a class type -- so a struct around the
/// same four bytes would not compile, however much better it would document
/// itself.
///
/// The distinction is therefore not enforced here.  It is enforced where it
/// can be and where it matters: on the Intel side `tf32` is
/// `esimd::tfloat32`, a real class, and `simd<float, N>` will not pass for
/// `simd<tf32, N>` there.  Both spellings are well-formed C++ and only one is
/// the instruction's operand, so the check belongs on the side that can make
/// it.
using tf32 = uint32_t;

/// The two TF32 halves 3xTF32 multiplies: `upper` rounded to TF32, `lower`
/// what that left over.
///
/// `lower` goes in unrounded.  The instruction reads a TF32 operand by
/// ignoring its low 13 bits, so rounding it first changes the result by less
/// than the truncation that follows anyway -- measured over 4096 m16n8k8
/// 3xTF32 tiles (K = 56) against an FP64 reference, the error is the same to
/// two digits (max 18.3 against 18.0, mean 2.43 against 2.42, in units of
/// 2^-24 of the sum of |a b|).  `upper` takes `cvt.rn` from sm_90 on, which
/// is one instruction there (`F2FP.TF32.F32.PACK_B`), where `cvt.rna` is
/// emulated by a compare, a select and two integer operations.  Together two
/// instructions per value instead of eight, for the same accuracy.
///
/// Not the split the host applies to a prepared operand
/// (`tests/harness/layout.split_tf32`): each is a valid decomposition, and
/// nothing requires the kernel's own to match it bit for bit.
__device__ __forceinline__ void splitFloatTF32(tf32 &upper, tf32 &lower,
                                               float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("cvt.rn.tf32.f32 %0, %1;\n" : "=r"(upper) : "f"(value));
#else
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(upper) : "f"(value));
#endif
  lower = __float_as_uint(value - __uint_as_float(upper));
}

/// Two floats to nearest even BF16, packed as NVIDIA's BF16 engines read two
/// neighboring steps of K: `first` in the low half of the word, `second` in
/// the high -- a row of a core matrix and a column of tensor memory hold K
/// that way, the lower address the lower K (`forms.k_pairs`).
///
/// `cvt.rn.bf16x2.f32` from sm_80 on, which puts its first source in the
/// high half; before, the same rounding by integer arithmetic, where an
/// infinity stays one and a NaN stays a NaN, quieted.
__device__ __forceinline__ uint32_t packBF16x2(float first, float second) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t word;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(word) : "f"(second), "f"(first));
  return word;
#else
  const auto half = [](float value) -> uint32_t {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
      return (bits >> 16) | ((bits & 0x007FFFFFu) != 0u ? 0x40u : 0u);
    }
    return ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) & 0xFFFFu;
  };
  return half(first) | (half(second) << 16);
#endif
}

/// The three BF16 terms 6xBF16 multiplies of two neighboring steps of K,
/// each a word of two as `packBF16x2` packs them: `hi` the values to nearest
/// even, `mid` what that left, to nearest even, and `lo` what those two left
/// -- the remainders carried in F32, so that the three terms of each value
/// sum to it exactly from 2^-110 in magnitude up to where the first
/// overflows (`forms.BF16_TRIPLE`, `prepare.split_bf16`).  Three conversions
/// and four subtractions for two values.
__device__ __forceinline__ void splitFloatBF16x3(uint32_t &hi, uint32_t &mid,
                                                 uint32_t &lo, float first,
                                                 float second) {
  hi = packBF16x2(first, second);
  const float r1 = first - __uint_as_float(hi << 16);
  const float s1 = second - __uint_as_float(hi & 0xFFFF0000u);
  mid = packBF16x2(r1, s1);
  lo = packBF16x2(r1 - __uint_as_float(mid << 16),
                  s1 - __uint_as_float(mid & 0xFFFF0000u));
}

} // namespace tensorforge

#endif

#endif // SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_CUDA_MMA_H_

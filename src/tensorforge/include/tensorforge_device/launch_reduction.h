// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
#ifndef SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_LAUNCH_REDUCTION_H_
#define SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_LAUNCH_REDUCTION_H_

// One result for all the elements of a launch: the smallest time step, an
// energy.  Behind the batch loop each lane has its part of the elements that
// it took; the lanes of a wave make one number of theirs, and one of them
// takes it to memory.  With `cuda.h` or `hip.h` ahead of it.

namespace tensorforge {

#if defined(__CUDACC__)
inline constexpr unsigned ReducedLanes = 32;
#else
inline constexpr unsigned ReducedLanes = WaveSize;
#endif

/// The place of a lane in its block, by which the waves are filled.
__device__ __forceinline__ unsigned laneOfBlock() {
  return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

/// Whether the wave of this lane has all its lanes.  The last one of a block
/// of 24 has not, and an exchange with one that is missing gives a number of
/// nobody.
__device__ __forceinline__ bool wholeWave() {
  return (laneOfBlock() | (ReducedLanes - 1)) <
         blockDim.x * blockDim.y * blockDim.z;
}

/// `Op` over what the lanes of the wave hold; what the lane holds itself
/// where the wave is not whole.
template <typename Op, typename T>
__device__ __forceinline__ T reduceWave(const T &value) {
  return wholeWave() ? reduction<Op, ReducedLanes, 1>(value) : value;
}

/// Whether the lane takes to memory what `reduceWave` gave it: one of a whole
/// wave, and else each.
__device__ __forceinline__ bool leadsWave() {
  return !wholeWave() || laneOfBlock() % ReducedLanes == 0;
}

/// `*to = Op(*to, value)` for one of many that do so at the same time.
///
/// By the bits, for as long as another was there first.  A lane that finds a
/// number in memory which its own does not change leaves without a write:
/// of thousands that come with a minimum a few are smaller than those ahead
/// of them.  Memory that holds a NaN keeps it.  `to` is a pointer to `T`,
/// which on AMD's side names global memory in its type.
template <typename Op, typename P, typename T>
__device__ __forceinline__ void atomicUpdate(P to, T value) {
  using Bits = std::conditional_t<sizeof(T) == 8, unsigned long long, unsigned>;
  static_assert(sizeof(T) == sizeof(Bits), "four bytes or eight");
  auto *const place = (Bits *)to;
  if constexpr (std::is_integral_v<T> && Op::Op == Operation::Add) {
    // two's complement: the sum of the bits is the sum
    atomicAdd(place, static_cast<Bits>(value));
  } else {
    Bits held = *const_cast<const volatile Bits *>(place);
    while (true) {
      T now;
      memcpy(&now, &held, sizeof(T));
      now = Op::applyOperation(now, value);
      Bits next;
      memcpy(&next, &now, sizeof(T));
      if (next == held) {
        return;
      }
      const Bits seen = atomicCAS(place, held, next);
      if (seen == held) {
        return;
      }
      held = seen;
    }
  }
}

} // namespace tensorforge

#endif // SEISSOL_TENSORFORGE_INCLUDE_TENSORFORGE_DEVICE_LAUNCH_REDUCTION_H_

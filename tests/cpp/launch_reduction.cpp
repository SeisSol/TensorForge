// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
//
// `launch_reduction.h` on the host, a lane at a time: what one of many makes
// of a number in memory while another is at it, and which lanes of a block
// take what their wave has to memory.  The exchange within a wave is made of
// the shuffles of `cuda.h` and `hip.h` and needs lanes; here it leaves a mark
// (`tests/lowering/test_batch_reduction.py` runs it on a device).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "tensorforge_device/base.h"

#define __device__
#define __forceinline__ inline

struct Place {
  unsigned x, y, z;
};
static Place threadIdx{0, 0, 0}, blockDim{1, 1, 1};

namespace tensorforge {
constexpr unsigned WaveSize = 32;
constexpr double Exchanged = 1000;

template <typename Op, unsigned Block, unsigned Subblock, typename T>
T reduction(const T &value) {
  static_assert(Block == WaveSize && Subblock == 1, "the whole wave");
  return value + T(Exchanged);
}
} // namespace tensorforge

// What another lane leaves in memory once this one has read it, and how often
// this one asked for an exchange.
static void (*meanwhile)(void *) = nullptr;
static int exchanges = 0;

template <typename Bits> Bits atomicCAS(Bits *place, Bits held, Bits next) {
  ++exchanges;
  if (meanwhile != nullptr) {
    auto *const other = meanwhile;
    meanwhile = nullptr;
    other(place);
  }
  const Bits seen = *place;
  if (seen == held) {
    *place = next;
  }
  return seen;
}

template <typename Bits> Bits atomicAdd(Bits *place, Bits value) {
  const Bits seen = *place;
  *place = seen + value;
  return seen;
}

#include "tensorforge_device/launch_reduction.h"

namespace {

using namespace tensorforge;

int failed = 0;

void check(bool right, const char *what) {
  if (!right) {
    ++failed;
    std::fprintf(stderr, "%s\n", what);
  }
}

template <typename T, int Value> void leaves(void *place) {
  const T other(Value);
  std::memcpy(place, &other, sizeof(T));
}

/// `Op` of `value` and a number `memory`, where another lane leaves `Other`
/// between the read and the exchange, if any does.
template <typename T, Operation Op>
T updated(T memory, T value, void (*other)(void *) = nullptr) {
  exchanges = 0;
  meanwhile = other;
  atomicUpdate<ReductionOperation<T, Op>>(&memory, value);
  meanwhile = nullptr;
  return memory;
}

template <typename T> void numbers() {
  check(updated<T, Operation::Min>(5, 3) == T(3), "a smaller number");
  check(exchanges == 1, "by one exchange");
  check(updated<T, Operation::Min>(5, 7) == T(5), "a larger number");
  check(exchanges == 0, "without an exchange");
  check(updated<T, Operation::Max>(5, 7) == T(7), "the largest");
  check(updated<T, Operation::Add>(5, 7) == T(12), "a sum");
  check(updated<T, Operation::Add>(5, -7) == T(-2), "below zero");

  // another lane has been there
  check(updated<T, Operation::Min>(5, 3, leaves<T, 4>) == T(3),
        "smaller than what another left");
  check(exchanges == 2, "by a second exchange");
  check(updated<T, Operation::Min>(5, 3, leaves<T, 2>) == T(2),
        "larger than what another left");
  check(updated<T, Operation::Max>(-5, -3, leaves<T, -2>) == T(-2),
        "the largest that another left");
}

template <typename T> void points() {
  const T none = std::numeric_limits<T>::quiet_NaN();
  check(updated<T, Operation::Add>(1, 2, leaves<T, 8>) == T(10),
        "a sum of what another left");
  check(updated<T, Operation::Min>(5, none) == T(5), "no number is none");
  check(std::isnan(updated<T, Operation::Min>(none, 5)),
        "memory without a number keeps none");
}

/// How many lanes of a block take a number to memory, each of which has to
/// hold what its whole wave made or its own.
unsigned leaders(unsigned lanes, unsigned mults) {
  unsigned count = 0;
  blockDim = {lanes, mults, 1};
  const unsigned all = lanes * mults;
  for (unsigned lane = 0; lane < all; ++lane) {
    threadIdx = {lane % lanes, lane / lanes, 0};
    const bool whole = (lane / WaveSize + 1) * WaveSize <= all;
    const double held = lane;
    using Sum = ReductionOperation<double, Operation::Add>;
    check(reduceWave<Sum>(held) == (whole ? held + Exchanged : held),
          "who takes part in the exchange");
    count += leadsWave() ? 1 : 0;
  }
  return count;
}

} // namespace

int main() {
  numbers<float>();
  numbers<double>();
  numbers<std::int32_t>();
  numbers<std::int64_t>();
  points<float>();
  points<double>();

  check(leaders(32, 1) == 1, "a wave");
  check(leaders(16, 4) == 2, "two waves of four multiplications");
  check(leaders(24, 1) == 24, "a wave that is not whole");
  check(leaders(24, 3) == 2 + 8, "two whole waves and eight lanes");
  check(leaders(64, 2) == 4, "a multiplication over two waves");
  return failed == 0 ? 0 : 1;
}

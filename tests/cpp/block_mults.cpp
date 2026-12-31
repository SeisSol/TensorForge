// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: MIT
//
// `tensorforge::blockMults` (`base.h`): how many multiplications a block takes
// of a batch, where the kernel leaves that to the launch.  Plain integer
// arithmetic: what a launch of GH200's 132 multiprocessors gets is checked at
// compile time, and the properties over every batch of a few rounds at run
// time.

#include "tensorforge_device/base.h"

#include <cstddef>
#include <cstdio>

using tensorforge::blockMults;

// Sixteen at most, and up to four blocks a multiprocessor at once.
static_assert(blockMults(64, 16, 132, 528) == 1, "fewer than processors");
static_assert(blockMults(256, 16, 132, 528) == 2, "two on each of them");
static_assert(blockMults(1024, 16, 132, 528) == 8, "one block on each");
static_assert(blockMults(2112, 16, 132, 528) == 16, "a full block on each");
// Two blocks on every multiprocessor, and not a second full one on a few.
static_assert(blockMults(2113, 16, 132, 528) == 9, "two blocks on each");
static_assert(blockMults(8448, 16, 132, 528) == 16, "all that are held");
// Past what the device holds the blocks go round, and full ones need fewer.
static_assert(blockMults(8449, 16, 132, 528) == 16, "more than are held");
static_assert(blockMults(1000000, 16, 132, 528) == 16, "many rounds");
// A batch of none, and a device that says nothing of itself.
static_assert(blockMults(0, 16, 132, 528) == 16, "no element");
static_assert(blockMults(0, 1, 132, 528) == 1, "no element, one a block");
static_assert(blockMults(256, 16, 0, 528) == 16, "no processor");

namespace {
std::size_t ceilOf(std::size_t a, std::size_t b) { return (a + b - 1) / b; }

bool holds(std::size_t count, std::size_t most, std::size_t processors,
           std::size_t held) {
  const std::size_t mults = blockMults(count, most, processors, held);
  if (mults < 1 || mults > most) {
    return false;
  }
  // What the fullest processor has of blocks of `most`, each has at most of
  // the smaller ones; and with one multiplication less it would have more.
  const std::size_t blocks = ceilOf(count, most * processors) * processors;
  if (blocks > held) {
    return mults == most;
  }
  return ceilOf(count, mults) <= blocks &&
         (mults == 1 || ceilOf(count, mults - 1) > blocks);
}
} // namespace

int main() {
  for (const std::size_t most : {1, 3, 8, 16}) {
    for (const std::size_t processors : {1, 7, 64}) {
      for (const std::size_t rounds : {1, 3}) {
        const std::size_t held = rounds * processors;
        for (std::size_t count = 1; count <= 4 * most * processors + 1;
             ++count) {
          if (!holds(count, most, processors, held)) {
            std::printf("%zu elements in blocks of %zu at most, %zu "
                        "processors, %zu blocks held\n",
                        count, most, processors, held);
            return 1;
          }
        }
      }
    }
  }
  return 0;
}

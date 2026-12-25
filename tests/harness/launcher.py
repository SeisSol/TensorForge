# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A CUDA launcher run on the host, for the choices it makes among the
functions of its file: what it asks of the runtime is answered for a device of
any size, and a launch says which function was launched over how many
blocks."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, Sequence

import pytest

from . import syntax

#: The runtime: a device of `multiprocessors`, each holding `held` blocks of a
#: function at once, a thread of which takes `local` bytes of local memory.
#: An SM holds no block of a function that was not allowed the shared memory
#: it is asked about, as CUDA has it past 48 KB.  For every count of the
#: command line the launcher is called, and what `launch_config_<kernel>`
#: says of the count held against the launch.
SOURCE = r'''
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#define CHECK_ERR
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {}
};
using cudaStream_t = int *;
struct cudaFuncAttributes { std::size_t localSizeBytes; };
enum { cudaDevAttrMultiProcessorCount,
       cudaFuncAttributeMaxDynamicSharedMemorySize };
static int multiprocessors, called;
KERNELS
static struct Function {
  void (*kernel)();
  int held;
  std::size_t local, allowed;
} functions[] = {TABLE};
static Function &of(void (*kernel)()) {
  for (Function &function : functions) {
    if (function.kernel == kernel) {
      return function;
    }
  }
  std::abort();
}
static void cudaGetDevice(int *device) { *device = 0; }
static void cudaDeviceGetAttribute(int *value, int, int) {
  *value = multiprocessors;
}
static void cudaFuncSetAttribute(void (*kernel)(), int, std::size_t bytes) {
  of(kernel).allowed = bytes;
}
static void cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *blocks, void (*kernel)(), unsigned, std::size_t bytes) {
  *blocks = of(kernel).allowed == bytes ? of(kernel).held : 0;
}
static void cudaFuncGetAttributes(cudaFuncAttributes *attributes,
                                  void (*kernel)()) {
  attributes->localSizeBytes = of(kernel).local;
}
static std::size_t launched[7];
namespace tensorforge {
template <typename... Arguments>
void launchProgrammatic(void (*kernel)(), dim3 grid, dim3 block,
                        std::size_t bytes, cudaStream_t, Arguments...) {
  const std::size_t of_it[] = {grid.x, grid.y, grid.z, block.x, block.y,
                               block.z, bytes};
  std::copy(of_it, of_it + 7, launched);
  std::printf("%d %u\n", static_cast<int>(&of(kernel) - functions), grid.x);
}
}
LAUNCHER
static void compare(const tensorforge::LaunchConfig &config) {
  const std::size_t said[] = {
      config.grid[0], config.grid[1], config.grid[2], config.block[0],
      config.block[1], config.block[2], config.sharedMemBytes};
  if (!std::equal(said, said + 7, launched)) {
    std::fprintf(stderr, "launch_config_NAME says something else\n");
    std::exit(1);
  }
}
int main(int argc, char **argv) {
  multiprocessors = std::atoi(argv[1]);
  int at = 2;
  for (Function &function : functions) {
    function.held = std::atoi(argv[at++]);
    function.local = std::atoi(argv[at++]);
  }
  for (; at < argc; ++at) {
    const std::size_t count = std::strtoull(argv[at], nullptr, 10);
    launcher_NAME(ARGUMENTS);
    compare(launch_config_NAME(count, nullptr));
  }
}
'''


def launches(gen, functions: Sequence[str], where: Path) -> Callable:
    """`(multiprocessors, the blocks of each of `functions` an SM holds, the
    bytes of local memory a thread of each takes, element counts)` to `(which
    of the functions is launched, over how many blocks)` at each count, by
    `gen`'s launcher, compiled in `where`.  `gen` launches programmatically
    (`Options.programmatic_launch`): no host compiler reads `<<<`."""
    if syntax.compiler() is None:
        pytest.skip('no host C++ compiler')
    name, text = gen.get_base_name(), gen.get_launcher()
    params = re.search(rf'void launcher_{name}\(([^)]*)\)', text).group(1)
    parts = {
        'KERNELS': '\n'.join(
            # Each a body of its own, so that each has an address of its own.
            f'static void {function}() {{ called = {i}; }}'
            for i, function in enumerate(functions)),
        'TABLE': ', '.join(f'{{{function}, 0, 0, 0}}'
                           for function in functions),
        'ARGUMENTS': ', '.join(
            'count' if p.split()[-1] == 'numElements0' else '{}'
            for p in params.split(',')),
        'LAUNCHER': text}
    source = re.sub(r'\b(KERNELS|TABLE|ARGUMENTS|LAUNCHER)\b',
                    lambda at: parts[at[0]],
                    SOURCE.replace('NAME', name))
    (where / 'host.cpp').write_text(source)
    built = subprocess.run(
        [syntax.compiler(), '-std=c++17', str(where / 'host.cpp'), '-o',
         str(where / 'host')], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr

    def of(multiprocessors, held, local, counts):
        assert len(held) == len(local) == len(functions)
        ran = subprocess.run(
            [str(where / 'host'), str(multiprocessors),
             *(str(x) for pair in zip(held, local) for x in pair),
             *map(str, counts)],
            capture_output=True, text=True, timeout=60)
        assert ran.returncode == 0, ran.stderr
        return [tuple(map(int, line.split()))
                for line in ran.stdout.splitlines()]
    return of

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Lane patterns known at compile time, as hipcc lowers them (`laneIn`).

The builtin 4x4 transpose, `laneMerge` and the row-of-sixteen broadcast of
gfx10 on select by a fixed pattern of lanes.  Asked of the lane id, that is
two `v_mbcnt` (one in a wave of 32) and a comparison per pattern; asked as
`__builtin_amdgcn_inverse_ballot`, it is the pattern itself in scalar
registers, which the select takes as its mask.  On gfx1150 the three give
the lanes their names claim (checked on the device: every value of a block
of 256).  Skipped where hipcc is absent or does not know the target.

What a selection takes from another lane has to be moved ahead of it.  In C++
an arm runs in the lanes that take it, so a move written there reads lanes
that do not run it: their registers are whatever the compiler left in them,
and it restores a spilled one for the running lanes alone.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from harness import syntax
from tensorforge import toolchain

SNIPPET = r'''
#include "tensorforge_device/hip.h"
__global__ void k(float *o) {
  const int l = threadIdx.x;
  float w1, w2, w3, w4;
  tensorforge::transpose4x4b32(w1, w2, w3, w4, o[l], o[l + 256], o[l + 512],
                               o[l + 768]);
  float m = tensorforge::laneMerge<0x00ff00ff00ff00ffULL>(w1, w2);
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
  m += tensorforge::broadcast<32, 16, 1>(w3);
#endif
  o[l] = m + w3 * w4;
}
'''

ROWS = r'''
#include "tensorforge_device/hip.h"
__global__ void k(float *f, double *d) {
  const int l = threadIdx.x;
  f[l] = tensorforge::broadcast<32, 16, 0>(f[l]) *
         tensorforge::broadcast<32, 16, 1>(f[l]);
  d[l] = tensorforge::broadcast<32, 16, 0>(d[l]) *
         tensorforge::broadcast<32, 16, 1>(d[l]);
}
'''

#: What reads a register of another lane, by the names `hip.h` gives it and by
#: the builtins below them.
EXCHANGE = re.compile(
    r'\b(?:(?:dpp|dpp8|dppUpdate|movdpp16|swizzle|swizzle_bcst|bpermute|'
    r'permlanex16|readlane|broadcast|broadcast_warp|gather|swap)\s*[<(]|'
    r'__builtin_amdgcn_(?:mov_dpp|update_dpp|ds_swizzle|ds_bpermute|permlane|'
    r'readlane))')


def _instructions(source, arch, tmp_path):
    """The instructions hipcc makes of a kernel for `arch`."""
    hipcc = syntax.device_compiler('hip')
    if hipcc is None:
        pytest.skip('hipcc not found')
    src = tmp_path / 'masks.hip'
    src.write_text(source)
    run = subprocess.run([hipcc, '-O3', '-std=c++17', f'--offload-arch={arch}',
                          '-I', toolchain.include_dir(), '--cuda-device-only',
                          '-S', '-o', '-', str(src)],
                         capture_output=True, text=True, timeout=600)
    if run.returncode and 'offload-arch' in run.stderr:
        pytest.skip(f'hipcc does not know {arch}')
    assert run.returncode == 0, run.stderr[-2000:]
    return [line.strip() for line in run.stdout.splitlines()
            if line.startswith('\t') and not line.strip().startswith(';')]


@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1150', 'gfx1201',
                                  'gfx1250'])
def test_a_fixed_lane_pattern_reads_no_lane_id(arch, tmp_path):
    body = _instructions(SNIPPET, arch, tmp_path)
    assert not any(ins.startswith('v_mbcnt') for ins in body)
    assert not any(ins.startswith('v_cmp') for ins in body)
    # gfx1250 pairs two selects into one `v_dual_cndmask ... :: v_dual_cndmask`.
    assert sum(ins.count('cndmask') for ins in body) >= 9


@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1150', 'gfx1201', 'gfx1250'])
def test_a_row_of_sixteen_moves_in_every_lane(arch, tmp_path):
    """One move for each 32 bits of a value, which the broadcasts of its two
    rows share, and none under a mask of its own: nothing here writes
    `exec`."""
    body = _instructions(ROWS, arch, tmp_path)
    assert sum(ins.startswith('v_permlanex16_b32') for ins in body) == 3
    assert not [ins for ins in body if 'exec' in ins]


def test_no_exchange_of_the_header_is_an_arm_of_a_selection():
    header = Path(toolchain.include_dir()) / 'tensorforge_device' / 'hip.h'
    text = re.sub(r'//[^\n]*|/\*.*?\*/', '', header.read_text(), flags=re.S)
    assert EXCHANGE.search(text)
    for statement in text.split(';'):
        _, _, arms = statement.partition('?')
        assert not EXCHANGE.search(arms), ' '.join(statement.split())

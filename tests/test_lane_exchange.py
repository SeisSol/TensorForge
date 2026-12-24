# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a lane takes from another one is moved ahead of the selection.

In C++ an arm of a selection runs in the lanes that take it.  A move between
lanes written there reads lanes that do not run it: their registers are
whatever the compiler left in them, and it restores a spilled one for the
running lanes alone.  `hip.h` had one such move, `broadcast<32, 16, Lane>`
from gfx10 on.  The second test needs hipcc, and skips where there is none or
where it does not know the target.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from harness import syntax
from tensorforge import toolchain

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
    r'permlanex16|readlane|broadcast|broadcast_warp|swap)\s*[<(]|'
    r'__builtin_amdgcn_(?:mov_dpp|update_dpp|ds_swizzle|ds_bpermute|permlane|'
    r'readlane))')


def test_no_exchange_of_the_header_is_an_arm_of_a_selection():
    header = Path(toolchain.include_dir()) / 'tensorforge_device' / 'hip.h'
    text = re.sub(r'//[^\n]*|/\*.*?\*/', '', header.read_text(), flags=re.S)
    assert EXCHANGE.search(text)
    for statement in text.split(';'):
        _, _, arms = statement.partition('?')
        assert not EXCHANGE.search(arms), ' '.join(statement.split())


@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1150', 'gfx1201'])
def test_a_row_of_sixteen_moves_in_every_lane(arch, tmp_path):
    """One move for each 32 bits of a value, which the broadcasts of its two
    rows share, and none under a mask of its own: nothing here writes
    `exec`."""
    hipcc = syntax.device_compiler('hip')
    if hipcc is None:
        pytest.skip('hipcc not found')
    source = tmp_path / 'rows.hip'
    source.write_text(ROWS)
    run = subprocess.run([hipcc, '-O3', '-std=c++17', f'--offload-arch={arch}',
                          '-I', toolchain.include_dir(), '--cuda-device-only',
                          '-S', '-o', '-', str(source)],
                         capture_output=True, text=True, timeout=600)
    if run.returncode and 'offload-arch' in run.stderr:
        pytest.skip(f'hipcc does not know {arch}')
    assert run.returncode == 0, run.stderr[-2000:]
    body = [line.strip() for line in run.stdout.splitlines()
            if line.startswith('\t') and not line.strip().startswith(';')]
    assert sum(ins.startswith('v_permlanex16_b32') for ins in body) == 3
    assert not [ins for ins in body if 'exec' in ins]

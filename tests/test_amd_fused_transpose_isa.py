# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`transpose4x4b32Fused` as hipcc assembles it, per target.

The exchange is inline assembly, so the hazard recognizer does not see into
it and the assembler is the first to read it: whatever a target takes is
decided here and nowhere else.  Asked of the instructions the device
compiler writes rather than of the source: eight fused selections where the
target has a fused form -- the VOP2 one with the mask in VCC on gfx9, behind
the one wait gfx9's DPP hazard asks for; the VOP3 one with the mask in an
SGPR of its own on gfx11 and gfx12, behind the wait gfx12 asks of a VALU
reading what the SALU just wrote -- and the builtin form elsewhere.  On
gfx125x the compiler writes the eight, as `v_bitop3_b32`.

What the assembly's selections compute is checked on the device, not here:
on gfx1150 (Radeon 890M, ROCm 7.2) the gfx11 form gave the exchange the name
claims for every lane and agreed with the builtin form on 6.6e8 lane values
written by VALU right in front of it.  gfx125x's are read out of the machine
code below.  Skipped where hipcc is absent or does not know the target.
"""

from __future__ import annotations

import itertools
import re

import pytest

from harness import machine, wavesim

SNIPPET = r'''
#include "tensorforge_device/hip.h"
__global__ void k(float *o) {
  const float v1 = o[threadIdx.x] * 2.0f, v2 = o[threadIdx.x + 256] * 3.0f;
  const float v3 = o[threadIdx.x + 512] * 5.0f, v4 = o[threadIdx.x + 768] * 7.0f;
  float w1, w2, w3, w4;
  tensorforge::transpose4x4b32Fused(w1, w2, w3, w4, v1, v2, v3, v4);
  o[threadIdx.x] = w1 + 3.0f * w2 + 5.0f * w3 + 7.0f * w4;
}
'''


def _assemble(arch, tmp_path):
    return machine.instructions(
        machine.amd_assembly(SNIPPET, arch, tmp_path))


@pytest.mark.toolchain
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942'])
def test_on_gfx9_the_selections_take_vcc_behind_one_wait(arch, tmp_path):
    body = _assemble(arch, tmp_path)
    fused = [i for i, ins in enumerate(body)
             if ins.startswith('v_cndmask_b32_dpp')]
    assert len(fused) == 8
    assert not any(ins.startswith('v_mov_b32_dpp') for ins in body)
    assert any(ins.startswith('s_nop') for ins in body[:fused[0]])


BEHIND = r'''
#include "tensorforge_device/hip.h"
__global__ void k(float *o) {
  tensorforge::VectorT<float, 4> d{o[threadIdx.x], o[threadIdx.x + 64],
                                   o[threadIdx.x + 128], o[threadIdx.x + 192]};
  d = __builtin_amdgcn_mfma_f32_4x4x1f32(o[threadIdx.x + 256],
                                         o[threadIdx.x + 320], d, 0, 0, 0);
  float w1, w2, w3, w4;
  tensorforge::transpose4x4b32Fused(w1, w2, w3, w4, d[0], d[1], d[2], d[3]);
  o[threadIdx.x] = w1 + 3.0f * w2 + 5.0f * w3 + 7.0f * w4;
}
'''


@pytest.mark.toolchain
@pytest.mark.parametrize('arch, wanted', [('gfx90a', 5), ('gfx950', 4),
                                          ('gfx942', 3)])
def test_the_exchange_waits_for_the_tile_it_writes_back(arch, wanted,
                                                        tmp_path):
    """The columns of a matrix instruction go straight into it.  A VALU
    instruction reads them five wait states behind on gfx90a and four on
    gfx950 at the earliest, which the compiler does not keep in front of
    assembly; an MI300A waits by itself."""
    body = machine.instructions(machine.amd_assembly(BEHIND, arch, tmp_path))
    at = next(i for i, ins in enumerate(body) if ins.startswith('v_mfma'))
    first = next(i for i, ins in enumerate(body)
                 if ins.startswith('v_cndmask_b32_dpp'))
    states = sum(int(ins.split()[1], 0) + 1 if ins.startswith('s_nop') else 1
                 for ins in body[at + 1:first])
    assert at < first and states >= wanted


@pytest.mark.toolchain
@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1150', 'gfx1201'])
def test_on_gfx11_and_gfx12_each_selection_names_its_mask(arch, tmp_path):
    body = _assemble(arch, tmp_path)
    fused = [i for i, ins in enumerate(body)
             if ins.startswith('v_cndmask_b32_e64_dpp')]
    assert len(fused) == 8
    assert not any(ins.startswith('v_mov_b32_dpp') for ins in body)
    # The masks are SGPRs the compiler filled, none of them VCC, and the
    # block writes none of them.
    masks = {re.split(r',\s*', ins.split(None, 1)[1])[3] for ins in
             (body[i] for i in fused)}
    assert len(masks) == 4 and not any(m.startswith('vcc') for m in masks)
    block = body[fused[0]:fused[-1] + 1]
    assert all(ins.startswith('v_cndmask_b32_e64_dpp') for ins in block)
    waited = body[fused[0] - 1].startswith('s_wait_alu')
    assert waited == arch.startswith('gfx12')


SELECTION = re.compile(
    r'v_bitop3_b32_e64_dpp (v\d+), (v\d+), (v\d+), (v\d+) '
    r'bitop3:(0x[0-9a-f]+|\d+) quad_perm:\[(\d),(\d),(\d),(\d)\]')


def _behind(selections, held):
    """What the registers hold behind `selections`, a list of `SELECTION`
    groups, where they hold `held` in front of them: 32 words, one a lane.
    The table has bit `4 a + 2 b + c` for the bits `a`, `b` and `c` of the
    three sources (AMD, CDNA 5 ISA guide, V_BITOP3_B32)."""
    held = dict(held)
    for out, moved, x, y, table, *quads in selections:
        ctrl = sum(int(q) << 2 * i for i, q in enumerate(quads))
        table = int(table, 0)
        held[out] = [
            sum((a if row & 4 else ~a) & (b if row & 2 else ~b)
                & (c if row & 1 else ~c) & 0xffffffff
                for row in range(8) if table >> row & 1)
            for a, b, c in zip(wavesim.dpp(ctrl, held[moved]), held[x],
                               held[y])]
    return held


@pytest.mark.toolchain
@pytest.mark.parametrize('arch', ['gfx1250', 'gfx1251'])
def test_on_gfx125x_the_compiler_writes_the_selections(arch, tmp_path):
    """Eight again, none of them assembly, whose operands would have to lie
    in the first quarter of a wave's registers.  And together they are the
    transpose: of the registers they find written, four are values and two
    are a word a lane, and for one assignment of `v1` to `v4` and of the two
    masks the four results are `transpose4x4b32`'s."""
    body = _assemble(arch, tmp_path)
    assert not any('fi:1' in ins or ins.startswith('v_mov_b32_dpp')
                   for ins in body)
    selections = [m.groups() for m in map(SELECTION.match, body) if m]
    assert len(selections) == 8 == sum('_dpp ' in ins for ins in body)
    # The registers read as they were found, and whether through the lanes.
    found, written = {}, set()
    for out, *sources in (s[:4] for s in selections):
        for at, reg in enumerate(sources):
            if reg not in written:
                found[reg] = found.get(reg, False) or at == 0
        written.add(out)
    values = [reg for reg, moved in found.items() if moved]
    words = [reg for reg, moved in found.items() if not moved]
    assert (len(values), len(words)) == (4, 2), selections
    results = [s[0] for i, s in enumerate(selections)
               if not any(s[0] in t[1:4] for t in selections[i + 1:])]
    assert len(results) == 4, selections
    tags = [[1 + 32 * r + lane for lane in range(32)] for r in range(4)]
    masks = [[0xffffffff * (mask >> lane & 1) for lane in range(32)]
             for mask in (0x55555555, 0x33333333)]
    want = sorted(wavesim.transpose4x4b32(tags))
    right = 0
    for v in itertools.permutations(values):
        for m in itertools.permutations(words):
            held = _behind(selections, {**dict(zip(v, tags)),
                                        **dict(zip(m, masks))})
            right += sorted(held[r] for r in results) == want
    assert right


@pytest.mark.toolchain
@pytest.mark.parametrize('arch', ['gfx1030'])
def test_without_vop3_dpp_the_builtin_form_stands(arch, tmp_path):
    body = _assemble(arch, tmp_path)
    assert not any('cndmask_b32_dpp' in ins or 'cndmask_b32_e64_dpp' in ins
                   for ins in body)
    assert sum(ins.startswith('v_mov_b32_dpp') for ins in body) == 8

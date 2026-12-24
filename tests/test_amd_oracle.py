# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""AMD's cross-lane and matrix instructions on the host oracle.

`kernel_eval` runs a HIP kernel's lanes together and gives each cross-lane
instruction the meaning its documents state.  Every such meaning is checked
here against a second statement of it, written down independently:

* the tile exchanges, the row share and the halves' swap of `hip.h` against
  the header's own code, run instruction by instruction (`harness.wavesim`);
* the matrix instructions against the extract of AMD's matrix instruction
  calculator (CDNA 1 to 3, RDNA 3 and 4) and the CDNA 5 guide's tables
  (7.12.2), both as vendored in `tests/data/amd_matrix_layouts.json`, and
  gfx950's against the CDNA 4 guide's formulas (7.1.4);
* the MFMA's broadcast and permutation modifiers against the calculator's
  rule for blocks and the guide's table for lanes.

What has no value on the hardware -- a shuffle from a lane that does not run
it, a WMMA in part of a wave -- has none here either and aborts, and so does
an MFMA that would write the registers of a lane a condition holds off.
Generated kernels that use all of it are compared with NumPy at the end.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from harness import wavesim
from tensorforge.backend.instructions.compute.primitives.amd import (
    catalog, layouts)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.helper import generate_tmp_matrix
from tensorforge.common.matrix import forms
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators.descriptions import GemmDescr
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

LAYOUTS = json.loads((Path(__file__).parent / 'data'
                      / 'amd_matrix_layouts.json').read_text())


def _run(lines, held, lanes=64, mults=1, **kwargs):
    """What the statements `lines` leave in `m1`, by slot, from `held` in
    `m0`; `me` is the lane of the block."""
    src = '\n'.join(
        ['__global__ void kernel(const float * m0, float * m1) {',
         f'int me = threadIdx.x + {lanes} * threadIdx.y;', *lines, '}'])
    mem = ke.evaluate_wave(src, lanes, mults=mults, block=True,
                           preset={'m0': [float(x) for x in held]},
                           globals_only=True, **kwargs)
    return {slot: value for (name, slot), value in mem.items()
            if name == 'm1'}


# --------------------------------------------------------------------------- #
# shuffles
# --------------------------------------------------------------------------- #

#: Registers in and out, whether it works in place, and the header's code.
EXCHANGES = {
    'transpose4x4b32': (4, False, wavesim.transpose4x4b32),
    # Another way to write the same map (`test_amd_fused_transpose_isa.py`).
    'transpose4x4b32Fused': (4, False, wavesim.transpose4x4b32),
    'transpose16x4': (4, False, wavesim.transpose16x4),
    'transpose16x2': (2, False, wavesim.transpose16x2),
    'transpose16x16b32': (16, True, wavesim.transpose16x16b32),
}

#: Lanes of a multiplication and multiplications of the block.
BLOCKS = [(64, 1), (32, 2), (16, 4)]


def _trade_banks(a, b, distance):
    """`tradeBanks<distance>`: two merging rotations of the row."""
    banks = {4: 0b1010, 8: 0b1100}[distance]
    return (wavesim.dpp_update(0x120 + distance, 0b1111, banks, b, a),
            wavesim.dpp_update(0x130 - distance, 0b1111, 0b1111 & ~banks,
                               a, b))


def _trade_rows(a, b):
    """`tradeRows`: `v_permlane16_swap_b32` over a wave of 32 -- "Odd rows of
    the first operand are swapped with even rows of the second operand (one
    row is 16 lanes)" ("CDNA4" instruction set architecture, VOP1)."""
    return ([a[l] if l % 32 < 16 else b[l - 16] for l in range(len(a))],
            [a[l + 16] if l % 32 < 16 else b[l] for l in range(len(a))])


def _stack_columns(regs, run):
    """`stackColumns<run, ...>`, trade by trade as the header's body has
    them."""
    r = wavesim.transpose4x4b32(regs[:4]) + wavesim.transpose4x4b32(regs[4:])
    for j in range(4):
        r[j], r[j + 4] = _trade_banks(r[j], r[j + 4], 4)
    out = [None] * 8
    for j in range(4):
        k = j % 2 + j // 2 * (6 - run)
        a, b = _trade_rows(r[k], r[k + run])
        out[j], out[j + 4] = _trade_banks(a, b, 8)
    return out


@pytest.mark.parametrize('lanes,mults', [(32, 2), (16, 4)])
@pytest.mark.parametrize('run,flag', [(2, 'true'), (4, 'true'), (2, 'false')])
def test_the_exchange_for_a_wmma_moves_what_the_header_moves(run, flag, lanes,
                                                             mults):
    """Two waves of 32, eight registers each.  AMD's emulator, which runs the
    machine code, gave the same map for gfx1151, gfx1201 and gfx1250."""
    regs = [[100 * r + l for l in range(64)] for r in range(8)]
    lines = [f'float v{r} = m0[{64 * r} + me];' for r in range(8)]
    lines += [f'float w{r} = 0.0f;' for r in range(8)]
    names = ', '.join([f'w{r}' for r in range(8)] + [f'v{r}' for r in range(8)])
    lines.append(f'tensorforge::stackColumns<{run}, {flag}>({names});')
    lines += [f'm1[{64 * r} + me] = w{r};' for r in range(8)]
    got = _run(lines, sum(regs, []), lanes, mults, wave=32)
    want = _stack_columns(regs, run)
    assert got == {64 * r + l: want[r][l] for r in range(8) for l in range(64)}
    with pytest.raises(ke.Abort, match='over a wave of 32 in one of 64'):
        _run(lines, sum(regs, []), lanes, mults)


@pytest.mark.parametrize('lanes,mults', BLOCKS)
@pytest.mark.parametrize('name', sorted(EXCHANGES))
def test_a_tile_exchange_moves_what_the_header_moves(name, lanes, mults):
    count, in_place, header = EXCHANGES[name]
    regs = [[100 * r + l for l in range(64)] for r in range(count)]
    lines = [f'float v{r} = m0[{64 * r} + me];' for r in range(count)]
    outs = ins = [f'v{r}' for r in range(count)]
    if not in_place:
        outs = [f'w{r}' for r in range(count)]
        lines += [f'float {w} = 0.0f;' for w in outs]
        lines.append(f'tensorforge::{name}({", ".join(outs + ins)});')
    else:
        lines.append(f'tensorforge::{name}({", ".join(outs)});')
    lines += [f'm1[{64 * r} + me] = {w};' for r, w in enumerate(outs)]
    got = _run(lines, sum(regs, []), lanes, mults)
    want = header(regs)
    assert got == {64 * r + l: want[r][l]
                   for r in range(count) for l in range(64)}


@pytest.mark.parametrize('lanes,mults', BLOCKS)
def test_the_row_share_and_the_swaps_read_the_header_s_lanes(lanes, mults):
    held = [7 * l + 3 for l in range(64)]
    lines, want = ['float v = m0[me];'], {}
    for row in range(16):
        # The kept one is the same move, which the compiler may not fold.
        name = 'movdpp16' if row % 2 else 'movdpp16Kept'
        lines.append(f'm1[{64 * row} + me] = tensorforge::{name}<{row}>(v);')
        want.update({64 * row + l: x for l, x in
                     enumerate(wavesim.movdpp16(held, row))})
    # A swap past the multiplication's own lanes reads another's of the wave:
    # what brings the blocks of an MFMA's D back to where they belong.
    for at, block in enumerate((1, 2, 4, 8, 16, 32, 64), 16):
        lines.append(f'm1[{64 * at} + me] = tensorforge::swap<{block}>(v);')
        want.update({64 * at + l: x for l, x in
                     enumerate(wavesim.swap(held, block))})
    assert _run(lines, held, lanes, mults) == want


@pytest.mark.parametrize('lanes,mults', [(64, 1), (8, 8)])
@pytest.mark.parametrize('ctrl', [0xe4, 0xb1, 0x4e, 0x1b, 0x124, 0x128, 0x12c])
@pytest.mark.parametrize('rows,banks', [(15, 15), (8, 15), (5, 10), (3, 1)])
def test_a_masked_merge_takes_the_lanes_of_both_masks(ctrl, rows, banks,
                                                      lanes, mults):
    """`dppUpdate` against `wavesim.dpp_update`, nested in itself as
    `amd.reorder` writes it."""
    new, old = [100 + l for l in range(64)], [200 + l for l in range(64)]
    call = f'tensorforge::dppUpdate<{ctrl}, {rows}, {banks}, false>'
    same = 'tensorforge::dppUpdate<228, 1, 15, false>'
    got = _run(['float a = m0[me];', 'float b = m0[64 + me];',
                f'm1[me] = {call}(a, {same}(b, b));'], new + old, lanes, mults)
    want = wavesim.dpp_update(ctrl, rows, banks, new, old)
    assert [got[l] for l in range(64)] == want


def test_a_masked_merge_counts_the_rows_of_the_wave():
    """The row mask covers a wave, so in a wave of 32 its lower two bits are
    each wave's two rows (the guide: bits 2 and 3 "wave 64 only")."""
    lines = ['float a = m0[me];',
             'm1[me] = tensorforge::dppUpdate<228, 1, 15, false>(a, 0.0f);']
    held = [1.0 + l for l in range(64)]
    for wave in (32, 64):
        got = _run(lines, held, wave=wave)
        assert [got[l] for l in range(64)] == [
            held[l] if l % wave < 16 else 0.0 for l in range(64)]


def test_a_merge_by_lane_takes_the_lanes_of_its_mask():
    mask = 0x00ff00ff12345678
    got = _run(['float a = m0[me];',
                f'm1[me] = tensorforge::laneMerge<{mask}ULL>(a, 0.0f);'],
               [1.0] * 64)
    assert [got[l] for l in range(64)] == [
        float(mask >> l & 1) for l in range(64)]


@pytest.mark.parametrize('statement', [
    'm1[me] = tensorforge::movdpp16<5>(v);',
    'm1[me] = tensorforge::swap<16>(v);',
    'm1[me] = tensorforge::broadcast<16, 1, 5>(v);',
    'm1[me] = tensorforge::gather<16>(v, 5);',
    'm1[me] = tensorforge::dppUpdate<78, 15, 15, false>(v, v);',
    'tensorforge::transpose4x4b32(v, v, v, v, v, v, v, v);',
    'tensorforge::stackColumns<2, true>(' + ', '.join('v' * 16) + ');',
], ids=lambda s: s.split('::')[1].split('(')[0])
def test_a_shuffle_from_a_lane_held_off_has_no_value(statement):
    """A DPP move reads zero from a lane the mask holds off, or leaves the
    destination, and `ds_bpermute` reads zero: nothing the kernel can have
    meant.  In every lane of the wave the statement has a value."""
    lines = ['float v = m0[me];', statement]
    wave = 32 if 'stackColumns' in statement else 64
    _run(lines, range(64), wave=wave)
    with pytest.raises(ke.Abort, match='does not (execute|run) it'):
        _run([lines[0], 'if (me % 16 < 2) {', statement, '}'], range(64),
             wave=wave)


def test_a_row_share_past_a_narrow_multiplication_is_the_neighbor_s():
    """Eight lanes a multiplication share a row of sixteen with another: a
    lane of the row past the reader's own multiplication is a neighbor's,
    and hands nothing over where that one is not running."""
    got = _run(['float v = m0[me];', 'm1[me] = tensorforge::movdpp16<9>(v);'],
               range(64), 8, 8)
    assert [got[l] for l in range(64)] == [l // 16 * 16 + 9 for l in range(64)]
    lines = ['float v = m0[me];', 'if (threadIdx.y % 2 == 0) {',
             'm1[me] = tensorforge::movdpp16<{}>(v);', '}']
    _run([*lines[:2], lines[2].format(5), lines[3]], range(64), 8, 8)
    with pytest.raises(ke.Abort, match='does not execute it'):
        _run([*lines[:2], lines[2].format(9), lines[3]], range(64), 8, 8)


def test_a_gather_names_a_lane_of_the_wave():
    """Four multiplications of sixteen lanes a wave: a gather over all of it
    reads whichever of them holds the lane it names."""
    got = _run(['float v = m0[me];',
                'm1[me] = tensorforge::gather<64>(v, (5 * me + 3) % 64);'],
               range(64), 16, 4)
    assert [got[l] for l in range(64)] == [(5 * l + 3) % 64 for l in range(64)]
    got = _run(['float v = m0[me];',
                'm1[me] = tensorforge::gather<32>(v, (5 * me + 3) % 32);'],
               range(64), 16, 4)
    assert [got[l] for l in range(64)] == [
        l // 32 * 32 + (5 * l + 3) % 32 for l in range(64)]


@pytest.mark.parametrize('lanes,mults', [(64, 1), (32, 2), (16, 4), (8, 8)])
@pytest.mark.parametrize('block,run', [(64, 32), (64, 16), (32, 16), (32, 1),
                                       (16, 1)])
def test_a_broadcast_shares_the_lanes_of_the_wave(block, run, lanes, mults):
    """`broadcast<64, 32, 1>` hands every lane what the upper half of the
    wave holds, whichever multiplications the two halves compute for."""
    count = block // run
    lines = ['float v = m0[me];'] + [
        f'm1[{64 * k} + me] = tensorforge::broadcast<{block}, {run}, {k}>(v);'
        for k in range(count)]
    got = _run(lines, range(64), lanes, mults)
    assert got == {64 * k + l: l // block * block + run * k + l % run
                   for k in range(count) for l in range(64)}


def test_a_gather_of_an_expression_is_what_it_comes_to_in_that_lane():
    """The emitter inlines a selection of registers into the call: the lane
    that is named selects, not the one that asks."""
    got = _run(['float v = m0[me];', 'float w = 100.0f + v;',
                'm1[me] = tensorforge::gather<64>((me % 2 == 0 ? v : w), '
                '(me + (3 * (me % 4))) ^ 1);'],
               range(64), 16, 4)
    source = [(l + 3 * (l % 4) ^ 1) % 64 for l in range(64)]
    assert [got[l] for l in range(64)] == [
        s if s % 2 == 0 else 100 + s for s in source]


@pytest.mark.parametrize('statement', [
    'm1[me] = tensorforge::broadcast<64, 32, 1>(v);',
    'm1[me] = tensorforge::gather<64>(v, 5);',
    'm1[me] = tensorforge::swap<64>(v);',
], ids=lambda s: s.split('::')[1].split('(')[0])
def test_a_shuffle_reaches_the_lanes_of_one_wave(statement):
    """`hip.h` asserts it, so a kernel that asks for more does not compile."""
    lines = ['float v = m0[me];', statement]
    _run(lines, range(64), wave=64)
    with pytest.raises(ke.Abort, match='over a wave of 32'):
        _run(lines, range(64), wave=32)


def test_a_fused_broadcast_starts_with_its_run_of_lanes():
    """`fmacdpp16<5>` reads lane 5 of the wave's row, which the second of two
    multiplications of eight lanes does not own; `fmacdpp8<5>` reads each
    one's own."""
    lines = ['float v = m0[me];', 'float c = 1.0f;',
             'tensorforge::fmacdpp{}<5>(c, v, v);', 'm1[me] = c;']
    got = _run([l.format(8) for l in lines], range(64), 8, 8)
    assert [got[l] for l in range(64)] == [
        1.0 + (l // 8 * 8 + 5) * l for l in range(64)]
    with pytest.raises(ke.Abort, match='starts inside one'):
        _run([l.format(16) for l in lines], range(64), 8, 8)


def test_the_two_spellings_of_a_fused_product_are_one():
    """`fmadpp16` is `fmacdpp16` in an instruction the compiler writes."""
    got = [_run(['float v = m0[me];', 'float c = 1.0f;',
                 f'tensorforge::{name}<5>(c, v, v);', 'm1[me] = c;'],
                range(64), 16, 4) for name in ('fmacdpp16', 'fmadpp16')]
    assert got[0] == got[1]
    assert [got[1][l] for l in range(64)] == [
        1.0 + (l // 16 * 16 + 5) * l for l in range(64)]


def test_a_moved_component_multiplies_a_whole_pair():
    """The packed broadcast: one move brings two steps, and each of them
    multiplies both numbers of a pair.  A GNU vector takes the scalar in
    front of a product as its splat; what mixes the two in another way is a
    splat gone missing."""
    head = ['tensorforge::VectorT<float, 2> p = {m0[me], m0[64 + me]};',
            'tensorforge::VectorT<float, 2> q = tensorforge::movdpp16<3>(p);',
            'tensorforge::VectorT<float, 2> s{};']
    held = [1.0 + l for l in range(128)]
    got = _run([*head, 's += ((q[0]) * p);', 'float e = q[1];',
                's += (e * p);', 'm1[me] = s[0];', 'm1[64 + me] = s[1];'],
               held)
    for l in range(64):
        moved = sum(held[at + l // 16 * 16 + 3] for at in (0, 64))
        assert (got[l], got[64 + l]) == (moved * held[l], moved * held[64 + l])
    for wrong in ('s += (p * q[0]);', 's += (q[0] + p);', 's += q[0];'):
        with pytest.raises(ke.Abort):
            _run([*head, wrong], held)


# --------------------------------------------------------------------------- #
# matrix instructions
# --------------------------------------------------------------------------- #

def _formula(op, which, first, second):
    """Where the CDNA 4 guide's 7.1.4.1 and 7.1.4.2 place an element of a
    single-block MFMA with an F32 accumulator: `(item, lane)`."""
    if which == 'D':
        return first % 4 + 4 * (first // (4 * (64 // op.n))), (
            second + op.n * (first // 4 % (64 // op.n)))
    k, other = (second, first) if which == 'A' else (first, second)
    held = op.k // (64 // op.m)
    return k % held, other + op.m * (k // held)


def _places(op, which, first, second, block):
    """Every `(slot, lane)` that holds an element: the lowest lane, and the
    runs of sixteen that repeat it on RDNA 3.  gfx1251's F64 WMMA by the F32
    one's tables, as AMD's emulator has it."""
    known = {**LAYOUTS['layouts'], **LAYOUTS['documented']['layouts']}
    known['wmma_f64_16x16x4_f64'] = known['wmma_f32_16x16x4_f32']
    entry = known.get(op.builtin)
    if entry is None:
        return [_formula(op, which, first, second)]
    slot, lane = entry[which]['base']
    for axis, value in zip(entry[which]['bits'], (block, first, second)):
        for bit, (more_slots, more_lanes) in enumerate(axis):
            if value >> bit & 1:
                slot, lane = slot + more_slots, lane + more_lanes
    return [(slot, lane + 16 * r) for r in range(entry[which]['replication'])]


def _registers(op, which, matrix, held):
    """The registers of an operand, `held` elements a lane, lane after
    lane, from its blocks' matrices."""
    regs = np.full((op.wave, held), np.nan)
    for (block, first, second), value in np.ndenumerate(matrix):
        for slot, lane in _places(op, which, first, second, block):
            regs[lane, slot] = value
    assert not np.isnan(regs).any()
    return regs


def _product(op, modifiers=(0, 0, 0), guard=None, seed=0, off=0, stay=None,
             spoil=None):
    """An instruction's D on the oracle, lane by lane, and the A, B and C it
    was given -- small integers, which every format holds, A's plus `off`.
    Under the condition `guard`, or in a loop the lanes for which `stay` does
    not hold have left.  `spoil`: one register, `(operand, lane, slot)`, that
    holds another number than its element."""
    rng = np.random.RandomState(seed)
    a = rng.randint(-9, 10, (op.blocks, op.m, op.k)) + off
    b = rng.randint(-9, 10, (op.blocks, op.k, op.n))
    c = rng.randint(-99, 100, (op.blocks, op.m, op.n))
    lines, held = [], []
    for name, which, matrix, frag in (('a', 'A', a, op.a), ('b', 'B', b, op.b),
                                      ('c', 'D', c, op.d)):
        n, base = frag.per_lane, len(held)
        registers = _registers(op, which, matrix, n)
        if spoil is not None and spoil[0] == which:
            registers[spoil[1:]] += 1
        held += list(registers.ravel())
        values = [f'm0[{base + k} + {n} * me]' for k in range(n)]
        lines.append(f'float {name} = {values[0]};' if n == 1 else
                     f'tensorforge::VectorT<float, {n}> {name} = '
                     '{' + ', '.join(values) + '};')
    args = {catalog.Call.MFMA: f'a, b, c, {modifiers[0]}, {modifiers[1]}, '
                               f'{modifiers[2]}',
            catalog.Call.WMMA: 'a, b, c',
            # As `engines._wmma_call` writes it, C's modifier a number and
            # the others booleans.
            catalog.Call.WMMA_MODS:
                f'false, a, false, b, {modifiers[0]}, c, false, false'}[op.call]
    n = op.d.per_lane
    call = f'__builtin_amdgcn_{op.builtin}({args});'
    if n == 1:
        issue = [f'm1[me] = {call}']
    else:
        issue = [f'tensorforge::VectorT<float, {n}> d = {call}']
        issue += [f'm1[{k} + {n} * me] = d[{k}];' for k in range(n)]
    if guard is not None:
        issue = [f'if ({guard}) {{', *issue, '}']
    if stay is not None:
        issue = [f'for (int i = 0; i < (({stay}) ? 1 : 0); ++i) {{', *issue,
                 '}']
    return _run(lines + issue, held, op.wave), a, b, c


def _expected(op, d):
    return {lane * op.d.per_lane + slot: x for (lane, slot), x in
            np.ndenumerate(_registers(op, 'D', d, op.d.per_lane))}


#: Every instruction whose operands AMD places, but those that multiply in a
#: format of their own (XF32).
PLACED = [op for op in catalog.MATRIX_OPS
          if op.arithmetic is None and layouts.established(op)]


def _op(builtin):
    return next(op for op in catalog.MATRIX_OPS if op.builtin == builtin)


def test_every_family_is_among_the_instructions_checked():
    assert {op.feature for op in catalog.MATRIX_OPS} - {
        op.feature for op in PLACED} == {'xf32-insts', 'gfx1251-gemm-insts'}


@pytest.mark.parametrize('op', PLACED, ids=lambda op: op.builtin)
def test_a_matrix_instruction_multiplies_what_the_documents_place(op):
    got, a, b, c = _product(op)
    assert got == _expected(op, c + a @ b)


def test_the_f64_wmma_multiplies_what_amd_s_emulator_places():
    """With a warning, since no document of AMD's says the same."""
    ke._matrix_model.cache_clear()
    ke._matrix_arguments.cache_clear()
    op = _op('wmma_f64_16x16x4_f64')
    with pytest.warns(ke.DerivedLayout, match='emulator'):
        got, a, b, c = _product(op)
    assert got == _expected(op, c + a @ b)


@pytest.mark.parametrize('builtin,cbsz', [
    ('mfma_f32_4x4x1f32', 1), ('mfma_f32_4x4x1f32', 2),
    ('mfma_f32_4x4x1f32', 3), ('mfma_f32_4x4x1f32', 4),
    ('mfma_f32_4x4x4bf16_1k', 3), ('mfma_f32_16x16x1f32', 1),
    ('mfma_f32_16x16x1f32', 2), ('mfma_f32_32x32x1f32', 1)])
def test_the_broadcast_hands_a_run_of_blocks_one_block_s_a(builtin, cbsz):
    """CBSZ and ABID as AMD's calculator reads them: block `b` multiplies
    the A of block `(b / 2^cbsz) 2^cbsz + abid`."""
    op = _op(builtin)
    for abid in range(1 << cbsz):
        got, a, b, c = _product(op, (cbsz, abid, 0), seed=abid)
        source = [(block >> cbsz << cbsz) + abid for block in range(op.blocks)]
        assert got == _expected(op, c + a[source] @ b), abid


#: BLGP by lane of B, a run of sixteen each: the CDNA 3 guide's table 29.
BLGP = {1: [0, 1, 0, 1], 2: [2, 3, 2, 3], 3: [1, 2, 3, 0], 4: [0] * 4,
        5: [1] * 4, 6: [2] * 4, 7: [3] * 4}


@pytest.mark.parametrize('blgp', sorted(BLGP))
def test_the_permutation_of_b_is_the_guide_s_table(blgp):
    """A 16x16x1 tile's B is one run of sixteen lanes a block, so the table
    says which block's B each block gets."""
    op = _op('mfma_f32_16x16x1f32')
    got, a, b, c = _product(op, (0, 0, blgp))
    assert got == _expected(op, c + a @ b[BLGP[blgp]])


def test_an_mfma_multiplies_whatever_the_mask():
    """It "ignores exec mask from MODE and forces it to 1 for all threads"
    (CDNA 3 guide, 7.1.2), but a lane that has left the loop hands in what
    its registers happen to hold.  Four lanes are a block of the 4x4x1 tile:
    they alone compute theirs, three of them read the fourth."""
    op = _op('mfma_f32_4x4x1f32')
    got, a, b, c = _product(op, stay='me < 4')
    want = _expected(op, c + a @ b)
    assert got == {slot: want[slot] for slot in range(4 * op.d.per_lane)}
    with pytest.raises(ke.Abort, match='not both of which run it'):
        _product(op, stay='me < 3')


#: A 4x4x1 tile of ones, which every lane of a wave can issue.
TILE = ['float x = m0[0];',
        'tensorforge::VectorT<float, 4> c = {0.0f, 0.0f, 0.0f, 0.0f};',
        'tensorforge::VectorT<float, 4> d = '
        '__builtin_amdgcn_mfma_f32_4x4x1f32(x, x, c, 0, 0, 0);',
        'm1[me] = d[0];']


@pytest.mark.parametrize('around', [
    # Half the wave under the condition, or on either side of it.
    ['if (me < 32) {', *TILE, '}'],
    ['if (me < 32) {', 'm1[me] = 0;', '}', 'else {', *TILE, '}'],
    # A condition further out, and one inside the loop over the elements.
    ['if (me < 32) {', 'if (me >= 0) {', *TILE, '}', '}'],
    ['for (int e = 0; e < 2; ++e) {', 'if (me != 5) {', *TILE, '}', '}'],
    # A loop within that one, some lanes of which are done with it.
    ['for (int e = 0; e < 2; ++e) {',
     'for (int i = 0; i < ((me < 32) ? 1 : 2); ++i) {', *TILE, '}', '}'],
], ids=['then', 'else', 'nested', 'in-the-loop', 'done-with-a-loop'])
def test_an_mfma_beside_lanes_held_off_does_not_run(around):
    """It writes their registers too, and the compiler counts on it that
    nothing does while they are held off."""
    with pytest.raises(ke.Abort, match='holds off lane .* of its wave'):
        _run(around, [1.0])


@pytest.mark.parametrize('around', [
    # A condition the wave shares, and one that every lane meets.
    ['if (me < 64) {', *TILE, '}'],
    ['if (me >= 0) {', *TILE, '}'],
    # Lanes that have left the loop over the elements, for good.
    ['for (int e = 0; e < ((me < 96) ? 1 : 2); ++e) {', *TILE, '}'],
    # Behind a condition nobody is held off any more.
    ['if (me < 32) {', 'm1[me] = 0;', '}', *TILE],
], ids=['another-wave', 'everybody', 'left', 'behind'])
def test_an_mfma_runs_where_its_wave_is_whole_or_gone(around):
    got = _run(around, [1.0], mults=2)
    assert set(got.values()) == {1.0}


@pytest.mark.parametrize('builtin', ['wmma_f32_16x16x4_f32',
                                     'wmma_f32_16x16x16_bf16_w32_gfx12'])
def test_a_wmma_takes_the_whole_wave(builtin):
    """"EXEC must be set to all 1's" (CDNA 5 guide, 7.12)."""
    with pytest.raises(ke.Abort, match='in 31 of the wave\'s 32 lanes'):
        _product(_op(builtin), guard='me != 7')


@pytest.mark.parametrize('which', 'AB')
@pytest.mark.parametrize('lane', [3, 19])
def test_an_operand_the_wave_holds_twice_is_one_operand(which, lane):
    """RDNA 3's WMMA takes A and B in either half of the wave, and no document
    says which half's a lane multiplies: a kernel that hands it two different
    ones has no result."""
    op = _op('wmma_f32_16x16x16_bf16_w32')
    assert op.replication('a') == op.replication('b') == 2
    with pytest.raises(ke.Abort, match=f'one element of {which} twice'):
        _product(op, spoil=(which, lane, 5))


def test_what_nobody_modeled_does_not_run():
    """XF32 rounds in a format of its own, a WMMA that negates its C is no
    plain product, and a builtin the catalog has no row for has no layout."""
    with pytest.raises(ke.Abort, match='format of its own'):
        _product(_op('mfma_f32_16x16x8_xf32'))
    with pytest.raises(ke.Abort, match='with modifiers'):
        _product(_op('wmma_f32_16x16x4_f32'), (1, 0, 0))
    with pytest.raises(ke.Abort, match='no row'):
        _run(['float v = m0[me];',
              'm1[me] = __builtin_amdgcn_mfma_i32_4x4x4i8(v, v, v, 0, 0, 0);'],
             range(64))


def test_a_layout_nobody_documents_says_so(monkeypatch):
    monkeypatch.setattr(layouts, 'established', lambda op: False)
    ke._matrix_model.cache_clear()
    ke._matrix_arguments.cache_clear()
    try:
        with pytest.warns(ke.DerivedLayout, match='wmma_f32_16x16x4_f32'):
            _product(_op('wmma_f32_16x16x4_f32'))
    finally:
        ke._matrix_model.cache_clear()
        ke._matrix_arguments.cache_clear()


# --------------------------------------------------------------------------- #
# BF16
# --------------------------------------------------------------------------- #

def _bf16(value):
    """`value`, a float, to the nearest BF16, ties to even."""
    bits, = struct.unpack('<I', struct.pack('<f', value))
    up = (bits & 0xffff) + (bits >> 16 & 1) > 0x8000
    return struct.unpack('<f', struct.pack('<I', (bits >> 16) + up << 16))[0]


@pytest.mark.parametrize('count,kind', [
    (4, '__bf16'), (8, '__bf16'), (8, 'int16_t'), (16, '__bf16'),
    (16, 'int16_t')])
def test_the_split_and_the_pack_of_bf16(count, kind):
    """`splitFloatx4BF16` hands back three terms a value, each the nearest
    BF16 of what the terms before it left; `packBF16x4` the upper halves.  So
    do the ones for eight and sixteen values, which take their floats a quad
    after the other -- in `__bf16`, or in the `short` registers RDNA's
    builtins have for it, which hold the same numbers here."""
    rng = np.random.RandomState(3)
    size = 64 * count
    held = [float(np.float32(x)) for x in
            rng.standard_normal(size) * 10.0 ** rng.randint(-6, 7, size)]
    names = [f'v{k}' for k in range(count)]
    lines = [f'float v{k} = m0[{64 * k} + me];' for k in range(count)]
    lines += [f'tensorforge::VectorT<{kind}, {count}> t{t}{{}};'
              for t in range(3)]
    lines.append(f'tensorforge::splitFloatx{count}BF16(t0, t1, t2, '
                 f'{", ".join(names)});')
    lines += [f'm1[{size * t + 64 * k} + me] = t{t}[{k}];'
              for t in range(3) for k in range(count)]
    lines += [f'tensorforge::VectorT<float, 4> q{q} = '
              f'{{{", ".join(names[4 * q:4 * q + 4])}}};'
              for q in range(count // 4)]
    pack = f'packBF16x{count}' + (f'<{kind}>' if kind != '__bf16' else '')
    lines.append(f'tensorforge::VectorT<{kind}, {count}> p = tensorforge::'
                 f'{pack}({", ".join(f"q{q}" for q in range(count // 4))});')
    lines += [f'm1[{3 * size + 64 * k} + me] = p[{k}];' for k in range(count)]
    got = _run(lines, held)
    for at, value in enumerate(held):
        rest = value
        for t in range(3):
            assert got[size * t + at] == _bf16(rest), (at, t)
            rest = float(np.float32(rest - got[size * t + at]))
        bits, = struct.unpack('<I', struct.pack('<f', value))
        assert got[3 * size + at] == struct.unpack(
            '<f', struct.pack('<I', bits & 0xffff0000))[0]


def test_a_pack_is_as_wide_as_its_name():
    with pytest.raises(ke.Abort, match='packBF16x16 of 8 terms'):
        _run(['float v = m0[me];',
              'tensorforge::VectorT<float, 4> q = {v, v, v, v};',
              'tensorforge::VectorT<__bf16, 16> p = '
              'tensorforge::packBF16x16(q, q);', 'm1[me] = p[0];'], range(64))


def test_a_bf16_instruction_takes_bf16_numbers_only():
    """A float handed to it unconverted is a kernel without its split."""
    with pytest.raises(ke.Abort, match='no BF16'):
        _product(_op('mfma_f32_16x16x16bf16_1k'), off=1 / 3)


# --------------------------------------------------------------------------- #
# the rest of what a kernel says
# --------------------------------------------------------------------------- #

def test_a_pin_and_a_plain_pointer_change_no_value():
    """`tensorforge::pin` keeps a value where it is computed; a merged run
    picks its member through a plain pointer; `__popc` counts bits."""
    got = _run([
        'float v = m0[me];', 'tensorforge::pin(v);',
        'const float *const table = (me % 2 == 0) ? (const float *)m0 : '
        '(const float *)m1;',
        'm1[me] = (me % 2 == 0) ? (table[me] + v) : (v);',
        'm1[64 + me] = __popc(me);',
        'm1[128 + me] = __popc(~me);'], range(64))
    assert [got[l] for l in range(64)] == [
        2.0 * l if l % 2 == 0 else l for l in range(64)]
    ones = [bin(l).count('1') for l in range(64)]
    assert [got[64 + l] for l in range(64)] == ones
    assert [got[128 + l] for l in range(64)] == [32 - n for n in ones]


# --------------------------------------------------------------------------- #
# generated kernels
# --------------------------------------------------------------------------- #

def _kernel(arch, datatype, lead, **options):
    """`Q += K_d (I star_d)` over three directions, dense: its generator and
    the tensors by alias."""
    def tensor(shape, alias, addressing=Addressing.STRIDED):
        return SubTensor(Tensor(list(shape), addressing,
                                BoundingBox([0, 0], list(shape)),
                                alias=alias, datatype=datatype))
    dofs, out = tensor((lead, 9), 'I'), tensor((lead, 9), 'Q')
    descrs = []
    for d in range(3):
        star = tensor((9, 9), f'star{d}')
        tmp = SubTensor(generate_tmp_matrix(dofs, star))
        descrs.append(GemmDescr(False, False, dofs, star, tmp))
        descrs.append(GemmDescr(
            False, False, tensor((lead, lead), f'K{d}', Addressing.NONE), tmp,
            out, alpha=1.0, beta=1.0))
    gen = Generator(descrs, Context(arch=arch, backend='hip',
                                    fp_type=datatype,
                                    options=Options(**options)))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    tensors = {}
    for outer in gen.descr_list:
        for op in outer.operations():
            for matrix in op.matrix_list():
                t = getattr(matrix, 'tensor', matrix)
                if not t.is_tmp and not getattr(t, 'is_variant', False):
                    tensors[t.alias] = t
    return gen, tensors


def _agrees(gen, tensors, tolerance=1e-12):
    """Whether one block computes what NumPy does, for every element of its
    multiplications, to `tolerance` of the largest value.  An operator stored
    in parts (`Tensor.storage_parts`) is one for all of them, split as the
    host splits it."""
    text = gen.get_kernel()
    lanes, mults = ke.launch_geometry(gen.get_launcher())
    fill = ke.Slot(5)
    numbers, preset = {}, {}
    for t in tensors.values():
        if t.storage_parts == 1:
            continue
        size = t.storage_elements()
        whole = np.array([fill.read(t.name, slot) for slot in range(size)],
                         np.float32)
        numbers.update(((t.name, slot), float(x))
                       for slot, x in enumerate(whole))
        preset[t.name] = [float(x) for x in forms.stored(
            t.storage_parts).store(whole, size if t.storage_planar else 0)]
    mem = ke.evaluate_wave(text, lanes, seed=5, mults=mults, block=True,
                           elements=mults, globals_only=True, preset=preset,
                           wave=gen._context.target.hw.vec_unit_length)

    def array(alias, element, read):
        """The matrix in memory, wherever the build stores its elements."""
        t = tensors[alias]
        out = np.empty(tuple(int(x) for x in t.shape))
        stored = t.storage_map()
        if stored is None:
            stored = range(out.size)
        base = 0 if t.addressing == Addressing.NONE else element * out.size
        for slot, cell in enumerate(stored):
            if cell is not None and cell >= 0:
                out[cell % len(out), cell // len(out)] = read(
                    (t.name, base + slot))
        return out

    for element in range(mults):
        def before(alias):
            return array(alias, element, lambda key: (
                numbers[key] if key in numbers else fill.read(*key)))
        want = before('Q')
        for d in range(3):
            want = want + before(f'K{d}') @ (before('I') @ before(f'star{d}'))
        got = array('Q', element, mem.__getitem__)
        assert (np.abs(got - want).max()
                <= tolerance * np.abs(want).max()), element


@pytest.mark.parametrize('arch,datatype,lead,parts', [
    # Two multiplications of 32 lanes share a wave and its instruction.
    ('gfx90a', Datatype.F32, 20, ('__builtin_amdgcn_mfma_', 'transpose')),
    ('gfx942', Datatype.F32, 20, ('__builtin_amdgcn_mfma_', 'transpose')),
    ('gfx950', Datatype.F32, 20, ('__builtin_amdgcn_mfma_', 'transpose')),
    ('gfx942', Datatype.F32, 56, ('__builtin_amdgcn_mfma_', 'transpose')),
    # The broadcast of an operand as a move of its own, kept in place.
    ('gfx1150', Datatype.F64, 20, ('tensorforge::pin(',)),
    ('gfx1250', Datatype.F64, 20, ('tensorforge::pin(',)),
], ids=lambda x: getattr(x, 'name', None) or (
    x if isinstance(x, str) else str(x) if isinstance(x, int) else ''))
def test_a_generated_kernel_computes_on_the_oracle(arch, datatype, lead,
                                                   parts):
    gen, tensors = _kernel(arch, datatype, lead)
    for part in parts:
        assert part in gen.get_kernel(), part
    _agrees(gen, tensors)


@pytest.mark.parametrize('lanes,gather', [
    (16, 'tensorforge::gather<64>('),
    # Two quarters a multiplication, which trade rows behind the products: a
    # gather of a selection.
    (32, 'tensorforge::gather<64>((')])
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=lambda x: x.name)
def test_a_stacked_kernel_computes_on_the_oracle(datatype, lanes, gather):
    """The multiplications of a wave stacked along an MFMA's M
    (`amd.stacked`), which gather the element's fragments out of each
    other's registers."""
    gen, tensors = _kernel('gfx942', datatype, 20, lanes_per_mult=lanes,
                           amd_matrix_k4='transpose')
    for part in ('_16x16x4f', gather):
        assert part in gen.get_kernel(), part
    _agrees(gen, tensors)

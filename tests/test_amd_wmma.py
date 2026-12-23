# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""gfx125x's own F32 and F64 WMMAs under the stacked scheme.

`primitives.amd.stacked` issues `wmma_f32_16x16x4_f32`, and on gfx1251
`wmma_f64_16x16x4_f64`, as it issues CDNA's 16x16x4 MFMAs
(`test_amd_stacked.py`): the multiplications of a wave stacked along the
instruction's M, whose D is then the register image the nest has.  Here a
wave holds two of sixteen lanes, and a lane two steps of every issue.  Checked
as there -- the claim against the layout tables, the emitter in the wave
simulator -- and as whole kernels: against NumPy on the host oracle, and
through hipcc where there is one.

None of it has run on a gfx1250 or a gfx1251.
"""

from __future__ import annotations

import collections
import dataclasses
import re
import subprocess
import warnings

import numpy as np
import pytest

from tensorforge.backend.instructions.compute.primitives import amd
from tensorforge.backend.instructions.compute.primitives.amd import (
    catalog, layouts, select, stacked)
from tensorforge.backend.instructions.compute.strategy import Span, Strategy
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.generators.descriptions import GemmDescr, GuardLiteral
from tensorforge.reference import kernel_eval as ke

from test_amd_oracle import _agrees
from test_amd_oracle import _kernel as _dense
from test_amd_stacked import (SimWriter, _ctx, _kernel, _no_write, _operands,
                              _Output, _random, _shape)
from test_amd_wave_in_step import Kernel, operand
from test_guarded_products import _products

WAVE, THREADS, MULTS, COLUMNS = 32, 16, 2, 8

#: The target checked and its instruction, by the type it accumulates in.
CASES = {Datatype.F32: ("gfx1250", "wmma_f32_16x16x4_f32"),
         Datatype.F64: ("gfx1251", "wmma_f64_16x16x4_f64")}
TYPES = sorted(CASES, key=lambda t: t.name)
OPS = {dtype: next(o for o in catalog.MATRIX_OPS if o.builtin == name)
       for dtype, (_, name) in CASES.items()}


def _asks(dtype, **options):
    return _ctx(arch=CASES[dtype][0], dtype=dtype, **options)


# -- the claim against the tables ------------------------------------------ #

@pytest.mark.parametrize("dtype", TYPES)
def test_d_lands_in_the_register_image(dtype):
    """``D[jj + 8 e][t]`` is slot `jj` of lane ``t + 16 e``: column `jj` of
    the `e`-th multiplication's lane `t`, as the nest's image holds it."""
    op = OPS[dtype]
    assert stacked.stacking(op) == stacked.QUARTER_MAJOR
    for e in range(MULTS):
        for jj in range(COLUMNS):
            for t in range(THREADS):
                assert layouts.position(op, "D", jj + COLUMNS * e, t) == (
                    jj, t + THREADS * e)


@pytest.mark.parametrize("dtype", TYPES)
def test_a_lane_holds_two_steps_of_its_half(dtype):
    op = OPS[dtype]
    assert stacked.steps_a_lane(op) == 2
    for lane in range(WAVE):
        for slot in range(2):
            step = 2 * (lane // THREADS) + slot
            assert layouts.element_at(op, "A", slot, lane) == (
                0, lane % THREADS, step)
            assert layouts.element_at(op, "B", slot, lane) == (
                0, step, lane % THREADS)


def test_the_scheme_takes_sixteen_lanes_where_the_target_has_one():
    def issued(arch, dtype, threads=THREADS):
        op = stacked.instruction(threads, dtype, _ctx(arch=arch, dtype=dtype))
        return op.builtin if op is not None else None
    f32, f64 = Datatype.F32, Datatype.F64
    assert issued("gfx1250", f32) == issued("gfx1251", f32) == (
        "wmma_f32_16x16x4_f32")
    assert issued("gfx1251", f64) == "wmma_f64_16x16x4_f64"
    # gfx1250 multiplies no F64 in its matrix core, and RDNA nothing but
    # sixteen-bit formats.
    assert issued("gfx1250", f64) is None
    for arch in ("gfx1100", "gfx1150", "gfx1201"):
        assert issued(arch, f32) is None and issued(arch, f64) is None
    # Thirty-two lanes would be sixteen columns an issue.
    for threads in (8, 32, 64):
        assert issued("gfx1250", f32, threads) is None
    # CDNA's stay the MFMAs.
    assert issued("gfx950", f32) == "mfma_f32_16x16x4f32"
    assert issued("gfx950", f64) == "mfma_f64_16x16x4f64"


@pytest.mark.parametrize("dtype", TYPES)
def test_nine_columns_are_a_tile_and_one_for_the_chain(dtype):
    shape = _shape(accumulator=dtype)
    ctx = _asks(dtype)
    assert Strategy.MATRIX in amd.strategies(shape, ctx)
    assert amd.plan(Strategy.MATRIX, shape, 9, ctx) == (
        Span(Strategy.MATRIX, 0, 8), Span(Strategy.DPP, 8, 9))
    assert amd.plan(Strategy.MATRIX, shape, 9,
                    _asks(dtype, amd_matrix_k4_pad=True)) == (
        Span(Strategy.MATRIX, 0, 9),)
    assert not stacked.stacks(shape, _asks(dtype, amd_matrix_k4=False))
    assert stacked.stacked_chain_tile(
        dataclasses.replace(shape, a_wave=True), (56, 9),
        _asks(dtype, mma_d_layout=True)).n == COLUMNS


# -- the emitter in the wave simulator -------------------------------------- #

def _simulate(dtype, op_rows, elements, kx=0, columns=COLUMNS,
              route="transpose", **options):
    ops, out = _operands(op_rows, elements, kx, columns,
                         shard=route == "shard", dtype=dtype, size=WAVE)
    writer = SimWriter(wave=WAVE)
    assert stacked.matmul_stacked(
        writer, ops, _asks(dtype, amd_matrix_k4=route, **options),
        Span(Strategy.MATRIX, 0, columns))
    assert writer.issued is OPS[dtype]
    want = np.einsum("rk,ekj->erj", op_rows,
                     np.asarray(elements)[:, :, :columns])
    return out[:, :op_rows.shape[0], :columns], want, writer


#: Rows, steps, and where in its first block of lanes the contraction starts.
WINDOWS = [
    (55, 35, 0),     # SeisSol's order-6 volume
    (64, 36, 0),     # whole tiles
    (21, 56, 0),     # a 21-row chain
    (20, 10, 0),     # order 4
    (55, 34, 1),     # a contraction from step 1, the derivative's
    (40, 13, 3),     # from step 3, ending inside a tile
    (17, 1, 0),      # one step of four
]


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("route", ["transpose", "shard"])
@pytest.mark.parametrize("rows,depth,kx", WINDOWS)
def test_the_emitted_program_computes_every_element(rows, depth, kx, route,
                                                    dtype):
    op_rows, elements = _random(rows, depth, COLUMNS, size=WAVE,
                                seed=rows * 100 + depth)
    got, want, writer = _simulate(dtype, op_rows, elements, kx=kx,
                                  route=route)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert writer.gathers == 0
    if route == "shard":
        # Two steps a lane and so two reads a fragment, behind one
        # rendezvous; no read where neither half's step is one of the
        # contraction's.
        assert writer.barriers == 1 and writer.exchanges == 0
        assert writer.shard_reads == sum(
            any(kx <= first + 2 * half + slot < depth + kx for half in range(2))
            for first in range(0, depth + kx, 4) for slot in range(2))
    else:
        # One exchange a tile of columns and sixteen steps.
        assert writer.exchanges == -(-(depth + kx) // 16)
        assert not writer.barriers


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("route", ["transpose", "shard"])
def test_a_padded_last_tile_computes_the_ninth_column(route, dtype):
    op_rows, elements = _random(55, 35, 9, seed=9, size=WAVE)
    got, want, writer = _simulate(dtype, op_rows, elements, columns=9,
                                  route=route, amd_matrix_k4_pad=True)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert writer.issues == 2 * 4 * 9


@pytest.mark.parametrize("dtype", TYPES)
def test_an_issue_a_nonzero_block_of_the_operator(dtype):
    blocks = [((0, 16), (4, 8)), ((16, 32), (0, 12)), ((48, 55), (28, 35))]
    op_rows, elements = _random(55, 35, 8, seed=7, zero_blocks=blocks,
                                size=WAVE)
    got, want, writer = _simulate(dtype, op_rows, elements)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert writer.issues == 36 - 1 - 3 - 2


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("fused", [True, False])
def test_the_exchange_is_fused_as_the_other_transposes_are(fused, dtype):
    """`Options.amd_fused_transpose`, on by default on AMD: a `double` as two
    words, each exchanged as a `float` is."""
    op_rows, elements = _random(20, 10, 8, seed=5, size=WAVE)
    seen = []

    class Spy(SimWriter):
        def split_op(self, name, *args, **kw):
            seen.append(name)
            return super().split_op(name, *args, **kw)
    ops, _ = _operands(op_rows, elements, 0, 8, dtype=dtype, size=WAVE)
    assert stacked.matmul_stacked(
        Spy(wave=WAVE), ops, _asks(dtype, amd_fused_transpose=fused),
        Span(Strategy.MATRIX, 0, 8))
    want = 'true' if fused else 'false'
    assert set(seen) == {f"tensorforge::stackColumns<2, {want}>"}


def test_the_chain_beside_a_wmma_is_one_the_compiler_places():
    """An operand of inline assembly is one of a wave's first 256 registers,
    and gfx125x has 1,024 of them: a kernel asked for WMMAs has its single
    precision chain in `fmadpp16`.  A target without that register file, a
    kernel that is chain throughout and double precision keep `fmacdpp16`."""
    def callee(arch, dtype=Datatype.F32, step=16, **options):
        options = {"amd_matrix_k4": True, **options}
        return select.fused_callee(step, dtype,
                                   _ctx(arch=arch, dtype=dtype, **options))
    for arch in ("gfx1250", "gfx1251"):
        for route in (True, "shard", "transpose"):
            assert callee(arch, amd_matrix_k4=route) == (
                "tensorforge::fmadpp16")
        assert callee(arch, amd_matrix_k4=False) == "tensorforge::fmacdpp16"
        assert callee(arch, Datatype.F64) == "tensorforge::fmacdpp16"
        assert callee(arch, step=8) == "tensorforge::fmacdpp8"
    for arch in ("gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1150",
                 "gfx1201"):
        assert callee(arch) == "tensorforge::fmacdpp16"


@pytest.mark.parametrize("dtype", TYPES)
def test_a_kernel_writes_the_chain_its_target_takes(dtype):
    """The ninth column of an unpadded tile, beside the instruction."""
    name = {Datatype.F32: "stacked_volume_f32",
            Datatype.F64: "stacked_volume_f64"}[dtype]
    arch = CASES[dtype][0]
    seen, other = "fmadpp16<", "fmacdpp16<"
    if dtype is Datatype.F64:
        seen, other = other, seen
    _, src = _kernel(name, arch=arch)
    assert seen in src and other not in src
    # And without the instruction, the assembly in either precision.
    _, off = _kernel(name, arch=arch, amd_matrix_k4=False)
    assert "fmadpp16<" not in off


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("route", ["transpose", "shard"])
def test_a_chain_adds_every_product_into_one_set_of_accumulators(route,
                                                                 dtype):
    """As on CDNA (`test_amd_stacked.py`): SeisSol's volume, the old value
    read into the accumulators once and written once."""
    from tensorforge.backend.instructions.compute.matmul import AccumulatorChain
    rng = np.random.default_rng(41)
    windows = ((1, 54), (1, 55), (1, 56))
    rows, depth, columns = 64, 35, 9
    q0 = rng.uniform(-1, 1, (MULTS, rows, columns))
    out = _Output(q0, size=WAVE)
    state, want, writer = {}, q0.copy(), SimWriter(wave=WAVE)
    ctx = _asks(dtype, amd_matrix_k4=route, mma_d_layout=True)
    for d, (r0, r1) in enumerate(windows):
        op_rows = np.zeros((rows, depth))
        op_rows[r0:r1] = rng.uniform(-1, 1, (r1 - r0, depth))
        elements = rng.uniform(-1, 1, (MULTS, depth, columns))
        chain = AccumulatorChain(opens=d == 0, closes=d == len(windows) - 1,
                                 state=state, rows=(1, 56), load=out.load,
                                 store=out.store)
        ops, _ = _operands(op_rows, elements, 0, columns,
                           shard=route == "shard", chain=chain, dtype=dtype,
                           size=WAVE)
        ops = dataclasses.replace(ops, C=_no_write)
        assert stacked.matmul_stacked(writer, ops, ctx,
                                      Span(Strategy.MATRIX, 0, columns))
        want[:, r0:r1] += np.einsum("rk,ekj->erj", op_rows[r0:r1], elements)
    np.testing.assert_allclose(out.values, want, rtol=1e-12, atol=1e-12)
    assert out.reads == out.writes == 4 * columns
    assert writer.issues == 3 * 4 * 9 * 2


def test_the_emulator_s_layout_is_named_in_the_kernel():
    """No document of AMD's places the F64 WMMA's elements."""
    op_rows, elements = _random(20, 10, 8, seed=5, size=WAVE)
    _, _, f64 = _simulate(Datatype.F64, op_rows, elements)
    assert len(f64.comments) == 1 and "emulator" in f64.comments[0]
    _, _, f32 = _simulate(Datatype.F32, op_rows, elements)
    assert not f32.comments


# -- whole kernels ----------------------------------------------------------- #

@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("lead", [20, 56])
@pytest.mark.parametrize("options", [
    {}, {"amd_matrix_k4": "transpose"}, {"amd_matrix_k4_pad": True},
    {"mma_d_layout": True},
    {"preload_globals": False, "stage_members": False}],
    ids=lambda o: "-".join(o) or "plain")
def test_a_kernel_computes_what_numpy_does(options, lead, dtype):
    """`Q += K_d (I star_d)` over three directions on the host oracle, one
    block.  Unpadded, the ninth column goes through the DPP chain beside the
    instruction, reading the operator by itself: a wave of 32 has no `blgp`
    whose reads it could share, out of global memory either (`stage_members`
    off)."""
    arch, name = CASES[dtype]
    gen, tensors = _dense(arch, dtype, lead, **{
        "lanes_per_mult": THREADS, "amd_matrix_k4": True, **options})
    assert f"__builtin_amdgcn_{name}(" in gen.get_kernel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ke.DerivedLayout)
        _agrees(gen, tensors)


@pytest.mark.parametrize("dtype", TYPES)
def test_an_element_s_own_condition_keeps_a_wmma_out(dtype):
    """The instruction wants every lane of its wave.  So the multiplications
    of the wave take their trips together, an element's flag masks what is
    written, and a product under a condition that each element decides for
    itself is the chain's (`test_guarded_products.py`)."""
    arch, name = CASES[dtype]
    rows, steps = 20, 10
    o, p = (operand((rows, steps), alias, dtype, Addressing.NONE)
            for alias in "OP")
    q = operand((steps, COLUMNS), "Q", dtype)
    c, e = (operand((rows, COLUMNS), alias, dtype) for alias in "CE")
    descrs = [GemmDescr(False, False, o, q, e),
              GemmDescr(False, False, p, q, c)]
    descrs[1].condition = [GuardLiteral(operand((1,), "c", Datatype.BOOL),
                                        negated=False)]
    kernel = Kernel(descrs, arch, dtype, THREADS, amd_matrix_k4=True)
    assert (kernel.lanes, kernel.wave) == (THREADS, WAVE)
    assert "batchIdGroup0" in kernel.text
    assert f"__builtin_amdgcn_{name}(" in kernel.text
    assert {alias: product._plan()[0].strategy for alias, (product, _)
            in _products(kernel).items()} == {
        "E": Strategy.MATRIX, "C": Strategy.DPP}
    elements = kernel.mults + 3
    flags = [int(at % 7 != 5) for at in range(elements)]
    decided = [int(at % 3 == 0) for at in range(elements)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ke.DerivedLayout)
        kernel.run(elements, flags, c=decided)
    for at in range(elements):
        shared, own, given = (kernel.array(alias, at, after=False)
                              for alias in "OPQ")
        for alias, operator, written in (("E", shared, flags[at]),
                                         ("C", own,
                                          flags[at] and decided[at])):
            want = (operator @ given if written
                    else kernel.array(alias, at, after=False))
            off = np.abs(kernel.array(alias, at) - want).max()
            assert off <= (1e-13 * np.abs(want).max() if written else 0), (
                alias, at)


@pytest.mark.parametrize("name,dtype", [("stacked_volume_f32", Datatype.F32),
                                        ("stacked_volume_f64", Datatype.F64)])
def test_the_volume_issues_once_a_nonzero_block(name, dtype):
    """Half of CDNA's issues, which take two tiles of four columns: a tile
    of eight for the same sixteen rows and four steps."""
    arch, builtin = CASES[dtype]
    case, src = _kernel(name, arch=arch)
    count = 0
    for values, (r0, r1) in zip(case.OPERATORS, case.WINDOWS):
        for rt in range(0, r1, 16):
            for kt in range(0, 35, 4):
                count += bool((values[max(rt, r0):min(rt + 16, r1),
                                      kt:min(kt + 4, 35)] != 0).any())
    assert len(re.findall(rf"__builtin_amdgcn_{builtin}\(", src)) == count
    _, off = _kernel(name, arch=arch, amd_matrix_k4=False)
    assert "wmma" not in off
    # A target without the instruction keeps its kernel.
    _, rdna = _kernel(name, arch="gfx1201")
    assert "wmma" not in rdna and "stackColumns" not in rdna


# -- the machine code -------------------------------------------------------- #

EXCHANGE = r'''
#include "tensorforge_device/hip.h"
__global__ void k(%(T)s *o) {
  %(T)s v[8], w[8];
  for (int i = 0; i < 8; ++i) v[i] = o[threadIdx.x + 256 * i];
  tensorforge::stackColumns<%(run)d, %(fused)s>(
      w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
      v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
  for (int i = 0; i < 8; ++i) o[threadIdx.x + 256 * i] = w[i];
}
'''


def _from_assembly(isa):
    """The DPP instructions the header's inline assembly wrote: it names
    `fi:1`, which no instruction of the compiler's has."""
    return re.findall(r"^\s+v_\w+_dpp\b[^\n]*\bfi:1\b[^\n]*", isa, re.M)


def _assemble(source, arch, tmp_path):
    from harness import syntax
    from tensorforge import toolchain
    hipcc = syntax.device_compiler("hip")
    if hipcc is None:
        pytest.skip("hipcc not found")
    path = tmp_path / "wmma.hip"
    path.write_text(source)
    run = subprocess.run([hipcc, "-O3", "-std=c++17", "-w",
                          f"--offload-arch={arch}", "-I",
                          toolchain.include_dir(), "--cuda-device-only",
                          "-S", "-o", "-", str(path)],
                         capture_output=True, text=True, timeout=1200)
    if run.returncode and "offload-arch" in run.stderr:
        pytest.skip(f"hipcc does not know {arch}")
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


@pytest.mark.parametrize("arch,T,run,fused,want", [
    # Two fused 4x4 transposes of eight selections, a masked move for each
    # half of the four trades of the banks of four and the four of the banks
    # of eight, and a swap of the rows for every pair of registers.
    ("gfx1250", "float", 2, "true", (16, 16, 4)),
    ("gfx1250", "float", 4, "true", (16, 16, 4)),
    ("gfx1251", "double", 2, "true", (32, 32, 8)),
    # Unfused, a move for each of them; the selections behind some of them,
    # which the compiler pairs up, are not counted here.
    ("gfx1250", "float", 2, "false", (0, 32, 4)),
    ("gfx1251", "double", 2, "false", (0, 64, 8)),
])
def test_the_exchange_is_what_the_design_counts(arch, T, run, fused, want,
                                                tmp_path):
    isa = _assemble(EXCHANGE % dict(T=T, run=run, fused=fused), arch, tmp_path)
    count = tuple(len(re.findall(rf"^\s+{name}", isa, re.M)) for name in (
        r"v_bitop3_b32_e64_dpp", r"v_mov_b(?:32|64)(?:_e32)?_dpp",
        r"v_permlane16_swap_b32"))
    assert count == want
    assert not re.search(r"^\s+ds_", isa, re.M)
    assert not _from_assembly(isa)


#: The fused exchange of eight registers, four of each: the instruction, the
#: lanes it moves, and where it writes them -- the table of a selection or the
#: banks of a masked move.  `0xd8` keeps a lane's own value where its word is
#: set, `0xe4` where it is not.
STEPS = [
    # The even lanes of a pair's first register keep theirs and the odd ones
    # take the lane below; its second register the reverse.
    ("v_bitop3_b32", "quad_perm:[0,0,2,2]", "0xd8"),
    ("v_bitop3_b32", "quad_perm:[1,1,3,3]", "0xe4"),
    # As much between the halves of a quad.
    ("v_bitop3_b32", "quad_perm:[0,1,0,1]", "0xd8"),
    ("v_bitop3_b32", "quad_perm:[2,3,2,3]", "0xe4"),
    # Banks of four: the odd ones from the bank below, the even ones from the
    # one above.
    ("v_mov_b32", "row_ror:4", "0xa"),
    ("v_mov_b32", "row_ror:12", "0x5"),
    # Banks of eight.
    ("v_mov_b32", "row_ror:8", "0xc"),
    ("v_mov_b32", "row_ror:8", "0x3"),
]


@pytest.mark.parametrize("run", [2, 4])
def test_every_move_of_the_exchange_writes_the_lanes_it_is_for(run, tmp_path):
    """The host oracle takes the exchange for a map and never sees the
    header's code.  Which registers meet is not asked here."""
    isa = _assemble(EXCHANGE % dict(T="float", run=run, fused="true"),
                    "gfx1250", tmp_path)
    found = collections.Counter()
    for line in isa.splitlines():
        what = re.match(r"\s+(v_bitop3_b32|v_mov_b32)\w*_dpp\b", line)
        if what is None:
            continue
        moved = re.search(r"quad_perm:\[[\d,]+\]|row_ror:\d+", line)
        where = re.search(r"bitop3:(\w+)" if "bitop3:" in line
                          else r"bank_mask:(\w+)", line)
        found[what[1], moved[0], where[1]] += 1
    assert found == {step: 4 for step in STEPS}


CHAIN = r'''
#include "tensorforge_device/hip.h"
__global__ void k(%(T)s *o, const %(T)s *p) {
  const %(T)s a0 = p[threadIdx.x], a1 = p[threadIdx.x + 256];
  const %(T)s b0 = p[threadIdx.x + 512], b1 = p[threadIdx.x + 768];
  %(T)s c0 = o[threadIdx.x], c1 = o[threadIdx.x + 256];
%(body)s
  if (threadIdx.x %% 16 < 10) {
    o[threadIdx.x] = c0;
    o[threadIdx.x + 256] = c1;
  }
}
'''


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1251"])
def test_the_chain_is_fused_without_assembly(arch, tmp_path):
    """Thirty-two products of two operands: an instruction each, the
    broadcast in it, and no move beside them -- what `fmadpp16`'s changes of
    sign and its pin are there for.  One factor changes its sign in the
    instruction, the other once for all the rows it is broadcast to.  The sums
    are stored under a guard, as those of a kernel whose rows do not fill its
    lanes: products free to sink into that branch leave their moves behind."""
    body = "\n".join(f"  tensorforge::fmadpp16<{row}>(c{at}, a{at}, b{at});"
                     for row in range(16) for at in range(2))
    isa = _assemble(CHAIN % dict(T="float", body=body), arch, tmp_path)
    products = re.findall(
        r"^\s+v_fma_f32_e64_dpp\s+v\d+, v\d+, (-?)v\d+, v\d+ "
        r"row_share:(\d+) ", isa, re.M)
    assert sorted(products) == sorted(("-", str(row)) for row in range(16)
                                      for _ in range(2))
    assert len(re.findall(r"^\s+v_\w+\b.*\b0x80000000\b", isa, re.M)) == 2
    assert not re.search(r"^\s+v_mov_b(?:32|64)(?:_e32)?_dpp", isa, re.M)
    assert not _from_assembly(isa)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("route", ["transpose", "shard"])
def test_a_kernel_builds_for_its_target(route, dtype, tmp_path):
    """SeisSol's order-6 volume, the ninth column padded: every issue of the
    kernel in the machine code, no call and no scratch."""
    arch, builtin = CASES[dtype]
    name = {Datatype.F32: "stacked_volume_f32",
            Datatype.F64: "stacked_volume_f64"}[dtype]
    _, src = _kernel(name, arch=arch, amd_matrix_k4=route,
                     amd_matrix_k4_pad=True)
    isa = _assemble('#include "tensorforge_device/hip.h"\n' + src, arch,
                    tmp_path)
    issues = len(re.findall(rf"__builtin_amdgcn_{builtin}\(", src))
    assert issues and len(re.findall(rf"^\s+v_{builtin}\b", isa,
                                     re.M)) == issues
    assert not re.search(r"^\s+s_swappc_b64", isa, re.M)
    scratch = [int(x) for x in re.findall(
        r"\.private_segment_fixed_size:\s*(\d+)", isa)]
    assert scratch and max(scratch) == 0, scratch

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Single precision in BF16 terms on the WMMAs of gfx125x, RDNA 4 and RDNA 3.

`Options.amd_matrix_k4_emulate` splits both operands of a product into three
BF16 terms and adds six term products into the F32 accumulator: on CDNA with
the BF16 MFMAs (`test_amd_stacked.py`), here with the WMMAs of a wave of 32,
which holds two multiplications of sixteen lanes.  They differ in how many
steps of the contraction a lane holds: sixteen of an issue's thirty-two on
gfx125x, eight of sixteen on RDNA 4, and on RDNA 3 all sixteen, in either half
of the wave.  Checked as the F32 and the F64 WMMAs are (`test_amd_wmma.py`):
the claims against the layout tables, the emitter in the wave simulator, whole
kernels against NumPy on the host oracle, and through hipcc where there is one.

None of it has run on a device.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import re
import warnings

import numpy as np
import pytest

from harness import machine
from tensorforge.backend.instructions.compute.primitives.amd import (
    catalog, layouts, select, stacked)
from tensorforge.backend.instructions.compute.strategy import Span, Strategy
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval as ke

from test_amd_oracle import _agrees
from test_amd_oracle import _kernel as _dense
from test_amd_stacked import (SimWriter, _case, _ctx, _no_write, _operands,
                              _Output, _random)
from test_amd_wmma import EXCHANGE
from test_form_choices import _seissol63

WAVE, THREADS, MULTS, COLUMNS = 32, 16, 2, 8
F32, F64 = Datatype.F32, Datatype.F64

#: A target of each instruction, its steps a lane, and the halves of the wave
#: that hold steps of their own.
CASES = {"gfx1250": ("wmma_f32_16x16x32_bf16", 16, 2),
         "gfx1201": ("wmma_f32_16x16x16_bf16_w32_gfx12", 8, 2),
         "gfx1150": ("wmma_f32_16x16x16_bf16_w32", 16, 1)}
ARCHS = sorted(CASES)
OPS = {arch: next(o for o in catalog.MATRIX_OPS if o.builtin == name)
       for arch, (name, _, _) in CASES.items()}
#: The products a tile and issue takes.
PRODUCTS = 6


def _asks(arch, dtype=F32, **options):
    return _ctx(arch=arch, dtype=dtype,
                **{"amd_matrix_k4": True, "amd_matrix_k4_emulate": True,
                   **options})


# -- the claims against the tables ------------------------------------------ #

@pytest.mark.parametrize("arch", ARCHS)
def test_a_and_b_hold_the_same_steps_in_a_lane(arch):
    """Which step a slot holds is the emitter's to choose, as long as A's and
    B's slots of a lane hold the same one.  Every half has steps of its own,
    or -- RDNA 3 -- each has them all."""
    op, (_, vector, shares) = OPS[arch], CASES[arch]
    assert (stacked.steps_a_lane(op), stacked.shares(op)) == (vector, shares)
    halves = [set(), set()]
    for lane in range(WAVE):
        for slot in range(vector):
            _, row, step = layouts.element_at(op, "A", slot, lane)
            _, kstep, column = layouts.element_at(op, "B", slot, lane)
            assert row == column == lane % THREADS and step == kstep
            halves[lane // THREADS].add(step)
    assert [len(h) for h in halves] == [vector, vector]
    assert halves[0] | halves[1] == set(range(op.k))
    assert bool(halves[0] & halves[1]) == (shares == 1)


@pytest.mark.parametrize("arch", ARCHS)
def test_d_lands_in_the_register_image(arch):
    """Column `jj` of the `e`-th multiplication's lane `t` is slot `jj` of
    lane ``t + 16 e``, as the nest's image holds it: M row ``jj + 8 e``, on
    RDNA 3 ``e + 2 jj``."""
    op, minor = OPS[arch], arch == "gfx1150"
    assert stacked.stacking(op) == (stacked.QUARTER_MINOR if minor
                                    else stacked.QUARTER_MAJOR)
    for e in range(MULTS):
        for jj in range(COLUMNS):
            row = e + MULTS * jj if minor else jj + COLUMNS * e
            for t in range(THREADS):
                assert layouts.position(op, "D", row, t) == (
                    jj, t + THREADS * e)


def test_the_instruction_of_every_target():
    def issued(arch, threads=THREADS, dtype=F32, **options):
        op = stacked.instruction(threads, dtype, _asks(arch, dtype, **options))
        return op.builtin if op is not None else None
    for case, twins in (("gfx1250", ("gfx1250", "gfx1251")),
                        ("gfx1201", ("gfx1200", "gfx1201")),
                        ("gfx1150", ("gfx1100", "gfx1150"))):
        name = CASES[case][0]
        shape = "16x16x32" if case == "gfx1250" else "16x16x16"
        for arch in twins:
            assert issued(arch) == name
            assert issued(arch, amd_matrix_k4_emulate_tile=shape) == name
            assert issued(arch, amd_matrix_k4_emulate_tile="auto") == name
            # No target has the other's, nor a tile of thirty-two lanes.
            for tile in ("16x16x16", "16x16x32", "32x32x8", "32x32x16"):
                assert tile == shape or issued(
                    arch, amd_matrix_k4_emulate_tile=tile) is None
            assert issued(arch, threads=32) is None
    # Doubles are not split: gfx1251 has its own, the others nothing.
    assert issued("gfx1251", dtype=F64) == "wmma_f64_16x16x4_f64"
    for arch in ARCHS:
        assert issued(arch, dtype=F64) is None


def test_how_rdna_rounds_is_said_to_be_unmeasured():
    """The same six products everywhere, but CDNA's class in `Options.
    accuracy` is not lent to the units of RDNA."""
    for arch, op in OPS.items():
        plan = stacked.emulation(op)
        assert plan.products == stacked.BF16X6.products
        assert len(plan.products) == PRODUCTS
        assert (plan is stacked.BF16X6) == (arch == "gfx1250")


@pytest.mark.parametrize("arch", ARCHS + ["gfx942"])
def test_a_kernel_says_that_its_rounding_is_unmeasured(arch):
    gen, _ = _dense(arch, F32, 20, lanes_per_mult=THREADS, amd_matrix_k4=True,
                    amd_matrix_k4_emulate=True)
    notes = [line for line in gen.get_kernel().splitlines()
             if line.lstrip().startswith("// accuracy:")]
    if arch in ("gfx1150", "gfx1201"):
        assert len(notes) == 1 and "below accuracy=ffma" in notes[0]
        assert "unmeasured" in notes[0]
    else:
        assert not notes


# -- the emitter in the wave simulator --------------------------------------- #

def _simulate(arch, op_rows, elements, kx=0, columns=COLUMNS,
              route="transpose", prepared=False, **options):
    """The product as the emitter writes it, NumPy's, and the writer that
    counted.  Both operands are rounded to floats first."""
    op_rows = op_rows.astype(np.float32).astype(float)
    elements = np.asarray(elements, dtype=np.float32).astype(float)
    ops, out = _operands(op_rows, elements, kx, columns,
                         shard=route == "shard", dtype=F32, size=WAVE,
                         prepared=prepared)
    writer = SimWriter(wave=WAVE)
    assert stacked.matmul_stacked(
        writer, ops, _asks(arch, amd_matrix_k4=route, **options),
        Span(Strategy.MATRIX, 0, columns))
    assert writer.issued is OPS[arch]
    want = np.einsum("rk,ekj->erj", op_rows, elements[:, :, :columns])
    got = out[:, :op_rows.shape[0], :columns]
    assert np.abs(got - want).max() < 1e-6 * np.abs(want).max()
    return writer


#: Rows, steps, and where in its first block of lanes the contraction starts.
WINDOWS = [
    (55, 35, 0),     # SeisSol's order-6 volume
    (64, 32, 0),     # whole tiles
    (21, 56, 0),     # a 21-row chain
    (20, 10, 0),     # order 4, less than half an issue of gfx125x's
    (55, 34, 1),     # a contraction from step 1, the derivative's
    (40, 13, 3),     # from step 3, ending inside an issue
    (55, 34, 4),     # from step 4, a quad in
    (17, 1, 0),      # one step
]


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("route", ["transpose", "shard"])
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("rows,depth,kx", WINDOWS)
def test_the_emitted_program_computes_every_element(rows, depth, kx, prepared,
                                                    route, arch):
    """At the precision of an F32 product, where one BF16 product would hold
    1e-2 -- and with no step read twice."""
    if prepared and kx % 4:
        pytest.skip("the operator is offered split where it starts on a quad")
    op_rows, elements = _random(rows, depth, COLUMNS, size=WAVE,
                                seed=rows * 100 + depth)
    writer = _simulate(arch, op_rows, elements, kx=kx, route=route,
                       prepared=prepared)
    op = OPS[arch]
    issues, tiles = -(-(depth + kx) // op.k), -(-rows // THREADS)
    assert writer.issues == PRODUCTS * issues * tiles
    # The elements' fragment split once an issue, the operator's once a tile
    # of rows besides, where the host did not split it.
    assert writer.splits == issues * (1 if prepared else 1 + tiles)
    if route == "shard":
        assert writer.barriers == 1
        assert not writer.exchanges and not writer.gathers
    else:
        # One exchange a tile of columns and sixteen steps, and on RDNA 3 a
        # gather a step, which hands it to both halves.
        assert writer.exchanges == -(-(depth + kx) // THREADS)
        assert writer.gathers == (depth if arch == "gfx1150" else 0)
        assert not writer.barriers


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("route", ["transpose", "shard"])
def test_a_padded_last_tile_computes_the_ninth_column(route, arch):
    op_rows, elements = _random(55, 35, 9, seed=9, size=WAVE)
    writer = _simulate(arch, op_rows, elements, columns=9, route=route,
                       amd_matrix_k4_pad=True)
    assert writer.issues == PRODUCTS * 2 * 4 * -(-35 // OPS[arch].k)


@pytest.mark.parametrize("arch", ARCHS)
def test_an_issue_a_nonzero_block_of_the_operator(arch):
    blocks = [((0, 16), (0, 32)), ((48, 55), (32, 48))]
    op_rows, elements = _random(55, 48, 8, seed=7, zero_blocks=blocks,
                                size=WAVE)
    writer = _simulate(arch, op_rows, elements)
    k = OPS[arch].k
    assert writer.issues == PRODUCTS * (4 * -(-48 // k) - 32 // k - 1)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("route", ["transpose", "shard"])
@pytest.mark.parametrize("prepared", [False, True])
def test_a_chain_adds_every_product_into_one_set_of_accumulators(route, arch,
                                                                 prepared):
    from tensorforge.backend.instructions.compute.matmul import AccumulatorChain
    rng = np.random.default_rng(43)
    windows = ((1, 54), (1, 55), (1, 56))
    rows, depth, columns = 64, 35, 9
    q0 = rng.uniform(-1, 1, (MULTS, rows, columns))
    out = _Output(q0, size=WAVE)
    state, want, writer = {}, q0.copy(), SimWriter(wave=WAVE)
    ctx = _asks(arch, amd_matrix_k4=route, mma_d_layout=True)
    for d, (r0, r1) in enumerate(windows):
        op_rows = np.zeros((rows, depth))
        op_rows[r0:r1] = rng.uniform(-1, 1, (r1 - r0, depth))
        op_rows = op_rows.astype(np.float32).astype(float)
        elements = rng.uniform(-1, 1, (MULTS, depth, columns)).astype(
            np.float32).astype(float)
        chain = AccumulatorChain(opens=d == 0, closes=d == len(windows) - 1,
                                 state=state, rows=(1, 56), load=out.load,
                                 store=out.store)
        ops, _ = _operands(op_rows, elements, 0, columns,
                           shard=route == "shard", chain=chain, dtype=F32,
                           size=WAVE, prepared=prepared)
        ops = dataclasses.replace(ops, C=_no_write)
        assert stacked.matmul_stacked(writer, ops, ctx,
                                      Span(Strategy.MATRIX, 0, columns))
        want[:, r0:r1] += np.einsum("rk,ekj->erj", op_rows[r0:r1], elements)
    assert np.abs(out.values - want).max() < 1e-6 * np.abs(want).max()
    assert out.reads == out.writes == 4 * columns


# -- whole kernels ------------------------------------------------------------ #

#: What the kernels below agree with NumPy to: a sum over six products of
#: terms, evaluated in double precision, is short of the two operands' last
#: terms only, about 2^-24 of them each.
TOLERANCE = 1e-6


@pytest.mark.oracle
@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("lead,options", [
    (20, {}), (56, {}), (20, {"amd_matrix_k4_pad": True}),
    (20, {"mma_d_layout": True}), (20, {"prepare_operands": False}),
    (20, {"amd_fused_transpose": False})],
    ids=lambda v: str(v) if isinstance(v, int) else "-".join(v) or "plain")
def test_a_kernel_computes_what_numpy_does(lead, options, arch):
    """`Q += K_d (I star_d)` over three directions on the host oracle, one
    block, the element's operand out of its registers."""
    gen, tensors = _dense(arch, F32, lead, **{
        "lanes_per_mult": THREADS, "amd_matrix_k4": True,
        "amd_matrix_k4_emulate": True, **options})
    assert f"__builtin_amdgcn_{CASES[arch][0]}(" in gen.get_kernel()
    _agrees(gen, tensors, TOLERANCE)


def _volume(arch, directions=3, **options):
    """SeisSol's order-6 volume (`cases/stacked_volume_f32`), or its first
    directions."""
    case = _case("stacked_volume_f32")
    asked = {**case.OPTIONS, "amd_matrix_k4_emulate": True, **options}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        gen = Generator(case.descr_list()[:2 * directions], Context(
            arch=arch, backend="hip", fp_type=case.DTYPE,
            options=Options(**asked)))
        gen.generate()
    return case, gen


@pytest.mark.parametrize("arch", ARCHS)
def test_the_shard_route_computes_what_numpy_does(arch):
    """The volume's first direction, whose element's operand sits in shared
    memory: each lane reads another multiplication's copy."""
    case, gen = _volume(arch, directions=1, amd_matrix_k4="shard")
    text = gen.get_kernel()
    assert f"__builtin_amdgcn_{CASES[arch][0]}(" in text
    assert "stackColumns" not in text
    tensors = {}
    for outer in gen.descr_list:
        for op in outer.operations():
            for matrix in op.matrix_list():
                t = getattr(matrix, "tensor", matrix)
                if not t.is_tmp:
                    tensors[t.alias] = t
    lanes, mults = ke.launch_geometry(gen.get_launcher())
    fill = ke.Slot(5)
    operator = tensors["kDivM0"]
    mem = ke.evaluate_wave(
        text, lanes, seed=5, mults=mults, block=True, elements=mults,
        globals_only=True, wave=WAVE,
        preset={operator.name: list(operator.storage_values())})

    def array(alias, element, read):
        t = tensors[alias]
        rows, columns = (int(x) for x in t.shape)
        return np.array([[read((f"{t.name}@{element}", i + rows * j))
                          for j in range(columns)] for i in range(rows)])
    (r0, r1), depth = case.WINDOWS[0], case._K
    for element in range(mults):
        def before(alias):
            return array(alias, element, lambda key: fill.read(*key))
        want = before("Q")
        want[r0:r1] += case.OPERATORS[0][r0:r1, :depth] @ (
            before("I")[:depth] @ before("star0"))
        got = array("Q", element, lambda key: mem.get(key, fill.read(*key)))
        assert np.abs(got - want).max() < TOLERANCE * np.abs(want).max()


def test_the_chain_beside_a_split_product_is_the_compiler_s_in_either_type():
    """What follows a BF16 WMMA of gfx125x has to be an instruction the
    compiler sees (`test_nothing_meets_a_product_too_early`), a chain of
    doubles too.  RDNA's units run beside nothing, and gfx950's have no such
    chain."""
    for arch in ("gfx1250", "gfx1251"):
        for dtype in (F32, F64):
            assert select.fused_callee(16, dtype, _asks(arch, dtype)) == (
                "tensorforge::fmadpp16")
    for arch in ("gfx1150", "gfx1201", "gfx950"):
        assert select.fused_callee(16, F32, _asks(arch)) == (
            "tensorforge::fmacdpp16")


# -- the machine code --------------------------------------------------------- #

#: What has to stand between a WMMA of 16-bit terms and a vector instruction
#: that reads or writes its D, or writes its A or B: V_NOPs or vector
#: instructions that have nothing to do with it.  One more in front of another
#: such WMMA that reads the D as A or B.  From AMD's "CDNA5" instruction set
#: architecture, 7.12.1, and for gfx1251, whose instruction takes twice as
#: long, from LLVM (`GCNHazardRecognizer::checkWMMACoexecutionHazards`).
SLOTS = {"gfx1250": 4, "gfx1251": 8}


def _vgprs(text):
    """The vector registers `text` names."""
    out = set()
    for one, first, last in re.findall(r"\bv(?:(\d+)\b|\[(\d+):(\d+)\])",
                                       text):
        out.update(range(int(first or one), int(last or one) + 1))
    return out


def _too_early(isa, arch):
    """How many BF16 WMMAs a listing has, and the instructions that come too
    close behind one of them: `(WMMA, instruction, slots between)`.  Read in
    the order of the listing, inline assembly like the rest; the way back of a
    loop is not followed."""
    # A register past the first 256 stands there as its place in a bank, and
    # the register itself in a comment.
    isa = re.sub(r"\bv[\d\[\]:]+ */\* *(v[\d\[\]:]+) *\*/", r"\1", isa)
    count, found, behind = 0, [], []
    for line in isa.splitlines():
        code = line.strip()
        if re.match(r"s_(?:branch|endpgm|setpc_b64)\b", code):
            behind = []
        if not re.match(r"v_\w+", code):
            continue
        written, named = set(), _vgprs(code)
        for half in code.split("::"):
            name, *operands = re.split(r"[ ,]+", half.strip())
            for operand in operands[:2 if "swap" in name else 1]:
                written |= _vgprs(operand)
        narrow = re.match(r"v_wmma\w+_bf16\b", code)
        if narrow:
            d, a, b = map(_vgprs, re.split(r"[ ,]+", code)[1:4])
        for first, d0, inputs, slots in behind:
            need = SLOTS[arch] + bool(narrow)
            meets = (d0 & (a | b) if narrow
                     else d0 & named or inputs & written)
            if meets and slots < need:
                found.append((first, code, slots))
        behind = [(*entry, slots + 1) for *entry, slots in behind
                  if slots < SLOTS[arch]]
        if narrow:
            count += 1
            behind.append((code, d, a | b, 0))
    return count, found


@pytest.mark.toolchain
@pytest.mark.parametrize("arch", ["gfx1250", "gfx1251"])
def test_nothing_meets_a_product_too_early(arch, tmp_path):
    """SeisSol's derivative at order 4, whose products read the sums of the
    one before.  The numbers of a kernel cannot show such a place, on the host
    oracle or in AMD's emulator.  With the chain in assembly, whose operands
    nobody checks, the listing has some."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        gen = Generator(_seissol63("elastic-4-s-s1", "gpu_derivative"), Context(
            arch=arch, backend="hip", fp_type=F32,
            options=Options(lanes_per_mult=THREADS, amd_matrix_k4=True,
                            amd_matrix_k4_emulate=True)))
        gen.generate()
    src = '#include "tensorforge_device/hip.h"\n' + gen.get_kernel()
    assert "tensorforge::fmadpp16<" in src
    count, found = _too_early(machine.amd_assembly(src, arch, tmp_path, "-w"),
                              arch)
    assert count == src.count("__builtin_amdgcn_wmma_f32_16x16x32_bf16(")
    assert not found, found[:3]
    _, found = _too_early(machine.amd_assembly(src.replace(
        "tensorforge::fmadpp16<", "tensorforge::fmacdpp16<"), arch, tmp_path,
        "-w"), arch)
    assert found


@pytest.mark.toolchain
@pytest.mark.parametrize("fused,want", [("true", (32, 0, 8)),
                                        ("false", (0, 32, 8))])
@pytest.mark.parametrize("arch,run", [("gfx1201", 4), ("gfx1150", 4)])
def test_the_exchange_on_rdna(arch, run, fused, want, tmp_path):
    """Two instructions for every pair of registers and trade, a selection in
    one with its move or a masked move, and between the rows of the wave a
    lane permutation of each register."""
    isa = machine.amd_assembly(EXCHANGE % dict(T="float", run=run, fused=fused),
                               arch, tmp_path, "-w")
    assert tuple(len(re.findall(rf"^\s+{name}\b", isa, re.M)) for name in (
        "v_cndmask_b32_e64_dpp", r"v_mov_b32(?:_e32)?_dpp",
        r"v_permlanex16_b32(?:_e64)?")) == want


def _scratch(isa):
    return max(int(x) for x in re.findall(
        r"\.private_segment_fixed_size:\s*(\d+)", isa))


HELPERS = r'''
#include "tensorforge_device/hip.h"
using Vec = tensorforge::VectorT<%(kind)s, %(count)d>;
__global__ void k(Vec *o, const float *x, const tensorforge::VectorT<float, 4> *q) {
  Vec t[3];
  const float *v = &x[%(count)d * threadIdx.x];
  tensorforge::splitFloatx%(count)dBF16(t[0], t[1], t[2], %(values)s);
  for (int i = 0; i < 3; ++i) o[4 * threadIdx.x + i] = t[i];
  o[4 * threadIdx.x + 3] = tensorforge::packBF16x%(count)d%(pack)s(%(quads)s);
}
'''


@pytest.mark.toolchain
@pytest.mark.parametrize("arch,kind,count", [
    ("gfx1250", "__bf16", 16), ("gfx1201", "int16_t", 8),
    ("gfx1150", "int16_t", 16), ("gfx950", "__bf16", 8)])
def test_the_split_and_the_pack_build_for_their_target(arch, kind, count,
                                                       tmp_path):
    source = HELPERS % dict(
        kind=kind, count=count, pack="<int16_t>" if kind == "int16_t" else "",
        values=", ".join(f"v[{i}]" for i in range(count)),
        quads=", ".join(f"q[4 * threadIdx.x + {i}]"
                        for i in range(count // 4)))
    isa = machine.amd_assembly(source, arch, tmp_path, "-w")
    assert not re.search(r"^\s+s_swappc_b64", isa, re.M)
    assert _scratch(isa) == 0


@pytest.mark.toolchain
@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("route", ["transpose", "shard"])
def test_a_kernel_builds_for_its_target(route, arch, tmp_path):
    """SeisSol's order-6 volume, the ninth column padded: every issue of the
    kernel in the machine code, no call, and no spill the kernel without the
    instruction does not have.  gfx1150 leaves the ninth column to the
    multiply-adds: its instruction wants all sixteen steps of both factors in
    every lane, three terms of each, and with sixteen columns an image the
    kernel is some 150 registers past the 256 a wave has there."""
    name = CASES[arch][0]
    head = '#include "tensorforge_device/hip.h"\n'
    _, gen = _volume(arch, amd_matrix_k4=route,
                     amd_matrix_k4_pad=arch != "gfx1150")
    src = gen.get_kernel()
    isa = machine.amd_assembly(head + src, arch, tmp_path, "-w")
    issues = len(re.findall(rf"__builtin_amdgcn_{name}\(", src))
    assert issues and len(re.findall(
        rf"^\s+v_wmma_f32_16x16x{OPS[arch].k}_bf16\b", isa, re.M)) == issues
    assert not re.search(r"^\s+s_swappc_b64", isa, re.M)
    _, plain = _volume(arch, amd_matrix_k4=False, amd_matrix_k4_emulate=False)
    assert "wmma" not in plain.get_kernel()
    assert _scratch(isa) <= _scratch(machine.amd_assembly(
        head + plain.get_kernel(), arch, tmp_path, "-w"))

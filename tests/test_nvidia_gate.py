# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The NVIDIA matmul path is asked whether it can emit, not told to try.

The emitter's preconditions are a question the caller asks first,
`nvidia.supports()`, and `_is_matmul` consults it.  As `assert` statements in
the emitter they would not be a rejection but an abort: a case with a 16-wide
wave would stop generating altogether, when the generic path handles it
perfectly well.  This file checks both halves -- that the gate turns the right
cases away, and that a case it turns away still comes out of the generator.

With the path enabled, 9 of the corpus's CUDA cases take it, and the same 9
snapshots change.  No HIP snapshot moves.

The path is parked (`nvidia.ENABLED`) pending a run on real hardware: `"+f"`
versus `"=f"`/`"f"` on the accumulator is a register-allocation difference no
front end can see.  The tests below that need the emitter's output turn it on
for themselves.  A parked path whose tests skip is a path that quietly rots,
so what is checked here is the emitter, which is worth checking whether or not
it is deployed.  `test_the_switch_is_off` is the separate, one-line statement
of the deployment decision.
"""

from __future__ import annotations

import pytest

from tensorforge.backend.instructions.compute.primitives import nvidia
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

ATOM_TYPE = Datatype.F32


# --------------------------------------------------------------------------- #
# What the gate admits
# --------------------------------------------------------------------------- #

def test_a_warp_wide_dense_case_of_the_atoms_type_is_admitted():
    assert nvidia.supports(32, ATOM_TYPE, sparse=None)


@pytest.mark.parametrize("threads", [1, 2, 4, 8, 16])
def test_a_width_that_divides_the_wave_is_admitted(threads):
    """A multiplication narrower than the warp shares it with its neighbors:
    `matmul` runs one round of fragments per multiplication and wires each
    one's `B` in and its `D` out through its own shared region."""
    assert nvidia.supports(threads, ATOM_TYPE, sparse=None)


@pytest.mark.parametrize("threads", [64, 128])
def test_two_or_four_warps_are_admitted(threads):
    """A multiplication wider than the warp spreads its rows over its warps a
    block of 32 at a time, and each warp runs the instructions for its own
    (`WIDE_WARPS`)."""
    assert nvidia.supports(threads, ATOM_TYPE, sparse=None)


@pytest.mark.parametrize("threads", [3, 12, 24, 48, 96, 256])
def test_any_other_wave_width_is_turned_away(threads):
    """A width that does not divide the warp would split a multiplication
    across two of them, and so would one that is not two or four of it."""
    assert not nvidia.supports(threads, ATOM_TYPE, sparse=None)


def test_a_different_operand_type_is_turned_away():
    """`ATOM` is a TF32 instruction and nothing downstream compares the
    operand type against it, so an f64 case would emit
    `mma.sync...f32.tf32.tf32.f32` over doubles.  Quietly wrong is worse than
    loudly unsupported."""
    other = Datatype.I64
    assert not nvidia.supports(32, other, sparse=None)


def test_a_sparse_operand_is_turned_away():
    """`matmul` already declines these by returning `False`.  The gate has to
    agree, so that a sparse operand never reaches a plan naming a matrix
    arrangement it would only decline."""
    assert not nvidia.supports(32, ATOM_TYPE, sparse=lambda k, j: True)


# --------------------------------------------------------------------------- #
# A rejected case still generates
# --------------------------------------------------------------------------- #

def _generate(case, backend="cuda", arch="sm_86"):
    import importlib.util
    from pathlib import Path

    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    path = Path(__file__).parent / "cases" / case
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = Context(arch=arch, backend=backend,
                  fp_type=getattr(mod, "DTYPE", None) or Datatype.F32)
    gen = Generator(mod.descr_list(), ctx)
    gen.generate()
    return gen.get_kernel()


#: `NAME` is `gemm_56x18_x_18x18`; the snapshot goes by that.
CASE_THAT_TAKES_THE_PATH = "rectangular.py"


@pytest.fixture
def enabled(monkeypatch):
    """The emitter, independent of whether the path is deployed."""
    monkeypatch.setattr(nvidia, "ENABLED", True)


@pytest.mark.parametrize("config, kernel", [
    ("damage-nonlinearck-o4-s", "derivative"),
    ("damage-nonlinearck-o6-s", "damageCellIntegral"),
])
def test_a_sparse_a_stages_its_zeros(config, kernel):
    """SeisSol's damage operators are sparse, and a structural zero of `A` is
    no read at all (`Symbol.load`).  The staging tile still needs the zero;
    handed on as it comes it would be a store of nothing, and neither kernel
    would generate under tensor cores ("a None operand reached the
    emitter")."""
    import contextlib
    import io

    import seissol_suite as fx
    from tensorforge.common.context import Options
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator

    descrs = DescriptionReader(None, {}).read(
        fx.description("damage-nonlinearck", config, f"gpu_{kernel}"))[0]
    ctx = Context(arch="sm_80", backend="cuda", fp_type=Datatype.F32,
                  options=Options(tensor_cores=True))
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    assert nvidia.INSTRS[1].name in gen.get_kernel()


@pytest.mark.parametrize("config", ["damage-nonlinearck-o4-d",
                                    "damage-nonlinearck-o6-d"])
def test_a_deep_atom_reads_zero_past_b(config):
    """sm_90's F64 atom is sixteen deep, so the last step of a reduction can
    reach a slot of `B` past the operand's depth -- one the staging never
    fills, since nothing lies there to read.  Looking it up would be a
    KeyError; `A`'s padding makes every product there zero, so the slot reads
    zero."""
    import contextlib
    import io

    import seissol_suite as fx
    from tensorforge.common.context import Options
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator

    descrs = DescriptionReader(None, {}).read(
        fx.description("damage-nonlinearck", config, "gpu_derivative"))[0]
    ctx = Context(arch="sm_90", backend="cuda", fp_type=Datatype.F64,
                  options=Options(tensor_cores=True))
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    assert "mma.sync" in gen.get_kernel()


@pytest.mark.parametrize("config, kernel, dtype", [
    ("elastic-linearck-o6-s", "gpu_volume", Datatype.F32),
    ("elastic-linearck-o6-s", "gpu_localFluxAll", Datatype.F32),
    ("elastic-linearck-o6-d", "gpu_volume", Datatype.F64),
])
def test_an_operator_read_over_a_window_is_stored_in_fragment_order(
        config, kernel, dtype):
    """SeisSol's operators are read over windows -- `kDivM` from row one --
    and an operand read over less than its box got no order unless the caller
    passed `prepare_operands` itself.  Without one, every element copied the
    operator through the staging tile into the fragments; measured on GH200,
    that was most of what the matrix path lost against the vector FMAs
    (`localFluxAll` o6 in single 16.6 against 11.9 ns per element ordered).
    So the order is the default wherever `mma.sync` reads the operand
    (`nvidia.order_before_packing`), and no staging tile is left."""
    import contextlib
    import io

    import seissol_suite as fx
    from tensorforge.common.context import Options
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator

    descrs = DescriptionReader(None, {}).read(
        fx.description("elastic-linearck", config, kernel))[0]
    ctx = Context(arch="sm_90", backend="cuda", fp_type=dtype,
                  options=Options(tensor_cores=True))
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    source = gen.get_kernel()
    assert "mma.sync" in source
    assert "atile" not in source


def _matrix_offered(threads, depth, a_uniform, arch="sm_90", **options):
    from tensorforge.backend.instructions.compute.strategy import (
        ComputeShape, Strategy)
    from tensorforge.common.context import Options
    ctx = Context(arch=arch, backend="cuda", fp_type=Datatype.F32,
                  options=Options(tensor_cores=True, **options))
    shape = ComputeShape(threads=threads, accumulator=Datatype.F32,
                         sparse=False, explicit_simd=False, depth=depth,
                         a_uniform=a_uniform)
    return Strategy.MATRIX in nvidia.strategies(shape, ctx)


def test_a_narrow_multiplication_with_its_own_a_stays_on_the_nest():
    """Below the wave the warp runs one round per multiplication, and with an
    `A` per element each round reads the fragments its own multiplication
    staged.  That computed wrong numbers -- SeisSol's viscoelastic derivative
    at 16 lanes, `dQane(0) x E`, up to 4.6 % off on sm_90 and sm_120 -- so it
    is declined until the cause is found.  A batch-constant `A`, read once
    from the first multiplication's copy, agrees to rounding and keeps the
    path."""
    assert not _matrix_offered(16, 32, a_uniform=False)
    assert _matrix_offered(16, 32, a_uniform=True)
    assert _matrix_offered(32, 32, a_uniform=False)


def test_a_target_no_entry_is_for_is_offered_nothing():
    """sm_75 has `mma.sync`, and only the integer one: no entry of the table
    multiplies floats there.  The path offered all the same, `matmul` would
    be asked to issue an instruction that nothing names."""
    assert nvidia.instrs_for(Datatype.F32, sm=75) == ()
    assert not _matrix_offered(32, 32, a_uniform=True, arch="sm_75")
    assert _matrix_offered(32, 32, a_uniform=True, arch="sm_80")


def test_the_depth_floor_is_a_build_option():
    """`MIN_DEPTH` keeps a contraction of 9 on the nest, and that is not a
    rule: SeisSol's derivative o6 in double was twice as fast with its star
    products on DMMA (GH200, 79.3 against 40.9 ns per element) while the
    volume was 15 to 17 % slower.  So a build can lower it, and the tuner
    tries it (`Options.mma_min_depth`)."""
    assert not _matrix_offered(32, 9, a_uniform=True)
    assert _matrix_offered(32, 9, a_uniform=True, mma_min_depth=8)
    assert not _matrix_offered(32, 7, a_uniform=True, mma_min_depth=8)


def _stored_parts(config, kernel, dtype, **options):
    """The parts each prepared operand of a fixture kernel is stored in, from
    the kernel's own metadata."""
    import contextlib
    import io
    import json
    import re

    import seissol_suite as fx
    from tensorforge.common.context import Options
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator

    descrs = DescriptionReader(None, {}).read(
        fx.description("elastic-linearck", config, kernel))[0]
    ctx = Context(arch="sm_90", backend="cuda", fp_type=dtype,
                  options=Options(tensor_cores=True, **options))
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    meta = json.loads(re.search(r"tensorforge-meta: (\{.*\})",
                                gen.get_kernel()).group(1))
    return {o["alias"]: o["parts"] for o in meta["operands"] if o["ordered"]}


def test_a_presplit_operator_is_stored_as_its_tf32_halves():
    """With `mma_presplit` the fragment order asks for the two TF32 halves
    (`SplitOrder`), so the products read them as they lie instead of
    splitting every fragment after the load.  Measured on GH200 it is a
    question per kernel: the viscoelastic derivative o6 6.7 % faster, the
    volume 5.9 % and the local flux 19 % slower (the halves hold registers),
    so it is an option the tuner tries and not the default.  Double has no
    halves and keeps one part."""
    plain = _stored_parts("elastic-linearck-o6-s", "gpu_volume",
                          Datatype.F32)
    split = _stored_parts("elastic-linearck-o6-s", "gpu_volume",
                          Datatype.F32, mma_presplit=True)
    assert plain and set(plain.values()) == {1}
    assert split.keys() == plain.keys() and set(split.values()) == {2}
    double = _stored_parts("elastic-linearck-o6-d", "gpu_volume",
                           Datatype.F64, mma_presplit=True)
    assert double and set(double.values()) == {1}


def test_the_switch_is_off():
    """Not an opinion about whether it should be -- a place where the
    deployment decision is written down once, so flipping it is a diff."""
    assert nvidia.ENABLED is False, (
        "the path is live now; drop this test and re-record the CUDA "
        "snapshots, which move for 9 cases")


def test_a_case_that_takes_the_path_emits_the_instruction(enabled):
    source = _generate(CASE_THAT_TAKES_THE_PATH)
    assert nvidia.INSTRS[1].name in source, (
        "the case no longer reaches the MMA path; pick another one")


def test_the_same_case_still_generates_when_the_gate_says_no(enabled,
                                                            monkeypatch):
    monkeypatch.setattr(nvidia, "supports", lambda *a, **k: False)
    source = _generate(CASE_THAT_TAKES_THE_PATH)
    assert source, "generation produced nothing"
    assert nvidia.INSTRS[1].name not in source, "the gate was not consulted"


# --------------------------------------------------------------------------- #
# The inline asm the path emits
# --------------------------------------------------------------------------- #

def test_the_accumulator_is_one_read_write_operand(enabled):
    """`D` and `C` are the same accumulator at every call site.

    Listing it as `"=f"` under outputs and again as `"f"` under inputs states
    two unrelated operands that happen to name one C++ lvalue, and nothing
    then requires the compiler to give them the same register: it may read the
    accumulator into one and write the result into another, dropping the
    accumulation.  `"+f"` is the constraint that says read-and-write.
    """
    source = _generate(CASE_THAT_TAKES_THE_PATH)
    assert '"+f"' in source, "the accumulator is not a read-write operand"
    assert '"=f"' not in source, (
        "an output-only constraint on an operand that is also read")


def test_the_operand_numbering_survives_the_fold(enabled):
    """PTX numbers outputs and inputs in one sequence, so folding C into D
    shifts A and B down by `len(C)`.  Getting that wrong reads the wrong
    registers and still compiles."""
    import re

    source = _generate(CASE_THAT_TAKES_THE_PATH)
    m = re.search(r'"\{([%\d,]+)\}, \{([%\d,]+)\}, \{([%\d,]+)\}, '
                  r'\{([%\d,]+)\};"', source)
    assert m, "no mma operand groups found"
    d, a, b, c = (g.split(",") for g in m.groups())
    assert d == c, "D and C must name the same operands once folded"
    numbers = [int(x.lstrip("%")) for x in d + a + b]
    assert numbers == list(range(len(numbers))), (
        f"operand numbering is not contiguous from 0: {numbers}")


def test_the_matmul_emits_no_raw_statements(enabled):
    """No raw statement in the path, asserted rather than remembered.

    Every operand in this path is a value: the accessors hand back the value
    instead of a name to write into, the accumulator slots and the padding
    fragments are `declare`, the warp syncs are `barrier`, the staging store
    is `store` over a `pack`, and `mma.sync` is the matrix op (`matrix_mac`).

    A count, not a list, because the list would need re-recording on every
    unrelated change.  Zero is the only number here that means anything: one
    raw statement is a place where a pass cannot see what the code does, and
    the point is that there is no such place.
    """
    import traceback

    from tensorforge.backend.pir import build as pir_build

    seen = []
    original = pir_build.IRBuilder.__call__

    def call(self, code, *args, **kwargs):
        frame = next((f for f in reversed(traceback.extract_stack())
                      if f.filename.endswith('primitives/nvidia.py')), None)
        if frame is not None:
            seen.append(f'nvidia.py:{frame.lineno}: {code.strip()[:60]}')
        return original(self, code, *args, **kwargs)

    pir_build.IRBuilder.__call__ = call
    try:
        _generate(CASE_THAT_TAKES_THE_PATH)
    finally:
        pir_build.IRBuilder.__call__ = original

    assert not seen, "raw statements left in the MMA path:\n" + "\n".join(seen)


def test_the_matmul_emits_no_raw_index_expressions(enabled):
    """The addresses are operations, not text.

    The addresses in this path are `threadIdx.x` and constants.  Text is
    where an address stops being analysable: `cse` cannot merge two identical
    `rawexpr` nodes because they are not pure, the bank census would have to
    parse the generated source to answer a question the IR can answer
    directly, and a pass wanting to reason about the access pattern would have
    nothing to reason over.

    A count, not a list, for the same reason as the statement test beside it.
    """
    import traceback

    from tensorforge.backend.pir import build as pir_build

    seen = []
    original = pir_build.IRBuilder.rawexpr

    def rawexpr(self, text, *args, **kwargs):
        frame = next((f for f in reversed(traceback.extract_stack())
                      if f.filename.endswith('primitives/nvidia.py')), None)
        if frame is not None:
            seen.append(f'nvidia.py:{frame.lineno}: {text.strip()[:60]}')
        return original(self, text, *args, **kwargs)

    pir_build.IRBuilder.rawexpr = rawexpr
    try:
        _generate(CASE_THAT_TAKES_THE_PATH)
    finally:
        pir_build.IRBuilder.rawexpr = original

    assert not seen, "raw index expressions left:\n" + "\n".join(seen)


def test_the_repeated_thread_reads_collapse(enabled):
    """What operations buy beyond the opacity count.

    Every one of those addresses starts with `threadIdx.x`, and a `rawexpr`
    naming it is opaque and impure, so each would be its own read.  As
    operations they are one value.
    """
    source = _generate(CASE_THAT_TAKES_THE_PATH)
    assert source.count('threadIdx.x') < 300, (
        f"{source.count('threadIdx.x')} thread-index reads; they are supposed "
        f"to be hash-consed")


# -- which instruction, and why that one ----------------------------------- #

def test_the_ranking_reproduces_the_indices_it_replaced():
    """The entry is picked by one function, `instr_for`, rather than by an
    index kept by hand at each call site.  A size computed for one entry and
    an issue of another is a buffer nobody fills; the point of one function
    is that they cannot differ."""
    assert nvidia.instr_for(Datatype.F32, 9, 56, 56, sm=80) is nvidia.INSTRS[1]
    assert nvidia.instr_for(Datatype.F64, 9, 56, 56, sm=80) is nvidia.INSTRS[2]


def test_the_i8_entries_are_not_candidates():
    """`generate`'s I8 branch is a `pass`, so an I8 entry would be selected
    and then emit nothing.

    Asked at the widest capability in the table rather than at the baseline:
    the baseline is a floor that excludes, so `instrs_for` returns nothing
    there and the loop below would pass by never running -- which is the
    trivially-true property `tools/mutation_check.py` exists to catch.
    """
    for dtype in (Datatype.F32, Datatype.F64):
        candidates = nvidia.instrs_for(dtype, sm=90)
        assert candidates, dtype
        for op in candidates:
            assert op.mode in nvidia.EMITTED_MODES


def test_the_baseline_excludes_rather_than_guesses():
    """The floor for a caller with no target, and it is set to exclude.

    `sm_of` reads the target's compute capability off the context, and
    `matmul`, `strategies` and `prepared_order` all pass it, so what is left
    for the baseline is the case where there is no context at all.

    75 rather than 80 for that case, because a floor should refuse.  Every F32
    entry in the table is sm_80, so a caller with no target selects nothing
    and falls through to the generic nest, instead of being handed sm_80 PTX
    for a target that may not run it.
    """
    assert nvidia.BASELINE_SM == 75
    assert nvidia.instrs_for(Datatype.F32) == ()
    assert nvidia.instrs_for(Datatype.F64) == ()


def test_the_context_is_what_brings_an_entry_into_reach():
    """`sm_of` is the plumbing, and this is what it buys.

    The SM_90 F64 entries are wider in both m and k, so a ranking prefers them
    -- and without the context they would be unreachable on every target,
    sm_120 included.
    """
    wide = [op for op in nvidia.INSTRS if op.d is Datatype.F64 and op.sm > 80]
    assert wide, 'the table carries SM_90 F64 entries'

    assert not set(wide) & set(nvidia.instrs_for(Datatype.F64, sm=80))
    assert set(wide) & set(nvidia.instrs_for(Datatype.F64, sm=90))
    assert nvidia.instr_for(Datatype.F64, 9, 56, 56, sm=90) in wide

    ctx = Context(arch='sm_120', backend='cuda', fp_type=Datatype.F32)
    assert nvidia.sm_of(ctx) == 120
    assert nvidia.instr_for(Datatype.F64, 9, 56, 56,
                            sm=nvidia.sm_of(ctx)) in wide


def test_an_unreadable_target_falls_to_the_floor():
    """A model this cannot parse yields the floor, not a guess.

    The failure mode it forecloses: crediting an unrecognized target with
    instructions it may not have.  `None` reaches here from the tests that
    call `strategies` without a context.
    """
    assert nvidia.sm_of(None) == nvidia.BASELINE_SM

    class _NoModel:
        @property
        def target(self):
            raise AttributeError
    assert nvidia.sm_of(_NoModel()) == nvidia.BASELINE_SM


@pytest.mark.parametrize(
    "atom", [op for op in nvidia.INSTRS if op.mode in nvidia.EMITTED_MODES],
    ids=lambda op: op.name.split('.aligned.')[1])
def test_the_accumulator_epilogue_lands_every_slot_exactly_once(atom):
    """The epilogue's store and its read-back have to be inverses.

    They are written apart -- 32 lanes each store `cregs` registers into a
    shared tile, a barrier, then each lane reads a row of it back -- so nothing
    in the source makes them agree.  What has to hold is that the stores land
    on the `m x n` tile exactly once and that the read-back names the same
    cells; a store that misses one leaves the caller's previous value there,
    and a store that leaves the tile corrupts whatever follows it.

    Nothing else would catch a slip here.  An `m8n8k4.f64` epilogue that
    stored one of its two slots at `2 * t + 64` in a tile of 64 elements and
    never stored the other would be out of bounds and short by half, and the
    only symptom anywhere would be NaN out of a device run with the deployment
    switch flipped.
    """
    threads = 32
    cregs = (atom.m * atom.n) // threads
    slots = nvidia.accumulator_slots(atom)

    assert len(slots) == cregs, (
        f"{len(slots)} slots for {cregs} accumulator registers")
    assert sorted(s for s, _ in slots) == list(range(cregs)), (
        "the slots have to be the operand list's own indices")

    written = {}
    for lane in range(threads):
        for slot, off in slots:
            idx = 2 * lane + off
            assert 0 <= idx < cregs * threads, (
                f"lane {lane} slot {slot} writes {idx} into a tile of "
                f"{cregs * threads}")
            assert idx not in written, (
                f"lane {lane} slot {slot} overwrites {written[idx]} at {idx}")
            written[idx] = (lane, slot)

    # The read-back: `(t % m) * n + jj`, guarded to the lanes of one m-tile.
    read = {(lane % atom.m) * atom.n + jj
            for lane in range(threads) for jj in range(atom.n)}
    assert read == set(written), (
        "the epilogue reads cells the stores never wrote, or the other way "
        f"round: {sorted(read ^ set(written))[:8]}")


def test_every_entry_states_the_capability_it_needs():
    """On the entry itself, which a selection can read, not in a comment."""
    for op in nvidia.INSTRS:
        assert op.sm in (75, 80, 90), op.name

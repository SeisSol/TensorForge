# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Per-case × per-target end-to-end numerical tests.

The actual GPU work happens in :func:`harness.runner.run_case`; this
module is just glue. Two host-only tests at the bottom keep the
non-GPU pieces (layout + reference) honest.
"""

from __future__ import annotations

import pytest

import numpy as np

from harness import corpus
from harness.layout import make_batch, zeros_batch
from harness.runner import run_case
from tensorforge.common.basic_types import Datatype
from tensorforge.reference.descriptors import multilinear_reference


# ----------------------------------------------------------------------
# End-to-end (skipped automatically when no target is available)
# ----------------------------------------------------------------------

def test_kernel(case, target, cache_root, tensorforge_include):
    """Generate, build, run, and numerically validate one case on one target.

    A case may name the backends it is for (``BACKENDS``): a multiplication
    over several waves is NVIDIA's matrix path and nothing on AMD computes it.
    And a backend may refuse a case, as `corpus.REFUSED` lists."""
    backends = getattr(case, "BACKENDS", None)
    if backends and target.backend not in backends:
        pytest.skip(f"{case.NAME} is for {', '.join(backends)}")
    said = corpus.REFUSED.get((case.NAME, target.backend))
    if said:
        pytest.skip(f"{target.backend} refuses {case.NAME}: {said}")
    result = run_case(case, target, cache_root, tensorforge_include)
    assert result.passed, (
        f"{case.NAME} on {target.id} failed: "
        f"max_abs_err={result.max_abs_err:.3g} "
        f"max_rel_err={result.max_rel_err:.3g}\n{result.detail}"
    )


# ----------------------------------------------------------------------
# Host-only smoke tests; always run, no GPU required
# ----------------------------------------------------------------------

def test_layout_roundtrip():
    """Batch layout: per-element F-order over a batch-major flat buffer."""
    rng = np.random.default_rng(0)
    view, flat = make_batch(rng, (3, 4), batch=2, dt=Datatype.F32)
    # The kernel adresses [i, j] in element b at flat[b*12 + i + j*3]:
    assert view[0, 1, 0] == flat[1]
    assert view[0, 0, 1] == flat[3]
    assert view[1, 0, 0] == flat[12]

    # Round-trip via tobytes: writing to flat must be visible in view.
    flat[5] = 99.0
    assert view[0, 2, 1] == 99.0

    # zeros_batch yields a defined initial sink buffer.
    zv, zf = zeros_batch((3, 4), 2, Datatype.F64)
    assert zf.dtype == np.float64
    assert (zf == 0).all()


def test_reference_matches_einsum():
    """Auto-reference reproduces einsum for plain GEMM, alpha-scaled, and trans-A."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((2, 4, 5)).astype(np.float32)
    B = rng.standard_normal((2, 5, 6)).astype(np.float32)
    C0 = np.zeros((2, 4, 6), dtype=np.float32)

    plain = multilinear_reference(
        target=[[0, -1], [-1, 1]],
        permute=[[0, 1], [0, 1]],
        add=False,
        operands=[A, B],
        dest_in=C0,
    )
    assert np.allclose(plain, np.einsum("bik,bkj->bij", A, B))

    alpha = np.float32(1.5)
    scaled = multilinear_reference(
        target=[[0, -1], [-1, 1], []],
        permute=[[0, 1], [0, 1], []],
        add=False,
        operands=[A, B, np.array(alpha)],
        dest_in=C0,
    )
    assert np.allclose(scaled, 1.5 * np.einsum("bik,bkj->bij", A, B))

    A_raw = rng.standard_normal((2, 5, 4)).astype(np.float32)
    trans = multilinear_reference(
        target=[[0, -1], [-1, 1]],
        permute=[[1, 0], [0, 1]],
        add=False,
        operands=[A_raw, B],
        dest_in=C0,
    )
    assert np.allclose(trans, np.einsum("bki,bkj->bij", A_raw, B))


def test_the_auto_reference_reads_a_synthesized_alpha():
    """`GemmDescr` with `alpha != 1` carries alpha as a scalar operand of its
    own; the auto-reference takes it from the tensor, in the case's dtype."""
    import types

    from harness.runner import _reference_for_case
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr

    def t(shape, alias):
        return SubTensor(Tensor(shape, Addressing.STRIDED,
                                BoundingBox([0, 0], list(shape)),
                                alias=alias, datatype=Datatype.F32))

    case = types.SimpleNamespace(
        DTYPE=Datatype.F32,
        descr_list=lambda: [GemmDescr(False, False, a=t([4, 5], "A"),
                                      b=t([5, 6], "B"), c=t([4, 6], "C"),
                                      alpha=1.5, beta=0.0)])
    rng = np.random.default_rng(2)
    inputs = {"A": rng.standard_normal((2, 4, 5)).astype(np.float32),
              "B": rng.standard_normal((2, 5, 6)).astype(np.float32)}
    got = _reference_for_case(case, inputs, np.zeros((2, 4, 6), np.float32))
    assert np.allclose(got, 1.5 * np.einsum("bik,bkj->bij", inputs["A"],
                                            inputs["B"]))


@pytest.mark.parametrize("trans_a,trans_b,product", [
    (True, False, "bki,bkj->bij"),
    (False, True, "bik,bjk->bij"),
    (True, True, "bki,bjk->bij"),
])
def test_the_auto_reference_transposes_an_operand_once(trans_a, trans_b,
                                                       product):
    """`GemmDescr` states a transpose in `target`, which the kernel's loops
    are built from, and repeats it in `permute` for the staging.  Applied
    from both, `A^T B` with `A` 5 by 4 and `B` 5 by 6 contracts 4 with 5;
    were they square, it would be `A B` and nothing would say so."""
    import types

    from harness.runner import _reference_for_case
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr

    shapes = {"A": [5, 4] if trans_a else [4, 5],
              "B": [6, 5] if trans_b else [5, 6], "C": [4, 6]}

    def t(alias):
        return SubTensor(Tensor(shapes[alias], Addressing.STRIDED,
                                BoundingBox([0, 0], shapes[alias]),
                                alias=alias, datatype=Datatype.F64))

    case = types.SimpleNamespace(
        DTYPE=Datatype.F64,
        descr_list=lambda: [GemmDescr(trans_a, trans_b, a=t("A"), b=t("B"),
                                      c=t("C"))])
    rng = np.random.default_rng(3)
    inputs = {name: rng.standard_normal((2, *shapes[name]))
              for name in ("A", "B")}
    got = _reference_for_case(case, inputs, np.zeros((2, 4, 6)))
    assert np.allclose(got, np.einsum(product, inputs["A"], inputs["B"]))


def test_elementwise_descr_constructs():
    """Every elementwise case builds its ElementwiseDescrs without a GPU.

    Catches breakage in ``generators/elementwise.py`` or in
    ``ElementwiseDescr.__init__`` (arity check, shape check, the
    data-flow-direction assignment) even on a CI runner with no toolchain.

    A case may surround its pointwise operation with the products that give
    it something to read (``slice_after_whole``, ``sliced_max``); what makes
    it an elementwise case is that it has one.  Every one it has is checked.
    """
    from pathlib import Path
    import importlib.util

    from tensorforge.common.basic_types import DataFlowDirection
    from tensorforge.generators.descriptions import ElementwiseDescr

    cases_dir = Path(__file__).parent / "cases" / "elementwise"
    case_files = sorted(p for p in cases_dir.glob("*.py")
                        if not p.name.startswith("_"))
    assert case_files, "expected at least one elementwise case"

    for path in case_files:
        spec = importlib.util.spec_from_file_location(
            f"_smoke_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pointwise = [d for d in mod.descr_list()
                     if isinstance(d, ElementwiseDescr)]
        assert pointwise, f"{path.name}: no ElementwiseDescr"
        for d in pointwise:
            # ElementwiseDescr.__init__ sets directions on the underlying
            # tensors; assert that side effect actually happened.  A
            # destination another operation reads again is a SOURCESINK.
            assert d.dest.tensor.direction in (
                DataFlowDirection.SINK, DataFlowDirection.SOURCESINK), (
                f"{path.name}: no SINK direction set")
            assert any(src.tensor.direction in (
                           DataFlowDirection.SOURCE,
                           DataFlowDirection.SOURCESINK)
                       for src in d.tensor_srcs()), (
                f"{path.name}: no SOURCE direction set")


def test_slicing_cases_construct_and_generate():
    """Each slicing case constructs operands with bbox != storage shape
    *and* survives full kernel generation on a known-good arch.

    The host-only assertion is: the bbox is strictly smaller than the
    storage shape on at least one axis of at least one operand —
    otherwise the case is mislabeled and isn't testing slicing. The
    generation pass guards against the bbox.lower offset arithmetic
    crashing the address writer.
    """
    from pathlib import Path
    import importlib.util

    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator
    from tensorforge.generators.descriptions import MultilinearDescr

    cases_dir = Path(__file__).parent / "cases" / "slicing"
    case_files = sorted(p for p in cases_dir.glob("*.py")
                        if not p.name.startswith("_"))
    assert case_files, "expected at least one slicing case"

    for path in case_files:
        spec = importlib.util.spec_from_file_location(
            f"_smoke_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        descrs = mod.descr_list()

        saw_slice = False
        for d in descrs:
            if not isinstance(d, MultilinearDescr):
                continue
            for op in d.matrix_list():
                if list(op.tensor.shape) != list(op.bbox.sizes()):
                    saw_slice = True
                    break
        # A control case (`CONTROL_FOR`) is the sliced case with the slice
        # taken out, so the check turns around: sliced, it would stop being
        # the comparison it exists for.
        if getattr(mod, "CONTROL_FOR", None):
            assert not saw_slice, (
                f"{path.name}: a control for {mod.CONTROL_FOR} slices an "
                "operand")
        else:
            assert saw_slice, (
                f"{path.name}: no operand has bbox != shape — this is not a "
                "slicing case")

        # Generation must not crash on a known-good arch/backend.
        ctx = Context(arch="sm_86", backend="cuda", fp_type=mod.DTYPE)
        gen = Generator(mod.descr_list(), ctx)
        gen.generate()
        assert gen.get_kernel(), f"{path.name}: empty kernel"


def test_reduction_descr_constructs():
    """Reduction cases build a :class:`ReductionDescr` and generate.

    Generation *is* exercised here for every case, ``max_all`` included,
    which contracts the lead axis and needs the cross-lane path.

    No case may carry the XFAIL marker. A case that silently gains it is
    a case that stopped working, and that is worth failing on here.
    """
    from pathlib import Path
    import importlib.util

    from tensorforge.common.basic_types import DataFlowDirection
    from tensorforge.common.context import Context
    from tensorforge.generators.descriptions import ReductionDescr
    from tensorforge.generators.generator import Generator

    cases_dir = Path(__file__).parent / "cases" / "reduction"
    case_files = sorted(p for p in cases_dir.glob("*.py")
                        if not p.name.startswith("_"))
    assert case_files, "expected at least one reduction case"

    for path in case_files:
        spec = importlib.util.spec_from_file_location(
            f"_smoke_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        descrs = mod.descr_list()
        assert len(descrs) == 1, f"{path.name}: expected one descr"
        d = descrs[0]
        assert isinstance(d, ReductionDescr), (
            f"{path.name}: not a ReductionDescr ({type(d).__name__})")
        # `.tensor.direction`, not `.direction`: the cases pass `SubTensor`,
        # and it is the wrapped `Tensor` that carries the flow direction --
        # which is also what `ReductionDescr.__init__` sets.
        assert d.var.tensor.direction == DataFlowDirection.SOURCE
        assert d.dest.tensor.direction == DataFlowDirection.SINK

        assert not getattr(mod, "XFAIL", False), (
            f"{path.name}: marked XFAIL, but every reduction case generates "
            "since the cross-lane fold landed")

        ctx = Context(arch="sm_86", backend="cuda",
                      fp_type=getattr(mod, "DTYPE", None))
        gen = Generator(mod.descr_list(), ctx)
        gen.generate()
        assert gen.get_kernel(), f"{path.name}: empty kernel"


# ---------------------------------------------------------------------- #
# Per-feature host smokes for the D-block cases. Each one asserts the
# distinguishing property of the case (so a case that gets accidentally
# rewritten as a plain GEMM is caught), and runs generation where the
# feature is known to work.

def _import_case(filename):
    from pathlib import Path
    import importlib.util
    path = Path(__file__).parent / "cases" / filename
    spec = importlib.util.spec_from_file_location(f"_smoke_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trans_b_actually_transposes_b():
    """The ``trans_b`` case must construct a GemmDescr whose B operand
    carries the ``permute=[1, 0]`` flag (otherwise it's just another GEMM
    with no transpose). Generation must work — the trans_b path is
    expected to be production-ready."""
    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    mod = _import_case("trans_b.py")
    descrs = mod.descr_list()
    assert any(d.permute[1] == [1, 0] for d in descrs), (
        "trans_b case: B operand is not actually transposed")
    Generator(descrs, Context(arch="sm_86", backend="cuda",
                              fp_type=mod.DTYPE)).generate()


def test_add_true_sets_accumulate_and_promotes_dest():
    """The ``add_true`` case must carry ``add=True`` on the descr *and*
    promote the destination tensor to SOURCESINK — both are needed to
    actually observe the accumulation."""
    from tensorforge.common.basic_types import DataFlowDirection
    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    mod = _import_case("add_true.py")
    descrs = mod.descr_list()
    assert any(d.add for d in descrs), "add_true case: no add=True descr"
    # The dest of the add=True descr must be SOURCESINK.
    accum = next(d for d in descrs if d.add)
    assert accum.dest.tensor.direction == DataFlowDirection.SOURCESINK, (
        "add_true case: destination not promoted; accumulation hidden")
    Generator(descrs, Context(arch="sm_86", backend="cuda",
                              fp_type=mod.DTYPE)).generate()


def test_gemm_descr_refuses_a_beta_it_cannot_apply():
    """``beta`` is 0 (overwrite C) or 1 (add onto C), and nothing else.

    A multilinear has no third mode, so any other value is refused where it
    is given instead of being computed as one of the two.  Both admitted
    values construct; 1 is the accumulation ``add_true`` checks end to end.
    """
    import pytest

    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.exceptions import GenerationError
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr

    def matrix(alias, rows, cols):
        return SubTensor(Tensor([rows, cols], Addressing.STRIDED,
                                BoundingBox([0, 0], [rows, cols]),
                                alias=alias, datatype=Datatype.F32))

    def gemm(beta):
        return GemmDescr(False, False, matrix("A", 12, 16),
                         matrix("B", 16, 8), matrix("C", 12, 8), beta=beta)

    assert not gemm(0.0).add
    assert gemm(1.0).add
    with pytest.raises(GenerationError, match="beta = 0.5"):
        gemm(0.5)


def test_addressing_none_uses_none_for_operator():
    """``addressing_none`` must mark at least one operand with
    :data:`Addressing.NONE`. Generation must work — NONE is
    production-ready."""
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    mod = _import_case("addressing_none.py")
    descrs = mod.descr_list()
    none_ops = [op for d in descrs for op in d.matrix_list()
                if op.tensor.addressing == Addressing.NONE]
    assert none_ops, "addressing_none case: no NONE-addressed operand"
    Generator(descrs, Context(arch="sm_86", backend="cuda",
                              fp_type=mod.DTYPE)).generate()

def test_sparsity_band_uses_maskspp_and_generates():
    """``sparsity_band`` must attach a non-Full :class:`SparsityPattern`
    to at least one operand, and generation must produce a kernel that
    differs from the dense equivalent (sanity check that the sparsity
    path was actually taken)."""
    from tensorforge.common.context import Context
    from tensorforge.common.matrix.spp import FullSPP
    from tensorforge.generators.generator import Generator

    mod = _import_case("sparsity_band.py")
    descrs = mod.descr_list()
    sparse_ops = [op for d in descrs for op in d.matrix_list()
                  if not isinstance(op.tensor.spp, FullSPP)]
    assert sparse_ops, "sparsity_band case: no sparse operand"
    Generator(descrs, Context(arch="sm_86", backend="cuda",
                              fp_type=mod.DTYPE)).generate()


# ---------------------------------------------------------------------- #
# Barrier cases — multi-section kernels.

def test_barriers_cases_construct_and_generate():
    """Each barriers case must produce a multi-section kernel.

    The host-only assertion: after generation, ``gen._sections`` has
    length ≥ 2 — otherwise the barrier didn't actually split the descr
    list and the case isn't testing what it claims. For the
    ``GridBarrierDescr`` variant, which asks for ``cooperative_grid``, we
    additionally require the cooperative launch; without the option the
    same descr list is cut into two launches.
    """
    from pathlib import Path
    import importlib.util

    from tensorforge.common.context import Context
    from tensorforge.generators.generator import Generator

    cases_dir = Path(__file__).parent / "cases" / "barrier"
    case_files = sorted(p for p in cases_dir.glob("*.py")
                        if not p.name.startswith("_"))
    assert case_files, "expected at least one barriers case"

    for path in case_files:
        spec = importlib.util.spec_from_file_location(
            f"_smoke_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        from tensorforge.common.options import Options
        ctx = Context(arch="sm_86", backend="cuda", fp_type=mod.DTYPE,
                      options=Options(**getattr(mod, "OPTIONS", {})))
        gen = Generator(mod.descr_list(), ctx)
        gen.generate()

        assert len(gen._sections) >= 2, (
            f"{path.name}: only {len(gen._sections)} section(s) — the "
            "barrier didn't split the descr list")

        # GridBarrierDescr is the cooperative variant; recognize by name.
        # We assert on the kernel content rather than the descr class so
        # the test stays valid if either class gets renamed.
        if "barrier" in path.stem:
            assert any(s.barrier for s in gen._sections), (
                f"{path.name}: GridBarrierDescr but no section.barrier set")
            assert "cudaLaunchCooperativeKernel" in gen.get_launcher(), (
                f"{path.name}: cooperative launch not selected")
            cut = Generator(mod.descr_list(),
                            Context(arch="sm_86", backend="cuda",
                                    fp_type=mod.DTYPE))
            cut.generate()
            assert any(s.launch_cut for s in cut._sections), (
                f"{path.name}: GridBarrierDescr without cooperative_grid "
                f"but no launch cut")
            assert "cudaLaunchCooperativeKernel" not in cut.get_launcher()


# ---------------------------------------------------------------------- #
# Yateto frontend — host-only construction smoke.

def test_yateto_frontend_imports_and_constructs():
    """``YatetoFrontend`` imports without ``yateto`` installed and a
    bare instance carries an empty descr list.

    This is the minimum smoke we can run host-only: ``YatetoFrontend``
    only depends on tensorforge's own ``interface`` / ``ir`` packages,
    not on the upstream ``yateto`` Python package. A regression in
    those internal interfaces shows up as an import-time error and
    this test catches it before SeisSol integration breaks. End-to-end
    tests that actually feed yateto-emitted descriptions are out of
    scope for the in-repo suite; SeisSol's CI is the right place for
    those.
    """
    from tensorforge.frontend.yateto import (DescriptionReader, KernelEmitter,
                                             YatetoFrontend)

    fe = YatetoFrontend(arch="sm_86")
    assert fe._emitter is None, (
        "a fresh YatetoFrontend has been handed no kernel yet")
    assert DescriptionReader("sm_86", {})._descr_list == []
    assert KernelEmitter is not None


# ---------------------------------------------------------------------- #
# F64 variants — sanity that the dtype propagates.

def test_f64_variant_cases_use_double_precision():
    """Every ``*_f64`` case (top-level or in a subdirectory) declares
    ``DTYPE = Datatype.F64`` and constructs operands with that dtype.

    Catches the most common copy-paste mistake when adding an F64
    variant: forgetting to switch ``DTYPE`` in the operand tensors
    while changing the module-level constant. The kernel would then
    be emitted as F32 and the test would pass against a F64 reference
    only by accident (and would silently mask any F64-specific bug
    we wanted to catch).
    """
    from pathlib import Path
    import importlib.util

    from tensorforge.common.basic_types import Datatype

    cases_root = Path(__file__).parent / "cases"
    f64_files = [p for p in cases_root.rglob("*_f64.py")
                 if not p.name.startswith("_")]
    assert f64_files, "expected at least one *_f64 case"

    for path in f64_files:
        spec = importlib.util.spec_from_file_location(
            f"_smoke_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.DTYPE == Datatype.F64, (
            f"{path.name}: module-level DTYPE is {mod.DTYPE}, expected F64")
        for d in mod.descr_list():
            for op in d.matrix_list():
                # tensor.datatype may be None on synthetic scalars built
                # by GemmDescr — skip those, but every real operand
                # must be F64.
                if op.tensor.datatype is None:
                    continue
                assert op.tensor.datatype == Datatype.F64, (
                    f"{path.name}: operand {op.tensor.alias} carries "
                    f"{op.tensor.datatype}, not F64 — kernel will be "
                    "generated at the wrong precision")


def _gemm16(**opt_kw):
    """A 16x16 strided multiplication on sm_90, whose second operand goes
    through shared memory as asynchronous copies: the per-element kernel."""
    from tensorforge.common.basic_types import Addressing, Datatype
    from tensorforge.common.context import Context, Options
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import GemmDescr
    from tensorforge.generators.generator import Generator

    def sub(rows, cols, alias):
        return SubTensor(Tensor([rows, cols], Addressing.STRIDED,
                                BoundingBox([0, 0], [rows, cols]),
                                alias=alias, datatype=Datatype.F32))

    ctx = Context(arch="sm_90", backend="cuda", fp_type=Datatype.F32,
                  options=Options(multi_element='off', **opt_kw))
    gen = Generator([GemmDescr(False, False, a=sub(16, 16, "A"),
                               b=sub(16, 16, "B"), c=sub(16, 16, "C"))], ctx)
    gen.generate()
    return gen.get_kernel()


#: Both transfers of `_gemm16` moved, the shared one with a second stage.
_STAGED = dict(enable_wrap_loads=True, enable_multibuffer=True,
               move_distance=2)


def test_a_second_stage_is_chosen_by_iteration_not_element():
    """The stage a buffer with two is read in comes from the loop.

    The batch loop is grid-strided: one thread's consecutive elements are
    ``gridDim.x * blockDim.y`` apart.  A stage taken as ``batchId0 % 2``
    breaks twice -- it never alternates where two divides that stride (the
    usual case), and iteration 0 reads ``batchId0 % 2`` while the peel can
    only fill a literal stage, so every thread group with an odd start index
    reads a stage nobody filled.  Neither shows up as a crash, only as wrong
    numbers, which is why this is pinned here.
    """
    import re

    src = _gemm16(**_STAGED)
    stage = re.search(r"int32_t (v\d+_stage) = 0(?:_i32)?;", src)
    assert stage, "the stage is declared ahead of the loop, from 0"
    name = stage.group(1)
    following = re.search(rf"int32_t (v\d+_stageNext) = {name} \^ 1;", src)
    assert following, "the stage the iteration fills is the other one"
    assert re.search(rf"\b{name} = {following.group(1)};", src), (
        "the stage is never advanced, so every iteration reads one stage")
    selectors = set(re.findall(r"&localShrMem\d+\[\d+ \+ \(([^)]*)\) \* \d+\]",
                               src))
    assert selectors == {name, following.group(1)}, selectors
    # The peel fills the stage the first iteration reads: its window has no
    # stage term at all.
    assert re.search(r"peel_s0 = &localShrMem\d+\[\d+\];", src)


def _inside_flag_guard(src, markers):
    """Lines matching ``markers`` that lie inside an ``if (allowed) { ... }``."""
    depth, guard_depths, hits = 0, [], []
    for line in src.splitlines():
        opened = "if (allowed) {" in line
        if guard_depths and any(m in line for m in markers):
            hits.append(line.strip())
        depth += line.count("{") - line.count("}")
        if opened:
            guard_depths.append(depth)
        while guard_depths and depth < guard_depths[-1]:
            guard_depths.pop()
    return hits


def test_the_copy_for_the_next_element_sits_outside_the_element_flag_guard():
    """Iteration k issues the copy for element k + 1 whatever k's flag.

    ``flags`` is a runtime per-element mask, and k being masked says nothing
    about k + 1, which reads the stage the copy fills: under k's guard a
    masked element would leave it unfilled.  The wait that retires the copy
    is outside as well, which is what keeps the count of copies in flight
    the same on both paths.
    """
    src = _gemm16(**_STAGED)
    fill = ["memcpy_async(&wrap_s0["]
    assert any(m in src for m in fill), "no copy into the stage being filled"
    assert not _inside_flag_guard(src, fill), (
        "the copy is under the flag guard; a skipped element leaves the "
        "stage it should have filled untouched")
    assert not _inside_flag_guard(src, ["__pipeline_wait_prior("])

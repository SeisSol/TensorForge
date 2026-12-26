# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The measurement driver still agrees with the generator.

The failure this is here for has a shape: a driver builds its call site from
its own idea of the launcher's parameter list, the launcher's parameter list
changes, and the driver keeps emitting -- it only stops at the compiler, on
whichever machine has the toolchain, in a message about argument count that
names neither the generator nor the driver. `driver_emit` and `driver_bench`
share `launcher_call_expr` for exactly this reason, and what follows checks
that the shared answer is the right one across the corpus rather than that the
two agree with each other.

Host-only: generation and text, no compiler.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
from pathlib import Path

import pytest

from harness import UNSUPPORTED, driver_bench, driver_emit, runner
from harness.driver_emit import collect_operands, launcher_call_expr
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators import elementwise as ew
from tensorforge.generators.generator import Generator

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"

#: One arch per backend; the launcher signature does not vary with the arch,
#: and sweeping architectures here would buy repetitions rather than coverage.
BACKENDS = (("cuda", "sm_80"), ("hip", "gfx90a"), ("acpp", "pvc"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"db_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def _generate(mod, backend, arch):
    with contextlib.redirect_stdout(io.StringIO()):
        return runner._generate(mod, arch, backend)


def _split_top_level(text: str):
    """Comma-separated items, ignoring commas inside brackets.

    `static_cast<float>(2.0f)` and `dim3(a, b, c)` both appear in these lists,
    so a plain `split(",")` reports an argument count that is wrong in exactly
    the cases where the count is interesting.
    """
    items, depth, current = [], 0, ""
    for ch in text:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        if ch == "," and depth == 0:
            items.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        items.append(current.strip())
    return items


def _prototype_params(header: str):
    """The launcher's parameters.  The header states the launch as well
    (`launch_info_*`, `launch_config_*`), so the prototype is found by name
    rather than taken to be the whole header."""
    line = next(ln for ln in header.splitlines()
                if ln.startswith("void launcher_"))
    inner = line[line.index("(") + 1:line.rindex(")")]
    return _split_top_level(inner)


# ----------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("backend,arch", BACKENDS,
                         ids=[b for b, _ in BACKENDS])
def test_the_drivers_fit_the_kernel_of_a_case(any_case, backend, arch):
    """Three questions of one build, which is most of the work.

    The call has as many arguments as the launcher has parameters: the check
    the compiler would eventually make, made here instead. Asked of every
    case, because the parameter list is not one list: a `NONE`-addressed
    operand drops its `extraOffset`, a scalar collapses to a literal, a
    barrier raises the section count and with it the number of `numElements`
    and `flags` parameters. A case exercising only the common shape would
    pass while any of those drifted.

    A case that writes several tensors says which one it means. Its
    `reference()` returns one array and receives one `dest_in`, so the
    snapshot handed to it and the buffer read back afterwards have to be the
    same operand. Chosen independently -- the input preparation taking the
    last sink, the comparison the first -- they would agree only as long as
    every case had exactly one, and a case with two would report a kernel bug
    that is not there.

    The workload has its entry points. The driver holds function pointers and
    never sees a launcher signature: a workload that emitted a body but no
    entry point links, runs, and measures the wrong thing -- there is no
    symbol clash to catch it.
    """
    try:
        gen = _generate(any_case, backend, arch)
    except UNSUPPORTED as refusal:              # `test_corpus.py` lists them.
        pytest.skip(f"{backend} does not take the case: {refusal}")
    operands = collect_operands(gen)

    params = _prototype_params(gen.get_header())
    args = _split_top_level(launcher_call_expr(gen, operands)
                            .split("(", 1)[1].rsplit(")", 1)[0])
    assert len(params) == len(args), (params, args)

    sinks = [op.alias or op.kernel_name for op in operands if op.is_sink]
    output = getattr(any_case, "OUTPUT", None)
    assert sinks, "a case has to write something"
    if output is not None or len(sinks) > 1:
        assert output in sinks, (
            f"writes {sinks}; set OUTPUT to the one reference() returns")

    try:
        tu = driver_bench.emit_workload_tu(gen, backend, any_case.NAME, "")
    except NotImplementedError:
        return              # An operand it does not lay out, as it then says.
    tag = driver_bench.slug(any_case.NAME)
    for entry in ("setup", "launch", "teardown", "symbol"):
        assert f"tfb_{entry}_{tag}" in tu, f"no {entry}"


def test_pointer_based_addressing_builds_an_identity_pointer_table():
    """Built rather than refused, despite the objection that a timing run
    would be measuring the table as much as the kernel.

    Half of that is true and the half that is true is why the layout is
    pinned rather than left open.  The table is built once in `setup` and
    never touched by the timing loop, so its *construction* is not measured.
    What is measured is the permutation it encodes, and that is a first-order
    term: identity keeps the coalescing a STRIDED operand would get, so a
    number from it is the upper bound on what pointer indirection can reach,
    not what a mesh-ordered batch will see.

    Refusing would leave the one case the prefetch hint is for --
    `local_flux`, whose operands are `PTR_BASED` -- outside every measurement
    the corpus can make.  An upper bound that says which bound it is beats no
    number at all.
    """
    mod = _load(CASES / "addressing_ptr_based.py")
    gen = _generate(mod, "cuda", "sm_80")
    tu = driver_bench.emit_workload_tu(gen, "cuda", mod.NAME, "")
    ops = [o for o in collect_operands(gen) if o.addressing == "pointer_based"]
    assert ops, "the case no longer has a pointer-based operand"
    for op in ops:
        assert f"d_p_{op.kernel_name}" in tu, f"no table for {op.kernel_name}"
        # identity, and by the element stride rather than the scalar one --
        # a slab an element, `TFB_ELEMENT_SHIFT` scalars longer than its data
        # and the data that far into it, none unless asked (`_span`)
        assert re.search(rf"h\[i\] = d_{op.kernel_name} \+ i \* \(\(size_t\)"
                         rf"\d+u \+ tfb_element_shift\(\)\) \+ "
                         rf"tfb_element_shift\(\);", tu), (
            f"{op.kernel_name}: the table is not the identity layout, or it "
            f"advances by one scalar where the kernel indexes by one element")
        # a source-only batch is read through `const T**`; `T**` does not
        # convert to it, so the declaration has to carry the constness
        elem = op.ctype if op.is_sink else f"const {op.ctype}"
        assert f"static {elem}** d_p_{op.kernel_name}" in tu
    assert "return how == nullptr ? 0 :" in tu, "a shift nobody asked for"
    # Read once: the fill and the checksum ask for the shift a value and a
    # cell at a time, and a getenv each made one check on SNG2 take half an
    # hour (pvcport J6).
    assert "static const size_t shift = [] {" in tu, "the shift read per call"


def test_a_sparse_operand_is_allocated_at_its_storage_volume():
    """`Tensor.storage_volume()` is the batch stride the kernel indexes with
    (`ptr_manip.py`), and for a compressed tensor it is smaller than the
    bounding box's volume. Allocating the box would be harmless; the two names
    being one word apart is why this is pinned rather than assumed."""
    mod = _load(CASES / "sparsity_band.py")
    gen = _generate(mod, "cuda", "sm_80")
    sparse = [o for o in collect_operands(gen)
              if not o.is_scalar and o.storage_volume < o.volume]
    assert sparse, "the banded case stopped being stored compressed"
    tu = driver_bench.emit_workload_tu(gen, "cuda", mod.NAME, "")
    for op in sparse:
        assert f"(size_t){op.storage_volume}u" in tu
        assert f"DEV_MALLOC(d_{op.kernel_name}, (size_t){op.volume}u" not in tu


@pytest.mark.parametrize("datatype,size", [(Datatype.I32, 4),
                                           (Datatype.I64, 8)],
                         ids=["i32", "i64"])
def test_a_tensor_of_integers_has_a_buffer_of_its_element_s_size(datatype,
                                                                 size):
    """SeisSol's plasticity in one kernel counts its steps in integers of 32
    bits beside tensors of floats or doubles; both drivers knew the size of
    the latter alone, and the kernel was the one of a build no check and no
    measurement ran."""
    whole = BoundingBox([0], [16])
    dest, src = (SubTensor(Tensor([16], Addressing.STRIDED, whole, alias=name,
                                  datatype=datatype)) for name in "BA")
    ctx = Context(arch="sm_80", backend="cuda", fp_type=Datatype.F64)
    gen = Generator([ew.abs(dest, src)], ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    tu = driver_bench.emit_workload_tu(gen, "cuda", "integers", "")
    names = [op.kernel_name for op in collect_operands(gen)
             if not op.is_scalar]
    assert len(names) == 2
    for name in names:
        # One element more than the batch has, which nothing may write.
        assert (f"DEV_MALLOC(d_{name}, (size_t)16u * (batch + 1u) * {size});"
                in tu)
    checked = driver_emit.emit(gen, "cuda", default_batch=4)
    assert f"(size_t)16u * batch * {size}" in checked


def test_the_driver_declares_exactly_what_it_is_given():
    """A binary is linked from the workloads that compiled, so the driver is
    emitted twice -- once to know the names, once for the survivors. A stale
    declaration is an undefined symbol at link time and takes the whole binary
    with it."""
    names = ["gemm_square_16", "kernel_30948bd44e", "odd name/with-chars"]
    src = driver_bench.emit_driver(names, "cuda")
    for name in names:
        tag = driver_bench.slug(name)
        assert f"tfb_launch_{tag}" in src
    assert src.count("tfb_setup_") == 2 * len(names)      # decl and table
    assert "odd name/with-chars" in src, (
        "the table lost the human-readable name to sanitization; the driver "
        "matches on it and the report keys on it")


def test_slugs_are_identifiers_and_stay_distinct():
    assert driver_bench.slug("a-b.c") == "a_b_c"
    assert driver_bench.slug("9lives").startswith("w_")
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", driver_bench.slug("x/y z"))


def test_sycl_reports_the_absence_of_a_device_clock():
    """A SYCL launcher submits internally and returns void, so there is no
    event to time. The driver has to say so rather than print a zero, which a
    caller would divide by."""
    src = driver_bench.emit_driver(["w"], "acpp")
    assert "#define DEV_HAS_EVENTS         0" in src
    assert '\\"event_ns\\": null' in src

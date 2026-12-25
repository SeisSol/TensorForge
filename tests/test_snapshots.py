# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The code of a few small kernels, one for each form the generator writes.

A file of ``snapshots/`` is for reading.  It shows a kernel without the
numbers of its values and with what repeats written once (``harness.shown``),
so that a change of the generator shows in it as the lines that are written
differently, and one that only renumbers does not show at all.  A file that
changes is no failure in itself, it is a request to look.  Where the change is
meant::

    pytest test_snapshots.py --snapshot-update

and commit the difference together with the change that made it.

What a file does not say is whether the code is right.  Its numbers are asked
of the host oracle and of a device (``test_case_references.py``,
``test_seissol_numbers.py``, ``test_kernels.py``), its spelling of a compiler
(``test_syntax.py``), over all cases.  And whether a change left all code as
it was is a comparison of two trees (``tools/render_corpus.py``).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Tuple, Union

import pytest

import seissol_suite as suite
from conftest import _discover_cases              # same directory as this file
from harness import shown
from tensorforge import toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"


@dataclass(frozen=True)
class Shown:
    """A kernel, and what it is shown for."""
    what: str
    #: A case's name, or `(system, configuration, kernel)` of SeisSol's.
    kernel: Union[str, Tuple[str, str, str]]
    backend: str
    arch: str
    #: On top of those the case asks for.
    options: Mapping = field(default_factory=dict)
    #: The header and the launcher as well.
    whole: bool = False


#: SeisSol's volume kernel, for the forms that take a warp's lanes otherwise.
_VOLUME = ("elastic-linearck", "elastic-linearck-o3-s", "gpu_volume")


def _group(**options):
    """Several elements in a block, side by side."""
    return {"multi_element": "force", **options}


#: A kernel is here for a way to write code that no other one here has, and
#: among those that have it because it is short.
SHOWN = {
    # The backends, on one product, with the launch around the kernel.
    "cuda": Shown(
        "A product, the next element's loads wrapped around the loop",
        "gemm_square_16", "cuda", "sm_86", whole=True),
    "hip": Shown(
        "A product on AMD's matrix cores",
        "gemm_square_16", "hip", "gfx90a", whole=True),
    "acpp": Shown(
        "A product under AdaptiveCpp",
        "gemm_square_16", "acpp", "pvc", whole=True),
    "acpp-generic": Shown(
        "A product for a device not known yet",
        "gemm_square_16", "acpp", "generic"),
    "oneapi": Shown(
        "A product under DPC++, one work-item a lane",
        "gemm_square_16", "oneapi", "pvc", whole=True),
    "esimd": Shown(
        "A product under DPC++, in explicit vectors",
        "gemm_square_16", "esimd", "pvc", whole=True),

    # Other units for a product.
    "hip-dpp": Shown(
        "A product without matrix cores, by DPP in waves of 32",
        "wide_cascade_tail", "hip", "gfx1100"),
    "hip-dpp-sparse": Shown(
        "A product with a sparse operand, by DPP in waves of 64",
        "gemm_sparse_band_B", "hip", "gfx90a"),
    "hip-mfma-f64": Shown(
        "Four elements stacked along one matrix instruction, in F64",
        "stacked_ragged_f64", "hip", "gfx90a"),
    "cuda-vectors": Shown(
        "Four rows to a lane at once, and multiply-adds in pairs",
        "packed_vector", "cuda", "sm_120"),
    "cuda-mma-f32": Shown(
        "NVIDIA's matrix cores over one element, in F32 as three of TF32",
        "gemm_addressing_none_operator", "cuda", "sm_86",
        {"tensor_cores": True}),
    "cuda-mma-f64": Shown(
        "NVIDIA's matrix cores over one element, in F64",
        "gemm_addressing_none_operator_f64", "cuda", "sm_90",
        {"tensor_cores": True, "ceiling_dispatch": "off",
         "multi_element": "off"}),
    "oneapi-dpas": Shown(
        "Intel's matrix engine, asked by a sub-group",
        "gemm_addressing_none_operator", "oneapi", "pvc",
        {"sycl_dpas": True}),

    # Several elements in a block (generators/element_group.py).
    "slots": Shown(
        "Three elements to a warp, a lane for each column of an element",
        _VOLUME, "cuda", "sm_90", _group(multi_element_fma="slots")),
    "lanes": Shown(
        "An element to a lane",
        _VOLUME, "cuda", "sm_90", _group(multi_element_fma="lanes")),
    "group-mma": Shown(
        "Elements side by side in one product, on mma.sync",
        "packed_rows", "cuda", "sm_90", _group(multi_element_fma="warp")),
    "group-wgmma": Shown(
        "Elements side by side in one product, on wgmma",
        "packed_rows", "cuda", "sm_90a", _group(matrix_engine="auto")),
    "group-tcgen05": Shown(
        "Elements side by side in one product, on tcgen05",
        "packed_rows", "cuda", "sm_100a", _group(matrix_engine="auto")),
    "tile": Shown(
        "The high-order tile: warps with a task each, on tcgen05",
        "stacked_volume_f32", "cuda", "sm_100a",
        _group(matrix_engine="auto", matrix_tile="high")),

    # Several operations.
    "derivative": Shown(
        "SeisSol's time derivative: every product is read by the next",
        ("acoustic-linearck", "acoustic-linearck-o2-s", "gpu_derivative"),
        "cuda", "sm_86"),
    "merged": Shown(
        "Four products into one output, merged into a loop over tables",
        ("elastic-linearck", "elastic-linearck-o3-s", "gpu_localFluxAll"),
        "cuda", "sm_86", {"multi_element": "off", "merge_variants": True}),
    "launches": Shown(
        "Two products and a barrier of the grid between them: two launches",
        "barrier_two_gemms_16x16", "cuda", "sm_86",
        {"cooperative_grid": False}, whole=True),
    "launch-cooperative": Shown(
        "The same in one cooperative launch",
        "barrier_two_gemms_16x16", "cuda", "sm_86", whole=True),
    "ceiling": Shown(
        "A product in two functions, the one for large batches in fewer "
        "registers",
        "gemm_addressing_none_operator", "cuda", "sm_90",
        {"multi_element": "off"}, whole=True),

    # Operands: how they are reached, and how they are stored.
    "operand-shared": Shown(
        "An operand of all elements, copied once for a block",
        "gemm_addressing_none_operator", "hip", "gfx90a"),
    "operand-pointers": Shown(
        "Operands behind a pointer for each element",
        "gemm_addressing_ptr_based", "acpp", "pvc"),
    "operand-indexed": Shown(
        "Operands behind an index for each element, two elements stacked",
        "gemm_addressing_indexed_stacked", "cuda", "sm_86"),
    "operand-window": Shown(
        "A product over a part of its operands, two in a sub-group",
        "tc_window_past_block", "acpp", "pvc"),
    "operand-packed": Shown(
        "An operand stored by its nonzeros, found by a count of bits",
        "packed_bits", "cuda", "sm_86"),
    "operand-blocks": Shown(
        "An operand stored by the run of each column, read in blocks of a "
        "sub-group",
        "packed_runs", "oneapi", "pvc"),
    "operand-ell": Shown(
        "An operator with two nonzeros a row, gathered",
        "ell_left_two", "cuda", "sm_86"),
    "operand-permutation": Shown(
        "A permutation: no arithmetic is left",
        "structured_right_permutation", "acpp", "pvc"),
    "accumulate": Shown(
        "A sum into the output, by atomic additions",
        "gemm_add_accumulate", "hip", "gfx90a"),
    "widen": Shown(
        "A float operand in a product of doubles",
        "widen_then_ml", "hip", "gfx1250"),

    # Loops, functions and folds.
    "loop-tail": Shown(
        "A rolled sum, its last steps written out",
        "k_unroll_tail", "cuda", "sm_86"),
    "loop-trips": Shown(
        "A rolled sum, the next trip's values read ahead",
        "trip_prepared", "cuda", "sm_86"),
    "elementwise": Shown(
        "A function of each entry of a product",
        "mixed_ml_then_ew", "cuda", "sm_86"),
    "reduction": Shown(
        "A sum over the axis the lanes run along, read by a product",
        "mixed_red_lead_then_ml", "cuda", "sm_86"),
}


@pytest.fixture(autouse=True)
def _no_ocloc(monkeypatch):
    """Every kernel as on a machine with no `ocloc` to ask, as in
    `test_sycl_dpas`: a file does not depend on the test machine's IGC."""
    for probe in ("intel_dpas_tf32", "intel_neo_revision"):
        monkeypatch.setattr(toolchain, probe, lambda *a, **k: None)


def _generated(what: Shown) -> Generator:
    if isinstance(what.kernel, str):
        case = next(c for c in _discover_cases() if c.NAME == what.kernel)
        descrs, dtype = case.descr_list(), case.DTYPE
        options = getattr(case, "OPTIONS", {})
        attrs = getattr(case, "ATTRS", None)
    else:
        system, config, _ = what.kernel
        descrs = DescriptionReader(None, {}).read(
            suite.description(*what.kernel))[0]
        double = suite.config(system, config)["precision"] == "d"
        dtype = Datatype.F64 if double else Datatype.F32
        options, attrs = {}, None
    gen = Generator(descrs, Context(
        arch=what.arch, backend=what.backend, fp_type=dtype,
        options=Options(**{**options, **what.options})), attrs=attrs)
    gen.generate()
    return gen


def _written(what: Shown) -> str:
    """What the file of a kernel says."""
    gen = _generated(what)
    kernel = (what.kernel if isinstance(what.kernel, str)
              else " ".join(what.kernel[1:]))
    options = "".join(f", {k}={v}" for k, v in what.options.items())
    head = (f"// {what.what}\n"
            f"// {kernel} for {what.backend} {what.arch}{options}\n")
    parts = [gen.get_header(), gen.get_launcher()] if what.whole else []
    return "\n".join([head, *map(shown.shown, [*parts, gen.get_kernel()])])


@pytest.mark.parametrize("name", SHOWN)
def test_a_kernel_is_written_as_shown(name, request):
    now = _written(SHOWN[name])
    path = SNAPSHOT_DIR / f"{name}.cpp"
    if request.config.getoption("--snapshot-update"):
        path.write_text(now)
        return
    then = path.read_text() if path.exists() else ""
    if then == now:
        return
    changed = "\n".join(difflib.unified_diff(
        then.splitlines(), now.splitlines(), "shown", "generated",
        lineterm=""))
    pytest.fail(f"{SHOWN[name].what}: the generator writes {name} another "
                f"way.\nIf that is meant: pytest test_snapshots.py "
                f"--snapshot-update, and commit the difference with the "
                f"change.\n\n{changed}")


def test_every_file_is_of_a_kernel_shown(request):
    """A kernel taken off the list leaves its file, which nothing compares
    any more."""
    if request.config.getoption("--snapshot-update"):
        pytest.skip("the files are being rewritten")
    assert {p.name for p in SNAPSHOT_DIR.glob("*.cpp")} == {
        f"{name}.cpp" for name in SHOWN}


# ----------------------------------------------------------------------
# What is shown of a kernel
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def kernel() -> str:
    return _generated(SHOWN["cuda"]).get_kernel()


def test_a_renumbered_kernel_is_shown_the_same(kernel):
    renumbered = re.sub(r"\bv(\d+)_", lambda m: f"v{int(m[1]) + 17}_", kernel)
    renumbered = re.sub(r"\b(i?r)(\d+)\b",
                        lambda m: f"{m[1]}{int(m[2]) + 3}", renumbered)
    assert renumbered != kernel
    assert shown.shown(renumbered) == shown.shown(kernel)


@pytest.mark.parametrize("line", [r".*__syncwarp\(.*\n", r".*\{\};\n",
                                  r" *#pragma unroll\n"])
def test_a_line_left_out_shows(kernel, line):
    without = re.sub(line, "", kernel, count=1)
    assert without != kernel
    assert shown.shown(without) != shown.shown(kernel)


def test_a_second_function_is_shown_where_it_differs():
    """The body it shares with the first stands once, and a line of its own
    brings back what is above it."""
    kernel = _generated(SHOWN["ceiling"]).get_kernel()
    first, second = re.split(r"(?=__global__)", kernel)[1:]
    of_one, of_both = shown.shown(first), shown.shown(kernel)
    assert of_one in of_both
    behind = of_both.split(of_one, 1)[1].splitlines()
    assert re.fullmatch(r" *\.\.\. \d+ lines as above", behind[-1])
    assert len(behind) < len(of_one.splitlines()) / 2
    last = second.rindex("glb_m0[")
    altered = (first + second[:last] + "glb_m0[1 + "
               + second[last + len("glb_m0["):])
    assert "glb_m0[1 + " in shown.shown(altered)


def test_what_repeats_is_written_once():
    text = "".join(f"  a[{i}] = b[{i}];\n  c[{i}] = 0;\n" for i in range(9))
    assert shown.shown(f"{{\n{text}}}\n") == (
        "{\n"
        "  a[0] = b[0];\n"
        "  c[0] = 0;\n"
        "  ... 8 more like these 2 lines\n"
        "}\n")
    assert shown.shown("x = (((v1_p * v2_q) + (v3_p * v4_q)) + "
                       "(v5_p * v6_q));\n") == "x = (p * q ... 3 terms);\n"

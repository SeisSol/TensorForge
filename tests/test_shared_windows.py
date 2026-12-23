# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a kernel reads from shared memory, the kernel has put there.

A staged operand's copy can be lost on the way from the build to the text --
taken for a store nobody reads, say, because the loads name the window
otherwise than the store does.  The kernel still compiles and has the same
shape, and it computes with what the memory held before.  Where the source is
CUDA's the host oracle runs it and sees that; the other lowerings are asked
here, by their text (`harness.windows`).
"""

from __future__ import annotations

import contextlib
import io

import pytest

from harness import windows
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

#: Every way a window is spelled and filled: the lane guard's in a lane's own
#: element, the block reads', the explicit vector's.  `generic` is what
#: AdaptiveCpp compiles for where the device is not known yet, a target with
#: no vendor's instructions.
TARGETS = (("cuda", "sm_86"), ("hip", "gfx90a"), ("oneapi", "pvc"),
           ("esimd", "pvc"), ("acpp", "pvc"), ("acpp", "sm_86"),
           ("acpp", "gfx942"), ("acpp", "generic"))

#: An operand staged for one multiplication, in either precision and behind
#: a pointer table, and one for each of two in a row.
CASES = ("gemm_square_16", "gemm_square_16_f64", "gemm_addressing_ptr_based",
         "chain_three_matrices")


def _case(name):
    from conftest import _discover_cases          # same directory as this file
    return next(c for c in _discover_cases() if c.NAME == name)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("backend,arch", TARGETS,
                         ids=[f"{b}-{a}" for b, a in TARGETS])
def test_a_window_that_is_read_is_written(name, backend, arch):
    case = _case(name)
    gen = Generator(case.descr_list(),
                    Context(arch=arch, backend=backend, fp_type=case.DTYPE,
                            options=Options(**getattr(case, "OPTIONS", {}))),
                    attrs=getattr(case, "ATTRS", None))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    lost = windows.unwritten(gen.get_kernel())
    assert not lost, (
        f"{name} on {backend}/{arch} reads {lost} from shared memory, and "
        f"nothing in the kernel writes there")


# -- the check itself --------------------------------------------------------- #

_READS = """
  float *localShrMem0 = &totalShrMem[256];
  float *s0 = &localShrMem0[0];
  {fill}
  float v1 = s0[threadIdx.x];
"""


@pytest.mark.parametrize("fill", [
    "s0[threadIdx.x] = v0;",
    "if (threadIdx.x < 9) { s0[threadIdx.x] = v0; }",
    "*(tensorforge::VectorT<float, 4>*)&s0[threadIdx.x * 4] = v0;",
    "__pipeline_memcpy_async(&s0[0], &glb_m0[0], 16);",
    "tensorforge::slmStore<float, 16>(s0 + (16), v0);",
])
def test_every_form_of_a_write_counts(fill):
    assert windows.unwritten(_READS.replace("{fill}", fill)) == []


@pytest.mark.parametrize("fill", [
    "",
    "// s0 = store{r>s}(localShrMem0, r1);",
    "v2 = s0[threadIdx.x] + v0;",
    "bool v2 = s0[threadIdx.x] == v0;",
    "s1[threadIdx.x] = s0[threadIdx.x];",
    "tensorforge::VectorT<float, 4> v2 = "
    "*(tensorforge::VectorT<float, 4>*)&s0[threadIdx.x * 4];",
    "__pipeline_memcpy_async(&s1[0], &s0[0], 16);",
])
def test_nothing_else_does(fill):
    assert windows.unwritten(_READS.replace("{fill}", fill)) == ["s0"]


def test_a_window_nobody_reads_is_not_asked_about():
    assert windows.unwritten("float *s0 = &localShrMem0[0];\n") == []

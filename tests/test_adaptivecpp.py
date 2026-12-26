# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a kernel needs to be compiled by AdaptiveCpp for a GPU by name.

AdaptiveCpp compiles a kernel for an NVIDIA or AMD device
(`--acpp-targets=cuda:sm_90`) twice, for the device and for the host.  Both
passes see its closure and have to lay it out alike; its body is the
device's, which may hold instructions and builtins that the host's compiler
does not know.
"""

from __future__ import annotations

import re
import subprocess

import pytest

from harness import corpus, syntax, toolchain
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.generators.generator import Generator
from tensorforge.toolchain import COMPILERS

_HEAD = re.compile(
    r"void kernel_\w+\(sycl::queue \*stream, sycl::range<3> group_count, "
    r"sycl::range<3> group_size, (?P<params>[^)]*)\)")
_CLOSURE = re.compile(
    r"\[(?P<held>[^\]\n]*)\]\(sycl::nd_item<3> item\) *\{\n"
    r" *#ifndef TENSORFORGE_HOST_PASS\n(?P<body>.*?)\n"
    r" *#else\n(?P<host>.*?)\n"
    r" *tensorforge::noHostKernel\(\"(?P<name>\w+)\"\);\n"
    r" *#endif\n *\}\);\n", re.S)


def _is_for_it(case) -> bool:
    """Whether a case is one AdaptiveCpp's kernels are held to."""
    return "acpp" in getattr(case, "BACKENDS", ("acpp",))


@pytest.mark.parametrize("arch", ["sm_86", "gfx90a"])
def test_a_closure_holds_the_same_in_both_passes(any_case, arch):
    """Every parameter and the shared memory, by name: `=` holds what the
    body it sees names, in that order, and the host's sees none."""
    if not _is_for_it(any_case):
        pytest.skip(f"{any_case.NAME} is for {any_case.BACKENDS}")
    kernel = corpus.source(any_case, "acpp", arch).kernel
    if not kernel:
        pytest.skip("refused")
    params = [re.search(r"(\w+)$", p).group(1)
              for p in _HEAD.search(kernel).group("params").split(", ")]
    shared = ["totalShrMem"] if "totalShrMem (" in kernel else []
    found = _CLOSURE.search(kernel)
    assert found.group("held").split(", ") == params + shared
    assert [line.strip() for line in found.group("host").split("\n")] == [
        f"static_cast<void>({name});" for name in ["item", *params, *shared]]
    assert f"void {found.group('name')}(" in kernel
    assert "[=](" not in kernel


def test_a_kernel_for_whatever_device_there_is_has_one_pass():
    """`generic` is compiled once, for the host as for the others."""
    from conftest import _discover_cases          # same directory as this file
    case = next(c for c in _discover_cases() if _is_for_it(c))
    for arch in ("pvc", "generic"):
        kernel = corpus.source(case, "acpp", arch).kernel
        assert "[=](sycl::nd_item<3> item)" in kernel
        assert "TENSORFORGE_HOST_PASS" not in kernel


@pytest.mark.parametrize("defined,printed", [
    (["-DACPP_LIBKERNEL_IS_DEVICE_PASS=0"], ""),
    (["-DACPP_LIBKERNEL_IS_DEVICE_PASS=1"], "the kernel\n"),
    ([], "the kernel\n")])
def test_the_host_has_no_kernel_and_says_so(tmp_path, defined, printed):
    """What `acpp.h` makes of AdaptiveCpp's macro, and of a compiler that has
    none.  A queue that chose the host is stopped: a kernel that did nothing
    would leave its outputs as they were."""
    compiler = syntax.compiler()
    if compiler is None:
        pytest.skip("no host C++ compiler")
    (tmp_path / "sycl").mkdir()
    (tmp_path / "sycl" / "sycl.hpp").write_text("")
    source, program = tmp_path / "pass.cpp", tmp_path / "pass"
    source.write_text('#include "tensorforge_device/acpp.h"\n'
                      "int main() {\n#ifndef TENSORFORGE_HOST_PASS\n"
                      'std::puts("the kernel");\n#else\n'
                      'tensorforge::noHostKernel("kernel_k");\n#endif\n}\n')
    subprocess.run([compiler, *defined, "-I", str(tmp_path), "-I",
                    str(syntax.INCLUDE), "-o", str(program), str(source)],
                   check=True)
    run = subprocess.run([str(program)], capture_output=True, text=True,
                         check=False)
    assert run.stdout == printed
    assert (run.returncode == 0) is bool(printed)
    assert ("kernel_k was generated for a GPU" in run.stderr) is not bool(printed)


@pytest.mark.parametrize("arch,backend,options,included", [
    ("sm_86", "acpp", dict(tensor_cores=True), True),
    ("sm_86", "acpp", {}, False),
    ("gfx942", "acpp", dict(tensor_cores=True), False),
    ("pvc", "oneapi", dict(tensor_cores=True), False)])
def test_what_the_tensor_cores_multiply_is_included(arch, backend, options,
                                                    included):
    """The terms `mma.sync` takes an operand in are declared in a header of
    their own, for such a kernel does not include `cuda.h`."""
    headers = Context(arch=arch, backend=backend, fp_type=Datatype.F32,
                      options=Options(**options)).target.headers()
    assert ("tensorforge_device/cuda_mma.h" in headers) is included
    assert ("tensorforge_device/acpp.h" in headers) is (backend == "acpp")


@pytest.mark.parametrize("arch,spelled", [
    ("sm_86", "static __device__"), ("gfx942", "constexpr"),
    ("pvc", "constexpr")])
def test_a_table_is_where_the_device_has_room(arch, spelled):
    """In device memory and not in an NVIDIA device's 64 kB of constant
    memory, where clang puts whatever is `const`."""
    lexic = Context(arch=arch, backend="acpp",
                    fp_type=Datatype.F32).target.lexic
    assert lexic.module_constant("float", "table", ["1.0f", "2.0f"],
                                 align=256) == (
        f"alignas(256) {spelled} float table[2] = {{1.0f, 2.0f}};")


@pytest.mark.parametrize("arch", ["sm_86", "sm_90"])
def test_a_block_asks_for_no_more_than_it_gets(any_case, arch):
    """AdaptiveCpp launches with the 48 kB of shared memory a function has by
    default, and drops a launch that asks for more in silence.  Of the corpus
    `mma_chunked_f64_preload` asked for 66."""
    if not _is_for_it(any_case):
        pytest.skip(f"{any_case.NAME} is for {any_case.BACKENDS}")
    kernel = corpus.source(any_case, "acpp", arch).kernel or ""
    assert max(map(int, re.findall(r"(\d+) B shared", kernel)),
               default=0) <= 48 * 1024


def _built(backend, change=lambda hw: None, **options):
    """The corpus's `local_flux` for an sm_90, on a device changed first."""
    from conftest import _discover_cases          # same directory as this file
    case = next(c for c in _discover_cases() if c.NAME == "local_flux")
    context = Context(arch="sm_90", backend=backend, fp_type=Datatype.F64,
                      options=Options(**options))
    change(context.target.hw)
    gen = Generator(case.descr_list(), context)
    gen.generate()
    return gen.built


def test_the_blocks_of_a_core_share_all_it_has():
    """What one of them may ask for is no measure of how many there are."""
    cuda, acpp = (_built(backend, preload_shards=True)
                  for backend in ("cuda", "acpp"))
    assert 0 < acpp._launch.shared_bytes == cuda._launch.shared_bytes
    assert acpp._resident_blocks() == cuda._resident_blocks() > 1


def test_the_shards_of_an_operand_stay_within_a_block(monkeypatch):
    """Also where so few blocks fit into a core that a block's share of its
    memory is more than one may ask for."""
    budgets = []
    whole = Generator._shard_budget
    monkeypatch.setattr(Generator, "_shard_budget", lambda self, body:
                        budgets.append(whole(self, body)) or budgets[-1])

    def one_block(hw):
        hw.max_block_per_sm = 1
    first = []
    for backend in ("acpp", "cuda"):
        del budgets[:]
        _built(backend, one_block, preload_shards=True)
        first.append(budgets[0])
    acpp, cuda = first
    assert acpp > 0
    assert cuda - acpp == (227 - 48) * 1024 // 8


def test_the_shards_take_no_block_from_a_core(monkeypatch):
    """What they may take is what a block's share of the core's memory leaves,
    not what one may ask for."""
    asked = []
    whole = Generator._shard_budget

    def look(self, body):
        arena = self._section.shr_mem_obj
        block, mult = arena.get_global_size(), arena.get_size_per_mult()
        mults, _ = self._mults_for(block, mult, stages=True)
        asked.append((8 * (block + mult * mults), 8 * whole(self, body)))
        return asked[-1][1] // 8
    monkeypatch.setattr(Generator, "_shard_budget", look)
    _built("acpp", preload_shards=True)
    (taken, budget), *_ = asked
    assert budget > 0
    assert (227 * 1024 // (taken + budget) == 227 * 1024 // taken
            > 227 // 48)


def test_a_kernel_of_one_pass_includes_nothing_of_the_two():
    assert ("tensorforge_device/acpp.h"
            not in Context(arch="pvc", backend="acpp",
                           fp_type=Datatype.F32).target.headers())


def test_a_kernel_on_the_tensor_cores_finds_its_helpers():
    """`test_shim_names.py` asks for the corpus's targets, which hold no
    NVIDIA device under AdaptiveCpp."""
    from conftest import _discover_cases          # same directory as this file
    called = set()
    for case in _discover_cases():
        if (getattr(case, "OPTIONS", {}).get("tensor_cores")
                and _is_for_it(case)):
            kernel = corpus.source(case, "acpp", "sm_86").kernel
            called |= set(re.findall(r"tensorforge::(\w+)", kernel))
    assert {"tf32", "splitFloatTF32"} <= called
    declared = re.sub(r"//[^\n]*", "", "".join(
        (syntax.INCLUDE / "tensorforge_device" / name).read_text()
        for name in ("base.h", "acpp.h", "cuda_mma.h")))
    assert not {name for name in called
                if not re.search(rf"\b{name}\b", declared)}


@pytest.mark.parametrize("arch,device", [
    ("sm_86", "cuda:sm_86"), ("gfx942", "hip:gfx942"), ("pvc", "generic")])
def test_the_harness_names_the_device(monkeypatch, tmp_path, arch, device):
    """To the probe and to the build of a kernel.  Untold, AdaptiveCpp builds
    for what its installation was configured with: `cuda:sm_60` in the image
    the GPU job runs in, where a kernel with `mma.sync` does not assemble."""
    said, program = tmp_path / "said", tmp_path / "acpp"
    program.write_text(f'#!/bin/sh\necho "$@" >> "{said}"\n')
    program.chmod(0o755)
    for variable in COMPILERS["acpp"].env:
        monkeypatch.setenv(variable, str(program))
    monkeypatch.setattr(toolchain, "_probe_cache", {})
    assert toolchain._probe_compile("acpp", arch, tmp_path / "probe")
    toolchain.build(toolchain.BuildInputs(
        workdir=tmp_path, includes_src="", kernel_src="", header_src="",
        launcher_src="", driver_src="",
        target=toolchain.Target("acpp", arch, "", 0, ""),
        tensorforge_include=tmp_path / "include"), tmp_path / "cache")
    calls = [call.split() for call in said.read_text().splitlines()]
    assert len(calls) == 2
    assert all(f"--acpp-targets={device}" in call for call in calls), calls

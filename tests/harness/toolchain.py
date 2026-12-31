# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Per-arch feasibility probing, and compilation of the test binaries.

Two things gate a test ``Target``: the GPU is present (from
:mod:`gpu_detect`) *and* a toolchain exists that can target its arch.
A probe compile is done once per ``(backend, arch)`` and cached in
memory for the session.  Where the compilers are and how a target is named
to them is :mod:`tensorforge.toolchain`'s; what is built here, and without
an optimization flag, is the harness's own.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from tensorforge import toolchain

from . import whole_files
from .gpu_detect import DetectedGPU


@dataclass(frozen=True)
class Target:
    """A single runnable configuration: a device plus a backend."""
    backend: str     # "cuda" | "hip" | "oneapi" | "esimd" | "acpp"
    arch: str
    vendor: str
    device_index: int
    device_name: str

    @property
    def id(self) -> str:
        return f"{self.backend}-{self.arch}-dev{self.device_index}"


# ----------------------------------------------------------------------
# Probing
# ----------------------------------------------------------------------

_probe_cache: Dict[Tuple[str, str], bool] = {}


def installed(backend: str) -> Optional[str]:
    """The compiler for ``backend``, where there is a program to run.

    `toolchain.Compiler.find` hands back a path the environment names as it
    stands, so that a wrong one shows in the error of the build that uses it.
    A test asks something else, whether this machine can answer at all: a
    name that leads to no program is a machine without the compiler, and
    what needs one is skipped there rather than failed.
    """
    entry = toolchain.COMPILERS.get(backend)
    named = entry.find() if entry is not None else None
    return shutil.which(named) if named else None


def _sycl_flags(backend: str, arch: str) -> List[str]:
    """What a SYCL compiler builds the device code for, and how.

    icpx: nothing by default, a JIT build, for the harness runs on whatever
    device the queue selector finds.  `TF_SYCL_AOT=1` compiles for the
    detected device instead, which moves IGC's work from the first launch of
    every test binary to the build -- worth it on a machine that runs the
    whole corpus, and it reports a spill at build time rather than never.
    `TF_ICPX_DEVICE_OPTIONS` reaches the device compiler (`toolchain.Icpx`).

    AdaptiveCpp: the detected device, by name.  Left to itself it takes the
    target its installation was configured with, and a kernel written for one
    device is not one for every older: `mma.sync` stopped the assembler where
    that was an sm_60.  With `-O3`, as an application is built: unasked,
    AdaptiveCpp does not optimize at all.
    """
    if backend == "acpp":
        return ["-O3", *toolchain.COMPILERS[backend].target_flags(arch)]
    if os.environ.get("TF_SYCL_AOT", "") not in ("1", "true", "yes", "on"):
        return []
    return toolchain.COMPILERS[backend].target_flags(arch)


def _probe_compile(backend: str, arch: str, scratch: Path) -> bool:
    """Compile a trivial kernel for ``arch`` to see if the toolchain can."""
    key = (backend, arch)
    if key in _probe_cache:
        return _probe_cache[key]

    cc = installed(backend)
    if cc is None:
        _probe_cache[key] = False
        return False

    scratch.mkdir(parents=True, exist_ok=True)
    entry = toolchain.COMPILERS[backend]
    if backend == "cuda":
        src = scratch / "probe.cu"
        src.write_text("__global__ void k() {}\n")
        obj = scratch / "probe.o"
        cmd = [cc, *entry.language_flags(), *entry.target_flags(arch), "-c",
               str(src), "-o", str(obj)]
    elif backend == "hip":
        src = scratch / "probe.cpp"
        src.write_text("#include <hip/hip_runtime.h>\n__global__ void k() {}\n")
        obj = scratch / "probe.o"
        cmd = [cc, *entry.language_flags(), *entry.target_flags(arch), "-c",
               str(src), "-o", str(obj)]
    elif backend in ("oneapi", "esimd", "acpp"):
        # For the device `_sycl_flags` names.  The ESIMD probe includes the
        # ESIMD header: a toolchain without it builds SPMD SYCL and not a
        # line of the other.
        src = scratch / f"probe_{backend}.cpp"
        src.write_text(
            "#include <sycl/sycl.hpp>\n"
            + ("#include <sycl/ext/intel/esimd.hpp>\n" if backend == "esimd" else "")
            + "int main() { sycl::queue q; q.wait(); return 0; }\n"
        )
        obj = scratch / f"probe_{backend}.bin"
        cmd = [cc, *entry.language_flags(), *_sycl_flags(backend, arch),
               str(src), "-o", str(obj)]
    else:
        _probe_cache[key] = False
        return False

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        _probe_cache[key] = False
        return False

    ok = (res.returncode == 0)
    _probe_cache[key] = ok
    return ok


def discover_targets(gpus: List[DetectedGPU], scratch: Path,
                     backends: Optional[List[str]] = None) -> List[Target]:
    """Cross-product GPUs with backends whose toolchain can build for them.

    Backend / vendor compatibility:

    * ``cuda``    only on NVIDIA
    * ``hip``     only on AMD
    * ``oneapi``  only on Intel, for whose devices alone kernels are
                  generated (`hw_descr_factory`).
    * ``esimd``   only on Intel: the explicit-SIMD lowering, built by the
                  same icpx as ``oneapi``.
    * ``acpp``    runs on whatever AdaptiveCpp is configured for; we
                  enable it on every GPU but AMD's, for which no kernel is
                  generated (`hw_descr_factory`), and let the probe filter.
    """
    if backends is None:
        backends = ["cuda", "hip", "oneapi", "esimd", "acpp"]

    targets: List[Target] = []
    for gpu in gpus:
        for backend in backends:
            if backend == "cuda" and gpu.vendor != "nvidia":
                continue
            if backend == "hip" and gpu.vendor != "amd":
                continue
            if backend in ("oneapi", "esimd") and gpu.vendor != "intel":
                continue
            if backend == "acpp" and gpu.vendor == "amd":
                continue
            if not _probe_compile(backend, gpu.arch, scratch / "probe"):
                continue
            targets.append(Target(
                backend=backend, arch=gpu.arch, vendor=gpu.vendor,
                device_index=gpu.index, device_name=gpu.name,
            ))
    return targets


# ----------------------------------------------------------------------
# Compilation
# ----------------------------------------------------------------------

@dataclass
class BuildInputs:
    """Everything the emit stage produced, plus metadata needed to build."""
    workdir: Path
    includes_src: str           # from gen.get_helper_headers()
    kernel_src: str             # from gen.get_kernel()
    header_src: str             # from gen.get_header()
    launcher_src: str           # from gen.get_launcher()
    driver_src: str             # from driver_emit
    target: Target
    tensorforge_include: Path   # path to tensorforge/include/
    #: What lies beside the kernel, by name: headers that it includes.
    files: Mapping[str, str] = field(default_factory=dict)


def _cache_hash(b: BuildInputs) -> str:
    h = hashlib.sha256()
    h.update(b.target.id.encode())
    # the device flags as well: the same source compiled otherwise is another
    # binary, and a cache keyed on the text alone would return the first
    if b.target.backend in ("oneapi", "esimd", "acpp"):
        h.update(" ".join(_sycl_flags(b.target.backend,
                                      b.target.arch)).encode())
    elif b.target.backend == "hip":
        # `TF_HIPCC_OPTIONS` rides along with the target (`toolchain.Hipcc`)
        h.update(" ".join(toolchain.COMPILERS["hip"].target_flags(
            b.target.arch)).encode())
    elif b.target.backend == "cuda":
        # the checks `TF_TMEM_ACCESS_CHECK` builds in (`toolchain.Nvcc.
        # check_flags`): only a build with them switched on gets a key of its
        # own, so the binaries built without them keep theirs
        checks = toolchain.COMPILERS["cuda"].check_flags(b.target.arch)
        if checks:
            h.update(" ".join(checks).encode())
    for part in (b.includes_src, b.kernel_src, b.header_src, b.launcher_src, b.driver_src):
        h.update(part.encode())
    for name, text in sorted(b.files.items()):
        h.update(f"{name}\0{text}\0".encode())
    # and the runtime those sources include, which they name and do not hold
    h.update(toolchain.runtime_digest(str(b.tensorforge_include)).encode())
    return h.hexdigest()[:16]


def build(b: BuildInputs, cache_root: Path) -> Path:
    """Compile the driver; return the path to the executable.

    Uses a content-hash cache so repeated runs of the same case skip
    compilation. The cache key covers kernel/launcher/driver text, the
    device runtime they include and the target, so any generator or runtime
    change invalidates cleanly.
    """
    key = _cache_hash(b)
    out_dir = cache_root / key
    exe = out_dir / "test"
    if exe.exists():
        return exe

    out_dir.mkdir(parents=True, exist_ok=True)

    # Layout mirrors what the generator assumes: kernel+header together,
    # driver + launcher each as its own TU. Keeping the driver separate
    # makes retargeting to hipcc/acpp a one-file change.
    whole_files.put(out_dir / "kernels.h", b.header_src)
    for name, text in b.files.items():
        whole_files.put(out_dir / name, text)
    whole_files.put(out_dir / ("main.cu" if b.target.backend == "cuda"
                               else "main.cpp"), b.driver_src)

    if b.target.backend == "cuda":
        kernel_file = out_dir / "kernels.cu"
        whole_files.put(kernel_file, b.includes_src + "\n" + b.kernel_src + "\n" + b.launcher_src)
        driver_file = out_dir / "main.cu"
        _compile_cuda(b, kernel_file, driver_file, exe)
    elif b.target.backend == "hip":
        kernel_file = out_dir / "kernels.cpp"
        whole_files.put(kernel_file, b.includes_src + "\n" + b.kernel_src + "\n" + b.launcher_src)
        driver_file = out_dir / "main.cpp"
        _compile_hip(b, kernel_file, driver_file, exe)
    elif b.target.backend in ("oneapi", "esimd", "acpp"):
        kernel_file = out_dir / "kernels.cpp"
        # SYCL launchers reference sycl::queue / sycl::range; the kernel
        # source itself is plain SYCL C++. Both go in one TU.
        whole_files.put(
            kernel_file, "#include <sycl/sycl.hpp>\n#include \"kernels.h\"\n"
            + b.includes_src + "\n" + b.kernel_src + "\n" + b.launcher_src
        )
        driver_file = out_dir / "main.cpp"
        _compile_sycl(b, kernel_file, driver_file, exe)
    else:
        raise RuntimeError(f"no build recipe for backend {b.target.backend!r}")

    return exe


def _compile_cuda(b: BuildInputs, kernel: Path, driver: Path, exe: Path) -> None:
    cc = installed("cuda")
    if cc is None:
        raise RuntimeError("nvcc not found")

    entry = toolchain.COMPILERS["cuda"]
    aux_cu = b.tensorforge_include / entry.aux
    cmd = [
        cc, *entry.language_flags(), *entry.target_flags(b.target.arch),
        "-I", str(b.tensorforge_include),
        "-I", str(exe.parent),
        str(driver), str(kernel), str(aux_cu),
    ]
    res = whole_files.make(cmd, exe, keep=True)
    if res.returncode != 0:
        _dump_failure(exe.parent, res)
        raise RuntimeError(f"nvcc failed; see {exe.parent}/compile.log")


def _compile_hip(b: BuildInputs, kernel: Path, driver: Path, exe: Path) -> None:
    cc = installed("hip")
    if cc is None:
        raise RuntimeError("hipcc not found")

    entry = toolchain.COMPILERS["hip"]
    aux = b.tensorforge_include / entry.aux
    cmd = [
        cc, *entry.language_flags(), *entry.target_flags(b.target.arch),
        "-I", str(b.tensorforge_include),
        "-I", str(exe.parent),
        str(driver), str(kernel), str(aux),
    ]
    res = whole_files.make(cmd, exe, keep=True)
    if res.returncode != 0:
        _dump_failure(exe.parent, res)
        raise RuntimeError(f"hipcc failed; see {exe.parent}/compile.log")


def _compile_sycl(b: BuildInputs, kernel: Path, driver: Path, exe: Path) -> None:
    """Build a SYCL test binary.

    ``oneapi`` and ``acpp`` differ in what names the device they build for
    (`_sycl_flags`); the rest of the command line is the same.
    """
    cc = installed(b.target.backend)
    if cc is None:
        raise RuntimeError(f"{b.target.backend} compiler not found")

    entry = toolchain.COMPILERS[b.target.backend]
    aux = b.tensorforge_include / entry.aux
    cmd = [cc, *entry.language_flags(),
           *_sycl_flags(b.target.backend, b.target.arch),
           "-I", str(b.tensorforge_include),
           "-I", str(exe.parent),
           str(driver), str(kernel), str(aux)]
    res = whole_files.make(cmd, exe, keep=True)
    if res.returncode != 0:
        _dump_failure(exe.parent, res)
        raise RuntimeError(f"{b.target.backend} compile failed; see {exe.parent}/compile.log")


def _dump_failure(where: Path, res: subprocess.CompletedProcess) -> None:
    log = where / "compile.log"
    log.write_text(textwrap.dedent(f"""\
        cmd: {' '.join(res.args)}
        returncode: {res.returncode}

        --- stdout ---
        {res.stdout}
        --- stderr ---
        {res.stderr}
    """))

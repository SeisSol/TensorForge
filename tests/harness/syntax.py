# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Hand a generated kernel to a real C++ front end.

The whole mechanism: take the ``// === kernel ===`` section out of a snapshot,
put it on top of ``tests/shim/tensorforge_host.h``, run ``g++ -fsyntax-only``.
Shared between ``tests/test_syntax.py`` and ``tools/syntax_check.py`` so that
the pytest and the command-line runner cannot answer differently.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from tensorforge import toolchain

from .toolchain import installed

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
SHIM = TESTS / "shim" / "tensorforge_host.h"
SYCL_SHIM = TESTS / "shim" / "tensorforge_sycl.h"
SNAPSHOT_DIR = TESTS / "snapshots"

#: Which shim answers for which backend.  A snapshot is named
#: ``<case>.<backend>.cpp``, so the backend is recoverable from the path and
#: no caller has to pass it -- the alternative would be a default argument,
#: and a default here means a CUDA shim silently checking a SYCL kernel and
#: reporting that `sycl::queue` does not exist as if the *generator* were at
#: fault.
_SHIMS = {
    "cuda": SHIM,
    "hip": SHIM,
    "oneapi": SYCL_SHIM,
    "acpp": SYCL_SHIM,
    "esimd": SYCL_SHIM,
}


def shim_for(backend: Optional[str]) -> Path:
    return _SHIMS.get(backend or "", SHIM)


def backend_of(path: Path) -> Optional[str]:
    """The backend a snapshot was generated for, from ``<case>.<backend>.cpp``."""
    parts = path.name.split(".")
    return parts[-2] if len(parts) >= 3 else None

#: A snapshot of a case that failed to generate records the exception instead
#: of source.  `test_snapshots.py` writes those with this marker.
_FAILURE_MARKER = "!!"

_KERNEL = re.compile(r"^// === kernel ===\n(.*?)(?=^// === |\Z)", re.M | re.S)


#: Generated source known not to compile, by snapshot name.
#:
#: Empty, with the mechanism in place: keeping it empty is the point.
#:
#: An ESIMD snapshot does not compile where it reaches a predicated store: a
#: guard on the lead axis that narrowing cannot remove.  A vector that has to
#: *start* somewhere other than element zero needs a base offset to say it
#: with, which `LeadIndex` carries, and `DataView.split_lead_shift` puts the
#: leftover lanes into a register address -- so a head block, a ragged tail
#: and a later slot are all just a vector with a base, and no mask survives
#: the corpus.
#:
#: A list and not a pattern.  A pattern such as "contains a mask and an `if`"
#: stops describing the set as soon as narrowing changes which cases fail and
#: why -- and a heuristic that quietly misclassifies is worse than none,
#: because the entry it wrongly excuses looks reviewed.
NOT_YET_ESIMD: dict = {}


def known_bad(path) -> str:
    """The recorded reason this snapshot does not compile, or ``''``.

    Here rather than in `test_syntax.py` because `tools/syntax_check.py` needs
    the same answer.  Without it the command-line runner would report
    permanent failures for cases the suite already tracks as expected -- and
    standing reds are how a check stops being read.
    """
    return NOT_YET_ESIMD.get(path.name, "")


def compiler() -> Optional[str]:
    return (os.environ.get("TF_HOST_CXX")
            or shutil.which("g++") or shutil.which("clang++"))


def kernel_section(text: str) -> Optional[str]:
    """The generated kernel, or None when there is nothing to check."""
    if text.lstrip().startswith(_FAILURE_MARKER):
        return None                    # a recorded generation failure
    m = _KERNEL.search(text)
    return m.group(1) if m else None


def translation_unit(kernel: str, shim: Optional[Path] = None) -> str:
    return f'#include "{shim or SHIM}"\n\n{kernel}'


@dataclass(frozen=True)
class Result:
    path: Path
    ok: Optional[bool]                 # None: nothing to check
    stderr: str = ""
    reason: str = ""

    def errors(self, limit: int = 12) -> List[str]:
        out = [ln for ln in self.stderr.splitlines() if ": error:" in ln]
        return out[:limit]


def check_source(kernel: str, cxx: Optional[str] = None,
                 path: Optional[Path] = None,
                 shim: Optional[Path] = None) -> Result:
    cxx = cxx or compiler()
    with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as f:
        f.write(translation_unit(kernel, shim))
        tmp = f.name
    try:
        r = subprocess.run(
            [cxx, "-fsyntax-only", "-std=c++17", "-w", tmp],
            capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    # The temporary name is noise in a failure report and makes it unstable
    # from run to run; put the snapshot's name there instead.
    stderr = r.stderr.replace(tmp, str(path) if path else "<generated>")
    return Result(path or Path("<generated>"), r.returncode == 0, stderr)


def check_snapshot(path: Path, cxx: Optional[str] = None) -> Result:
    kernel = kernel_section(path.read_text())
    if kernel is None:
        return Result(path, None, reason="no kernel section (generation "
                                         "failure or unrecognized layout)")
    return check_source(kernel, cxx, path, shim_for(backend_of(path)))


def snapshots(pattern: str = "*.cpp") -> List[Path]:
    return sorted(SNAPSHOT_DIR.glob(pattern))


# ----------------------------------------------------------------------
# The device front end
# ----------------------------------------------------------------------
#
# `g++ -fsyntax-only` answers "is this well-formed C++", which is the class of
# defect that escapes everything else and is worth the four seconds.  It does
# not answer "will the *device* front end take it", and the two differ: a GNU
# `vector_size` typedef is well-formed to g++ and rejected by nvcc in device
# code with "is a vector, which is not supported in device code".
#
# That difference is not hypothetical.  `CudaLexic.get_fptype` renders a packed
# value as `tensorforge::VectorT<float, 4>`, deliberately and with its reasons
# written down, and nvcc's refusal is why `cuda.h` defines that type as a
# struct rather than a `vector_size` typedef.  The NVIDIA matrix path makes
# *values* of that type and is parked behind `nvidia.ENABLED`, so the corpus
# never reaches it -- which is exactly the arrangement where a defect waits.
#
# Neither invocation below generates an object: `-ptx` stops nvcc after the
# device compile, `--cuda-device-only -fsyntax-only` stops clang before code
# generation.  Half a second per case, against four for the whole host corpus.

@dataclass(frozen=True)
class _DeviceFrontEnd:
    #: The entry of `tensorforge.toolchain.COMPILERS`: where the binary is,
    #: and how an architecture is named to it.
    backend: str
    #: The architecture to compile *for*.  A front end targets any
    #: architecture it knows without the hardware present, so this is a
    #: property of the check and not of the machine running it -- the same
    #: pair `test_snapshots.py` freezes, so a failure names a target the
    #: corpus already carries.
    arch: str
    flags: tuple

    @property
    def compiler(self) -> toolchain.Compiler:
        return toolchain.COMPILERS[self.backend]

    @property
    def default(self) -> str:
        return self.compiler.binary

    @property
    def env(self) -> str:
        return self.compiler.env[0]


_DEVICE_FRONT_ENDS = {
    "cuda": _DeviceFrontEnd(
        backend="cuda", arch="sm_86", flags=("-x", "cu", "-ptx")),
    "hip": _DeviceFrontEnd(
        backend="hip", arch="gfx90a",
        flags=("-x", "hip", "--cuda-device-only", "-fsyntax-only")),
}

INCLUDE = TESTS.parent / "src" / "tensorforge" / "include"


#: The architecture one case is compiled for, where the front end's default
#: cannot answer the question the case asks.
#:
#: `gemm_square_16_f128` carries `__float128`, which nvcc declines in device
#: code below Blackwell.  Compiled for `sm_86` the case reports an
#: architecture, not a kernel, and no generator change can make it green.
#:
#: What makes this an entry rather than a second corpus: the case generates
#: the same source at both targets, byte for byte, which
#: `test_the_f128_source_does_not_depend_on_the_target` states.  So raising
#: the architecture here changes which compiler answers and not what it is
#: asked, and `snapshots/gemm_square_16_f128.cuda.cpp` still carries exactly
#: what a failure would name.  An entry that did not have that property would
#: need the snapshot corpus to gain the target too.
DEVICE_ARCH = {
    ("gemm_square_16_f128", "cuda"): "sm_120",
}

#: Front-end refusals to read as "not an answer" rather than "no".
#:
#: A toolchain that cannot target an architecture cannot say whether the
#: source is good for it, and reporting that as a rejected kernel would put
#: the reader in front of a diff that has nothing wrong with it.  Older nvcc
#: against a `DEVICE_ARCH` entry is the case that reaches this.
_NO_SUCH_TARGET = (
    "unsupported gpu architecture",          # nvcc
    "is not defined for option 'gpu-architecture'",
    "unknown cuda gpu architecture",         # clang in CUDA mode
    "invalid target id",                     # clang/hipcc
)

#: And what a toolkit says that is older than a header the runtime's own
#: includes (`tensorforge_device/cuda.h`): it takes no kernel at all.
_NO_SUCH_HEADER = "cuda/ptx: no such file"


#: Generated source the device front end is known to refuse, by
#: ``(case, backend)``, with the reason.
#:
#: The same arrangement as `NOT_YET_ESIMD` and for the same reason: a check
#: that is permanently red is a check nobody reads.  An entry here is a claim
#: that the refusal is understood, not that it is acceptable, so it is a debt
#: and the empty state is the one to hold it in.
#:
#: Note what does *not* belong here.  A refusal that another target would not
#: make is a `DEVICE_ARCH` entry, since the front end can compile for any
#: architecture it knows without the hardware present.  And a defect of ours
#: belongs in a test that states it without a front end present --- an entry
#: here would go on asserting it on every machine that has no nvcc, which is
#: most of them.
DEVICE_KNOWN_BAD = {}


def device_known_bad(case_name: str, backend: str) -> str:
    """The recorded reason this pair does not compile, or ``''``."""
    return DEVICE_KNOWN_BAD.get((case_name, backend), "")


def device_arch(case_name: str, backend: str) -> Optional[str]:
    """The architecture to compile this pair for, or None where there is none.

    The front end's default unless the case has an entry, so a caller can hand
    the same answer to `Context` and to `check_device_source`: generating for
    one target and compiling for another would check a kernel nobody asked
    for.
    """
    fe = device_front_end(backend)
    if fe is None:
        return None
    return DEVICE_ARCH.get((case_name, backend), fe.arch)


def device_front_end(backend: str) -> Optional[_DeviceFrontEnd]:
    """The front end for this backend, or None where there is not one.

    SYCL is absent on purpose rather than by omission: `acpp` and `icpx` are
    whole-program compilers with no device-only mode that stops this early,
    and a check that quietly compiled the host half too would be a slower
    version of the one above wearing this one's name.
    """
    return _DEVICE_FRONT_ENDS.get(backend)


def device_compiler(backend: str) -> Optional[str]:
    if device_front_end(backend) is None:
        return None
    return installed(backend)


def check_device_source(kernel: str, headers, backend: str,
                        arch: Optional[str] = None,
                        path: Optional[Path] = None,
                        cc: Optional[str] = None) -> Result:
    """Hand one generated kernel to the device front end.

    `headers` is the generator's own list --- `target.headers()` plus
    `gen.get_helper_headers()` --- and not a fixed preamble, because which
    helper headers a kernel needs is a property of what it emitted.  A
    barrier case pulls in cooperative groups and a plain GEMM does not.
    """
    fe = device_front_end(backend)
    if fe is None:
        return Result(path or Path("<generated>"), None,
                      reason=f"no device front end for backend {backend!r}")
    cc = cc or device_compiler(backend)
    if cc is None:
        return Result(path or Path("<generated>"), None,
                      reason=f"{fe.default} not found; set ${fe.env}")

    suffix = ".cu" if backend == "cuda" else ".hip.cpp"
    preamble = "\n".join(f'#include "{h}"' for h in headers)
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(preamble + "\n" + kernel)
        tmp = f.name
    try:
        r = subprocess.run(
            [cc, *fe.compiler.language_flags(), "-w",
             *fe.compiler.target_flags(arch or fe.arch), *fe.flags,
             "-I", str(INCLUDE), tmp, "-o", os.devnull],
            capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    stderr = r.stderr.replace(tmp, str(path) if path else "<generated>")
    lowered = stderr.lower()
    if any(msg in lowered for msg in _NO_SUCH_TARGET):
        return Result(path or Path("<generated>"), None,
                      reason=f"{fe.default} cannot target {arch or fe.arch}")
    if _NO_SUCH_HEADER in lowered:
        return Result(path or Path("<generated>"), None,
                      reason=f"{fe.default} is older than <cuda/ptx>, which the "
                             f"runtime's header includes")
    return Result(path or Path("<generated>"), r.returncode == 0, stderr)

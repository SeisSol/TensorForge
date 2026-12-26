# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the machine at hand has: a device compiler, one that builds for a
target, a device to run on, and room for how many processes of a run.

A test that cannot do without one of these asks for it here.  Where the
machine has it the test is handed it, and where not the test is skipped and
the summary of the run says what was missing.

A test that asks says so ahead of the run, by the marker `toolchain` or
`gpu` (pytest.ini), so that a run can be chosen by what it needs.  One that
asks without its marker fails here, and on every machine, those included
that lack what it asks for: a choice by markers would be wrong for that test
and nobody would see it.
"""

from __future__ import annotations

import ctypes
import functools
import gc
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pytest

from tensorforge import toolchain

from . import gpu_detect
from .toolchain import installed

#: The test that is run, as conftest.py sets it; none outside of a run.
asking: Optional[pytest.Item] = None


def _marked(*markers: str) -> None:
    if asking is None or any(asking.get_closest_marker(m) for m in markers):
        return
    pytest.fail(f'{asking.nodeid} asks for a {markers[0]} and is not marked '
                f'`pytest.mark.{markers[0]}`', pytrace=False)


# ----------------------------------------------------------------------
# Compilers
# ----------------------------------------------------------------------

#: What the runtime's header takes from the toolkit
#: (`tensorforge_device/cuda.h`): an nvcc without it builds no kernel.
_HEADER = 'cuda/ptx'


@functools.lru_cache(maxsize=None)
def _nvcc_lacks_the_header(nvcc: str) -> bool:
    """Whether that is what `nvcc` says.  Whatever else it may not like is
    for the test to show."""
    lacking = 'the toolkit does not have it'
    with tempfile.TemporaryDirectory() as where:
        source = Path(where) / 'header.cu'
        source.write_text(f'#if !__has_include(<{_HEADER}>)\n'
                          f'#error {lacking}\n#endif\n')
        return lacking in subprocess.run(
            [nvcc, '-E', *toolchain.COMPILERS['cuda'].language_flags(),
             str(source)], capture_output=True, text=True, timeout=60).stderr


def compiler(backend: str) -> str:
    """The device compiler of `backend`, one that takes our kernels."""
    _marked('toolchain', 'gpu')
    entry = toolchain.COMPILERS[backend]
    found = installed(backend)
    if found is None:
        pytest.skip(f'{entry.binary} not found; set ${entry.env[0]}')
    if backend == 'cuda' and _nvcc_lacks_the_header(found):
        pytest.skip(f'{entry.binary} is older than <{_HEADER}>, which the '
                    f"runtime's header includes")
    return found


def program(name: str) -> str:
    """A tool of a vendor's that no variable names."""
    _marked('toolchain', 'gpu')
    found = shutil.which(name)
    if found is None:
        pytest.skip(f'{name} not found')
    return found


#: The first CUDA release that builds a target with one architecture's own
#: features: an older one lists the plain target and refuses this
#: ("Unsupported gpu architecture"), as 12.4 refuses sm_100a.
_RELEASE = {'sm_90a': (12, 0), 'sm_100a': (12, 8)}

#: And the first that knows the targets of a family, `sm_100f` and the like.
_RELEASE_OF_FAMILIES = (12, 9)


@functools.lru_cache(maxsize=None)
def _nvcc_builds(nvcc: str) -> Tuple[List[str], Tuple[int, int]]:
    """The plain targets `nvcc` lists, and its release."""
    def said(option):
        return subprocess.run([nvcc, option], capture_output=True, text=True,
                              timeout=60).stdout

    release = re.search(r'release (\d+)\.(\d+)', said('--version'))
    return (said('--list-gpu-code').split(),
            (int(release[1]), int(release[2])) if release else (0, 0))


def nvcc(arch: str) -> str:
    """An nvcc that builds for `arch`."""
    found = compiler('cuda')
    listed, release = _nvcc_builds(found)
    needed = _RELEASE.get(arch, _RELEASE_OF_FAMILIES if arch.endswith('f')
                          else (0, 0))
    if arch.rstrip('af') not in listed or release < needed:
        pytest.skip(f'nvcc {release[0]}.{release[1]} builds no {arch}')
    return found


def nvcc_release() -> Tuple[int, int]:
    """Of the nvcc that builds the tests' kernels: (12, 6)."""
    return _nvcc_builds(compiler('cuda'))[1]


def cuobjdump(binary: Path, listing: str = '-sass') -> str:
    """What is in an object nvcc built: its instructions, or with `-ptx` the
    text they were made of."""
    beside = Path(compiler('cuda')).parent / 'cuobjdump'
    tool = shutil.which('cuobjdump') or shutil.which(beside)
    if tool is None:
        pytest.skip('cuobjdump not found')
    return subprocess.run([tool, listing, str(binary)], capture_output=True,
                          text=True, timeout=600).stdout


def amd_compile(source: str, arch: str, where: Path,
                *flags: str) -> subprocess.CompletedProcess:
    """hipcc over `source` for `arch`, its assembly to the standard output;
    `where` is a directory of the test's own."""
    hipcc = compiler('hip')
    path = where / f'{arch}.hip'
    path.write_text(source)
    run = subprocess.run(
        [hipcc, '-O3', '-std=c++17', f'--offload-arch={arch}', '-I',
         toolchain.include_dir(), *flags, '--cuda-device-only', '-S', '-o',
         '-', str(path)], capture_output=True, text=True, timeout=1200)
    # In the compiler's own words: hipcc repeats the command that failed, and
    # that names the target.
    said = re.sub(r'(?m)^failed to execute:.*$', '', run.stderr)
    if run.returncode and re.search(r'offload[- ]arch|unsupported .*arch|'
                                    r'invalid target ID', said):
        pytest.skip(f'hipcc does not know {arch}')
    return run


def amd_assembly(source: str, arch: str, where: Path, *flags: str) -> str:
    """What hipcc makes of `source` for `arch` (`amd_compile`)."""
    run = amd_compile(source, arch, where, *flags)
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


def amd_clang() -> str:
    """A clang that compiles HIP code for AMD's devices and needs no ROCm for
    it: enough for a header of ours, and not for a kernel."""
    _marked('toolchain')
    for name in ('clang++', 'clang'):
        found = shutil.which(name)
        if found is not None and subprocess.run(
                [found, '-x', 'hip', '--offload-arch=gfx942',
                 '--offload-device-only', '-nogpulib', '-nogpuinc', '-S',
                 '-o', '-', '-'], input='', capture_output=True, text=True,
                timeout=60).returncode == 0:
            return found
    pytest.skip('no clang that compiles HIP device code for AMDGPU')


def instructions(assembly: str) -> List[str]:
    """The lines of an assembly that are neither labels nor comments."""
    return [line.strip() for line in assembly.splitlines()
            if line.startswith('\t') and not line.strip().startswith(';')]


# ----------------------------------------------------------------------
# Devices
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Device:
    """A device of this machine for a test that builds its own program."""
    gpu: gpu_detect.DetectedGPU

    @property
    def arch(self) -> str:
        return self.gpu.arch

    def run(self, *command, timeout: float = 600,
            **environment) -> subprocess.CompletedProcess:
        """Run a program that finds this device and no other."""
        return subprocess.run(
            [str(part) for part in command], capture_output=True, text=True,
            timeout=timeout, env={
                **os.environ, **environment,
                **gpu_detect.only(self.gpu.vendor, self.gpu.index)})


@functools.lru_cache(maxsize=None)
def _devices(vendor: str) -> List[gpu_detect.DetectedGPU]:
    return {'nvidia': gpu_detect.detect_nvidia,
            'amd': gpu_detect.detect_amd}[vendor]()


def nvidia(at_least: int = 0, exactly: str = '') -> Device:
    """The first NVIDIA device a run may take that is new enough: `at_least`
    80 for sm_80 and what came after it, or `exactly` one architecture."""
    _marked('gpu')
    for gpu in _devices('nvidia'):
        if int(gpu.arch[3:]) >= at_least and exactly in ('', gpu.arch):
            return Device(gpu)
    pytest.skip(f'no {exactly} GPU' if exactly
                else f'no GPU of sm_{at_least} or newer' if at_least
                else 'no NVIDIA GPU')


def amd(exactly: str = '') -> Device:
    """The first AMD device a run may take, or the first of `exactly` one
    architecture."""
    _marked('gpu')
    for gpu in _devices('amd'):
        if exactly in ('', gpu.arch):
            return Device(gpu)
    pytest.skip(f'no {exactly} GPU' if exactly else 'no AMD GPU')


# ----------------------------------------------------------------------
# Room
# ----------------------------------------------------------------------

#: How much more a process may hold behind a test than when it was last
#: cleared of what tests have left.
LEFT = 100 << 20


def held() -> int:
    """The bytes this process holds; none where the system does not say."""
    try:
        pages = Path('/proc/self/statm').read_text().split()[1]
    except OSError:
        return 0
    return int(pages) * os.sysconf('SC_PAGE_SIZE')


class Clearing:
    """A pytest plugin: what a test with large builds leaves goes ahead of the
    next one.  The objects of a build refer to each other in rings.  Python
    looks for the old ones among them the less often the more a process holds,
    and the room they had, the allocator keeps for this process."""

    def __init__(self):
        self.held = held()

    def pytest_runtest_logfinish(self):
        if held() > self.held + LEFT:
            gc.collect()
            trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
            if trim is not None:
                trim(0)
            self.held = held()


#: The memory a worker of a run is counted with, its compiler's included.  By
#: itself it holds up to 1 GB behind a test, and 2 GB within the few that take
#: the most.
WORKER = 2 << 30


def _groups(root: Path) -> Iterator[Path]:
    """The control group this process is in, and those around it: a container
    is one, and each may set a limit."""
    top = root / 'sys/fs/cgroup'
    for line in (root / 'proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            group = top / line[len('0::'):].strip('/')
            yield group
            while group != top:
                group = group.parent
                yield group


def _cores(root: Path) -> int:
    """The whole cores this process may use."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    for group in _groups(root):
        try:
            quota, period = (group / 'cpu.max').read_text().split()
        except OSError:
            continue
        if quota != 'max':
            cores = min(cores, int(quota) // int(period))
    return cores


def _memory(root: Path) -> int:
    """The bytes this process and those it starts may still take."""
    def fields(path):
        return {name.rstrip(':'): int(value) for name, value, *_ in
                map(str.split, path.read_text().splitlines())}

    memory = fields(root / 'proc/meminfo')['MemAvailable'] << 10
    for group in _groups(root):
        try:
            limit = (group / 'memory.max').read_text().strip()
            taken = int((group / 'memory.current').read_text())
            # Files that were read and are let go of for the asking.
            cached = fields(group / 'memory.stat')['inactive_file']
        except OSError:
            continue
        if limit != 'max':
            memory = min(memory, int(limit) - taken + cached)
    return memory


def workers(root: Path = Path('/')) -> int:
    """How many processes of a run there is room for: one a core, as far as
    the memory goes (`WORKER`).  One too many, and the system kills one of
    them, which ends the run, or stops answering at all."""
    try:
        return max(1, min(_cores(root), _memory(root) // WORKER))
    except OSError:
        # No Linux: the memory is not known.
        return os.cpu_count() or 1

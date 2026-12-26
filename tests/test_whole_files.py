# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Two runs that build one program at the same time, in one directory
(`harness.whole_files`).

What takes the compiler's place here runs a whole second build in the middle
of one command of the first, where half of the command's output is written.
No file the first has may be written again under its hands, and the program
the second one hands back is whole and stays."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from harness import toolchain, whole_files

TOOLS = Path(__file__).resolve().parent.parent / 'tools'
for extra in (str(TOOLS / 'bench'), str(TOOLS)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import build as bench_build  # noqa: E402
import test_bench_build as bb  # noqa: E402

#: What a compiler writes of its output at a time: twice, and it is whole.
HALF = 'half of it\n'

#: A time in nanoseconds that no file written by now has.
LONG_AGO = 10 ** 18


class Compiler:
    """Runs `again`, a build, in the middle of its command number `at`."""

    def __init__(self, again, at):
        self.again, self.at, self.commands = again, at, 0
        self.program = None

    def __call__(self, command, **kwargs):
        out = Path(command[command.index('-o') + 1])
        for name in command:
            if name.endswith('.o') and name != str(out):
                assert Path(name).read_text() == 2 * HALF, name
        with open(out, 'w') as half:
            half.write(HALF)
            half.flush()
            if self.commands == self.at:
                self.commands += 1
                self.program = self.beside(out)
            else:
                self.commands += 1
            half.write(HALF)
        return subprocess.CompletedProcess(command, 0, '', '')

    def beside(self, out):
        """The second build's program; the first's files are held open."""
        files = {path: open(path) for path in out.parent.iterdir()
                 if path != out}
        for path in files:
            os.utime(path, ns=(LONG_AGO, LONG_AGO))
        program = self.again()
        assert program.read_text() == 2 * HALF
        for path, held in files.items():
            assert os.fstat(held.fileno()).st_mtime_ns == LONG_AGO, path
            held.close()
        return program, program.stat().st_ino


def judged(first, compiler):
    """The program of the build that was interrupted is the other's, and
    nothing is left beside the build's own files."""
    program, inode = compiler.program
    assert first == program
    assert first.stat().st_ino == inode
    assert first.read_text() == 2 * HALF
    for path in first.parent.iterdir():
        assert not re.search(r'\.[0-9a-f]{12}(\.|$)', path.name), path


# The kernel, the driver, the auxiliary, the link.
@pytest.mark.parametrize('at', range(4))
def test_two_runs_of_the_benchmark(monkeypatch, tmp_path, at):
    unit = bb._unit(('a', 'square_notrans'))

    def build():
        built = bench_build.build(unit, cache=tmp_path, jobs=1)
        assert not built.error and built.workloads[0].ok
        return built.exe

    compiler = Compiler(build, at)
    monkeypatch.setattr(bench_build, 'compiler_binary', lambda which: 'cc')
    monkeypatch.setattr(subprocess, 'run', compiler)
    judged(build(), compiler)
    assert compiler.commands == 8


@pytest.mark.parametrize('backend,arch', [
    ('cuda', 'sm_90'), ('hip', 'gfx942'), ('oneapi', 'pvc'), ('acpp', 'pvc')])
def test_two_workers_of_a_test_session(monkeypatch, tmp_path, backend, arch):
    inputs = toolchain.BuildInputs(
        workdir=tmp_path, includes_src='', kernel_src='kernel',
        header_src='header', launcher_src='launcher', driver_src='driver',
        target=toolchain.Target(backend, arch, '', 0, ''),
        tensorforge_include=tmp_path / 'include')

    def build():
        return toolchain.build(inputs, tmp_path / 'cache')

    compiler = Compiler(build, 0)
    monkeypatch.setattr(toolchain, 'installed', lambda which: 'cc')
    monkeypatch.setattr(subprocess, 'run', compiler)
    judged(build(), compiler)
    assert compiler.commands == 2


def test_a_command_that_fails_has_no_output(monkeypatch, tmp_path):
    def fails(command, **kwargs):
        Path(command[-1]).write_text(HALF)
        return subprocess.CompletedProcess(command, 1, '', 'no')

    monkeypatch.setattr(subprocess, 'run', fails)
    assert whole_files.make(['cc'], tmp_path / 'a.o').returncode == 1
    assert not list(tmp_path.iterdir())


def test_a_file_nobody_finished_is_not_there(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with whole_files.into(tmp_path / 'a.cu') as part:
            part.write_text(HALF)
            raise KeyboardInterrupt
    assert not list(tmp_path.iterdir())


def test_a_file_is_written_beside_its_place_and_with_its_suffix(tmp_path):
    """A compiler goes by the suffix, and a file is moved to its place in one
    step only within one file system."""
    path = tmp_path / 'a.cu'
    with whole_files.into(path) as one, whole_files.into(path) as other:
        assert one.parent == other.parent == tmp_path
        assert one.suffix == other.suffix == '.cu'
        assert len({one, other, path}) == 3

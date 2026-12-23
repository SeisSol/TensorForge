# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A test that needs a compiler asks whether the machine has one.

A variable that names a compiler that is not there is how a run without one
is told to do without (`TF_NVCC=/nonexistent/nvcc`).  Taken for a compiler,
the name is found and cannot be started, and every test that needs it fails
in place of being skipped.
"""

from __future__ import annotations

import pytest

from harness import syntax, toolchain
from tensorforge.toolchain import COMPILERS

BACKENDS = sorted(COMPILERS)


@pytest.fixture
def named(monkeypatch, tmp_path):
    """Name a compiler for `backend`, one that is there or one that is not."""
    def name(backend, there):
        program = tmp_path / COMPILERS[backend].binary
        if there:
            program.write_text("#!/bin/sh\n")
            program.chmod(0o755)
        for variable in COMPILERS[backend].env:
            monkeypatch.setenv(variable, str(program))
        return str(program)
    return name


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_named_compiler_that_is_not_there_is_none(named, backend):
    named(backend, there=False)
    assert toolchain.installed(backend) is None
    assert syntax.device_compiler(backend) is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_named_compiler_that_is_there_is_taken(named, backend):
    program = named(backend, there=True)
    assert toolchain.installed(backend) == program


def test_a_backend_nothing_compiles_has_no_compiler():
    assert toolchain.installed("fortran") is None

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Does the *wrapped* output compile with a second stage?

`test_syntax` compiles every case as the defaults build it, and so what the
wrap pass emits: the peel ahead of the loop, the pointers bound for the next
element, the carried tokens and flag words.  `enable_multibuffer` adds a
second stage where the copies are asynchronous, which the loop carries, and
the windows into it.  It is off by default, and without a compile "the pass
accepted this loop" would be a claim about the IR rather than about the code.

Such a claim can be wrong and still render: a peel that names a pointer whose
binding comes later, or the copy of a declaration that kept the original's
name.  A compile catches either in a second.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

import pytest

from harness import UNSUPPORTED, syntax
from tensorforge.common.context import Context, Options
from tensorforge.generators.generator import Generator

CASES = Path(__file__).resolve().parent / "cases"

pytestmark = pytest.mark.skipif(
    syntax.compiler() is None,
    reason="no host compiler available for a syntax check")

#: Where copies are asynchronous: anywhere else the second stage changes
#: nothing.
BACKEND, ARCH = "cuda", "sm_86"
STAGED = dict(enable_wrap_loads=True, enable_multibuffer=True)


def _generate(mod, options):
    ctx = Context(arch=ARCH, backend=BACKEND,
                  fp_type=getattr(mod, "DTYPE", None),
                  options=Options(**options))
    gen = Generator(mod.descr_list(), ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    return gen.get_kernel()


def _cases():
    for path in sorted(CASES.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location("ws_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(mod)
        except Exception:
            continue
        if hasattr(mod, "NAME") and hasattr(mod, "descr_list"):
            yield mod


@pytest.mark.parametrize("name", [m.NAME for m in _cases()])
def test_wrapped_kernel_is_well_formed(name):
    mod = next((m for m in _cases() if m.NAME == name), None)
    assert mod is not None

    try:
        kernel = _generate(mod, STAGED)
    except UNSUPPORTED as exc:
        # Only a skip if it fails *both* ways.  A case that generates without
        # the pass and not with it is a regression the pass caused, and
        # skipping on any exception is how this test would hide exactly what
        # it exists to find: a wrapped kernel nothing compiles can carry a
        # name nothing declares, and a skip here is the same hole one level
        # in.
        try:
            _generate(mod, dict(enable_wrap_loads=False))
        except UNSUPPORTED:
            pytest.skip(f"does not generate either way: {type(exc).__name__}")
        raise AssertionError(
            f"{name} generates with the wrap pass off and not on: "
            f"{type(exc).__name__}: {exc}") from exc

    if not kernel:
        pytest.skip("no kernel section")

    result = syntax.check_kernel(kernel, BACKEND, name)
    if result.ok is None:
        pytest.skip(result.reason)

    assert result.ok, (
        f"{name} does not compile with {STAGED}:\n"
        f"{result.stderr}")

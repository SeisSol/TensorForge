# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A run is red for a failure that is not on the list, and for nothing else.

`known_failures.txt` names the tests that fail and why, and `conftest.py`
expects them to.  Three things can go wrong with that without a word: a
failure nobody listed is swallowed, a listed one still turns the run red, or
an entry outlives its test and excuses nothing.  The first two are asked of a
session of three tests run with the suite's own `conftest.py`, the last of the
list as it is.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import conftest
from harness import known_failures

HERE = Path(__file__).resolve().parent

_TESTS = """
import pytest

@pytest.mark.parametrize("n", [1, 2])
def test_listed(n):
    assert n == 1

def test_other():
    assert {holds}
"""

_LIST = """# a remark
The first reason, which goes
on in a second line.
    test_sample.py::test_listed[1]
    test_sample.py::test_listed[2]
"""


def session(where, sample, *arguments, known="", above=False):
    """A run of the tests `sample` under a copy of the suite's settings, with
    the list `known` and started in `tests/` or the directory above: the
    return code of pytest, and what it printed."""
    tests = where / "tests"
    shutil.copytree(HERE / "harness", tests / "harness",
                    ignore=shutil.ignore_patterns("__pycache__"))
    # The harness imports the last one from beside it.
    for name in ("conftest.py", "pytest.ini", "sycl_oracle.py"):
        shutil.copy(HERE / name, tests / name)
    (tests / "known_failures.txt").write_text(known)
    (tests / "test_sample.py").write_text(sample)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PYTEST_") and k != conftest.MUTATION_RUN}
    env[conftest.TARGETS_ENV] = "[]"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE.parent / "src"), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
         *arguments],
        cwd=where if above else tests, env=env, capture_output=True,
        text=True, timeout=300)
    return run.returncode, run.stdout + run.stderr


@pytest.mark.parametrize("workers", ["0", "2"])
@pytest.mark.parametrize("above", [False, True], ids=["in-tests", "above"])
def test_a_listed_failure_does_not_fail_the_run(tmp_path, workers, above):
    """`[2]` fails and is listed, `[1]` is listed and passes: the run is
    green, and names `[1]` as an entry to take off -- with one process and
    with several, started in `tests/` and from the directory above."""
    code, out = session(tmp_path, _TESTS.replace("{holds}", "True"),
                        "-n", workers, known=_LIST, above=above)
    assert code == 0, out
    assert "1 passed, 1 xfailed, 1 xpassed" in out, out
    named = out.split("known failures that passed", 1)[1]
    assert "test_sample.py::test_listed[1]" in named, out
    assert "test_sample.py::test_listed[2]" not in named, out


@pytest.mark.parametrize("workers", ["0", "2"])
def test_any_other_failure_does(tmp_path, workers):
    code, out = session(tmp_path, _TESTS.replace("{holds}", "False"),
                        "-n", workers, known=_LIST)
    assert code == 1, out
    assert "1 failed, 1 xfailed, 1 xpassed" in out, out
    assert "FAILED test_sample.py::test_other" in out, out


_DEVICES = """
import pytest

@pytest.mark.parametrize("where", [
    "cuda-sm_86-dev0", "cuda-sm_86-dev1-o4", "cuda-sm_86-dev12", "cuda-sm_90-dev0"])
def test_on(where):
    assert not where
"""


def test_a_device_is_listed_for_all_of_its_architecture(tmp_path):
    """One GPU here and four there, each with an id of its own."""
    code, out = session(tmp_path, _DEVICES, known=(
        "Its compiler.\n    test_sample.py::test_on[cuda-sm_86-dev0]\n"
        "    test_sample.py::test_on[cuda-sm_86-o4]\n"))
    assert code == 1 and "1 failed, 3 xfailed" in out, out
    assert "FAILED test_sample.py::test_on[cuda-sm_90-dev0]" in out, out


def test_a_reason_stands_over_the_ids_below_it(tmp_path):
    path = tmp_path / "list.txt"
    path.write_text(_LIST + "\nAnother.\n    test_b.py::test_x\n")
    first = "The first reason, which goes on in a second line."
    assert known_failures.read(path) == {
        "test_sample.py::test_listed[1]": first,
        "test_sample.py::test_listed[2]": first,
        "test_b.py::test_x": "Another."}


@pytest.mark.parametrize("text,said", [
    ("    test_a.py::test_x\n", "has no reason"),
    ("Why.\n    test_a.py::test_x\nAnd.\n    test_a.py::test_x\n",
     "is listed twice"),
    ("Why.\n    test_a.py::test_x\nNothing below.\n", "no test stands under"),
    ("Why.\n    test_a.py::test_x[hip-gfx942-dev0]\nAnd.\n"
     "    test_a.py::test_x[hip-gfx942-dev1]\n", "is listed twice"),
])
def test_an_entry_that_says_nothing_is_refused(tmp_path, text, said):
    path = tmp_path / "list.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=said):
        known_failures.read(path)


def _without_a_test(known, collected, varying):
    """The listed ids no test has, in the files that were collected.  One of
    a `varying` test may be another machine's."""
    files = {name.split("::")[0] for name in collected}
    return sorted(name for name in known if name not in collected
                  and name.split("::")[0] in files
                  and name.split("[")[0] not in varying)


def test_every_entry_names_a_test(request):
    """A test that is renamed leaves its old id behind.  The list then excuses
    nothing there, and the new id is a new failure; asked before that."""
    known = known_failures.read()
    gone = sorted(name for name in known
                  if not (HERE / name.split("::")[0]).is_file())
    assert not gone, f"no such file: {gone}"
    collected = request.config.stash[conftest.COLLECTED]
    assert known_failures.listed_id(request.node.nodeid,
                                    request.config.rootpath) in collected
    if any("::" in arg for arg in request.config.args):
        pytest.skip("single tests were asked for, and the rest not collected")
    gone = _without_a_test(known, collected,
                           request.config.stash[conftest.VARYING])
    assert not gone, f"no test has the id: {gone}"


def test_an_id_without_a_test_is_seen():
    collected = {"test_a.py::test_x[1]", "test_b.py::test_y",
                 "test_b.py::test_z[no-target]"}
    listed = ["test_a.py::test_x[1]", "test_a.py::test_x[2]",
              "test_b.py::test_z[cuda-sm_86]", "test_c.py::test_z"]
    assert _without_a_test(listed, collected, {"test_b.py::test_z"}) == [
        "test_a.py::test_x[2]"]

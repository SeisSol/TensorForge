# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Pytest wiring for the TensorForge end-to-end harness.

Discovery flow:

1. At session start, find GPUs (``gpu_detect``) and probe available
   toolchains (``toolchain.discover_targets``). The result is cached on
   pytest's config-cache so repeated runs skip the probe compile.
2. Walk ``tests/cases/**/*.py``; each file is one case module.
3. ``pytest_generate_tests`` parametrizes every test taking a
   ``case``/``target`` fixture pair across the cross product.

The build cache lives under ``~/.cache/tensorforge-tests`` by default;
override with ``TF_TEST_CACHE``. Failing runs leave artifacts under
``<cache>/_failures/<case>-<target>/``.

When no GPU + toolchain combination is present, all GPU-bound tests
are skipped with a clear reason — ``pytest`` itself still runs (and
``test_layout_roundtrip`` and ``test_reference_matches_einsum`` in
``test_kernels.py`` exercise the host-only pieces).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

from harness import known_failures, machine
from harness.corpus import Corpus
from harness.gpu_detect import detect_all
from harness.toolchain import Target, discover_targets
from harness.trials import Trials


HERE = Path(__file__).parent
CASES_ROOT = HERE / "cases"

# The tests stand in folders, and one module of them reads another by its name.
sys.path += sorted({str(path.parent) for path in HERE.glob("*/test_*.py")})

# Default cache root: per-user, survives across sessions, easy to nuke.
_CACHE_ROOT = Path(os.environ.get(
    "TF_TEST_CACHE",
    str(Path.home() / ".cache" / "tensorforge-tests"),
))

# What the verifier finds in a body that a test builds is an error, wherever
# the text would have come out right all the same (`Options.ir_verify`).
os.environ.setdefault("TF_IR_VERIFY", "ends")

# tensorforge_aux.{cu,cpp} sit here; the build needs the include dir.
TENSORFORGE_INCLUDE = HERE.parent / "src" / "tensorforge" / "include"


# ----------------------------------------------------------------------
# Case discovery
# ----------------------------------------------------------------------

def _load_case(path: Path):
    """Load a case file as a module without polluting ``sys.modules`` globally."""
    rel = path.relative_to(HERE).with_suffix("")
    mod_name = "tf_cases__" + ".".join(rel.parts)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load case {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _discover_cases() -> list:
    cases = []
    for path in sorted(CASES_ROOT.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = _load_case(path)
        if not hasattr(mod, "NAME") or not hasattr(mod, "descr_list"):
            continue       # not a case file
        cases.append(mod)
    return cases


# ----------------------------------------------------------------------
# Target discovery (session-cached)
# ----------------------------------------------------------------------

#: The targets the controller discovered, as JSON, for the workers it starts.
#: Under xdist every worker is a session of its own, and each one used to probe
#: on its own: `nvidia-smi` under load could take longer than its timeout in one
#: of them, which then collected no tests for that GPU -- and xdist stops the
#: whole run when its workers collect different tests.  The probe compiles of
#: the workers also shared one scratch directory.  Discovered once and handed
#: down, every worker collects the same.
TARGETS_ENV = "TF_TEST_TARGETS_JSON"


def targets_to_json(targets: List[Target]) -> str:
    return json.dumps([dataclasses.asdict(t) for t in targets])


def targets_from_json(text: str) -> List[Target]:
    return [Target(**fields) for fields in json.loads(text)]


def _discover_targets_session(config) -> List[Target]:
    """Probe once per pytest session; cache on config for the run.  A worker
    takes what its controller found (`TARGETS_ENV`)."""
    cached = getattr(config, "_tf_targets", None)
    if cached is not None:
        return cached
    handed = os.environ.get(TARGETS_ENV)
    if handed is not None:
        config._tf_targets = targets_from_json(handed)
        return config._tf_targets
    gpus = detect_all()
    # `TF_TEST_BACKENDS=esimd,oneapi` keeps a run to the lowerings asked for:
    # on an Intel device both SYCL generators are targets, and a comparison
    # of one against the other is a run of each.
    asked = os.environ.get("TF_TEST_BACKENDS")
    backends = [b.strip() for b in asked.split(",") if b.strip()] if asked else None
    targets = discover_targets(gpus, _CACHE_ROOT / "probe", backends=backends)
    config._tf_targets = targets
    return targets


# ----------------------------------------------------------------------
# Pytest hooks
# ----------------------------------------------------------------------

#: How many objects have to be made that are still there before Python looks
#: for rings among the young ones that nothing refers to.  A build makes
#: millions and leaves few rings: with the 700 of Python 3.10 a sixth of the
#: time of a test that builds a lot goes into looking for them.  Python 3.14
#: takes as long with either number.
YOUNG = 10_000


def pytest_configure(config):
    """The controller discovers the targets before xdist starts its workers,
    which inherit its environment and so the same list (`TARGETS_ENV`)."""
    if sys.version_info < (3, 14):
        gc.set_threshold(YOUNG)
    config.pluginmanager.register(machine.Clearing())
    if hasattr(config, "workerinput") or TARGETS_ENV in os.environ:
        return
    os.environ[TARGETS_ENV] = targets_to_json(_discover_targets_session(config))


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers():
    """`-n auto`: as many workers as there is room for.  xdist by itself
    starts one a core, whatever they hold together; what its own variable
    says goes first there and here."""
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None
    return machine.workers()


def seissol_target(named: str) -> Tuple[str, str]:
    """The architecture and the backend of `hip/gfx942`."""
    backend, _, arch = named.partition("/")
    if backend not in ("cuda", "hip", "oneapi") or not arch:
        raise argparse.ArgumentTypeError(
            f"{named!r} is no architecture of cuda, hip or oneapi")
    return arch, backend


def part(named: str) -> Tuple[int, int]:
    """The two numbers of `2/3`."""
    k, _, n = named.partition("/")
    if not (k.isdecimal() and n.isdecimal() and 1 <= int(k) <= int(n)):
        raise argparse.ArgumentTypeError(
            f"{named!r} is no part of a whole, as 2/3 is")
    return int(k), int(n)


def pytest_addoption(parser):
    parser.addoption(
        "--part", metavar="K/N", type=part, default=(1, 1),
        help="run the Kth of N parts of the tests that were asked for: one "
             "of N runs, on as many machines, that together run them all")
    parser.addoption(
        "--snapshot-update", action="store_true", default=False,
        help="rewrite the kernels shown under tests/snapshots/ instead of "
             "comparing against them")
    parser.addoption(
        "--seissol", action="store_true", default=False,
        help="every recorded SeisSol kernel: built for every target "
             "(test_seissol_suite.py), and run on the host oracle against "
             "NumPy, orders 3 to 6 (test_seissol_numbers.py); hours. Without "
             "it a sample is built and run, and everything is read")
    parser.addoption(
        "--seissol-results", metavar="FILE", default=None,
        help="keep in FILE what each kernel on the host oracle came to, and "
             "take from it what is there already: a run that was stopped goes "
             "on, and after a change of the generator only the kernels whose "
             "code changed run again")
    parser.addoption(
        "--seissol-target", metavar="BACKEND/ARCH", type=seissol_target,
        help="build the kernels that test_seissol_numbers.py runs on the host "
             "oracle for this architecture of cuda, hip or oneapi and not for "
             "cuda/sm_90")


# `tools/mutation_check.py` writes this while a source file is deliberately
# broken, and removes it when the run finishes.  It survives a killed run --
# which is exactly when it matters.
MUTATION_LOCK = Path(__file__).resolve().parents[1] / ".mutation-in-progress"

#: Set by `tools/mutation_check.py` in the environment of the tests it runs
#: on a tree it broke on purpose: the lock is then held by a run that is
#: alive, and those tests are the point of it.
MUTATION_RUN = "TF_MUTATION_RUN"


def pytest_collection(session):
    """Refuse to run on a tree a killed mutation run left broken.

    The harness restores its own mutations on the next invocation, which
    covers the case where the next thing you run is the harness. It is not,
    usually: it is pytest, and then every result in the session describes
    source nobody meant to test. A symptom may be a snapshot that differs --
    indistinguishable from the difference a deliberate change makes.

    Refusing is right rather than restoring silently: the tree may also hold
    edits made since, and guessing which is which is not this hook's job.

    The harness's own tests run while the lock is held, and are told apart
    by `MUTATION_RUN`: refused, they would test nothing, and a refusal exits
    nonzero just as a failure does.
    """
    if not MUTATION_LOCK.exists() or os.environ.get(MUTATION_RUN):
        return
    paths = [p for p in MUTATION_LOCK.read_text().split("\n") if p]
    raise pytest.UsageError(
        "a mutation run was killed and left "
        f"{len(paths)} file(s) deliberately broken:\n  "
        + "\n  ".join(paths)
        + "\n\nRestore them, then remove the lock:\n"
        f"  git checkout -- {' '.join(paths)}\n"
        f"  rm {MUTATION_LOCK}\n"
        "or re-run tools/mutation_check.py, which restores them itself.")


#: Every test the run collected, spelled as the list of known failures spells
#: it, `-k` and `-m` aside (`test_known_failures.py`).
COLLECTED = pytest.StashKey[set]()

#: The functions among them that have other ids elsewhere: a test that runs on
#: a device has one for each device of the machine, and one of SeisSol's
#: kernels (`asked`) one for each the run was asked for.
VARYING = pytest.StashKey[set]()


def shares(item) -> str:
    """What a test has to be in one part of a run with: the others of its file
    where they make their builds once for all of them (`trial`), and the
    others of its case, whose code the run generates once (`sources`)."""
    if "trial" in getattr(item, "fixturenames", ()):
        return str(item.path)
    if "any_case" in getattr(item, "fixturenames", ()):
        return f"case {item.callspec.params['any_case'].NAME}"
    return item.nodeid


@pytest.hookimpl(hookwrapper=True)
def pytest_collection_modifyitems(config, items):
    """A failure the list names is expected (`known_failures.txt`): the test
    runs and does not fail the run.  Not strict, as a listed test may pass on
    a machine that lacks what it fails with elsewhere; what passes is named at
    the end instead.  Under xdist every worker marks what it collected.

    Of what `-k` and `-m` have left, `--part` takes every Nth test: tests
    that stand together cost about the same, a test's cases above all, so the
    parts take about as long as each other.  Those that share their builds
    count as one (`shares`)."""
    for item in items:
        if "target" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gpu)
    known = known_failures.read()
    ids = [known_failures.listed_id(item.nodeid, config.rootpath)
           for item in items]
    config.stash[COLLECTED] = set(ids)
    config.stash[VARYING] = {
        name.split("[")[0] for item, name in zip(items, ids)
        if {"target", "asked"}.intersection(getattr(item, "fixturenames", ()))}
    for item, name in zip(items, ids):
        if name in known:
            item.add_marker(pytest.mark.xfail(reason=known[name],
                                              strict=False))
    yield
    k, n = config.getoption("--part")
    turns = {}
    here, left = [], []
    for item in items:
        turn = turns.setdefault(shares(item), len(turns))
        (here if turn % n == k - 1 else left).append(item)
    if left:
        items[:] = here
        config.hook.pytest_deselected(items=left)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Say whose markers `harness.machine` looks at, ahead of the fixtures,
    which may ask it as well."""
    machine.asking = item


def _tell_github(terminalreporter):
    """The names of the tests that failed as a notice of the run, by one of
    GitHub's workflow commands: it stands beside the job, for everybody, where
    the log takes a login."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    failed = [report.nodeid for kind in ("failed", "error")
              for report in terminalreporter.stats.get(kind, ())]
    if failed:
        # A line break and a percent sign as the command spells them.
        names = "%0A".join(name.replace("%", "%25") for name in failed)
        terminalreporter.write_line(
            f"::error title={len(failed)} failed::{names}")


def pytest_terminal_summary(terminalreporter, config):
    """The listed tests that passed, so that they can be taken off the list."""
    _tell_github(terminalreporter)
    known = known_failures.read()
    passed = {known_failures.listed_id(report.nodeid, config.rootpath)
              for report in terminalreporter.stats.get("xpassed", ())}
    passed &= set(known)
    if not passed:
        return
    terminalreporter.section("known failures that passed")
    terminalreporter.write_line(
        "Take them off tests/known_failures.txt, unless they fail elsewhere:")
    for name in sorted(passed):
        terminalreporter.write_line(f"  {name}")


def pytest_report_header(config):
    targets = _discover_targets_session(config)
    if not targets:
        return "tensorforge: no GPU + toolchain combination detected"
    lines = ["tensorforge targets:"]
    for t in targets:
        lines.append(f"  - {t.id}  ({t.device_name})")
    return "\n".join(lines)


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = _discover_cases()
        params = []
        for c in cases:
            marks = []
            # Cases that hit known-broken pipeline paths set XFAIL=True
            # with a docstring-style XFAIL_REASON. Using ``strict=True``
            # turns the xpass into a hard failure once the path lights
            # up — a deliberate signal to drop the marker from the case.
            if getattr(c, "XFAIL", False):
                marks.append(pytest.mark.xfail(
                    reason=getattr(c, "XFAIL_REASON", "marked XFAIL by case"),
                    strict=True,
                    run=True,
                ))
            params.append(pytest.param(c, marks=marks, id=c.NAME))
        metafunc.parametrize("case", params)
    if "any_case" in metafunc.fixturenames:
        # Deliberately not the `case` fixture: that one carries the case's
        # XFAIL marker, which is a statement about *numerics on device*.
        # Generation is a separate question -- a case that is expected to
        # produce wrong results still has source to look at, and with
        # strict=True the marker would turn a passing check of it into a hard
        # XPASS failure.
        cases = _discover_cases()
        metafunc.parametrize("any_case", cases,
                             ids=[c.NAME for c in cases])
    if "target" in metafunc.fixturenames:
        targets = _discover_targets_session(metafunc.config)
        if not targets:
            # Parametrize with a single skip-marker so the test still
            # appears in the report rather than vanishing silently.
            metafunc.parametrize(
                "target",
                [pytest.param(None, marks=pytest.mark.skip(
                    reason="no usable GPU+toolchain target"))],
                ids=["no-target"],
            )
        else:
            metafunc.parametrize(
                "target", targets,
                ids=[t.id for t in targets],
            )


# ----------------------------------------------------------------------
# Shared fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def one_function(monkeypatch):
    """A kernel's text as that of one function, for a test that counts in it.
    On sm_90 and sm_100 many a kernel is written twice, under two launch
    bounds (`Options.ceiling_dispatch`), and on sm_100 many a one is built
    again on fewer lanes (`Options.lanes_dispatch`): what a test finds in its
    text it finds twice.  Asked for by the tests that need it alone: all
    others build what a caller gets."""
    monkeypatch.setenv("TF_CEILING_DISPATCH", "off")
    monkeypatch.setenv("TF_LANES_DISPATCH", "off")


@pytest.fixture
def per_element(monkeypatch):
    """Kernels over one element a multiplication, for a test that reads that
    form's text or what is decided for it.  Under CUDA on sm_90 and sm_100 a
    caller who asks for nothing gets the form that was measured to be the
    faster one (`Options.multi_element` `auto`), over a group of elements in
    many a kernel.  Asked for by the tests that need it alone, or by a file
    that is about the per-element form; all others build what a caller
    gets."""
    monkeypatch.setenv("TF_MULTI_ELEMENT", "off")


@pytest.fixture(scope="module")
def trial() -> Trials:
    """`Generator.trial` for the tests of a search that stand in for the
    compiler: it makes each build once for the tests of a file."""
    return Trials()


@pytest.fixture(scope="session")
def cache_root() -> Path:
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return _CACHE_ROOT


@pytest.fixture(scope="session")
def sources(request, tmp_path_factory) -> Corpus:
    """What the generator writes for a case, once in the run: xdist gives each
    of its workers a directory within the run's own."""
    own = tmp_path_factory.getbasetemp()
    shared = own.parent if hasattr(request.config, "workerinput") else own
    return Corpus(shared / "corpus")


@pytest.fixture(scope="session")
def tensorforge_include() -> Path:
    if not TENSORFORGE_INCLUDE.exists():
        pytest.skip(f"missing tensorforge include dir: {TENSORFORGE_INCLUDE}")
    return TENSORFORGE_INCLUDE

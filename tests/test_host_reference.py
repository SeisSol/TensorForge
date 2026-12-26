# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The host oracle states yateto's `=`, not "write where it was computed".

An oracle that assigned an operation's result over the box it computed and
kept whatever the destination held elsewhere would do exactly what a kernel
does that forgets the zeros an assignment owes, and agree with it: a kernel
like SeisSol's free-surface-gravity step, re-assigning a temporary from a
product one row supports and keeping the previous step's other rows, would
pass the host check and fail the GPU unit test.

Three rules, the ones `MultilinearBuilder._promised_box` makes the stores
keep: an assignment onto the tensor itself defines the whole tensor (zeros
where nothing was computed), one onto a slice defines that slice only, and an
accumulation defines nothing.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tensorforge.reference import descriptors as reference
from test_known_failures import session

ROOT = Path(__file__).resolve().parent.parent
HOST = ROOT / "tools" / "host"
# `prefix_bisect` imports `lockstep` from its own directory
if str(HOST) not in sys.path:
    sys.path.insert(0, str(HOST))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"host_{name}",
                                                  HOST / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _view(name, bbox, tbbox=((0,), (4,)), offset=(0,), sliced=False,
          is_tmp=False, shape=(4,)):
    return dict(name=name, alias=name, shape=list(shape),
                ashape=[h - l for l, h in zip(*tbbox)],
                tbbox=[list(tbbox[0]), list(tbbox[1])],
                bbox=[list(bbox[0]), list(bbox[1])], offset=list(offset),
                addressing="strided", is_tmp=is_tmp, storage=4,
                sliced=sliced, pack=None, data=None)


def _copy(dest, src, add=False):
    """`dest[i] (+)= src[i]`, as a capture writes it."""
    return dict(kind="multilinear", dest=dest, ops=[src], target=[[0]],
                permute=[[0]], add=add)


def _run(row, before):
    arrays = {"M": np.array(before, dtype=float),
              "b": np.array([5.0, 6.0, 7.0, 8.0])}
    reference.apply(row, arrays)
    return arrays["M"]


# `b` supports cell 0 only, so every row below computes M over [0, 1)
NARROW = _view("b", ((0,), (1,)), tbbox=((0,), (1,)))


def test_an_assignment_to_the_tensor_defines_all_of_it():
    row = _copy(_view("M", ((0,), (4,))), NARROW)
    assert _run(row, [9, 9, 9, 9]).tolist() == [5, 0, 0, 0]


def test_an_assignment_to_a_slice_defines_the_slice_only():
    # M(2:4) = b: view cell 0 is M[2], view cell 1 M[3], nothing else is ours
    row = _copy(_view("M", ((0,), (2,)), offset=(2,), sliced=True), NARROW)
    assert _run(row, [9, 9, 9, 9]).tolist() == [9, 9, 5, 0]


def test_a_slice_at_offset_zero_is_still_a_slice():
    row = _copy(_view("M", ((0,), (2,)), sliced=True), NARROW)
    assert _run(row, [9, 9, 9, 9]).tolist() == [5, 0, 9, 9]


def test_an_accumulation_defines_nothing():
    row = _copy(_view("M", ((0,), (4,))), NARROW, add=True)
    assert _run(row, [9, 9, 9, 9]).tolist() == [14, 9, 9, 9]


def test_a_factor_is_the_entry_its_view_names():
    """`M = b S[1, 2]`: a view over no axis, at an offset into a matrix."""
    row = _copy(_view("M", ((0,), (4,))), _view("b", ((0,), (4,))))
    row["ops"].append(_view("S", ((), ()), tbbox=((0, 0), (2, 3)),
                            offset=(1, 2), sliced=True, shape=(2, 3)))
    row["target"].append([])
    arrays = {"M": np.zeros(4), "b": np.arange(4.0),
              "S": np.arange(6.0).reshape(2, 3)}
    reference.apply(row, arrays)
    assert arrays["M"].tolist() == [0, 5, 10, 15]


def test_a_seed_lands_where_the_tensor_is_stored():
    rows = [_copy(_view("M", ((1,), (3,)), tbbox=((1,), (3,))), NARROW),
            _copy(_view("T", ((0,), (4,)), is_tmp=True), NARROW)]
    shapes = {"M": (4,), "T": (4,), "b": (4,)}
    storage = reference.storage_of(rows)
    arrays = {n: np.zeros(s) for n, s in shapes.items()}
    seeded = reference.seed_destinations(rows, arrays, shapes, storage, 3)
    assert seeded == {"M"}                  # a temporary has no entry value
    assert arrays["M"][0] == arrays["M"][3] == 0
    assert np.all(arrays["M"][1:3] != 0)


def _reassigned(read_between):
    """`M = b0; [out1 = M;] M = b1; out = M`, `M` a temporary and `b1` stored
    over one cell: yateto's `out` is `[b1[0], 0, 0, 0]`."""
    b1 = _view("b1", ((0,), (1,)), tbbox=((0,), (1,)))
    b0 = _view("b0", ((0,), (4,)))
    m = _view("M", ((0,), (4,)), is_tmp=True)
    rows = [_copy(m, b0)]
    if read_between:
        rows.append(_copy(_view("out1", ((0,), (4,))), m))
    return rows + [_copy(m, b1), _copy(_view("out", ((0,), (4,))), m)]


@pytest.mark.parametrize("read_between", [False, True])
def test_a_temporary_reassigned_from_a_narrower_product(read_between):
    # generated, run on every lane, and held to the reference: a kernel that
    # kept M's earlier cells would agree with a reference that kept them
    bisect = _load("prefix_bisect")
    rows = _reassigned(read_between)
    assert bisect.evaluate(rows, len(rows)) < 1e-6


@pytest.mark.parametrize("cell", [0, 3])
def test_a_cell_that_is_no_number_is_wrong_wherever_it_lies(cell, monkeypatch):
    """Neither tool calls a kernel right that leaves a NaN."""
    import lockstep
    read = lockstep.read

    def lost(*args):
        got = np.array(read(*args), dtype=float)
        got[cell] = np.nan
        return got

    monkeypatch.setattr(lockstep, "read", lost)
    rows = _reassigned(False)
    assert _load("prefix_bisect").evaluate(rows, len(rows)) == np.inf

    validate = _load("validate_dump")
    whole = ((0,), (4,))
    monkeypatch.setattr(validate.reference, "load", lambda *_: [
        _copy(_view("m0", whole), _view("m1", whole))])
    for step in ("extract", "flatten_batching"):
        monkeypatch.setattr(lockstep, step, lambda *_: "")
    monkeypatch.setattr(lockstep, "run", lambda *_: None)
    read = lambda *_: np.zeros(4)
    assert validate.check("", "", "") == (np.inf, [("m0", np.inf)])


_ASKS = """
from tensorforge.reference import kernel_eval

def _run():
    memory = kernel_eval.evaluate_wave('''void kernel(float* m0, float* m1) {
  m0[threadIdx.x] = 1.0e9f;
  m1[threadIdx.x] = 0.0f;
}
''', 4, globals_only=True)
    return {at: value for at, value in memory.items() if at[0] == "m0"}

def test_every_cell():
    assert all(abs(value / 1e9 - 1) < 1e-4 for value in _run().values())

def test_two_builds():
    assert _run() == _run()

def test_past_a_nan():
    assert not any(abs(value / 1e9 - 1) > 1e-4 for value in _run().values())

def test_the_first_cell():
    assert _run()["m0", 0] == 1e9

def test_how_many():
    assert len(_run()) == 4

def test_nothing():
    pass
"""


@pytest.mark.parametrize("by, blind", [
    ("nan", {"how_many", "past_a_nan"}),
    ("shift", {"how_many"}),
    ("last", {"how_many", "the_first_cell"})])
def test_blind_tests_are_named(by, blind, tmp_path, monkeypatch):
    """Those that asked for numbers and pass whatever they are, over the
    processes of a run."""
    monkeypatch.setenv("TENSORFORGE_SPOIL_BY", by)
    monkeypatch.setenv("PYTHONPATH", str(HOST))
    code, out = session(tmp_path, _ASKS, "-p", "blind_tests", "-n", "2")
    assert code == 1, out
    named = out.split("passed with spoiled numbers", 1)[1]
    assert set(re.findall(r"^ +1  test_sample\.py::test_(\w+)$", named,
                          re.M)) == blind, out


def test_blind_tests_from_the_command_line():
    run = subprocess.run(
        [sys.executable, str(HOST / "blind_tests.py"), "test_compare.py",
         "-p", "no:cacheprovider", "-k", "a_share_of_the_larger_number"],
        capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "7 passed" in run.stdout and "\n0 tests\n" in run.stdout


def test_the_lane_count_is_the_kernels_own():
    lockstep = _load("lockstep")
    src = ('    // tensorforge-meta: {"launch":{"threads_per_mult":4},'
           '"version":"0.0.1\\n"}\n')
    assert lockstep.lanes_of(src) == 4
    assert lockstep.lanes_of("no meta line") == lockstep.THREADS

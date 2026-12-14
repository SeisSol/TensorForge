# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`tools/mutation_check.py` against the guard in `tests/conftest.py`.

The guard refuses to collect on a tree a killed mutation run left broken, and
it took the harness's own runs for that: the lock is held while the tests
run.  Every mutation was refused at collection, a refusal exits nonzero as a
failure does, and so every one was reported caught, in a second each.  Held
here: the guard lets a live run through and still refuses a stale lock, the
harness marks the runs it makes, and a run that tested nothing is not a
catch.  And the timeout (`TF_MUTANT_TIMEOUT`): a run that hangs is counted as
caught and named apart, and a synthetic group whose mutation hangs its test --
which starts a process of its own besides, as pytest-xdist's workers are --
is stopped at a short timeout with nothing of it left running.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import conftest                                   # same directory as this file

ROOT = Path(__file__).resolve().parent.parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        'mutation_check_under_test', ROOT / 'tools' / 'mutation_check.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_guard_refuses_a_stale_lock_and_lets_a_live_run_through(
        tmp_path, monkeypatch):
    lock = tmp_path / '.mutation-in-progress'
    lock.write_text('src/tensorforge/generators/tuning.py\n')
    monkeypatch.setattr(conftest, 'MUTATION_LOCK', lock)
    monkeypatch.delenv(conftest.MUTATION_RUN, raising=False)
    with pytest.raises(pytest.UsageError, match='deliberately broken'):
        conftest.pytest_collection(None)
    monkeypatch.setenv(conftest.MUTATION_RUN, '1')
    conftest.pytest_collection(None)


def test_the_harness_marks_the_runs_it_makes(tmp_path, monkeypatch):
    harness = _harness()
    # Untimed, as without `TF_MUTANT_TIMEOUT`, whatever this run was given.
    monkeypatch.setattr(harness, 'MUTANT_TIMEOUT', None)
    seen = {}

    def run(cmd, capture_output, text, env):
        seen['env'] = env
        return SimpleNamespace(returncode=1, stdout='', stderr='')

    monkeypatch.setattr(harness.subprocess, 'run', run)
    # Away from the tree: the harness clears `src/tensorforge`'s bytecode
    # caches where it runs.
    monkeypatch.chdir(tmp_path)
    harness._run_tests('tests/test_nothing.py')
    assert seen['env'][conftest.MUTATION_RUN] == '1'


def test_a_run_that_tested_nothing_is_no_catch(tmp_path, monkeypatch):
    harness = _harness()
    assert harness.verdict(1) == harness.verdict(2) == 'caught'
    assert harness.verdict(0) == 'missed'
    for status in (3, 4, 5):
        assert harness.verdict(status).startswith('not run')

    victim = tmp_path / 'victim.py'
    victim.write_text('x = 1\n')
    monkeypatch.chdir(tmp_path)                   # where the lock is written
    statuses = iter([4, 1, 0])
    monkeypatch.setattr(harness, '_run_tests',
                        lambda target: SimpleNamespace(returncode=next(statuses)))
    mutations = [(f'mutation {i}', lambda: (victim, 'x = 2\n'))
                 for i in range(3)]
    assert harness.run('group', 'tests', mutations) == (1, 3)
    assert victim.read_text() == 'x = 1\n'
    assert not (tmp_path / '.mutation-in-progress').exists()


def test_a_hung_run_is_caught_and_named_apart(tmp_path, monkeypatch, capsys):
    """Tests a mutation hangs would hang CI as well: caught, but reported as
    timed out and named apart from the mutations that failed a test."""
    harness = _harness()
    assert harness.verdict(harness.TIMED_OUT) == 'caught (timed out)'

    victim = tmp_path / 'victim.py'
    victim.write_text('x = 1\n')
    monkeypatch.chdir(tmp_path)
    statuses = iter([1, harness.TIMED_OUT])
    monkeypatch.setattr(harness, '_run_tests',
                        lambda target: SimpleNamespace(returncode=next(statuses)))
    mutations = [('fails a test', lambda: (victim, 'x = 2\n')),
                 ('hangs', lambda: (victim, 'x = 3\n'))]
    assert harness.run('group', 'tests', mutations) == (2, 2)
    assert harness.TIMED_OUT_MUTANTS == ['group: hangs']
    out = capsys.readouterr().out
    assert 'counted as caught: hangs\n' in out
    assert victim.read_text() == 'x = 1\n'


#: The synthetic group's test: with its mutation (`HANG = True`) it starts a
#: process of its own, as pytest-xdist's workers are, says both pids, and
#: sleeps far past any timeout.
HANGING_TEST = '''\
import os
import subprocess
import sys
import time

import victim


def test_victim():
    if victim.HANG:
        child = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(600)'])
        with open('pids.txt', 'w') as f:
            f.write(f'{os.getpid()} {child.pid}')
        time.sleep(600)
'''


def _alive(pid: int) -> bool:
    """Whether process `pid` still runs -- there, and not a zombie waiting for
    its parent to reap it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def test_a_hung_group_is_stopped_and_leaves_nothing_running(tmp_path,
                                                            monkeypatch):
    """A synthetic group whose one mutation hangs its test, with a timeout of
    ten seconds: caught and named as timed out, the file restored, and
    neither pytest nor the process its test started left running."""
    harness = _harness()
    victim = tmp_path / 'victim.py'
    victim.write_text('HANG = False\n')
    (tmp_path / 'test_victim.py').write_text(HANGING_TEST)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harness, 'MUTANT_TIMEOUT', 10.0)
    mutations = [('hangs', lambda: (victim, 'HANG = True\n'))]
    pids = []
    try:
        caught = harness.run('synthetic', 'test_victim.py -p no:cacheprovider',
                             mutations)
        pids = [int(p) for p in (tmp_path / 'pids.txt').read_text().split()]
        assert caught == (1, 1)
        assert harness.TIMED_OUT_MUTANTS == ['synthetic: hangs']
        assert victim.read_text() == 'HANG = False\n'
        assert not (tmp_path / '.mutation-in-progress').exists()
        deadline = time.monotonic() + 10
        while any(_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not [p for p in pids if _alive(p)], \
            'the hung run left a process behind'
    finally:
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass

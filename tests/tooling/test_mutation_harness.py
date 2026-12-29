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
is stopped at a short timeout with nothing of it left running.  And the
baseline: each group's target runs once unmutated before its mutations; a
target that fails there -- a timeout included -- makes the group VOID, none of
its mutations made or run or counted, the group named in the closing line and
the run failed, where every mutation would have read as caught.  And the
mutation itself: one that leaves a file no test can import is refused, and so
is one whose anchor stands at several places.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import signal
import time
from types import SimpleNamespace

import pytest

import conftest

from harness import places

ROOT = places.ROOT


def _harness():
    spec = importlib.util.spec_from_file_location(
        'mutation_check_under_test', ROOT / 'tools' / 'mutation_check.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _edits():
    """What the mutations are made with, from beside the harness."""
    _harness()
    return importlib.import_module('mutants.edits')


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
    statuses = iter([0, 4, 1, 0])                 # the baseline's first
    monkeypatch.setattr(harness, '_run_tests',
                        lambda target: SimpleNamespace(returncode=next(statuses)))
    mutations = [(f'mutation {i}', lambda: (victim, 'x = 2\n'))
                 for i in range(3)]
    assert harness.run('group', 'tests', mutations) == (1, 3)
    assert victim.read_text() == 'x = 1\n'
    assert not (tmp_path / '.mutation-in-progress').exists()


def test_a_mutation_that_leaves_no_python_is_refused(tmp_path):
    """The one statement of a block deleted, or the line a block stands under:
    the module cannot be imported, which fails every test that needs it."""
    edits = _edits()
    victim = tmp_path / 'victim.py'
    victim.write_text('if LIMIT:\n'
                      '    LIMIT = 2\n'
                      '\n'
                      '\n'
                      'class Trip:\n'
                      '    def stage(self, flag):\n'
                      '        if flag:\n'
                      '            self.wait()\n'
                      '        self.read()\n')
    for needed in ('            self.wait()\n', 'if LIMIT:\n'):
        for mutation in (edits.sub(victim, needed, '', 1),
                         edits.subs(victim, (needed, ''))):
            with pytest.raises(AssertionError, match='leaves no Python'):
                mutation()
    for call in ('            self.wait()\n', '        self.read()\n'):
        path, text = edits.sub(victim, call, call.replace('self.', 'other.'), 1)()
        assert path == victim and 'other.' in text
    # The text of another language is nobody's to parse here.
    header = tmp_path / 'victim.h'
    header.write_text('if (flag) {\n  wait();\n}\n')
    assert edits.sub(header, '  wait();\n', '', 1)() == (
        header, 'if (flag) {\n}\n')


#: One term in a function, and twice in a method.
TWICE = ('def first(a):\n'
         '    return a + 1\n'
         '\n'
         '\n'
         'class Trip:\n'
         '    def second(self, a):\n'
         '        a = a + 1\n'
         '        return a + 1\n')


def test_an_anchor_at_several_places_is_refused(tmp_path, monkeypatch, capsys):
    """The first of them was changed, which is another function's as soon as
    a line like it is written ahead of the one that was meant.  The tests may
    catch that as well, and the fault the mutation names is never made."""
    harness, edits = _harness(), _edits()
    victim = tmp_path / 'victim.py'
    victim.write_text(TWICE)
    refused = [('sub', edits.sub(victim, 'a + 1', 'a - 1', 1)),
               ('too few', edits.sub(victim, 'a + 1', 'a - 1', 4)),
               ('subs', edits.subs(victim, ('first', 'last'),
                                   ('a + 1', 'a - 1')))]
    for _, mutation in refused:
        with pytest.raises(AssertionError, match='at 3 places'):
            mutation()

    # As an anchor that is gone, in the dry run.
    monkeypatch.setattr(harness, 'GROUPS', {'group': ('tests', refused)})
    assert harness._dry_run(['group']) == 1
    out = capsys.readouterr().out
    assert '  group: subs: the anchor stands at 3 places in' in out
    assert '\n3 anchor(s) no longer match\n' in out

    # Where every place is meant, that is said.
    for mutation in (edits.sub(victim, 'a + 1', 'a - 1', 3),
                     edits.sub(victim, 'a + 1', 'a - 1', 0)):
        assert mutation() == (victim, TWICE.replace('a + 1', 'a - 1'))


def test_a_mutation_names_the_function_it_is_made_in(tmp_path):
    """A line that several functions have is changed in the one named, a
    method by its class's name and its own."""
    edits = _edits()
    victim = tmp_path / 'victim.py'
    victim.write_text(TWICE)

    def changed(old, new, within):
        return edits.sub(victim, old, new, 1, within=within)()[1]
    assert changed('a + 1', 'a - 1', 'first') == (
        TWICE.replace('a + 1', 'a - 1', 1))
    assert changed('return a + 1', 'return a', 'Trip.second') == (
        TWICE[:-len(' + 1\n')] + '\n')
    with pytest.raises(AssertionError, match='at 2 places'):
        changed('a + 1', 'a - 1', 'Trip.second')
    with pytest.raises(AssertionError, match='did not apply'):
        changed('a = a + 1', 'a = a', 'first')
    with pytest.raises(AssertionError, match='leaves no Python'):
        changed('return a + 1', '', 'first')
    with pytest.raises(AssertionError, match='defines second 0 times'):
        changed('a = a + 1', 'a = a', 'second')
    victim.write_text(TWICE + '\n\ndef first(a, b):\n    return a + b\n')
    with pytest.raises(AssertionError, match='defines first 2 times'):
        changed('a + 1', 'a - 1', 'first')


def test_a_package_means_its_module_with_the_anchor(tmp_path):
    """A path that is a package: the one module of it the anchor stands in,
    with the statement `within` names; in none or in several the mutation does
    not apply."""
    edits = _edits()
    package = tmp_path / 'package'
    package.mkdir()
    first, second = package / 'first.py', package / 'second.py'
    first.write_text('A = 1\n\n\ndef one():\n    return A + 1\n')
    second.write_text('B = 2\n\n\ndef two():\n    return A + 1\n')
    assert edits.sub(package, 'B = 2', 'B = 3', 1)()[0] == second
    assert edits.subs(package, ('A = 1', 'A = 2'),
                      ('def one', 'def three'))()[0] == first
    path, text = edits.sub(package, 'A + 1', 'A - 1', 1, within='two')()
    assert path == second and 'A - 1' in text
    for mutation, found in (
            (edits.sub(package, 'A + 1', 'A - 1', 1), 2),
            (edits.sub(package, 'A + 1', 'A - 1', 1, within='three'), 0),
            (edits.subs(package, ('C = 3', 'C = 4')), 0)):
        with pytest.raises(AssertionError,
                           match=f'did not apply .*{found} modules'):
            mutation()


def test_a_hung_run_is_caught_and_named_apart(tmp_path, monkeypatch, capsys):
    """Tests a mutation hangs would hang CI as well: caught, but reported as
    timed out and named apart from the mutations that failed a test."""
    harness = _harness()
    assert harness.verdict(harness.TIMED_OUT) == 'caught (timed out)'

    victim = tmp_path / 'victim.py'
    victim.write_text('x = 1\n')
    monkeypatch.chdir(tmp_path)
    statuses = iter([0, 1, harness.TIMED_OUT])    # the baseline's first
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
    ten seconds, its test green unmutated (the baseline): caught and named as
    timed out, the file restored, and neither pytest nor the process its test
    started left running."""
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


def _victim(tmp_path, monkeypatch):
    """A file to mutate, in `tmp_path`, made the working directory: where the
    harness writes its lock."""
    victim = tmp_path / 'victim.py'
    victim.write_text('x = 1\n')
    monkeypatch.chdir(tmp_path)
    return victim


def test_a_green_target_runs_its_mutants_after_the_baseline(tmp_path,
                                                            monkeypatch):
    """The target runs once unmutated before any mutation is made; green, its
    mutations are made and run, and counted, as before."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    seen = []

    def tests(target):
        seen.append(victim.read_text())
        return SimpleNamespace(returncode=[0, 1, 0][len(seen) - 1])
    monkeypatch.setattr(harness, '_run_tests', tests)
    mutations = [(f'mutation {i}', lambda i=i: (victim, f'x = {i + 2}\n'))
                 for i in range(2)]
    assert harness.run('group', 'tests', mutations) == (1, 2)
    assert seen == ['x = 1\n', 'x = 2\n', 'x = 3\n']
    assert harness.VOID_GROUPS == []
    assert victim.read_text() == 'x = 1\n'


#: What pytest prints for a target red unmutated, `-x` stopping at it.
RED = ('F\n=== short test summary info ===\n'
       'FAILED tests/test_x.py::test_y - AssertionError: no\n'
       '!!!!! stopping after 1 failures !!!!!\n1 failed in 0.01s\n')


def test_a_red_target_voids_its_group(tmp_path, monkeypatch, capsys):
    """A target that fails unmutated fails with every mutation as well, and
    every one would read as caught: the group is VOID -- no mutation made or
    run, no file written, none counted -- and says which tests failed."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    runs, made = [], []

    def tests(target):
        runs.append(target)
        return SimpleNamespace(returncode=1, stdout=RED, stderr='')
    monkeypatch.setattr(harness, '_run_tests', tests)

    def make():
        made.append(victim.read_text())
        return victim, 'x = 2\n'
    mutations = [('mutation 0', make), ('mutation 1', make)]
    assert harness.run('red', 'tests/test_x.py', mutations) == (0, 2)
    assert runs == ['tests/test_x.py'] and made == []
    assert harness.VOID_GROUPS == ['red (2 mutants)']
    assert victim.read_text() == 'x = 1\n'
    assert not (tmp_path / '.mutation-in-progress').exists()
    out = capsys.readouterr().out
    assert 'VOID' in out and '(pytest exit 1)' in out
    assert '    FAILED tests/test_x.py::test_y - AssertionError: no\n' in out


def test_a_target_that_times_out_unmutated_is_void_too(tmp_path, monkeypatch,
                                                       capsys):
    """A target that times out unmutated would time out with every mutation,
    each counted as caught: VOID as well, the output's last lines told where
    pytest printed no summary."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    monkeypatch.setattr(harness, 'MUTANT_TIMEOUT', 5.0)
    partial = ''.join(f'line {i}\n' for i in range(30))
    monkeypatch.setattr(harness, '_run_tests', lambda target: SimpleNamespace(
        returncode=harness.TIMED_OUT, stdout=partial, stderr=''))
    mutations = [('mutation', lambda: (victim, 'x = 2\n'))]
    assert harness.run('slow', 'tests', mutations) == (0, 1)
    assert harness.VOID_GROUPS == ['slow (1 mutants)']
    assert harness.TIMED_OUT_MUTANTS == []
    out = capsys.readouterr().out
    assert '(timed out after 5 s)' in out
    assert '    line 29\n' in out and '    line 19\n' not in out


@pytest.mark.parametrize('said,void', [
    ('6 skipped in 0.09s', True), ('1 passed, 6 skipped in 0.09s', False),
    ('2 skipped, 1 xfailed in 0.09s', False)])
def test_a_target_whose_tests_are_all_skipped_is_void(tmp_path, monkeypatch,
                                                      capsys, said, void):
    """Where the compiler or the device is not there that the tests of a
    group ask for, they pass with any mutation, and none of them was asked."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    monkeypatch.setattr(harness, '_run_tests', lambda target: SimpleNamespace(
        returncode=0, stdout=f'ssssss\n{said}\n', stderr=''))
    made = []

    def make():
        made.append(victim.read_text())
        return victim, 'x = 2\n'
    assert harness.run('idle', 'tests', [('mutation', make)]) == (0, 1)
    out = capsys.readouterr().out
    assert bool(made) != void
    assert harness.VOID_GROUPS == (['idle (1 mutants)'] if void else [])
    assert ('*** VOID ***: every test of the target is skipped here' in out
            ) == void
    assert ('*** MISSED ***' in out) != void


@pytest.mark.parametrize('said,note', [
    ('42 passed, 37 skipped in 45.20s',
     '*** MISSED *** (37 tests of the target skipped here)'),
    ('42 passed in 45.20s', '*** MISSED ***'),
    ('1 failed, 3 passed, 2 skipped in 0.90s', 'caught')])
def test_a_missed_mutation_says_how_many_tests_were_skipped(
        tmp_path, monkeypatch, capsys, said, note):
    """A mutation that only a skipped test would see is missed for want of a
    compiler or a device, and not of a test: its line says so."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    codes = iter((0, int('failed' in said)))
    monkeypatch.setattr(harness, '_run_tests', lambda target: SimpleNamespace(
        returncode=next(codes), stdout=f'ssss\n{said}\n', stderr=''))
    harness.run('partly', 'tests', [('mutation', lambda: (victim, 'x = 2\n'))])
    line, = (line for line in capsys.readouterr().out.splitlines()
             if line.lstrip().startswith('mutation '))
    assert line.split(None, 1)[1] == note


def test_a_result_is_in_the_file_before_the_next_mutant_runs(tmp_path,
                                                             monkeypatch):
    """A run takes hours, and its output goes to a file more often than not:
    what is known stands in it when the next tests start."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    said, seen = tmp_path / 'said.txt', []

    def run_tests(target):
        seen.append(said.read_text().splitlines()[-1].strip())
        return SimpleNamespace(returncode=len(seen) - 1,
                               stdout='1 passed in 0.09s\n', stderr='')
    monkeypatch.setattr(harness, '_run_tests', run_tests)
    with open(said, 'w') as out, contextlib.redirect_stdout(out):
        harness.run('slow', 'tests', [
            (name, lambda: (victim, 'x = 2\n')) for name in ('one', 'two')])
    assert [line.split()[0] for line in seen] == ['===', 'the', 'one']
    assert seen[-1].endswith(' caught')


def test_main_names_a_void_group_and_exits_nonzero(tmp_path, monkeypatch,
                                                   capsys):
    """The closing line names each void group and its mutations beside the
    count, and the run exits nonzero, as for a mutation missed."""
    harness = _harness()
    victim = _victim(tmp_path, monkeypatch)
    monkeypatch.setattr(harness, 'GROUPS', {'red': (
        'tests/test_x.py', [('mutation', lambda: (victim, 'x = 2\n'))])})
    monkeypatch.setattr(harness, '_run_tests', lambda target: SimpleNamespace(
        returncode=1, stdout=RED, stderr=''))
    monkeypatch.setattr(harness.sys, 'argv', ['mutation_check.py', 'red'])
    assert harness.main() == 1
    last = capsys.readouterr().out.rstrip('\n').splitlines()[-1]
    assert last.startswith('0/1 mutations caught'), last
    assert last.endswith('; VOID, their target failing or skipped unmutated: '
                         'red (1 mutants)'), last


def test_a_void_group_fails_the_run_with_no_mutation_to_count(tmp_path,
                                                              monkeypatch):
    """A void group fails the run even with no mutation to count, where the
    count alone would read 0/0, all caught: its target fails, and nothing of
    it was tested."""
    harness = _harness()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harness, 'GROUPS', {'empty': ('tests/test_x.py', [])})
    monkeypatch.setattr(harness, '_run_tests',
                        lambda target: SimpleNamespace(returncode=1))
    monkeypatch.setattr(harness.sys, 'argv', ['mutation_check.py', 'empty'])
    assert harness.main() == 1

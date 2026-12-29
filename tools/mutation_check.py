# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Do the guards actually catch anything?

Every check added here is only worth its runtime if it can fail.  A test that
passes because the property is trivially true, or because the test and the
code under test share a mistake, is worse than no test: it reads as coverage.

So each guard has a matching mutation --- the defect it exists to catch, put
in --- and this runs them all and reports which are caught.  They stand in
`tools/mutants`, in a module named like the folder of the tests.  They are
defects this code can actually have, not invented ones:

* `fmacdpp4` emitted for gfx900, where the specializations are switched off
* `fmacdpp8` selected, which the runtime declares nowhere
* the MFMA tail recomputed, so two paths write the same columns
* the `LaneAxis` lane map with `stride` read as packing
* the broadcast layout with the right numbers in the wrong roles
* `0.0f` handed to a `T &` parameter of `transpose4x4b32`
* a shared buffer declared inside a body, outside the sized arena
* two buffers occupied together placed on the same bytes

Source files are edited in place and restored in a `finally`.  Run it on a
clean tree.

A `finally` does not survive SIGKILL, and a timeout is SIGKILL.  When that
happens the tree is left mutated, and the next thing anyone runs may be
`pytest --snapshot-update`, which records the mutated generator's output --
where a change was made on purpose the only symptom is a difference, which
there would be anyway.  So the mutated paths are also
written to a lock file, checked on startup and restored from git before
anything else runs.

A mutation can hang its tests instead of failing them -- the configuration
the tuner picked tuned again, a loop that no longer ends.  With
`TF_MUTANT_TIMEOUT` set, each mutation's tests run at most that many seconds
and are then stopped, their whole session with them (pytest-xdist's workers,
whatever a test started); such a run counts as caught, since it would hang CI
as well, but is reported as `caught (timed out)` and named apart in the
closing line.  Unset, the tests run as long as they take.

Before a group's mutations, its target runs once unmutated.  A target that
fails already -- a test red on this tree, a run that times out -- fails with
every mutation as well, and every one would be reported caught: nothing was
tested, and it reads exactly like a strong result.  Such a group is VOID:
none of its mutations is made or run, none counts as caught, the closing line
names it, and the run exits nonzero, as for a mutation missed.  The baseline
costs one full run of each target -- unmutated, `-x` stops at nothing -- and
there is no switch to skip it: a skipped baseline is where that false
confidence comes back.

    python3 tools/mutation_check.py            # all groups
    python3 tools/mutation_check.py layout     # one group
    TF_MUTANT_TIMEOUT=900 python3 tools/mutation_check.py delegation
"""

import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mutants import GROUPS                                      # noqa: E402

LOCK = Path('.mutation-in-progress')

#: Seconds the tests of one mutation may run, from `TF_MUTANT_TIMEOUT`; as
#: long as they take where it is unset.  A mutation that hangs them -- the
#: configuration the tuner picked tuned again, a loop that no longer ends --
#: would hang CI as well: noticed, and counted as caught (`TIMED_OUT`), but
#: named apart (`TIMED_OUT_MUTANTS`).
MUTANT_TIMEOUT = (float(os.environ['TF_MUTANT_TIMEOUT'])
                  if os.environ.get('TF_MUTANT_TIMEOUT') else None)

#: What `_run_tests` reports for tests it stopped at `MUTANT_TIMEOUT`: the
#: status `timeout(1)` gives, which pytest never does.
TIMED_OUT = 124

#: The mutations whose tests `MUTANT_TIMEOUT` stopped, as `group: name`, in
#: the order `run` met them, for the closing line (`main`).
TIMED_OUT_MUTANTS = []

#: The groups whose target failed unmutated, or had each of its tests skipped
#: -- VOID, none of their mutations
#: made or run (`run`) -- as `group (count mutants)`, in the order `run` met
#: them, for the closing line (`main`).
VOID_GROUPS = []


def _stop_session(proc):
    """Kill the session `proc` leads -- pytest, pytest-xdist's workers and
    whatever a test started in it -- and collect what was written."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        return proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        # Something outside the session still holds the pipes: let them go.
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        return '', ''


def _run_tests(target):
    """Run pytest on a mutated tree, with the bytecode cache out of the way.

    Source files here are rewritten several times a second, and CPython
    invalidates a `.pyc` by comparing the source mtime at one-second
    resolution.  Two writes inside the same second therefore leave the stale
    cache in place, and the subprocess imports the *unmutated* module ---
    which reports the guard as working when it was never exercised.  This
    harness exists to catch exactly that class of false confidence, so it had
    better not produce it.

    Where `MUTANT_TIMEOUT` is set, pytest leads a session of its own, and tests
    that outlast it are stopped, the session with them (`_stop_session`), and
    reported as `TIMED_OUT`.
    """
    for tree in ('src/tensorforge', 'tools/mutants'):
        for cache in Path(tree).rglob('__pycache__'):
            shutil.rmtree(cache, ignore_errors=True)
    # This tree's package ahead of any installed one: the mutations are made
    # here, and a run that imported another copy would report every one of
    # them as uncaught.
    path = [str(Path('src').resolve())] + [
        p for p in [os.environ.get('PYTHONPATH')] if p]
    # The lock is this run's own while the tests run: `tests/conftest.py`
    # refuses a tree a killed run left broken, and tells this run from one by
    # `TF_MUTATION_RUN`.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join(path), TF_MUTATION_RUN='1')
    cmd = [sys.executable, '-B', '-m', 'pytest', *target.split(), '-q', '-x',
           '--no-header']
    if MUTANT_TIMEOUT is None:
        return subprocess.run(cmd, capture_output=True, text=True, env=env)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=MUTANT_TIMEOUT)
    except subprocess.TimeoutExpired:
        out, err = _stop_session(proc)
        return subprocess.CompletedProcess(cmd, TIMED_OUT, out, err)
    except BaseException:
        _stop_session(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


#: What pytest's exit status says about a mutation: tests ran and one failed
#: (1), or the mutated tree did not even collect (2) -- either way the suite
#: notices.  Everything else ran no test that could: a usage error (4), no
#: test collected (5), an internal error (3).  Those are reported, and not
#: counted as caught: a refusal exits nonzero exactly as a failure does.
#: Tests `MUTANT_TIMEOUT` stopped (`TIMED_OUT`) are caught as well, and say so.
CAUGHT = (1, 2)


def verdict(returncode: int) -> str:
    """`caught`, `caught (timed out)`, `missed` (the tests passed), or what
    kept them from running."""
    if returncode == TIMED_OUT:
        return 'caught (timed out)'
    if returncode in CAUGHT:
        return 'caught'
    if returncode == 0:
        return 'missed'
    return f'not run (pytest exit {returncode})'


def _outcomes(result) -> dict:
    """How many tests of a run ended how, from the last line pytest prints:
    `42 passed, 37 skipped in 45.20s`."""
    said = ((getattr(result, 'stdout', '') or '').splitlines() or [''])[-1]
    return {how: int(count)
            for count, how in re.findall(r'(\d+) ([a-z]+)', said)}


def _none_ran(result) -> bool:
    """Whether a run that passed skipped every test it had."""
    ended = _outcomes(result)
    return 'skipped' in ended and not (
        ended.keys() & {'passed', 'xfailed', 'xpassed'})


def _failures(result, last=10):
    """What a run's output says failed: pytest's short summary, its `FAILED`
    and `ERROR` lines -- or, where it printed none (a timeout, a crash, a
    collection that broke), the output's last `last` lines."""
    lines = '\n'.join(t for t in (getattr(result, 'stdout', ''),
                                  getattr(result, 'stderr', '')) if t
                      ).splitlines()
    named = [ln for ln in lines if ln.startswith(('FAILED ', 'ERROR '))]
    return named or lines[-last:] or ['(no output)']


def _recover():
    """Undo a run that was killed before its `finally` could run.

    `git checkout --` rather than the recorded text: the lock survives because
    the process did not, so whatever it was holding in memory is gone.  Only
    the paths named in the lock are touched, so unrelated edits in the working
    tree are left alone.
    """
    if not LOCK.exists():
        return
    paths = [p for p in LOCK.read_text().split('\n') if p]
    print(f'a previous run was killed with {len(paths)} file(s) mutated; '
          f'restoring from git:')
    for p in paths:
        print(f'  {p}')
    if paths:
        subprocess.run(['git', 'checkout', '--', *paths], check=False)
    LOCK.unlink()
    print()


def _say(line):
    """A line of the run, out as soon as it is known: a run takes hours, and a
    file holds back what is printed into it until a block of it is full."""
    print(line, flush=True)


def run(group, target, mutations):
    """Each of `mutations` made in turn and `target` run on it, the file
    restored after each: (caught, count).  First the target unmutated, the
    baseline: where it fails -- a timeout included -- every mutation would
    fail it too and be reported caught, so the group is VOID instead: no
    mutation of it made or run, (0, count), the group in `VOID_GROUPS`.  So
    is one whose tests are all skipped here, for want of a compiler or a
    device: they pass with every mutation, which would read as missed."""
    _say(f'\n=== {group}  ({target})')
    base = _run_tests(target)
    if base.returncode != 0:
        if base.returncode == TIMED_OUT:
            why = 'timed out' + (f' after {MUTANT_TIMEOUT:g} s'
                                 if MUTANT_TIMEOUT else '')
        else:
            why = f'pytest exit {base.returncode}'
        _say(f'  *** VOID ***: the target fails unmutated ({why}); none of '
             f'the {len(mutations)} mutations made or run, none caught:')
        for line in _failures(base):
            _say(f'    {line}')
        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')
        return 0, len(mutations)
    if _none_ran(base):
        _say(f'  *** VOID ***: every test of the target is skipped here; '
             f'none of the {len(mutations)} mutations made or run')
        VOID_GROUPS.append(f'{group} ({len(mutations)} mutants)')
        return 0, len(mutations)
    _say('  the target passes unmutated')
    originals = {}
    caught = 0
    timed = []
    try:
        for name, make in mutations:
            try:
                path, text = make()
            except AssertionError as exc:
                _say(f'  {name:56s} SKIPPED: {exc}')
                continue
            originals.setdefault(path, path.read_text())
            LOCK.write_text('\n'.join(str(p) for p in originals))
            path.write_text(text)
            r = _run_tests(target)
            said = verdict(r.returncode)
            hit = said.startswith('caught')
            caught += hit
            if r.returncode == TIMED_OUT:
                timed.append(name)
                TIMED_OUT_MUTANTS.append(f'{group}: {name}')
            line = said if hit else f'*** {said.upper()} ***'
            skipped = _outcomes(r).get('skipped')
            if skipped and not hit:
                # Whether a test is missing, or only what the tests that
                # would see it need.
                line += f' ({skipped} tests of the target skipped here)'
            _say(f'  {name:56s} {line}')
            for p, t in originals.items():
                p.write_text(t)
            originals.clear()
            LOCK.unlink(missing_ok=True)
    finally:
        for p, t in originals.items():
            p.write_text(t)
        LOCK.unlink(missing_ok=True)
    if timed:
        limit = f' after {MUTANT_TIMEOUT:g} s' if MUTANT_TIMEOUT else ''
        _say(f'  {len(timed)} timed out{limit}, counted as caught: '
             f'{", ".join(timed)}')
    return caught, len(mutations)


def _dry_run(wanted):
    """Report anchors that no longer match, without running a test.

    Applying a mutation costs a full test run; checking that its anchor is
    still findable costs a string search.  The second is the part that rots,
    and separating them is what lets a test assert freshness without taking
    minutes.
    """
    stale = 0
    for group in wanted:
        target, mutations = GROUPS[group]
        for name, mutation in mutations:
            try:
                # `make()` computes the mutated text and writes nothing, so
                # asking it is enough and there is nothing to undo.
                mutation()
            except AssertionError as exc:
                print(f'  {group}: {name}: {exc}')
                stale += 1
    print(f'\n{stale} anchor(s) no longer match')
    return 1 if stale else 0


def main():
    _recover()
    argv = sys.argv[1:]
    dry = '--dry-run' in argv
    if dry:
        argv = [a for a in argv if a != '--dry-run']
    wanted = argv or list(GROUPS)
    for group in wanted:
        if group not in GROUPS:
            print(f'unknown group {group!r}; have: {", ".join(GROUPS)}')
            return 2
    if dry:
        return _dry_run(wanted)
    total = hit = 0
    for group in wanted:
        target, mutations = GROUPS[group]
        c, n = run(group, target, mutations)
        hit += c
        total += n
    timed = (f', {len(TIMED_OUT_MUTANTS)} of them timed out: '
             f'{"; ".join(TIMED_OUT_MUTANTS)}' if TIMED_OUT_MUTANTS else '')
    void = (f'; VOID, their target failing or skipped unmutated: '
            f'{"; ".join(VOID_GROUPS)}' if VOID_GROUPS else '')
    print(f'\n{hit}/{total} mutations caught{timed}{void}')
    return 0 if hit == total and not VOID_GROUPS else 1


if __name__ == '__main__':
    sys.exit(main())

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Name the tests that would pass if a kernel computed something else.

    python3 blind_tests.py nvidia/test_wgmma.py nvidia/test_tcgen05.py
    python3 blind_tests.py --by last -n 8 -m "not gpu and not toolchain"

Runs tests of `tests/`, the arguments are pytest's, and spoils every number
the host oracle hands back to them (`tensorforge.reference.kernel_eval`).  A
test that asked for some and passes all the same is named at the end.  It may
be right to: some ask whether two accesses race, or what the oracle refuses.
One that compares numbers cannot see a wrong one.

`--by` says what becomes of the numbers:

    nan    each is a NaN, which no comparison holds for; the default
    shift  each is moved by a thousand times its size or more, in every
           evaluation by other amounts, so that two builds held against each
           other differ as well
    last   one cell in global memory is moved so, the last that the kernel
           stored a number other than zero in, for a test that looks at a
           part of the output only; the zeros are often those of the rows a
           matrix is padded with

What a test keeps for the next one, a cached evaluation, is counted for the
first alone.  The exit status is 0 where the run came to its end: which of
the tests named are wrong takes a reader.
"""
import argparse
import collections
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
#: How the numbers are spoiled, for every process of the run; without it
#: this module leaves the oracle alone.
BY = 'TENSORFORGE_SPOIL_BY'
WAYS = ('nan', 'shift', 'last')


def _number(value) -> bool:
    return isinstance(value, (int, float, np.number))


class _Spoiler:
    """Stands between the tests and the oracle."""

    def __init__(self, by: str):
        from tensorforge.reference import kernel_eval
        self.by, self.asked = by, 0
        self._random = random.Random(0)
        self._stored = None
        # The modules of tests/ take the functions by name as they are
        # imported, so these have to be in place before.
        for name in ('evaluate_wave', 'evaluate'):
            setattr(kernel_eval, name,
                    self._spoiling(getattr(kernel_eval, name)))
        if by == 'last':
            kernel_eval.Slot.write = self._noting(kernel_eval.Slot.write)

    def _noting(self, write):
        def noted(memory, base, index, value):
            if base.startswith('m') and _number(value) and value != 0:
                self._stored = (base, int(index))
            return write(memory, base, index, value)
        return noted

    def _spoiling(self, evaluate):
        def spoiled(*args, **options):
            self._stored = None
            memory = evaluate(*args, **options)
            self.asked += 1
            return {at: self._spoil(at, value)
                    for at, value in memory.items()}
        return spoiled

    def _spoil(self, at, value):
        if not _number(value) or self.by == 'last' and at != self._stored:
            return value
        if self.by == 'nan':
            return float('nan')
        # Past a tolerance that goes with the number, too.
        return value + self._random.uniform(1000, 2000) * max(1, abs(value))


_spoiler = _Spoiler(os.environ[BY]) if os.environ.get(BY) else None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    _spoiler.asked = 0
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    # Before the report is made, which takes them over: it is all that a
    # worker of xdist sends back.
    if call.when == 'call':
        item.user_properties.append(('evaluations', _spoiler.asked))
    yield


def pytest_terminal_summary(terminalreporter):
    blind = collections.Counter(
        report.nodeid.split('[')[0]
        for report in terminalreporter.stats.get('passed', ())
        if dict(report.user_properties).get('evaluations'))
    terminalreporter.section('passed with spoiled numbers')
    for name, tests in sorted(blind.items()):
        terminalreporter.write_line(f'{tests:5d}  {name}')
    terminalreporter.write_line(f'{sum(blind.values())} tests')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--by', choices=WAYS, default='nan',
                    help='what becomes of the numbers')
    args, tests = ap.parse_known_args()
    path = [str(Path(__file__).parent), str(ROOT / 'src'),
            os.environ.get('PYTHONPATH', '')]
    status = subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', 'blind_tests', '--tb=no', *tests,
         '-r', 'N'],
        cwd=ROOT / 'tests', check=False,
        env={**os.environ, BY: args.by,
             'PYTHONPATH': os.pathsep.join(filter(None, path))}).returncode
    return 0 if status in (0, 1) else status


if __name__ == '__main__':
    sys.exit(main())

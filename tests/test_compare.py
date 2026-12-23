# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the tests hold a kernel's numbers to (`harness.compare`), judged
itself, and that they compare by nothing that passes over a NaN."""
from __future__ import annotations

import ast
from math import inf, nan
from pathlib import Path

import numpy as np
import pytest

from harness.compare import apart, furthest, normwise, relative

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('got, want, off', [
    (3.0, 2.0, 1.0), (-1.0, 2.0, 3.0), (2.0, 2.0, 0.0), (nan, 2.0, inf),
    (2.0, nan, inf), (nan, nan, inf), (inf, 2.0, inf), (inf, inf, inf)])
def test_what_is_no_number_is_infinitely_far(got, want, off):
    assert apart(got, want) == off
    cells = apart(np.array([1.0, got, 1.0]), np.array([1.0, want, 0.5]))
    assert cells.tolist() == [0.0, off, 0.5]


@pytest.mark.parametrize('got, want, off', [
    (3.0, 2.0, 1 / 3), (2.0, 3.0, 1 / 3), (0.0, 0.0, 0.0), (0.0, 1e-40, 1e-10),
    (nan, 2.0, inf), (inf, 2.0, inf), (2.0, nan, inf)])
def test_a_share_of_the_larger_number(got, want, off):
    """An infinite number over itself is a NaN again, which would pass."""
    assert relative(got, want) == pytest.approx(off)


@pytest.mark.parametrize('found, off', [
    ([(1.0, 1.0), (3.0, 2.0)], 0.5),
    ([(0.25, 0.0)], 0.25),
    ([(nan, 1.0), (2.0, 2.0)], inf),
    ([(1.0, 1.0), (nan, 2.0)], inf),
    ([(1.0, 1.0), (inf, 2.0)], inf),
    ([(1.0, 1.0), (2.0, nan)], inf),
    ([(1.0, 7.0), (inf, inf)], inf)])
def test_the_furthest_of_all_wherever_it_stands(found, off):
    """`max` keeps a NaN that comes first, and no other."""
    assert furthest(found) == off
    assert furthest(iter(found)) == off


def test_each_output_against_its_own_largest_number():
    want = {('a', 0): 1.0, ('a', 1): 2.0, ('b', 0): 100.0, ('b', 1): 0.0}
    got = {**want, ('a', 1): 3.0, ('b', 1): 1.0, ('b', 2): nan}
    assert normwise(got, want) == {'a': 0.5, 'b': 0.01}
    assert normwise({**got, ('b', 1): nan}, want) == {'a': 0.5, 'b': inf}
    with pytest.raises(KeyError):
        normwise({('a', 0): 1.0}, want)


@pytest.mark.parametrize('lost', [nan, inf])
def test_the_corpus_check_counts_what_is_no_number(lost, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools' / 'host'))
    from corpus_check import _compare
    want = {('Q', 0): 1.0, ('Q', 1): 2.0}
    assert _compare(want, want) == (2, 0, 0.0, None)
    assert _compare({**want, ('Q', 1): lost}, want) == (2, 1, inf, ('Q', 1))


# ----------------------------------------------------------------------
# No comparison beside it
# ----------------------------------------------------------------------

def _is_difference(node) -> bool:
    """`abs(a - b)` or `np.abs(a - b)`."""
    if not isinstance(node, ast.Call) or not node.args:
        return False
    name = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
    return (name in ('abs', 'fabs', 'absolute')
            and isinstance(node.args[0], ast.BinOp)
            and isinstance(node.args[0].op, ast.Sub))


def _holds_one(node) -> bool:
    return any(map(_is_difference, ast.walk(node)))


def _passed_over(source: str) -> list:
    """The lines of `source` that let a difference pass which is no number:
    Python's `max` or `min` over one, and one asked whether it is larger."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ('max', 'min') and _holds_one(node):
            out.add(node.lineno)
        elif isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.Gt, ast.GtE)) for op in node.ops) \
                and _holds_one(node):
            out.add(node.lineno)
    return sorted(out)


@pytest.mark.parametrize('line', [
    'assert max(abs(got[k] - want[k]) for k in want) < 1e-5',
    'worst = max(worst, float(np.max(np.abs(got - want))))',
    'wrong = [k for k in want if abs(got[k] - want[k]) > 1e-9 * scale]',
    'bad = (np.abs(got - want) > 1e-9).sum()'])
def test_the_forms_that_pass_over_a_nan_are_found(line):
    assert _passed_over(f'pass\n{line}\n') == [2]


@pytest.mark.parametrize('line', [
    'assert max(apart(got[k], want[k]) for k in want) < 1e-5',
    'assert np.max(np.abs(got - want)) < 1e-5',
    'wrong = [k for k in want if not abs(got[k] - want[k]) <= tolerance]'])
def test_the_forms_that_catch_one_are_not(line):
    assert _passed_over(line) == []


#: Compares fractions, which hold no NaN.
EXACT = 'tests/test_immediates.py'


def test_nothing_here_compares_past_a_nan():
    """Neither a test nor a tool of the host oracle: numbers compared by hand
    go through `harness.compare`, or a kernel may leave out all but one of
    them and still count as right."""
    found = {}
    for path in sorted([*(ROOT / 'tests').rglob('*.py'),
                        *(ROOT / 'tools' / 'host').glob('*.py')]):
        source = path.read_text()
        name = path.relative_to(ROOT).as_posix()
        if name != EXACT and 'abs(' in source:
            for line in _passed_over(source):
                found[f'{name}:{line}'] = source.splitlines()[line - 1].strip()
    assert not found, '\n'.join(f'{at}: {text}' for at, text in found.items())

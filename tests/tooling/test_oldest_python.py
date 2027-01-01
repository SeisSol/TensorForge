# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Every file reads under the oldest Python that `pyproject.toml` asks for.
Who writes and tests with a newer one does not see it: a single file fails to
load, and only on a machine that has the old one."""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

OLDEST = tuple(map(int, re.search(
    r'^requires-python = ">=(\d+)\.(\d+)"$',
    (ROOT / 'pyproject.toml').read_text(), re.M).groups()))


def _quotes(token):
    return re.match(r'[a-zA-Z]*("""|\'\'\'|"|\')', token.string)[1]


def _newer(text):
    """What of `text` Python `OLDEST` cannot read, with its line.  `ast` knows
    the version of statements; a star in an index (3.11) and the quotes of an
    f-string inside it (3.12) pass there."""
    try:
        tree = ast.parse(text, feature_version=OLDEST)
    except SyntaxError as error:
        return [(error.lineno, error.msg)]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(
                node.slice, ast.Tuple) and any(
                    isinstance(x, ast.Starred) for x in node.slice.elts):
            index = ast.get_source_segment(text, node.slice)
            if not (index[0] == '(' and index[-1] == ')'):
                found.append((node.lineno, f'a star in the index {index}'))
    if sys.version_info >= (3, 12):
        around = []
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.FSTRING_END:
                around.pop()
            elif token.type in (tokenize.STRING, tokenize.FSTRING_START):
                if around and _quotes(token) in around:
                    found.append((token.start[0], 'quotes of the f-string '
                                                  'around it'))
                if token.type == tokenize.FSTRING_START:
                    around.append(_quotes(token))
    return found


@pytest.mark.skipif(OLDEST != (3, 10), reason='examples for Python 3.10')
@pytest.mark.parametrize('text, lines', [
    ('a["in", *key] = 1\n', [1]),
    ('a[("in", *key)] = 1\nb = (*a, 1)\n', []),
    ("b = 1\nc = f'{a['x']}'\n", [2]),
    ("c = f'{a[\"x\"]}' f'''{a['x']}'''\n", []),
    ('try:\n    f()\nexcept* ValueError:\n    pass\n', None),
    ('type A = int\n', None),
    ('match a:\n    case 1:\n        pass\n', []),
])
def test_what_the_oldest_python_cannot_read_is_found(text, lines):
    found = _newer(text)
    assert found if lines is None else [line for line, _ in found] == lines


def test_every_file_reads_under_the_oldest_python():
    found = [f'{path.relative_to(ROOT)}:{line}: {what}'
             for folder in ('src', 'tests', 'tools')
             for path in sorted((ROOT / folder).rglob('*.py'))
             for line, what in _newer(path.read_text(encoding='utf-8'))]
    assert found == []

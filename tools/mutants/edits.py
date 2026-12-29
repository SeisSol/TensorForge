# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a mutation is: one file of the tree and the text it is to have
instead, made of the text it has by an edit named here.  An edit is refused
where it changes nothing, stands at other places than it says, or leaves a
file nothing can import: each of these would read as a defect the tests catch.
"""

import ast
import functools
from pathlib import Path


@functools.lru_cache(maxsize=None)
def _statements(text):
    """The statements of a Python file and those of its classes, a class's own
    behind it: the offsets of their lines' start and end, and the name that
    one defines, a method's with its class's (`_Fold.issue`)."""
    lines = [0]
    for line in text.split('\n'):
        lines.append(lines[-1] + len(line) + 1)
    found, blocks = [], [(ast.parse(text), '')]
    for block, inside in blocks:
        for part in block.body:
            name = inside + part.name if hasattr(part, 'name') else None
            found.append((lines[part.lineno - 1], lines[part.end_lineno],
                          name))
            if isinstance(part, ast.ClassDef):
                blocks.append((part, f'{name}.'))
    return found


def _no_python(text, out, first, last):
    """Where `out` is no Python, the file `text` changed from `first` to
    `last`, or None.  The files are long and the mutations many: the smallest
    statement around the change is read first (`_statements`), and the file
    only where that is in error or there is none."""
    around = [(start, end) for start, end, _ in _statements(text)
              if start < first and last <= end]
    pieces = [out]
    if around:
        start, end = around[-1]
        piece = out[start:len(out) - (len(text) - end)]
        pieces.insert(0, 'if True:\n' + piece if piece[:1] == ' ' else piece)
    for piece in pieces:
        try:
            ast.parse(piece)
            return None
        except SyntaxError as exc:
            wrong = f'line {exc.lineno}: {exc.msg}'
    return wrong


def _applied(path, text, out, first, last):
    """The mutation of `text` between `first` and `last` as (path, `out`),
    where there is one to test: a file that is no Python any more fails every
    test that imports it, whatever the test is about, and would read as
    caught."""
    if out == text:
        raise AssertionError(
            f'mutation did not apply to {path}: the code has moved, so '
            f'this check is no longer testing anything')
    wrong = (_no_python(text, out, first, last) if path.suffix == '.py'
             else None)
    if wrong:
        raise AssertionError(
            f'the mutation leaves no Python in {path} ({wrong}), so this '
            f'check is no longer testing anything')
    return path, out


def _span(path, text, within):
    """The offsets of the function, the class or the method `within` names in
    `text`, or of the whole of it."""
    if within is None:
        return 0, len(text)
    spans = [(start, end) for start, end, name in _statements(text)
             if name == within]
    if len(spans) != 1:
        raise AssertionError(
            f'{path} defines {within} {len(spans)} times, so this check is '
            f'no longer testing anything')
    return spans[0]


def _part(path, old, within=None):
    """`path`, or where it is a package, its one module `old` stands in -- in
    the statement `within` names, where it names one."""
    if not path.is_dir():
        return path
    texts = {part: part.read_text() for part in sorted(path.glob('*.py'))}
    held = [part for part, text in texts.items() if old in text
            and (within is None or within in {
                name for _, _, name in _statements(text)})]
    if len(held) != 1:
        raise AssertionError(
            f'mutation did not apply to {path}: its anchor stands in '
            f'{len(held)} modules there and not in one, so this check is no '
            f'longer testing anything')
    return held[0]


def _one_place(path, found, count):
    """Refuse an anchor that stands at more places than the mutation says, or
    at fewer.  The first of them would be changed, which need not be the one
    the mutation is named for: its tests may well catch that, and nobody
    learns that the fault it names goes unnoticed."""
    if count and found and found != count:
        raise AssertionError(
            f'the anchor stands at {found} places in {path} and not at '
            f'{count}, so this check may be testing another one than it '
            f'names: take the lines around it into the anchor, name the '
            f'function (within=), or change every place (count=0)')


def sub(path, old, new, count=0, within=None):
    """A mutation as (path, replacement-text), failing loudly if it no-ops
    or leaves a file nothing can import (`_applied`).

    A mutation that does not apply silently reports its guard as working,
    which is the failure mode the whole tool exists to avoid.  One that
    applies elsewhere does as well: `old` stands at `count` places, or it is
    refused (`_one_place`); 0 changes every place there is.  Where a line
    stands in several functions, `within` names the one that is meant, a
    method with its class.  A `path` that is a package means the one module of
    it that has the anchor (`_part`).
    """
    def make():
        if not path.exists():
            # Same failure as a mutation that no longer applies, and reported
            # as one: a `FileNotFoundError` here would abort the whole sweep,
            # so one stale path would hide every group after it.
            raise AssertionError(
                f'{path} does not exist: the file has moved, so this check is '
                f'no longer testing anything')
        file = _part(path, old, within)
        text = file.read_text()
        start, end = _span(file, text, within)
        part = text[start:end]
        _one_place(file, part.count(old), count)
        return _applied(file, text,
                        text[:start] + part.replace(old, new) + text[end:],
                        start + part.find(old),
                        start + part.rfind(old) + len(old))
    return make


def written_otherwise(pattern, repl):
    """The code of every case altered on its way from the generator to the
    checks that read it (`harness.corpus`), by a pattern: the code names its
    values by number, and the pattern names the construct instead -- a call,
    its arity, a type."""
    return sub(Path('tests/harness/corpus.py'),
               'gen.get_launcher(), gen.get_kernel())',
               f'gen.get_launcher(), __import__("re").sub(\n'
               f'                      {pattern!r}, {repl!r},\n'
               f'                      gen.get_kernel(), count=1))', 1)


def subs(path, *pairs):
    """Several `sub`s of one file as one mutation, each applied in its turn
    at the one place it names: a defect that is two edits apart."""
    def make():
        if not path.exists():
            raise AssertionError(
                f'{path} does not exist: the file has moved, so this check is '
                f'no longer testing anything')
        file = _part(path, pairs[0][0])
        text = out = file.read_text()
        for old, new in pairs:
            if old not in out:
                raise AssertionError(
                    f'mutation did not apply to {file}: the code has moved, '
                    f'so this check is no longer testing anything')
            _one_place(file, out.count(old), 1)
            out = out.replace(old, new)
        return _applied(file, text, out, 0, len(text))
    return make

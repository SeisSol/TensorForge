# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A generated kernel in the form a person reads.

A kernel is hundreds of lines that say a few things many times: one product
after the other, each with values of its own numbers.  A change that adds one
value renumbers all behind it, and a file of the bare text shows a thousand
changed lines for one.  So of a kernel is shown how its lines are written and
how they nest:

* a value goes by its hint alone, `v430_acc` as `acc`;
* registers, buffers in shared memory and names that end in a digest or a
  running number are numbered in the order they appear in;
* lines that repeat but for the numbers in them stand once, with how many
  more there are, and so do the products of a sum and the entries of a list;
* a second function whose body is that of the one above it is shown to
  where the body starts;
* a long table is cut after its first entries, and what is for tools or
  changes with every release is left out.

What is lost on purpose is which value a line takes and every number but the
first: whether those are right is asked of the numbers a kernel computes
(`test_host_evaluation.py`, `test_seissol_numbers.py`).
"""

from __future__ import annotations

import itertools
import re
from typing import Dict, List, Set

#: Lines that are not the kernel's code: the record for tools, and the
#: version, which changes with every release.
_LEFT_OUT = re.compile(r'\s*// (tensorforge-meta: |generated with )')

_VALUE = re.compile(r'\bv\d+_(\w+)')

#: A buffer of the kernel: registers and shared memory, and the accumulators
#: of a product (`ir3` is written into `r3`, and keeps its number).
_BUFFER = re.compile(r'\b((?:\w+_)?i?)([rs])(\d+)\b')

#: A name made of a digest of what it stands for, or of a running number
#: (`eC_277`); not that of a target (`sm_86`).
_NUMBERED = re.compile(r'\b(?!sm_)([a-zA-Z]\w*?_)'
                       r'([0-9a-f]{12,}|[0-9A-F]{12,}|\d+)\b')

#: A list of literals longer than anybody reads.
_TABLE = re.compile(r'\{((?:\s*[\w.+-]+,){4})((?:\s*[\w.+-]+,){4,})'
                    r'(\s*[\w.+-]+,?\s*)\}')

#: Two products of the same kind of values added up, each one of its own or
#: a sum of such already.
_PRODUCTS = re.compile(
    r'\((?P<of>[\w.\[\]]+ \* [\w.\[\]]+)(?: \.\.\. (?P<n>\d+) terms)?\) \+ '
    r'\((?P=of)(?: \.\.\. (?P<m>\d+) terms)?\)')

_NUMBER = re.compile(r'\b\d[\w.]*(?:(?<=[eE])[-+]\d+)?')

#: What a function takes, and what stands before and behind it.
_TAKES = re.compile(r'( *)((?![ /]).*?\w ?\()([^()]*,[^()]*)(\).*)')

#: The fewest lines two functions end on alike that are a body: any two
#: share their closing braces.
_BODY = 12

#: The longest run of lines looked at as one that repeats.
_LONGEST = 48

#: The widest a line gets before what a function takes goes on lines of its
#: own.
_WIDEST = 120


def _numbered(text: str, pattern: re.Pattern, name) -> str:
    """`text` with the names of `pattern` numbered as they appear; `name` is
    given the match and the number, and says what the match's own is."""
    seen: Dict[tuple, int] = {}
    count: Dict[str, int] = {}

    def renamed(m):
        kind, own = name(m)
        if (kind, own) not in seen:
            seen[kind, own] = count[kind] = count.get(kind, -1) + 1
        return m.group(0)[:m.start(m.lastindex) - m.start()] + str(
            seen[kind, own])

    return pattern.sub(renamed, text)


def plain(text: str) -> List[str]:
    """The lines of `text` with nothing in them that a renumbering, a release
    or the digest of a description changes."""
    text = '\n'.join(line.rstrip() for line in text.splitlines()
                     if line.strip() and not _LEFT_OUT.match(line))
    text = _VALUE.sub(r'\1', text)
    text = re.sub(r'kernel_[0-9a-f]{12,}', 'kernel', text)
    text = _numbered(text, _NUMBERED, lambda m: (m.group(1), m.group(2)))
    text = _numbered(text, _BUFFER, lambda m: (m.group(2), m.group(3)))

    def cut(m):
        more = m.group(2).count(',') + 1
        return '{' + m.group(1) + f' ... {more} more' + '}'
    return [_listed(_summed(line))
            for line in _TABLE.sub(cut, text).splitlines()]


def _summed(line: str) -> str:
    """`line` with `((a * b) + (a * b)) + (a * b)` as
    `(a * b ... 3 terms)`."""
    def added(m):
        terms = int(m['n'] or 1) + int(m['m'] or 1)
        return f'({m["of"]} ... {terms} terms)'

    before = None
    while line != before:
        before = line
        line = _PRODUCTS.sub(added, line)
        line = re.sub(r'\((\([^()]* \.\.\. \d+ terms\))\)', r'\1', line)
    return line


def _shape(line: str) -> str:
    return _NUMBER.sub('#', line)


def _listed(line: str) -> str:
    """`line` with four or more like entries of a list, `"r"(b), "r"(b), ...`,
    as the first and how many more there are.  Numbers are not alike."""
    def kind(entry):
        return entry if _NUMBER.fullmatch(entry) else _shape(entry)

    out: List[str] = []
    for _, like in itertools.groupby(line.split(', '), kind):
        entries = list(like)
        more = len(entries) - 1
        out += [entries[0], f'... {more} more'] if more >= 3 else entries
    return ', '.join(out)


def folded(lines: List[str]) -> List[str]:
    """`lines` with what repeats, but for its numbers, written once.  Short
    runs first, so that a run of runs is one of their folded forms."""
    lines = list(lines)
    length = 1
    while length <= min(_LONGEST, len(lines) // 2):
        shapes = [_shape(line) for line in lines]
        out, at, found = [], 0, False
        while at < len(lines):
            block = shapes[at:at + length]
            more = 0
            while shapes[at + (more + 1) * length:
                         at + (more + 2) * length] == block:
                more += 1
            if more * length < 2:
                out.append(lines[at])
                at += 1
                continue
            out += lines[at:at + length]
            indent = min(len(x) - len(x.lstrip()) for x in out[-length:])
            of = 'it' if length == 1 else f'these {length} lines'
            out.append(f'{" " * indent}... {more} more like {of}')
            at += (more + 1) * length
            found = True
        lines = out
        length = 1 if found else length + 1
    return lines


def _once(lines: List[str]) -> List[str]:
    """`lines` with the body of a function left out where it is that of the
    one above, as in a kernel written under two launch bounds
    (`Options.ceiling_dispatch`)."""
    lines = list(lines)
    starts = [at for at, line in enumerate(lines)
              if line.startswith('__global__')] + [len(lines)]
    for above, start, end in reversed(list(zip(starts, starts[1:],
                                               starts[2:]))):
        same = 0
        while (same < min(start - above, end - start)
               and lines[start - 1 - same] == lines[end - 1 - same]):
            same += 1
        if same >= _BODY:
            first = lines[end - same]
            indent = len(first) - len(first.lstrip())
            lines[end - same:end] = [
                f'{" " * indent}... {same} lines as above']
    return lines


def _spread(line: str) -> List[str]:
    """`line`, or where it is too wide what a function takes one a line, so
    that one more is one line in a difference."""
    m = _TAKES.fullmatch(line)
    if len(line) <= _WIDEST or m is None:
        return [line]
    indent, head, takes, tail = m.groups()
    # Not at the comma between the arguments of a template.
    each = re.split(r', *(?![^<]*>)', takes)
    return [indent + head, *(f'{indent}    {x},' for x in each[:-1]),
            f'{indent}    {each[-1]}{tail}']


def shown(text: str) -> str:
    """What a person is shown of `text`."""
    return '\n'.join(out for line in _once(folded(plain(text)))
                     for out in _spread(line)) + '\n'


def forms(text: str) -> Set[str]:
    """The forms of a line `text` has: what is left of its lines without
    their numbers and the numbers of its buffers."""
    return {_BUFFER.sub(r'\1\2', _shape(line)).strip() for line in plain(text)
            if not line.lstrip().startswith('//')}

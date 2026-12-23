# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the text of an SPMD SYCL kernel leaves to IGC.

IGC reads a lane of another register where the value is used, and computes
what only a guarded statement or a select reads in the arm of a branch, from
registers the other arm may have written by then
(`pir.values.pin_crosslane_sources`).  `exposed` finds the places in the text
alone: a value computed from another lane's registers ahead of what tells the
lanes apart, read by some of them only, and not handed through a pin; and a
read of another lane's registers that only some lanes make.  The
generator's pass finds them in the IR, by what its statements say of
themselves; this asks what was written in the end, so neither can hide what
the other one overlooks.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple, Union

#: Text that reads another lane's registers.
_ACROSS = re.compile(r'\b(?:group_broadcast|split_broadcast|select_from_group|'
                     r'permute_group_by_xor|shift_group_\w+|'
                     r'reduce_over_group|\w+_scan_over_group)\b')
#: Text that is another number in every lane.  The multiplication's own index
#: (dimension 1) is none: where several share a sub-group, a lane reads those
#: of its own alone, and they agree on it, and on whether its element runs.
_LANE = re.compile(r'\bitem\.get_local_id\(2\)|'
                   r'\bget_sub_group\(\)\.get_local_(?:linear_)?id\(')
_PIN = re.compile(r'tensorforge::pin\((\w+)\);$')
#: The arguments of a template: a comma in them ends nothing.
_TEMPLATE = re.compile(r'(?<=\w)<[\w:, ]+>')
_ARRAY = re.compile(r'[\w: ]+ (\w+)\[\d+\]\{.*\};$')
_DECLARED = re.compile(r'(?:[\w:]+[ *]+)+(\w+)(?: = (.*)|\{.*\})?;$')
_STORED = re.compile(r'(\w+)\[(.*?)\] \+?= (.*);$')
_ASSIGNED = re.compile(r'(\w+) \+?= (.*);$')
_WORD = re.compile(r'[A-Za-z_]\w*')

#: A line, or a block: its head and what stands in it.
_Node = Union[str, Tuple[str, List['_Node']]]


def _lines(src: str) -> List[str]:
    """The lines of the kernel's lambda, bare."""
    opened = src.index('(sycl::nd_item<3> item)')
    out, depth = [], 0
    for line in src[opened:].split('\n'):
        line = line.split('//')[0].strip()
        depth += line.count('{') - line.count('}')
        if line and not line.startswith('#'):
            out.append(_TEMPLATE.sub('', line))
        if out and not depth:
            break
    return out[1:]


def _tree(lines: List[str]) -> List[_Node]:
    """The lines with every block in its place."""
    top: List[_Node] = []
    around = [top]
    for line in lines:
        if line.startswith('}'):
            if len(around) > 1:
                around.pop()
            line = line[1:].strip(' ;')
            if not line.endswith('{'):
                continue
        if line.endswith('{'):
            inner: List[_Node] = []
            around[-1].append((line[:-1].strip(), inner))
            around.append(inner)
        else:
            around[-1].append(line)
    return top


def _choices(text: str) -> List[Tuple[str, str]]:
    """`(condition, what some lanes only read)` of every `?`, `&&` and `||`
    in `text`: both arms, or the right operand."""
    def start(at: int) -> int:
        depth = 0
        while at > 0:
            ch = text[at - 1]
            depth += (ch in ')]') - (ch in '([')
            assigns = (ch == '=' and text[at] != '='
                       and text[at - 2] not in '=<>!')
            if depth < 0 or (not depth and (assigns or ch in ',?')):
                break
            at -= 1
        return at

    def end(at: int, *stops: str) -> int:
        depth = 0
        while at < len(text):
            ch = text[at]
            depth += (ch in '([') - (ch in ')]')
            if depth < 0 or (not depth and text.startswith(stops, at)):
                break
            at += 1
        return at

    out = []
    for m in re.finditer(r' (\?|&&|\|\|) ', text):
        stops = (',', ';') if m.group(1) == '?' else (',', ';', ' ? ', ' : ')
        out.append((text[start(m.start()):m.start()],
                    text[m.end():end(m.end(), *stops)]))
    return out


class _Reading:
    """The text of a kernel, read in the order it runs."""

    def __init__(self, src: str):
        self.tree = _tree(_lines(src))
        self.found: Dict[str, None] = {}
        #: Private arrays, and names that hold another number in every lane:
        #: an array's elements, what is loaded at such an address.  What a
        #: lane broadcasts is the same in all of them.
        self.arrays: Set[str] = set()
        self.lanes: Set[str] = set()
        #: How many lane guards stand around the innermost read of an array.
        self.deepest: Dict[str, int] = {}
        known = -1
        while known != len(self.lanes):
            known = len(self.lanes)
            self._survey(self.tree, 0)
        #: Names, and arrays, that hold what came of another lane's registers
        #: and went through no pin since; where a name was made.
        self.loose: Set[str] = set()
        self.made: Dict[str, int] = {}
        self._walk(self.tree, 0)

    # -- what the text says of itself, whatever the order ------------------- #

    @staticmethod
    def _set(line: str) -> Tuple[Optional[str], str, bool]:
        """`(name, what it reads, whether the name is an array's)`."""
        m = _STORED.match(line)
        if m:
            return m.group(1), f'{m.group(2)} {m.group(3)}', True
        m = _DECLARED.match(line) or _ASSIGNED.match(line)
        if m and not line.startswith(('return ', 'using ')):
            return m.group(1), m.group(2) or '', False
        return None, line, False

    def _splits(self, condition: str) -> bool:
        """Do the lanes disagree on `condition`?"""
        return bool(_LANE.search(condition)) or any(
            w in self.lanes for w in _WORD.findall(condition))

    def _guards(self, head: str) -> bool:
        """Is `head` one some lanes skip the block of?"""
        return bool(re.match(r'(?:else )?(?:if|for|while) \(', head)
                    and self._splits(head[head.index('('):]))

    def _survey(self, nodes: List[_Node], depth: int) -> None:
        guard = False
        for n in nodes:
            if not isinstance(n, str):
                head, inner = n
                guard = (guard if head == 'else' else self._guards(head))
                self._survey(inner, depth + guard)
                continue
            m = _ARRAY.match(n)
            if m:
                self.arrays.add(m.group(1))
                self.lanes.add(m.group(1))
                continue
            name, read, stored = self._set(n)
            for w in _WORD.findall(read):
                if w in self.arrays:
                    self.deepest[w] = max(self.deepest.get(w, 0), depth)
            if (name is not None and not stored and not _ACROSS.search(read)
                    and self._splits(read)):
                self.lanes.add(name)

    # -- in the order it runs ------------------------------------------------ #

    def _read(self, text: str, level: int, line: str) -> None:
        for w in dict.fromkeys(_WORD.findall(text)):
            if (w in self.loose
                    and (w in self.arrays or self.made.get(w, 0) < level)):
                self.found[f'{w}: {line}'] = None

    def _choose(self, text: str, depth: int, line: str) -> None:
        for condition, some in _choices(text):
            if self._splits(condition):
                self._read(some, depth + 1, line)
                if _ACROSS.search(some):
                    self.found[line] = None

    def _statement(self, line: str, depth: int) -> None:
        pin = _PIN.match(line)
        if pin:
            self.loose.discard(pin.group(1))
            return
        m = _ARRAY.match(line)
        if m:
            self.made[m.group(1)] = depth
            self.loose.discard(m.group(1))
            return
        name, read, stored = self._set(line)
        level = depth
        if stored and name in self.arrays:
            level = max(depth, self.deepest.get(name, 0))
        if level:
            # An array read in the guard was filled ahead of it: its stores
            # say so (`deepest`).
            self._read(' '.join(w for w in _WORD.findall(read)
                                if w not in self.arrays), level, line)
        self._choose(read, depth, line)
        if depth and _ACROSS.search(read):
            self.found[line] = None
        if name is None or (stored and name not in self.arrays):
            return                      # to memory: every lane has it there
        hit = bool(_ACROSS.search(read)) or any(
            w in self.loose for w in _WORD.findall(read))
        if hit:
            self.loose.add(name)
        elif not stored and not re.match(r'\w+ \+= ', line):
            self.loose.discard(name)    # set anew
        if not stored:
            self.made.setdefault(name, depth)

    def _walk(self, nodes: List[_Node], depth: int) -> None:
        guard, before = False, set()
        for n in nodes:
            if isinstance(n, str):
                self._statement(n, depth)
                continue
            head, inner = n
            if head == 'else':
                after, self.loose = self.loose, set(before)
                self._walk(inner, depth + guard)
                self.loose |= after
                continue
            self._choose(head, depth, head)
            guard, before = self._guards(head), set(self.loose)
            while True:
                start = set(self.loose)
                self._walk(inner, depth + guard)
                self.loose |= start
                if not head.startswith(('for ', 'while ')) \
                        or self.loose == start:
                    break


def exposed(src: str) -> List[str]:
    """The places of the SYCL kernel `src` where some lanes only read what was
    computed from other lanes' registers ahead of them, unpinned -- a line
    each, the value and the statement -- or read those registers
    themselves."""
    return list(_Reading(src).found)

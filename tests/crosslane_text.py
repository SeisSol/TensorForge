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

An array is read element by element where every index into it is made of
numbers and of the counters of loops that count from one number to another,
over all the trips of those loops at once; any other is one as a whole.
"""
from __future__ import annotations

import itertools
import re
from typing import Dict, Iterator, List, Optional, Set, Tuple, Union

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
#: The same of several numbers at once, through a pointer to them.
_WIDELY = re.compile(r'\*\([\w: ]+\*\)&(\w+)\[(.*?)\] = (.*);$')
_ASSIGNED = re.compile(r'(\w+) \+?= (.*);$')
_WORD = re.compile(r'[A-Za-z_]\w*')
#: A number that says its type (`tensorforge::literals`).
_TYPED = re.compile(r'(\d+)_i32$')
#: An integer that is computed once, and a loop that counts to a number.
_INTEGER = re.compile(r'int32_t (\w+) = (.*);$')
_COUNTS = re.compile(r'for \(int32_t (\w+) = (-?\d+); \1 < (-?\d+); '
                     r'(?:\+\+\1|\1 \+= (\d+))\)$')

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


def _apart(nodes: List[_Node], seen: Set[str]) -> List[_Node]:
    """The same with a name of its own for every array: two blocks of the
    text may each have one under the same name."""
    out: List[_Node] = []
    names: Dict[str, str] = {}

    def renamed(n: _Node) -> _Node:
        if not isinstance(n, str):
            return renamed(n[0]), [renamed(inner) for inner in n[1]]
        return _WORD.sub(lambda m: names.get(m.group(), m.group()), n)
    for n in nodes:
        if names:
            n = renamed(n)
        if not isinstance(n, str):
            n = n[0], _apart(n[1], seen)
        else:
            m = _ARRAY.match(n)
            if m and m.group(1) in seen:
                names[m.group(1)] = own = f'{m.group(1)}__{len(seen)}'
                n = f'{n[:m.start(1)]}{own}{n[m.end(1):]}'
                seen.add(own)
            elif m:
                seen.add(m.group(1))
        out.append(n)
    return out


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
        self.tree = _apart(_tree(_lines(src)), set())
        self.found: Dict[str, None] = {}
        #: Private arrays, and names that hold another number in every lane:
        #: an array's elements, what is loaded at such an address.  What a
        #: lane broadcasts is the same in all of them.
        self.arrays: Set[str] = set()
        self.lanes: Set[str] = set()
        #: What an integer is computed from, and what a counter runs through.
        self.sums: Dict[str, str] = {}
        self.trips: Dict[str, range] = {}
        self._numbers(self.tree)
        #: The elements an index names, and the arrays with one that does not
        #: say.
        self.at: Dict[str, Optional[List[int]]] = {}
        self.whole = {array for text in self._texts(self.tree)
                      for array, index in self._named(text)
                      if index is None or self._elements(index) is None}
        #: How many lane guards stand around the innermost read of an array's
        #: element, by its `_places`.
        self.deepest: Dict[str, int] = {}
        known = -1
        while known != len(self.lanes):
            known = len(self.lanes)
            self._survey(self.tree, 0)
        #: Names, and places in arrays, that hold what came of another lane's
        #: registers and went through no pin since; where a name was made.
        self.loose: Set[str] = set()
        self.made: Dict[str, int] = {}
        self._walk(self.tree, 0)

    # -- what the text says of itself, whatever the order ------------------- #

    @staticmethod
    def _set(line: str) -> Tuple[Optional[str], str, str]:
        """`(name, what it reads, the element of an array it is)`."""
        m = _STORED.match(line) or _WIDELY.match(line)
        if m:
            return (m.group(1), f'{m.group(2)} {m.group(3)}',
                    f'{"&" * line.startswith("*")}{m.group(1)}[{m.group(2)}]')
        m = _DECLARED.match(line) or _ASSIGNED.match(line)
        if m and not line.startswith(('return ', 'using ')):
            return m.group(1), m.group(2) or '', ''
        return None, line, ''

    def _texts(self, nodes: List[_Node]) -> Iterator[str]:
        """Every line but the declarations of arrays, and every head."""
        for n in nodes:
            if not isinstance(n, str):
                yield n[0]
                yield from self._texts(n[1])
            elif not _ARRAY.match(n):
                yield n

    def _numbers(self, nodes: List[_Node]) -> None:
        for n in nodes:
            if isinstance(n, str):
                m = _ARRAY.match(n)
                if m:
                    self.arrays.add(m.group(1))
                    self.lanes.add(m.group(1))
                m = _INTEGER.match(n)
                if m:
                    # Two of one name are none.
                    self.sums[m.group(1)] = (
                        '?' if m.group(1) in self.sums else m.group(2))
                m = _ASSIGNED.match(n)
                if m:
                    self.sums[m.group(1)] = '?'
                continue
            m = _COUNTS.match(n[0])
            if m:
                self.trips[m.group(1)] = range(
                    int(m.group(2)), int(m.group(3)), int(m.group(4) or 1))
            self._numbers(n[1])

    def _spelled(self, text: str) -> Optional[str]:
        """`text` in numbers and counters alone."""
        out = []
        for word in re.findall(r'\w+|\S', text):
            word = _TYPED.sub(r'\1', word)
            if word in self.sums:
                inner = self._spelled(self.sums[word])
                if inner is None:
                    return None
                word = f'({inner})'
            elif not (word.isdigit() or word in self.trips
                      or word in ('+', '-', '*', '(', ')')):
                return None
            out.append(word)
        return ' '.join(out)

    def _elements(self, index: str) -> Optional[List[int]]:
        """The elements `index` names over the trips of its loops."""
        if index not in self.at:
            spelled = self._spelled(index)
            if spelled is not None:
                counters = sorted(set(_WORD.findall(spelled)))
                at = compile(spelled, 'index', 'eval')
                spelled = sorted({
                    eval(at, {'__builtins__': {}}, dict(zip(counters, trip)))
                    for trip in itertools.product(
                        *(self.trips[c] for c in counters))})
            self.at[index] = spelled
        return self.at[index]

    def _named(self, text: str) -> Iterator[Tuple[str, Optional[str]]]:
        """The arrays in `text`, each with its index -- or None without one,
        and where the address is taken, which may be read more widely."""
        for m in _WORD.finditer(text):
            if m.group() not in self.arrays:
                continue
            if text[:m.start()].endswith('&'):
                yield m.group(), None
                continue
            start = end = m.end()
            depth = 0
            while text[end:end + 1] == '[' or depth:
                depth += (text[end] == '[') - (text[end] == ']')
                end += 1
                if not depth:
                    break
            yield m.group(), text[start + 1:end - 1] if end > start else None

    def _places(self, text: str) -> List[str]:
        """What `text` names of arrays: their elements, or one as a whole."""
        out: Dict[str, None] = {}
        for array, index in self._named(text):
            if array in self.whole:
                out[array] = None
            else:
                out.update((f'{array}[{e}]', None)
                           for e in self._elements(index))
        return list(out)

    def _names(self, text: str) -> List[str]:
        """The names in `text` that are no array's."""
        return [w for w in dict.fromkeys(_WORD.findall(text))
                if w not in self.arrays]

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
            if _ARRAY.match(n):
                continue
            name, read, element = self._set(n)
            for p in self._places(read):
                self.deepest[p] = max(self.deepest.get(p, 0), depth)
            if (name is not None and not element and not _ACROSS.search(read)
                    and self._splits(read)):
                self.lanes.add(name)

    # -- in the order it runs ------------------------------------------------ #

    def _read(self, text: str, level: int, line: str) -> None:
        for w in self._names(text):
            if w in self.loose and self.made.get(w, 0) < level:
                self.found[f'{w}: {line}'] = None

    def _choose(self, text: str, depth: int, line: str) -> None:
        for condition, some in _choices(text):
            if self._splits(condition):
                self._read(some, depth + 1, line)
                for p in self._places(some):
                    if p in self.loose:
                        self.found[f'{p}: {line}'] = None
                if _ACROSS.search(some):
                    self.found[line] = None

    def _statement(self, line: str, depth: int) -> None:
        pin = _PIN.match(line)
        if pin:
            self.loose.discard(pin.group(1))
            return
        m = _ARRAY.match(line)
        if m:
            self.loose = {p for p in self.loose
                          if p.split('[')[0] != m.group(1)}
            return
        name, read, element = self._set(line)
        places = self._places(element)
        # What an array holds that is read in a guard was stored ahead of it:
        # the store says so.
        level = max([depth] + [self.deepest.get(p, 0) for p in places])
        if level:
            self._read(read, level, line)
        self._choose(read, depth, line)
        if depth and _ACROSS.search(read):
            self.found[line] = None
        if name is None or (element and not places):
            return                      # to memory: every lane has it there
        hit = bool(_ACROSS.search(read)) or any(
            w in self.loose for w in self._names(read) + self._places(read))
        if hit:
            self.loose.update(places or [name])
        elif not element and not re.match(r'\w+ \+= ', line):
            self.loose.discard(name)    # set anew
        if not element:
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


def chosen(src: str) -> List[str]:
    """What the SYCL kernel `src` gives a value in both arms of a branch that
    the lanes of a sub-group take differently: a line each, the name and the
    branch."""
    reading = _Reading(src)
    found: Dict[str, None] = {}

    def given(nodes: List[_Node]) -> Iterator[str]:
        """The names and private arrays that `nodes` set, but do not make."""
        for n in nodes:
            if not isinstance(n, str):
                yield from given(n[1])
            elif _ASSIGNED.match(n):
                yield _ASSIGNED.match(n).group(1)
            else:
                m = _STORED.match(n) or _WIDELY.match(n)
                if m and m.group(1) in reading.arrays:
                    yield m.group(1)

    def walk(nodes: List[_Node]) -> None:
        before: Tuple[str, Set[str]] = ('', set())
        for n in nodes:
            if isinstance(n, str):
                before = '', set()
                continue
            head, inner = n
            walk(inner)
            if head.startswith('else'):
                found.update((f'{name}: {before[0]}', None)
                             for name in sorted(before[1] & set(given(inner))))
            before = ((head, set(given(inner))) if reading._guards(head)
                      else ('', set()))
    walk(reading.tree)
    return list(found)

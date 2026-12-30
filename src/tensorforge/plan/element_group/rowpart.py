# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The part of a section that the lanes of the slot form take by rows.

There a lane holds one quantity of its element with all its modes: the lift
and the derivatives work on those, and a product that mixes the quantities
brings every other one by a shuffle.  Where a kernel does more with the
quantities of one mode than a product -- the Riemann problem of a face, from
its normal and two impedances -- each step of it would move them again.  So a
lane takes a row of the face instead (`split_rows`): it reads what both sides
have there, works on that alone, and leaves the row in the warp's shared
memory, where the lanes of the quantities find their column.  What each
number of the row is made of is said here (`RowNumbers`), and only computed
where the kernel is emitted (`multi_element.rowpart`).
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field
from typing import (Dict, Iterator, List, NamedTuple, Optional, Sequence, Set,
                    Tuple, Union)

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan.element_group.model import _range, _stand_in


class Taken(NamedTuple):
    """What a constant with one entry in each row makes of the tensor it
    multiplies: in place of row `r` the row `rows[r]` of its `height`, times
    `factors[r]` -- None where every one is one.  The modes of a face as the
    cell behind it numbers them are its own in another order, or with
    another sign."""

    rows: Tuple[int, ...]
    height: int
    factors: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class RowPart:
    """What the lanes compute by rows ahead of the section's steps: the
    operations as they are described, whose results have the row on their
    first axis or have none."""

    steps: Tuple[object, ...]
    #: Each intermediate that the section's steps read, and the tensor of the
    #: element's, stored nowhere (`unstored`), that stands for it there.
    handed: Tuple[Tuple[object, object], ...]
    #: The rows of each.
    rows: int
    #: The constants that take one row for each (`taken_rows`), by `id`.
    taken: Dict[int, Taken] = field(default_factory=dict, compare=False)

    def inputs(self) -> List[object]:
        """What the kernel is handed of the operands: the element's tensors,
        and the factors it takes by value."""
        out: List[object] = []
        for op in self.steps:
            for sub in op.ops:
                t = sub.tensor
                if not t.is_tmp and not t.has_values() and not any(
                        t is o for o in out):
                    out.append(t)
        return out

    def shape(self) -> tuple:
        return (self.rows, tuple(t.alias for t, _ in self.handed), tuple(
            (op.dest.tensor.alias, bool(op.add),
             tuple(sub.tensor.alias for sub in op.ops),
             tuple(tuple(t) for t in op.target)) for op in self.steps))


def taken_rows(tensor) -> Optional[Taken]:
    """What `tensor`, a constant matrix with one entry in each row, takes of
    what it multiplies, its numbers as the kernel's type has them; None for
    any other."""
    if (tensor.is_tmp or not tensor.has_values()
            or len(tensor.bbox.lower()) != 2
            or any(int(x) for x in tensor.bbox.lower())):
        return None
    height, width = (int(x) for x in tensor.bbox.upper())
    rows, factors = [], []
    for r in range(height):
        entries = [(c, float(tensor.value((r, c)) or 0.0))
                   for c in range(width) if tensor.spp.is_nz((r, c))]
        entries = [(c, x) for c, x in entries if x]
        if len(entries) != 1:
            return None
        rows.append(entries[0][0])
        factors.append(float(np.float32(entries[0][1]))
                       if tensor.datatype is Datatype.F32 else entries[0][1])
    return Taken(tuple(rows), width, tuple(factors)
                 if any(x != 1.0 for x in factors) else None)


class _Rows:
    """Which operations compute a tensor's rows, each from one row of what
    the element has in memory."""

    def __init__(self, ops):
        self.ops = ops
        self.writers: Dict[int, List[int]] = {}
        #: The first operation that reads each.
        self.reader: Dict[int, int] = {}
        for n, op in enumerate(ops):
            self.writers.setdefault(id(op.dest.tensor), []).append(n)
            for sub in getattr(op, 'ops', ()):
                self.reader.setdefault(id(sub.tensor), n)
        self.taken: Dict[int, Taken] = {}
        self.found: Dict[tuple, Optional[Set[int]]] = {}
        #: The operations that mix the quantities of a row.
        self.mixing: Set[int] = set()

    def places(self, tensor, rows: Optional[int]) -> Optional[Set[int]]:
        """The places of the operations that `tensor`, an intermediate, takes
        where its first axis is a row of `rows`, or where it has no such axis
        (`rows` None); None where one of them needs more than that row."""
        key = id(tensor), rows
        if key not in self.found:
            self.found[key] = None  # what needs itself needs too much
            self.found[key] = self._places(tensor, rows)
        return self.found[key]

    def _places(self, tensor, rows):
        writers = self.writers.get(id(tensor), [])
        if not writers or self.ops[writers[0]].add or any(
                not self.ops[n].add for n in writers[1:]):
            return None
        if writers[-1] > self.reader.get(id(tensor), len(self.ops)):
            return None  # what is read is not yet all of it
        out: Set[int] = set(writers)
        for n in writers:
            op = self.ops[n]
            if op.guarded() or not _plain(op) or (
                    rows is not None and _range(op.dest, 0) != (0, rows)):
                return None
            # The axes that are a row, with the rows there are: the result's
            # first, and the one that a constant takes it to.
            carried = {} if rows is None else {0: rows}
            taking = set()
            for k, (sub, axes) in enumerate(zip(op.ops, op.target)):
                if (rows is not None and len(axes) == 2 and axes[0] == 0
                        and axes[1] < 0):
                    taken = taken_rows(sub.tensor)
                    if taken is not None:
                        self.taken[id(sub.tensor)] = taken
                        carried[axes[1]] = taken.height
                        taking.add(k)
            for k, (sub, axes) in enumerate(zip(op.ops, op.target)):
                if k in taking:
                    continue
                t = sub.tensor
                mine = [i for i, a in enumerate(axes) if a in carried]
                if mine and (mine != [0] or t.has_values() or _range(
                        sub, 0) != (0, carried[axes[0]])):
                    return None
                if mine and any(a < 0 for a in axes[1:]):
                    self.mixing.add(n)
                if t.is_tmp:
                    inner = self.places(t, carried[axes[0]] if mine else None)
                    if inner is None:
                        return None
                    out |= inner
                elif mine and (not t.is_dense() or any(
                        getattr(t, name, None) is not None
                        for name in ('storage_order', 'row_blocks'))):
                    return None
        return out


def _plain(op) -> bool:
    """Whether the operation is a product, or a copy, of whole tensors, their
    axes in the order they are stored, and of single entries of others."""
    from tensorforge.plan.descriptions import MultilinearDescr
    return (isinstance(op, MultilinearDescr)
            and all(list(p) == list(range(len(p))) for p in op.permute)
            and not any(getattr(s, 'sliced', False) and s.bbox.rank()
                        for s in (op.dest, *op.ops)))


def _with(op, dest, operands):
    """`op` with the tensors of its result and its operands in place of its
    own."""
    def view(sub, tensor):
        return sub if sub.tensor is tensor else SubTensor(
            tensor, sub.bbox, sub.offset, sub.sliced)
    if op.dest.tensor is dest and all(
            s.tensor is t for s, t in zip(op.ops, operands)):
        return op
    out = copy.copy(op)
    out.dest = view(op.dest, dest)
    out.ops = [view(s, t) for s, t in zip(op.ops, operands)]
    return out


def _apart(ops) -> List:
    """The operations with a tensor for each value of an intermediate: where
    a kernel does the same for one face after the other, it holds them all
    in the same.  The first value's is the description's own, and another's
    the same one for every classification of it."""
    now: Dict[int, object] = {}
    count: Dict[int, int] = {}
    out = []
    for op in ops:
        t = op.dest.tensor
        read = [now.get(id(s.tensor), s.tensor)
                for s in getattr(op, 'ops', ())]
        if t.is_tmp and not op.add:
            nth = count[id(t)] = count.get(id(t), -1) + 1
            values = vars(t).setdefault('row_values', {0: t})
            if nth not in values:
                values[nth] = copy.copy(t)
                vars(values[nth]).pop('stand_ins', None)
            now[id(t)] = values[nth]
        out.append(_with(op, now.get(id(t), t), read) if read else op)
    return out


def split_rows(ops: Sequence) -> Tuple[Optional[RowPart], List, str]:
    """The operations a lane takes by rows, the rest with what it reads of
    them in their place, and why there is no such part: those that compute
    what an operator then multiplies, the values of a face's nodes or modes,
    each row of it from one row of the element's tensors, the same or the one
    a constant takes for it (`taken_rows`).  Not where every number of the
    result comes of its own quantity alone: a lane that holds that has it all
    at hand."""
    given, ops = ops, _apart(ops)
    analysis = _Rows(ops)
    places: Set[int] = set()
    handed: Dict[int, object] = {}
    rows = None
    for op in ops:
        if not _plain(op) or len(op.ops) < 2:
            continue
        operator, sub = op.ops[:2]
        if (not sub.tensor.is_tmp or operator.tensor.is_tmp
                or operator.tensor.addressing.kind is not Addressing.NONE
                or [list(t) for t in op.target][:2] != [[0, -1], [-1, 1]]
                or taken_rows(operator.tensor) is not None):
            continue
        height = _range(sub, 0)[1]
        mine = analysis.places(sub.tensor, height)
        if (mine is None or not mine & analysis.mixing
                or rows not in (None, height)):
            continue
        rows = height
        places |= mine
        handed[id(sub.tensor)] = sub.tensor
    if not handed:
        return None, list(given), 'no operator multiplies what rows make'
    found = [(t, by) for (t, by), at in analysis.found.items()
             if at and at <= places]
    twice = next((op.dest.tensor.alias for op in ops for t, by in found
                  if t == id(op.dest.tensor) and by is not None
                  and (t, None) in found), None)
    if twice is not None:
        return None, list(given), f'{twice} is taken by rows and whole'
    rest = [n for n in range(len(ops)) if n not in places]
    made = {id(ops[n].dest.tensor) for n in places}
    for n in rest:
        for sub in ops[n].ops:
            if id(sub.tensor) in made and id(sub.tensor) not in handed:
                return None, list(given), (
                    f'{sub.tensor.alias} is read by rows and by columns')
    read = {id(s.tensor): max(places) for n in places for s in ops[n].ops
            if not s.tensor.is_tmp}
    early = next((ops[n].dest.tensor for n in rest if n < read.get(
        id(ops[n].dest.tensor), -1)), None)
    if early is not None:
        return None, list(given), (f'{early.alias} is written ahead of '
                                   f'what reads its rows')
    standing = {t: _stand_in(tensor, 'rows') for t, tensor in handed.items()}
    part = RowPart(tuple(ops[n] for n in sorted(places)),
                   tuple((tensor, standing[t])
                         for t, tensor in handed.items()),
                   rows, dict(analysis.taken))
    return part, [_with(given[n], given[n].dest.tensor, [
        standing.get(id(now.tensor), was.tensor)
        for now, was in zip(ops[n].ops, given[n].ops)]) for n in rest], ''


#: The place of the lane's row in a tensor's index: the constants that took
#: another row for it (`Taken`), by `id`, the last one last.
Way = Tuple[int, ...]


class RowEntry(NamedTuple):
    """A number of the element's memory, or one it is handed: of the lane's
    row where the index begins with a `Way`, else the same for every row."""

    tensor: object
    index: tuple

    @property
    def rowwise(self) -> bool:
        return bool(self.index) and isinstance(self.index[0], tuple)


class RowFactor(NamedTuple):
    """What the constant at the end of `way` multiplies the row it takes
    by (`Taken.factors`)."""

    way: Way


@dataclass(frozen=True, eq=False)
class RowSum:
    """A number a lane computes: a sum of products, each the tuple of what
    it multiplies."""

    terms: Tuple[Tuple[Union[float, RowEntry, RowFactor, 'RowSum'], ...], ...]


class RowNumbers:
    """What a lane computes of one row of an element: each entry of the
    part's tensors from the numbers that the element has in memory.  A row in
    an index is the way it came by (`Way`), a tuple; the other entries are
    numbers."""

    def __init__(self, part: RowPart):
        self.part = part
        self.writers: Dict[int, list] = {}
        for op in part.steps:
            self.writers.setdefault(id(op.dest.tensor), []).append(op)
        self.known: Dict[tuple, object] = {}

    def of(self, tensor, index: tuple):
        """The entry of `tensor` at `index`: None for zero, a float where the
        description has it, else a `RowEntry`, a `RowFactor` or a `RowSum`,
        the same one each time."""
        key = id(tensor), index
        if key not in self.known:
            self.known[key] = self._made(tensor, index)
        return self.known[key]

    def _made(self, tensor, index: tuple):
        if tensor.is_tmp:
            terms = tuple(
                term for op in self.writers[id(tensor)]
                if all(isinstance(i, tuple) or lo <= i < hi
                       for i, (lo, hi) in zip(index, (
                           _range(op.dest, n) for n in range(len(index)))))
                for term in self._terms(op, index))
            if all(isinstance(x, float) for term in terms for x in term):
                return sum(math.prod(term) for term in terms) or None
            if len(terms) == 1 and len(terms[0]) == 1:
                return terms[0][0]
            return RowSum(terms)
        if not tensor.spp.is_nz(tuple(
                int(tensor.bbox.lower()[n]) if isinstance(i, tuple) else i
                for n, i in enumerate(index))):
            return None
        if tensor.has_values():
            return float(tensor.value(index)) or None
        return RowEntry(tensor, index)

    def _terms(self, op, index: tuple) -> Iterator[tuple]:
        """The products `op` adds into its result at `index`: the numbers of
        each, none of them zero.  Of a constant that takes one row for
        another there is its factor: the row it takes is the others'."""
        place = dict(enumerate(index))
        spans: Dict[int, Tuple[int, int]] = {}
        read, scaled = [], []
        for sub, axes in zip(op.ops, op.target):
            axes = tuple(axes)
            if (id(sub.tensor) in self.part.taken and axes[0] == 0
                    and index and isinstance(index[0], tuple)):
                way = index[0] + (id(sub.tensor),)
                place[axes[1]] = way
                if self.part.taken[way[-1]].factors is not None:
                    scaled.append(RowFactor(way))
                continue
            read.append((sub, axes))
            for n, axis in enumerate(axes):
                lo, hi = _range(sub, n)
                if axis < 0:
                    at = spans.get(axis, (lo, hi))
                    spans[axis] = max(lo, at[0]), min(hi, at[1])
                elif (not isinstance(index[axis], tuple)
                      and not lo <= index[axis] < hi):
                    return  # the operand holds nothing there
        summed = [axis for axis in sorted(spans, reverse=True)
                  if axis not in place]
        for at in itertools.product(*(range(*spans[a]) for a in summed)):
            here = {**place, **dict(zip(summed, at))}
            numbers = [self.of(sub.tensor, tuple(here[a] for a in axes)
                               or tuple(int(x) for x in sub.offset))
                       for sub, axes in read]
            if not any(x is None for x in numbers):
                yield (*scaled, *numbers)

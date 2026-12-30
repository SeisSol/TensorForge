# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Results that are stored the other way round than the lanes hold them.

A lane of the slot form holds one quantity of its element at all modes, and a
product that mixes the quantities gives it a column of the result.  What a
face hands to its other side is wanted by modes instead: the numbers of one
mode side by side, `P(n, m) = C(n, q) X(m, q)`, which is a row of the result
for each mode.  Of the matrices with rows and columns exchanged it is a
product like the others, `P'(m, n) = X(m, q) C'(q, n)`, and a lane then has
one `n` of all modes, stored a number for itself (`turn`).

A kernel may state it for one mode after another, each from another tensor: in
the Bernstein basis a mode of a face's trace is one of the element's, and
those of each derivative follow one another.  Taken as they are they would be
as many products as there are modes.  So they are gathered (`by_modes`): an
operator for each tensor that takes the rows, `T(m, q) = E(m, r) X(r, q)`, and
one product that mixes them, `P' = T C'`.
"""

from __future__ import annotations

import copy
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from tensorforge.common.basic_types import Addressing
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import FullSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.plan.element_group.model import Range


def stored_as(tensor):
    """The tensor of the description's whose memory `tensor` is: its own, but
    for one that is another's `turn`."""
    return getattr(tensor, 'turned', None) or tensor


def turn(tensor):
    """`tensor`, a matrix each element has of its own, with its rows and
    columns exchanged: the numbers stay where they are, a row behind the
    other (`Tensor.row_blocks`).  One for all classifications of a
    description, whose plan and lowering tell tensors apart by identity."""
    standing = vars(tensor).setdefault('stand_ins', {})
    if 'turned' not in standing:
        out = copy.copy(tensor)
        vars(out).pop('stand_ins')
        box = tensor.bbox
        out.shape = tuple(tensor.shape)[::-1]
        out.bbox = BoundingBox(list(box.lower())[::-1],
                               list(box.upper())[::-1])
        out.spp = FullSPP(out.shape)
        out.start_alignment = max(tensor.start_alignment, tensor.alignment)
        out.alignment = 0
        out.row_blocks = 1, int(out.bbox.sizes()[1])
        out.turned = tensor
        standing['turned'] = out
    return standing['turned']


class _ByModes(NamedTuple):
    """One of the products: its operation, the modes it writes, the rows it
    takes them from, and its factor's view, or None."""

    op: object
    modes: Range
    rows: Range
    factor: Optional[object]

    @property
    def result(self):
        return self.op.dest

    @property
    def matrix(self):
        return self.op.ops[0]

    @property
    def source(self):
        return self.op.ops[1]


def _span(view, axis: int) -> Range:
    """The range of `view` along `axis`, in its tensor's coordinates."""
    box = view.storage_box()
    return int(box.lower()[axis]), int(box.upper()[axis])


def _owned(view) -> bool:
    """Whether `view` is of a dense matrix each element has of its own, stored
    column by column."""
    tensor = view.tensor
    return (not tensor.is_tmp and len(view.bbox.lower()) == 2
            and tensor.addressing.kind is not Addressing.NONE
            and tensor.is_dense() and tensor.storage_order is None
            and tensor.row_blocks is None and tensor.selection is None)


def _one(op) -> Optional[_ByModes]:
    """`op` as such a product, or None where it is none."""
    target = [list(t) for t in getattr(op, 'target', None) or ()]
    if (target[:2] != [[0, -1], [1, -1]]
            or [list(p) for p in op.permute][:2] != [[0, 1], [0, 1]]
            or target[2:] not in ([], [[]])):
        return None
    matrix, source = op.ops[:2]
    if (not _owned(op.dest) or not _owned(matrix)
            or len(source.bbox.lower()) != 2):
        return None
    modes, rows = _span(op.dest, 1), _span(source, 0)
    if (modes[1] - modes[0] != rows[1] - rows[0]
            or _span(op.dest, 0) != _span(matrix, 0)
            or _span(matrix, 1) != _span(source, 1)):
        return None
    return _ByModes(op, modes, rows, op.ops[2] if len(op.ops) > 2 else None)


def _says(op) -> frozenset:
    """What the condition of `op` says, whatever order its terms are in."""
    return frozenset((id(literal.tensor.tensor), tuple(literal.tensor.offset),
                      type(literal), *literal.key()[1:])
                     for literal in op.condition or ())


def _together(run: Sequence[_ByModes], one: _ByModes) -> bool:
    """Whether `one` is of the same result as those of `run`: under the same
    condition, of the same matrix, the next modes, and assigned or added to
    as those are."""
    last = run[-1]
    return (one.result.tensor is last.result.tensor
            and one.matrix.tensor is last.matrix.tensor
            and _span(one.matrix, 0) == _span(last.matrix, 0)
            and _span(one.matrix, 1) == _span(last.matrix, 1)
            and one.op.add == last.op.add and one.modes[0] == last.modes[1]
            and one.source.tensor is not one.result.tensor
            and _says(one.op) == _says(last.op))


def by_modes(ops: Sequence) -> list:
    """`ops` with every such product as the one of the turned matrices, and
    those of one mode after another gathered.  Not where another operation
    has to do with one of those matrices as it is stored: which of the two
    comes first is seen by the tensors alone."""
    runs: List[list] = []
    for op in ops:
        one = _one(op)
        if one is None:
            runs.append([op])
        elif (runs and isinstance(runs[-1][-1], _ByModes)
              and _together(runs[-1], one)):
            runs[-1].append(one)
        else:
            runs.append([one])
    while True:
        plain = {t for run in runs for t in _as_stored(run)}
        kept = [run for run in runs if isinstance(run[0], _ByModes)
                and plain & {id(run[0].result.tensor),
                             id(run[0].matrix.tensor)}]
        if not kept:
            break
        runs = [[one.op for one in run] if any(run is k for k in kept)
                else run for run in runs]
    return [op for run in runs
            for op in (_mixed(run) if isinstance(run[0], _ByModes) else run)]


def _as_stored(run: Sequence) -> List[int]:
    """The tensors, by `id`, that a run's operations take as they are stored:
    of a product by modes the one it takes rows of, its factor and what its
    condition reads."""
    views = []
    for each in run:
        if isinstance(each, _ByModes):
            views += [each.source, *([] if each.factor is None
                                     else [each.factor])]
            op = each.op
        else:
            op = each
            views += op.matrix_list()
        views += [literal.tensor for literal in op.condition or ()]
    return [id(view.tensor) for view in views]


def _mixed(run: Sequence[_ByModes]) -> list:
    """The operations of a run: the rows taken, and the product."""
    first, last = run[0], run[-1]
    modes = first.modes[0], last.modes[1]
    numbers, columns = _span(first.matrix, 0), _span(first.matrix, 1)
    plain = len(run) == 1 and first.modes == first.rows
    taken = first.source if plain else None
    out = []
    if taken is None:
        out, taken = _taken(run, modes, columns)
    result, matrix = turn(first.result.tensor), turn(first.matrix.tensor)
    whole = (_span(SubTensor(result), 0), _span(SubTensor(result), 1)) == (
        modes, numbers)
    sliced = not whole and (first.result.sliced or last.result.sliced)
    product = _product(
        first.op, SubTensor(result, _box(modes, numbers), sliced=sliced),
        [SubTensor(taken.tensor, _box(modes, columns)),
         SubTensor(matrix, _box(columns, numbers))],
        first.factor if plain else None, first.op.add)
    return [*out, product]


def _box(rows: Range, columns: Range) -> BoundingBox:
    return BoundingBox([rows[0], columns[0]], [rows[1], columns[1]])


def _product(like, dest, ops, factor, add: bool):
    """`dest (+)= ops[0] ops[1]`, times `factor`, under the condition of the
    operation `like`."""
    from tensorforge.plan.descriptions import MultilinearDescr
    scaled = [] if factor is None else [factor]
    return MultilinearDescr(
        dest, [*ops, *scaled], [[0, -1], [-1, 1], *([] for _ in scaled)],
        [[0, 1], [0, 1], *([] for _ in scaled)], add=add).under(like.condition)


def _taken(run: Sequence[_ByModes], modes: Range, columns: Range
           ) -> Tuple[list, SubTensor]:
    """An operator product for each tensor and factor that `run` reads, which
    puts its rows where their modes are, and what they are added up in."""
    parts: List[List[_ByModes]] = []
    for one in run:
        mine = next((p for p in parts
                     if p[0].source.tensor is one.source.tensor
                     and _same_factor(p[0].factor, one.factor)), None)
        if mine is None:
            parts.append([one])
        else:
            mine.append(one)
    into, operators = _numbered(run, parts, columns)
    out = []
    for part, operator in zip(parts, operators):
        tensor = part[0].source.tensor
        rows = (min(one.rows[0] for one in part),
                max(one.rows[1] for one in part))
        out.append(_product(
            run[0].op, SubTensor(into, _box(modes, columns)),
            [SubTensor(operator, _box(modes, rows)),
             SubTensor(tensor, _box(rows, columns))],
            _unknown(part[0].factor), add=bool(out)))
    return out, SubTensor(into)


def _known(factor) -> Optional[float]:
    """A factor's number where the description holds it: one where there is no
    factor."""
    if factor is None:
        return 1.0
    values = factor.tensor.get_values() if factor.tensor.has_values() else None
    if values is None or np.asarray(values).size != 1:
        return None
    return float(np.asarray(values).reshape(-1)[0])


def _unknown(factor):
    """The factor where its number is not in the operator."""
    return factor if _known(factor) is None else None


def _same_factor(one, other) -> bool:
    """Whether two factors go with one operator: the numbers of both known, or
    one of the kernel's arguments."""
    if _known(one) is not None or _known(other) is not None:
        return _known(one) is not None and _known(other) is not None
    return (one.tensor is other.tensor
            and tuple(one.offset) == tuple(other.offset))


def _numbered(run, parts, columns: Range) -> Tuple[Tensor, List[Tensor]]:
    """The intermediate and the operators of a run (`_taken`): made once for
    all classifications of a description."""
    result = run[0].result.tensor
    key = ('modes', columns, tuple(
        (id(one.source.tensor), one.modes, one.rows,
         _known(one.factor) if one.factor is not None else None)
        for one in run))
    standing = vars(result).setdefault('stand_ins', {})
    if key not in standing:
        height = int(result.shape[1])
        into = Tensor([height, columns[1]], Addressing.STRIDED,
                      BoundingBox([run[0].modes[0], columns[0]],
                                  [run[-1].modes[1], columns[1]]),
                      f'{result.alias}Modes', True, datatype=result.datatype)
        operators = []
        for part in parts:
            source = part[0].source.tensor
            numbers = np.zeros((height, int(source.shape[0])))
            for one in part:
                known = _known(one.factor)
                for m, r in zip(range(*one.modes), range(*one.rows)):
                    numbers[m, r] = 1.0 if known is None else known
            operators.append(Tensor(
                numbers.shape, Addressing.NONE, None,
                f'{source.alias}Rows', data=numbers,
                datatype=result.datatype))
        standing[key] = into, operators
    return standing[key]

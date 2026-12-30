# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Zeros behind the last number of an output, where the room is the element's
own (`Tensor.padded`).

L2 writes a sector back that a kernel has written in part, and has to fill it
from memory first.  An output of nine quantities at ten modes ends inside
one, in each element of the batch.  Where a description says that what is
behind the last number is nobody's, the kernel writes zeros there up to the
next sector or line, and none is read.

The slot form does so as it writes (`element_group.slot_tails`,
`SlotArea.tail`); here are the operations of a kernel per element."""

from __future__ import annotations

from typing import Dict, List

from tensorforge.backend.instructions.builders.pointwise_builders import (
    zeros_over)
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.generators.rolling import ForDescr


def closing(descrs, starts) -> Dict[int, List]:
    """By the operation, by `id`, behind which they go those that write zeros
    behind an output that `descrs` assign and have not read: the last one that
    writes it under the condition of the first.  Not one of a loop, whose
    outputs are others in each round.  `starts(tensor)`: the bytes that an
    element of it starts on."""
    begun, last, seen = {}, {}, set()
    for outer in descrs:
        for descr in outer.operations():
            seen.update(id(view.tensor) for view in descr.reads())
            dest = descr.writes()
            if dest is None:
                continue
            tensor, says = dest.tensor, _says(descr)
            if id(tensor) not in seen and not getattr(descr, 'add', False):
                begun[id(tensor)] = says
            seen.add(id(tensor))
            if (begun.get(id(tensor)) == says
                    and not isinstance(outer, ForDescr)):
                last[id(tensor)] = tensor, descr
    out: Dict[int, List] = {}
    for tensor, descr in last.values():
        if tensor.is_tmp or not _plain(tensor):
            continue
        for box in _behind(tensor, tensor.free_tail(starts(tensor))):
            zeros = zeros_over(tensor, box)
            zeros.condition = descr.condition
            out.setdefault(id(descr), []).append(zeros)
    return out


def _says(descr) -> tuple:
    """What the condition of `descr` says, whatever order its terms are in."""
    return tuple(sorted((type(literal).__name__, *literal.key())
                        for literal in descr.condition or ()))


def _plain(tensor) -> bool:
    """Whether what follows the last number of an element is the next row of
    its last column, and the first of the one behind it."""
    return (tensor.bbox.rank() > 0 and tensor.is_dense()
            and tensor.storage_order is None and tensor.row_blocks is None
            and tensor.selection is None
            and tensor.storage_volume() == tensor.get_actual_volume())


def _behind(tensor, count: int) -> List[BoundingBox]:
    """The `count` cells behind the last of `tensor`, in its coordinates: a
    column at a time, as many as it takes."""
    lower, upper = (list(map(int, bound())) for bound in (
        tensor.bbox.lower, tensor.bbox.upper))
    height = upper[0] - lower[0]
    if len(lower) == 1:
        return [BoundingBox(upper, [upper[0] + count])] if count else []
    boxes = []
    for column in range(-(-count // height)):
        # The last axis runs on, the ones between begin again.
        at, left = [], column
        for low, high in list(zip(lower, upper))[1:-1]:
            at.append(low + left % (high - low))
            left //= high - low
        at.append(upper[-1] + left)
        rows = min(height, count - column * height)
        boxes.append(BoundingBox([lower[0], *at], [
            lower[0] + rows, *(place + 1 for place in at)]))
    return boxes

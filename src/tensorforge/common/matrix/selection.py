# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand each batch element chooses for itself: a member of a family.

A family is a tensor with an axis more than its members, which lie one behind
the other along it: `R(k, l, side)`, a matrix for each side of a cell.  An
occurrence that gives this axis a number of the element's own for an index
(`SubTensor.selectors`) reads one member, and another element of the same
launch may read another.  SeisSol's neighboring flux is such a product: which
of the four matrices a face takes says the neighbor's side it lies on.  With a
kernel for each member the batch is sorted by the number first, into launches
of a few elements each.

To the generator the member is a tensor as any other of the element's
(`member`), of the axes that are left.  Only its address says where it comes
from (`Addressing.SELECTED`, `GetElementPtr`): the family's, and from there as
many members on as the number says.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..basic_types import Addressing, DataFlowDirection, Datatype, selected
from ..exceptions import GenerationError
from .boundingbox import BoundingBox
from .spp import NonzeroSPP
from .tensor import SubTensor, Tensor

#: The types a number that chooses may have.
NUMBERS = (Datatype.I8, Datatype.I16, Datatype.I32, Datatype.I64,
           Datatype.U32, Datatype.SIZE)


@dataclass(frozen=True)
class Choice:
  """One axis of a family along which each element chooses: `number` is the
  view that reads the element's integer.  It counts from the member `first`
  of the `members` that lie along the axis, and from one to the next the
  family's storage has `apart` numbers."""
  number: SubTensor
  first: int
  members: int
  apart: int


@dataclass(frozen=True)
class Selection:
  """Where a member is found: the `family`, and `by` which number along each
  axis that is chosen along."""
  family: Tensor
  by: Tuple[Choice, ...]

  def reads(self):
    """The views an element's address reads or starts from."""
    return [SubTensor(self.family)] + [choice.number for choice in self.by]

  def values(self):
    """The numbers of every member there is to choose, over the axes of a
    member and one more on which the members lie, or None where the kernel is
    not told them.  A member's place on it is what the element's numbers say,
    each `places` as many."""
    if (self.family.addressing != Addressing.NONE
        or not self.family.has_values()):
      return None
    numbers = np.asarray(self.family.get_values())[
        (..., *(slice(choice.first, None) for choice in self.by))]
    kept = numbers.ndim - len(self.by)
    return numbers.reshape((*numbers.shape[:kept], -1), order='F')

  def places(self) -> Tuple[Tuple[SubTensor, int], ...]:
    """Each number that chooses, and from one of its values to the next how
    many members of `values` there are."""
    out, apart = [], 1
    for choice in self.by:
      out.append((choice.number, apart))
      apart *= choice.members - choice.first
    return tuple(out)


def _name(tensor) -> str:
  return str(tensor.alias or tensor.name or 'an operand')


def cell(number: SubTensor) -> Tuple[int, ...]:
  """The one cell of its tensor that `number` reads: a view of one entry, or
  over no axis, whose offset then says which."""
  lower = list(number.bbox.lower()) or [0] * len(number.offset)
  return tuple(int(l) + int(o) for l, o in zip(lower, number.offset))


def _check(view, axes, numbers) -> None:
  """Refuse, by name, a choice no address can be computed for."""
  family = view.tensor
  name = _name(family)
  kept = view.bbox.rank() - len(axes)
  if axes != list(range(kept, kept + len(axes))):
    raise GenerationError(
        f'{name}: chosen along axis {axes[0]} of {view.bbox.rank()}.  A '
        f'member has to be one piece of the storage, so the members lie along '
        f'the last axis, or the last ones')
  if any(int(view.bbox.sizes()[axis]) != 1 for axis in axes):
    raise GenerationError(
        f'{name}: an axis that a number of the element is the index of has '
        f'the extent one, and the box is {view.bbox}')
  box = family.get_bbox()
  if any(int(box.lower()[axis]) != 0
         or int(box.upper()[axis]) != int(family.shape[axis])
         for axis in axes):
    raise GenerationError(
        f'{name}: its storage {box} leaves out members, of which an element '
        f'may choose one')
  if family.is_tmp:
    raise GenerationError(
        f'{name}: chosen from a temporary of the kernel, which has no address '
        f'an element could compute; the members have to be in memory')
  if not family.addressing.per_element() and (
      family.addressing != Addressing.NONE):
    raise GenerationError(f'{name}: chosen from a family with '
                          f'{family.addressing} addressing')
  if family.passed_by_value:
    raise GenerationError(
        f'{name}: chosen from a family that is passed by value: no member '
        f'has an address, and the members have to be in memory or their '
        f'numbers in the code')
  if family.selection is not None or family.stored_otherwise() is not None:
    raise GenerationError(
        f'{name}: its members do not lie one behind the other: it is stored '
        f'{family.stored_otherwise() or "as a member itself"}')
  for number in numbers:
    tensor = number.tensor
    if tensor.datatype not in NUMBERS:
      raise GenerationError(
          f'{name}: chosen by {_name(tensor)}, which is of type '
          f'{tensor.datatype} and no integer')
    if (tensor.is_tmp or tensor.selection is not None
        or tensor.stored_otherwise() is not None
        or len(cell(number)) != len(tensor.shape)
        or any(int(size) != 1 for size in number.bbox.sizes())):
      raise GenerationError(
          f'{name}: chosen by {_name(tensor)}, which is not one number of the '
          f'element in memory')


def member(view: SubTensor, known: dict) -> SubTensor:
  """The occurrence `view` as one of the member it chooses: without the axes
  that have a number of the element's own for an index.

  Two occurrences that choose alike are of one tensor, which `known` has: a
  dict the caller keeps for the operations of a kernel."""
  family = view.tensor
  axes = [axis for axis, number in enumerate(view.selectors)
          if number is not None]
  numbers = [view.selectors[axis] for axis in axes]
  _check(view, axes, numbers)
  kept = view.bbox.rank() - len(axes)
  lower, sizes = family.get_bbox().lower(), family.get_bbox().sizes()
  apart = [int(np.prod([int(s) for s in sizes[:axis]], dtype=np.int64))
           for axis in axes]
  first = [int(view.storage_box().lower()[axis]) - int(lower[axis])
           for axis in axes]
  key = (id(family), tuple(first), tuple(
      (id(number.tensor), cell(number)) for number in numbers))
  tensor = known.get(key)
  if tensor is None:
    tensor = known[key] = _member(family, kept, tuple(
        Choice(number, start, int(family.shape[axis]), step)
        for number, start, axis, step in zip(numbers, first, axes, apart)))
  box = [list(view.bbox.lower())[:kept], list(view.bbox.upper())[:kept]]
  # One matrix of a family is a slice of that and the whole of the member: a
  # slice of the member too where it leaves out what may be no zero.
  pattern = tensor.nonzero_pattern
  partly = (view.sliced and kept > 0
            and pattern.count_in(*box) < pattern.count_nz())
  return SubTensor(tensor, BoundingBox(*box), list(view.offset)[:kept],
                   sliced=partly)


def _member(family, kept, by) -> Tensor:
  """The tensor of the members of `family`, over the first `kept` axes."""
  box = family.get_bbox()
  # A name of its own: that of another entry of the number's is another's.
  of = ', '.join(
      _name(choice.number.tensor)
      + (str(list(cell(choice.number))) if cell(choice.number) else '')
      + (f' + {choice.first}' if choice.first else '') for choice in by)
  tensor = Tensor(
      shape=family.shape[:kept],
      addressing=selected(sum(choice.first * choice.apart for choice in by)),
      bbox=BoundingBox(list(box.lower())[:kept], list(box.upper())[:kept]),
      alias=f'{_name(family)}[{of}]', datatype=family.datatype,
      alignment=family.alignment if kept else 0)
  tensor.selection = Selection(family, by)
  if family.has_values():
    # Where one of the members that may be chosen has a number.
    held = family.get_values()[
        (..., *(slice(choice.first, None) for choice in by))] != 0
    tensor._nonzero_pattern = NonzeroSPP(
        np.asarray(held.any(axis=tuple(range(kept, held.ndim)))))
  for each in tensor.selection.reads():
    each.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)
  return tensor

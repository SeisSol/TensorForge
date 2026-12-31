# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Outputs that an element may leave out: its pointer to one is null.

SeisSol's predictor computes every order of an element's Taylor expansion,
and few elements have a reader for them -- a neighbor that takes smaller
steps, a fault.  The others have no memory for them, and say so by a null
pointer in the output's table (`Tensor.optional`).  One launch does for all,
and stores what there is a place for.

To the builders that is a condition like any other (`PlaceLiteral`).  It is
stated here, behind all that `legalize` rewrites:

* what writes an output that nothing in the list reads runs under it, and so
  does what computes a temporary for that alone: an element without a place
  for the result does not compute it, and reads nothing for it.  An input
  that only such outputs are made of may be missing there as well.  A
  function that gives several of them (`CallDescr`) runs for every element;
* an output that an operation reads is one that every element computes.  A
  temporary takes its place in the list, and behind the last write it is
  copied to the output, under the condition.

What an output held before the kernel is nothing where there is no output, so
one that is read before all of it is written is refused.
"""

from __future__ import annotations

from typing import Dict, List

from tensorforge.common.basic_types import Addressing
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.plan.descriptions import (MultilinearDescr, OneCall,
                                           PlaceLiteral, called_once)

def placed(descr_list: List) -> List:
  """`descr_list` with every store to an optional output under the condition
  that the element has a place for it: the list itself where it has no such
  output, or states the conditions already."""
  outputs: Dict[int, Tensor] = {}
  for descr in descr_list:
    for view in (*descr.matrix_list(), *descr.side_reads()):
      if view.tensor.optional:
        outputs.setdefault(id(view.tensor), view.tensor)
  for number, output in enumerate(outputs.values()):
    _check(output)
    descr_list = _placed(descr_list, output, number)
  return _with_their_temporaries(descr_list) if outputs else descr_list


def _name(tensor) -> str:
  return str(tensor.alias or tensor.name or 'an output')


def _check(output) -> None:
  """Refuse, by name, what no pointer can be null of."""
  if output.is_tmp or not output.addressing.kind.by_pointer():
    raise GenerationError(
        f'{_name(output)}: an element leaves an output out by a null pointer '
        f'to it, and this one is '
        + ('a temporary of the kernel' if output.is_tmp else
           f'reached by {output.addressing} addressing'))


def _placed(descrs: List, output, number: int) -> List:
  """`descrs` with the stores to `output`, the `number`-th optional one,
  under the condition."""
  writes = [n for n, descr in enumerate(descrs)
            if getattr(descr.writes(), 'tensor', None) is output]
  reads = [n for n, descr in enumerate(descrs)
           if any(view.tensor is output
                  for view in (*descr.reads(), *descr.side_reads()))]
  if not reads:
    return [_under(descr, output) if n in writes else descr
            for n, descr in enumerate(descrs)]
  if (not writes or min(reads) <= writes[0] or descrs[writes[0]].condition
          or not _whole(descrs[writes[0]])):
    raise GenerationError(
        f'{_name(output)}: an element may leave it out, and operation '
        f'{min(reads)} reads it before the kernel has written all of it')
  stand_in = _stand_in(output, number)
  out = [descr.renamed(output, stand_in) for descr in descrs]
  # What wrote and read it does so no longer.
  output.direction = None
  axes = list(range(len(output.shape)))
  store = MultilinearDescr(SubTensor(output), [SubTensor(stand_in)], [axes],
                           [axes], add=False, strict_match=False,
                           prefer_align=False)
  out.insert(writes[-1] + 1, _under(store, output))
  return out


def _with_their_temporaries(descrs: List) -> List:
  """`descrs` with what computes a temporary under the conditions of outputs
  that everything which reads it shares; a function that somebody writes under
  those that all of its results do, or it was called for each."""
  asked: Dict[int, List] = {}
  out = []
  for descr in reversed(called_once(descrs)):
    parts = descr.parts if isinstance(descr, OneCall) else [descr]
    written = [id(getattr(part.writes(), 'tensor', None)) for part in parts]
    for output in asked.get(written[0], ()):
      if all(any(output is other for other in asked.get(key, ()))
             for key in written):
        parts = [_under(part, output) for part in parts]
    for part, key in zip(parts[::-1], written[::-1]):
      places = places_asked(part)
      if _whole(part) and len(places) == len(part.condition or ()):
        # What stands before it reads and writes another value.
        asked.pop(key, None)
      for views, under in ((part.reads(), places), (part.side_reads(), ())):
        for tensor in (view.tensor for view in views if view.tensor.is_tmp):
          asked[id(tensor)] = [
              output for output in asked.get(id(tensor), under)
              if any(output is one for one in under)]
      out.append(part)
  return out[::-1]


def places_asked(descr) -> List[Tensor]:
  """The outputs that `descr` asks for a place for, to run at all."""
  return [literal.tensor.tensor for literal in descr.condition or ()
          if isinstance(literal, PlaceLiteral)]


def _under(descr, output):
  """`descr` under the condition that the element has a place for
  `output`."""
  place = PlaceLiteral(SubTensor(output))
  held = list(descr.condition or ())
  if any(literal.key() == place.key() for literal in held):
    return descr
  return descr.under([*held, place])


def _whole(descr) -> bool:
  """Whether `descr` gives all of its destination, wherever it runs: an
  assignment of all that is stored -- or through a narrower window of the
  tensor itself, which puts zeros around it (`SubTensor.owed_zeros`)."""
  view = descr.writes()
  if view is None or getattr(descr, 'add', False):
    return False
  box, stored = view.storage_box(), view.tensor.get_bbox()
  return not view.sliced or (
      list(box.lower()) == list(stored.lower())
      and list(box.upper()) == list(stored.upper()))


def _stand_in(output, number: int) -> Tensor:
  """The temporary that every element has in the place of `output`."""
  out = Tensor(list(output.shape), Addressing.PTR_BASED, output.get_bbox(),
               alias=f'_optional{number}', is_tmp=True,
               datatype=output.datatype, alignment=output.alignment)
  out.direction = output.direction
  out.assigned = True
  out.stands_for = output
  return out

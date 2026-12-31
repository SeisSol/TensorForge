# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop that each cell leaves for itself, as one that may run on.

`RepeatDescr` says what a cell is left with: what it had when it was done.
The lanes of a warp, or the rows that one lane holds, run their trips
together, and a cell that is done waits for the others.  That it keeps what it
has is stated here, in the body itself:

    done = unless
    do {
      next = f(x, ...)
      x = done ? x : next
      done = done || until
    } while (some cell is not done)

so that a trip more than a cell needs changes nothing of it, on whatever
target and by however many lanes the loop is left.  Where each lane holds one
cell and leaves with it, `done` is false in every trip that it runs, and a
compiler that sees the loop's end takes the choice away.

Only what somebody sees is kept so: what is read behind the loop, and what
the next trip reads.  The rest a trip computes for itself.

Lanes that leave a loop one after another do not meet in it, so nothing in it
is for more than one of them.  What the loop writes are temporaries of its
own, copied from what they stand for ahead of the loop and to it behind the
loop: a lane finds them in registers, whatever other operations make of the
tensor.  And what is the same on every trip is computed once, ahead of the
loop, with the copies it takes, those of the caller's numbers a cell among
them.

A loop in the body of another starts with the cells done that are done in the
one around it, and keeps for them what that one keeps.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Set, Tuple

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.selection import NUMBERS
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.plan.descriptions import (BatchReductionDescr,
                                           CallDescr,
                                           ElementwiseDescr,
                                           MultilinearDescr,
                                           OperationDescription,
                                           ReductionDescr, RepeatDescr,
                                           operand_name)


def kept(loop: RepeatDescr, legalizer, ahead: List,
         behind: List) -> List[OperationDescription]:
  """`loop` in the form the builder takes, with what goes ahead of it and
  behind it.  `ahead` are the operations before it, as they are built, and
  `behind` those after it; `legalizer` rewrites the operations of the body and
  names the temporaries."""
  if loop.legal():
    return [loop]
  loop = _in_parts(loop, legalizer)
  _check(loop)
  written = {id(view.tensor) for view in _written(ahead)}
  read = _read_behind(behind, _written(loop.body))
  some_never_start = any(one.unless is not None for one in _loops(loop))
  first, last, defined, seen = [], [], set(), set()
  for tensor, box in _boxes(_given(loop)):
    held = _like(tensor, box, legalizer._name('held'))
    first.append(_copy(SubTensor(held, box),
                       SubTensor(tensor, box, sliced=True)))
    loop = loop.renamed(tensor, held)
  for tensor, box in _boxes(_written(loop.body)):
    held = _like(tensor, box, legalizer._name('held'))
    whole, own = SubTensor(tensor, box, sliced=True), SubTensor(held, box)
    outlives = not tensor.is_tmp or id(tensor) in read
    if (not tensor.is_tmp or id(tensor) in written) and (
        some_never_start and outlives
        or getattr(loop.unless, 'tensor', None) is tensor
        or _read_first(loop.body, tensor, loop.until)):
      first.append(_copy(own, whole))
      defined.add(id(held))
    if outlives:
      last.append(_copy(whole, own))
      seen.add(id(held))
    loop = loop.renamed(tensor, held)
  return [op.under(loop.condition) for op in (
      *first, *_kept(loop, legalizer, defined, seen), *last)]


def _kept(loop: RepeatDescr, legalizer, defined: Set[int], seen: Set[int],
          around=None) -> List[OperationDescription]:
  """`loop` as one that leaves cells that are done as they are, ahead of which
  the tensors `defined` are written and behind which the tensors `seen` are
  read, by id.  `around`: which cells are done in the loop that this one
  stands in."""
  cells = loop.until.storage_box()
  body = [assigned for op in loop.body
          for assigned in _assigning(op, cells, legalizer)]
  before, keeps, until = [], set(), loop.until
  for tensor, box in _boxes(_written(body)):
    if id(tensor) in seen or _read_first(body, tensor, until):
      keeps.add(id(tensor))
      if id(tensor) not in defined:
        before.append(_copy(SubTensor(tensor, box), 0.0))

  done = legalizer._scratch_over(cells, 'done', Datatype.BOOL)
  first = [view for view in (around, loop.unless) if view is not None]
  before.append(ElementwiseDescr(Operation.OR, done, first)
                if len(first) == 2 else _copy(done, *(first or [0.0])))
  trip, written = [], defined | keeps
  for at, op in enumerate(body):
    if isinstance(op, RepeatDescr):
      later = _read_behind(body[at + 1:], _written([op]))
      trip += _kept(op, legalizer, written, keeps | later | {id(until.tensor)},
                    done)
    elif id(op.writes().tensor) not in keeps:
      trip.append(op)
    else:
      trip += _unless(done, op, legalizer)
    written = written | {id(view.tensor) for view in _written([op])}
  trip.append(ElementwiseDescr(Operation.OR, done, [done, until]))
  same, trip = _the_same_on_all(legalizer.run(trip, repeated_body=True))
  return [*before, *same, RepeatDescr(trip, until, loop.limit, done=done)]


def _in_parts(loop: RepeatDescr, legalizer) -> RepeatDescr:
  """`loop` with a function that somebody writes as an operation for each of
  its results, which go through temporaries: what a cell that is done keeps
  is decided behind all of them, and they are built as one call."""
  out = copy.copy(loop)
  out.body = []
  for op in loop.body:
    if isinstance(op, CallDescr):
      out.body += legalizer.parts(op, apart=True)
    else:
      out.body.append(_in_parts(op, legalizer)
                      if isinstance(op, RepeatDescr) else op)
  return out


def _check(loop: RepeatDescr) -> None:
  """Refuses, by name, a loop that a cell cannot run for itself."""
  cells = loop.until.storage_box()
  rank = cells.rank()
  if not rank:
    raise NotImplementedError(
        f'{loop}: a condition without axes, by which an element leaves a '
        f'loop as a whole')
  for one in _loops(loop):
    if one.until.tensor.datatype != Datatype.BOOL:
      raise NotImplementedError(f'{one}: it ends by a number, not a condition')
    most = getattr(one.limit, 'tensor', None)
    if most is not None and (most.is_tmp or most.datatype not in NUMBERS
                             or one.limit.bbox.rank()):
      raise NotImplementedError(
          f'{one}: how often it runs at most is no integer without axes '
          f'that the kernel is given')
    if not _same(one.until.storage_box(), cells):
      raise NotImplementedError(
          f'{one}: a loop in a loop over {cells} is over other cells')
  written = {id(op.writes().tensor) for op in loop.operations()}
  for op in loop.operations():
    if isinstance(op, BatchReductionDescr):
      raise NotImplementedError(
          f'{op}: a result of all the elements in a loop, which each cell '
          f'leaves for itself')
    for view, axes in _sources(op):
      if id(view.tensor) in written and not (
          axes[:rank] == list(range(rank))
          and _same(view.storage_box(), cells, rank)):
        raise NotImplementedError(
            f'{op}: reads {operand_name(view)} in other cells than the one '
            f'it computes, and those are at trips of their own')


def _loops(loop: RepeatDescr) -> List[RepeatDescr]:
  """`loop` and those in its body."""
  return [loop, *(one for op in loop.body if isinstance(op, RepeatDescr)
                  for one in _loops(op))]


def _sources(op) -> List[Tuple]:
  """The operands of `op`, each with the axes of the result it is read
  along; -1 is none."""
  if isinstance(op, MultilinearDescr):
    given = zip(op.ops, op.target)
  elif isinstance(op, ReductionDescr):
    left = iter(range(op.var.bbox.rank()))
    given = [(op.var, [-1 if axis in op.dims else next(left)
                       for axis in range(op.var.bbox.rank())])]
  else:
    given = [(view, op.target_of(n)) for n, view in enumerate(op.srcs)]
  return [(view, list(axes)) for view, axes in given
          if hasattr(view, 'tensor')]


def _the_same_on_all(trip: List) -> Tuple[List, List]:
  """What computes the same on every trip, which goes ahead of the loop, and
  what is left of `trip`."""
  out = []
  while True:
    written = [id(view.tensor) for view in _written(trip)]
    same = [op for op in trip if not isinstance(op, RepeatDescr)
            and op.writes().tensor.is_tmp
            and written.count(id(op.writes().tensor)) == 1
            and not getattr(op, 'add', False)
            and not any(id(view.tensor) in written for view in op.reads())]
    if not same:
      return out, trip
    out += same
    trip = [op for op in trip if not any(op is one for one in same)]


def _unless(done, op, legalizer) -> List[OperationDescription]:
  """`op`, an assignment, of which the cells that are `done` keep what they
  have."""
  view = op.writes()
  axes = list(range(view.bbox.rank()))
  fresh = legalizer._scratch_over(view.bbox, 'next', view.tensor.datatype)
  op = copy.copy(op)
  op.dest = fresh
  return [op, ElementwiseDescr(
      Operation.SELECT, view, [view, fresh, done],
      target=[axes, axes, list(range(done.bbox.rank()))])]


def _given(loop: RepeatDescr) -> List:
  """The views of what `loop` reads of the caller's memory along its cells
  and leaves as it is."""
  cells = loop.until.storage_box()
  written = {id(view.tensor) for view in _written([loop])}
  return [view for op in loop.operations() for view, axes in _sources(op)
          if not view.tensor.is_tmp and id(view.tensor) not in written
          and axes[:cells.rank()] == list(range(cells.rank()))
          and _same(view.storage_box(), cells, cells.rank())]


def _written(ops) -> List:
  """The views that `ops` write, those of a loop's body with them."""
  return [view for op in ops for view in op.written()]


def _boxes(views) -> List[Tuple]:
  """The tensors of `views`, each with the box that they name of it."""
  out = {}
  for view in views:
    tensor, box = out.get(id(view.tensor), (view.tensor, None))
    own = view.storage_box()
    out[id(tensor)] = tensor, own if box is None else box.unite(own)
  return list(out.values())


def _assigning(op, cells, legalizer) -> List[OperationDescription]:
  """The operation `op` of a loop over `cells` as assignments: one that
  accumulates or is scaled computes into a temporary, which an operation of
  the same cells then takes.  Refuses what does not compute a cell from the
  cell."""
  if op.guarded() or any(getattr(view, 'selectors', None)
                         for view in op.matrix_list()):
    raise NotImplementedError(
        f'{op}: an operation of a loop that each cell leaves for itself runs '
        f'under no condition but the loop\'s, and no element chooses its '
        f'operands')
  if isinstance(op, RepeatDescr):
    return [op]
  if isinstance(op, MultilinearDescr) and _pointwise(op):
    op = _factors(op, legalizer)
    return [x for one in op for x in _assigning(one, cells, legalizer)]
  if not isinstance(op, (ElementwiseDescr, ReductionDescr)):
    raise NotImplementedError(
        f'{op}: an operation of a loop that each cell leaves for itself '
        f'computes a cell from the cell; compute this ahead of the loop')
  view, rank = op.writes(), cells.rank()
  sources = [view] + ([op.var] if isinstance(op, ReductionDescr) else [])
  if not all(_same(one.storage_box(), cells, rank) for one in sources) or (
      isinstance(op, ReductionDescr) and min(op.dims) < rank):
    raise NotImplementedError(
        f'{op}: a loop over the cells {cells} of {operand_name(view)} '
        f'computes all of them, each from itself')
  if getattr(op, 'add_dims', None) is not None and (
      set(op.add_dims) != set(range(view.bbox.rank()))):
    raise NotImplementedError(
        f'{op}: adds on along some axes alone, in a loop')
  if not op.add and op.alpha is None:
    return [op]
  axes = list(range(view.bbox.rank()))
  fresh = legalizer._scratch_over(view.bbox, 'term', view.tensor.datatype)
  first = copy.copy(op)
  first.dest, first.add, first.alpha = fresh, False, None
  if getattr(first, 'add_dims', None) is not None:
    first.add_dims = None
  out = [first]
  if op.alpha is not None:
    out.append(ElementwiseDescr(Operation.MUL, fresh, [fresh, op.alpha],
                                target=[axes, []]))
  out.append(ElementwiseDescr(Operation.ADD, view, [view, fresh])
             if op.add else _copy(view, fresh))
  return out


def _pointwise(op: MultilinearDescr) -> bool:
  """Whether a product sums over nothing: each entry of the result is one of
  numbers."""
  return all(axis >= 0 for axes in op.target for axis in axes) and all(
      list(p) == list(range(len(p))) for p in op.permute or ())


def _factors(op: MultilinearDescr, legalizer) -> List[ElementwiseDescr]:
  """A product that sums over nothing, one factor after the other."""
  dest = op.writes()
  axes = list(range(dest.bbox.rank()))
  ops, target = list(op.ops), [list(t) for t in op.target]
  out = []
  while len(ops) > 2:
    fresh = legalizer._scratch_over(dest.bbox, 'factor', dest.tensor.datatype)
    out.append(ElementwiseDescr(Operation.MUL, fresh, ops[:2],
                                target=target[:2]))
    ops, target = [fresh, *ops[2:]], [axes, *target[2:]]
  out.append(ElementwiseDescr(
      Operation.MUL if len(ops) == 2 else Operation.COPY, dest, ops,
      target=target, add=op.add_dims or bool(op.add)))
  return out


def _copy(dest, source) -> ElementwiseDescr:
  return ElementwiseDescr(Operation.COPY, dest, [source])


def _like(tensor, box, name) -> Tensor:
  """A temporary for the cells `box` of `tensor`, in its coordinates."""
  return Tensor(list(tensor.shape), Addressing.PTR_BASED,
                BoundingBox(list(box.lower()), list(box.upper())), alias=name,
                is_tmp=True, datatype=tensor.datatype)


def _read_behind(ops, written) -> Set[int]:
  """The tensors, by id, of the views `written` ahead of `ops` that these read
  before they write them anew."""
  return {id(tensor) for tensor, _ in _boxes(written)
          if _read_first(ops, tensor)}


def _read_first(ops, tensor, until=None, written=None) -> bool:
  """Whether `ops`, what follows a loop or a trip that asks for `until` at its
  end, read cells of `tensor` that they have not written yet, as far as single
  writes tell: those of the trip before, or of ahead of `ops`.

  `written`: the boxes that are there already.  Those join them that `ops`
  write in every cell, which an operation under a condition does not, nor a
  loop that a cell may not start."""
  written = [] if written is None else written

  def asked(views) -> bool:
    return any(view.tensor is tensor and not any(
        _within(view.storage_box(), box) for box in written)
               for view in views)

  for op in ops:
    if isinstance(op, RepeatDescr):
      if asked(op._head() + op.condition_reads()) or _read_first(
          op.body, tensor, op.until, list(written)
          if op.guarded() or op.unless is not None else written):
        return True
      continue
    if asked(op.reads() + op.side_reads()
             + ([op.writes()] if getattr(op, 'add', False) else [])):
      return True
    if not op.guarded():
      written += [view.storage_box() for view in op.written()
                  if view.tensor is tensor]
  return until is not None and asked([until])


def _within(inner, outer) -> bool:
  return all(lo >= first and hi <= end for lo, hi, first, end in zip(
      inner.lower(), inner.upper(), outer.lower(), outer.upper()))


def _same(box, cells, rank: Optional[int] = None) -> bool:
  """Whether `box` is `cells`; with `rank`, whether its first axes are."""
  if box.rank() < cells.rank() or (rank is None
                                   and box.rank() != cells.rank()):
    return False
  return all(list(map(int, a()))[:cells.rank()] == list(map(int, b()))
             for a, b in ((box.lower, cells.lower), (box.upper, cells.upper)))

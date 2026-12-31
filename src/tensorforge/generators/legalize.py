# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a descriptor states that the builders do not take, as descriptors
they do.

A frontend states an operation the way its source language does.  yateto
names axes, so an operand of a pointwise operation may carry fewer of them,
or the same ones in another order; an operation may add onto its result or
be scaled by a factor; and an operand's box marks where it can be non-zero,
so it reads zero outside.  The builders take less: an `ElementwiseDescr`
over operands of the destination's shape that overwrites it, and a
`ReductionDescr` that overwrites.  Getting from the one to the other is a
question about descriptors, not about yateto, so it is answered here, once,
for every frontend: a descriptor list from the Python API or a test case is
rewritten exactly as one from yateto's reader.

Per descriptor, in list order:

* a number among the operands, or as a factor, is of the type the tensors
  beside it are computed in (`_typed`);
* a multilinear that adds on a product with an operand that stores nothing
  (`0.0 * C`) adds zero and is dropped (`_adds_zero`);
* a `SELECT` whose condition is one value per batch element becomes two
  guarded multilinears, one per branch (`_hoist`);
* an elementwise operation or a reduction that accumulates writes a scratch,
  which a multilinear adds on afterwards (`_accumulator`);
* an operand on other axes than the destination is copied onto them
  (`_conform`);
* where operand boxes cut the destination, it is cut with them, and an
  operand is read in a piece it covers and is 0 in one it does not
  (`_cells`);
* a factor is a multilinear over what was written (`_scale`);
* a product over blocks of an operand's rows, `C[m,q,f] = A[m,f,k] B[k,q]`,
  is one matrix product, `A`'s blocks stacked into its rows and the
  destination stored in blocks of them (`_stacked_rows`);
* what is stored to an output that an element may leave out is stored under
  the condition that it does not (`optional_outputs`);
* the operations of a loop leave a cell that is done as it is
  (`repeated`);

and an operation with a number for an operand drops it where an identity
makes it the same function of the others (`_simplify`).

A scratch tensor is named for what it holds -- `_conform`, `_accum`,
`_pieces` -- and numbered across the list, so the names, and with them the
kernels, depend on the list alone.  A list with nothing to rewrite comes back
with the same descriptors in it.
"""

from __future__ import annotations

import copy
import itertools
from typing import List

import numpy as np

from tensorforge.common.basic_types import (Addressing, Datatype, is_floating,
                                            work_type)
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.selection import member
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.generators import optional_outputs, repeated
from tensorforge.plan.descriptions import (BatchReductionDescr,
                                           CallDescr,
                                           CallPart,
                                           ElementwiseDescr,
                                           GuardLiteral,
                                           MultilinearDescr,
                                           ReductionDescr,
                                           RepeatDescr)


def legalize(descr_list: List) -> List:
  """`descr_list` with every descriptor the builders take as it is, and
  every other one replaced by those it stands for."""
  return optional_outputs.placed(_Legalizer().run(descr_list))


def _is_num(x) -> bool:
  """A constant operand, as `ElementwiseDescr.scalar_srcs` counts one."""
  return isinstance(x, (int, float, np.integer, np.floating))


def _is_literal(x) -> bool:
  """An operand without axes whose value is known: a number written into the
  kernel, as yateto hands one over."""
  tensor = getattr(x, 'tensor', None)
  return (tensor is not None and tensor.addressing is Addressing.SCALAR
          and not tensor.shape and tensor.has_values())


def _holds(datatype, view) -> bool:
  """Whether `datatype` has the number a literal stands for, up to rounding.
  Not where single precision has it as zero or as infinity, nor a type that
  few numbers are near enough in, half precision."""
  if datatype is not Datatype.F32:
    return datatype is Datatype.F64
  data = view.tensor.get_values()
  value, = np.ravel(list(data.values()) if isinstance(data, dict) else data)
  single = np.finfo(np.float32)
  return (value == 0 or not np.isfinite(value)
          or single.tiny <= abs(value) <= single.max)


def _empty(view) -> bool:
  return any(int(size) == 0 for size in view.bbox.sizes())


def _multilinear(dest, ops, target, add=False):
  """`dest = ops...` over the given axes, overwriting or adding on; each
  operand in its own axis order."""
  return MultilinearDescr(dest, ops, target,
                          [list(range(len(t))) for t in target], add=add,
                          strict_match=False, prefer_align=False)


def _adds_zero(d) -> bool:
  """Whether a multilinear adds a product with a factor that stores nothing.

  An operand whose box holds nothing is zero everywhere -- yateto sends
  `0.0 * C` as a temporary with no cells, as `_conform` reads it -- so the
  product is zero and adding it on changes nothing.  Built, it would run
  over an empty range: the accumulator it declares has no slots,
  `float ir5[0]{}`, which nvcc refuses in device code (`x + 0.0 * C`, a
  sum started from `0.0 * C`).  An assignment is left to the builder: it
  writes the zeros its destination is promised."""
  return bool(d.add) and any(
      not _is_num(op) and getattr(op, 'bbox', None) is not None and _empty(op)
      for op in d.ops)


class _Legalizer:
  def __init__(self):
    #: The members of families that operands of the list are (`_chosen`).
    self._members = {}
    #: Numbers the scratch tensors, so that two in one list do not share a
    #: name.
    self._scratch = 0
    #: Numbers the ternaries hoisted into guards: each gets a guard version
    #: of its own (`_hoist`).
    self._hoisted = 0

  def run(self, descr_list, repeated_body=False):
    """`descr_list` as the builders take it; `repeated_body`: these are the
    operations of a loop, of which none runs under a condition of its own."""
    descr_list = [_chosen(descr, self._members) for descr in descr_list]
    uses = _uses(descr_list)
    out = []
    for at, descr in enumerate(descr_list):
      if isinstance(descr, RepeatDescr):
        out += repeated.kept(descr, self, out, descr_list[at + 1:])
        continue
      if isinstance(descr, BatchReductionDescr):
        _check_result_of_all(descr, uses)
        out.append(descr)
        continue
      if isinstance(descr, CallDescr):
        out += self.parts(descr)
        continue
      descr = _typed(descr)
      if isinstance(descr, ElementwiseDescr):
        descr = _simplify(descr)
      if isinstance(descr, MultilinearDescr) and _adds_zero(descr):
        continue
      stack = (_row_stack(descr, uses)
               if isinstance(descr, MultilinearDescr) else None)
      if (isinstance(descr, ElementwiseDescr) and not repeated_body
          and self._hoistable(descr)):
        out += self._hoist(descr)
      elif isinstance(descr, ElementwiseDescr) and not descr.legal():
        out += self._under(descr, self._elementwise(descr))
      elif isinstance(descr, ReductionDescr) and not descr.legal():
        out += self._under(descr, self._reduction(descr))
      elif stack is not None:
        out.append(_stacked_rows(descr, *stack))
      else:
        out.append(descr)
    return out

  @staticmethod
  def _under(descr, produced):
    """What `descr` stands for, under its guard."""
    for each in produced:
      each.condition = descr.condition
    return produced

  # -- a ternary with one condition per element -------------------------- #

  @staticmethod
  def _hoistable(d):
    """Whether a ternary's condition is one value per batch element, and not
    the tensor the ternary writes -- the second half of a hoist reads the
    condition after the first half has written the result.  Nor where a
    branch is a number, or stores nothing (`0.0 * C`): the select takes that
    as the number 0, and a copy of it would have no cells to copy."""
    if d.op != Operation.SELECT:
      return False
    yes, no, cond = d.srcs
    if _is_num(cond) or d.target_of(2) or cond.tensor is d.dest.tensor:
      return False
    return not any(_is_num(branch) or (d.target_of(position) and _empty(branch))
                   for position, branch in enumerate((yes, no)))

  def _hoist(self, d):
    """`dest = cond ? yes : no` with a rank-0 condition, as two statements.

    `dest = yes` under the guard and `cond`, `dest = no` under the guard and
    not `cond`, so the condition is read once where each region opens, the
    branch not taken is not computed at all, and neither is a select per
    entry.  Each half is a single-operand multilinear: that is what
    broadcasts a branch of lower rank, permutes, accumulates and takes a
    factor.

    A guard version only groups neighboring statements under one guard, so a
    hoist's own is a negative one: a frontend's start at zero, and two
    hoists over the same condition tensor must not merge into one region.
    """
    self._hoisted += 1
    version = -self._hoisted
    yes, no, cond = d.srcs
    out = []
    for position, branch, negated in ((0, yes, False), (1, no, True)):
      ops, axes = [branch], [d.target_of(position)]
      if d.alpha is not None:
        ops, axes = ops + [copy.copy(d.alpha)], axes + [[]]
      descr = _multilinear(d.dest, ops, axes, add=d.add_mask())
      descr.condition = list(d.condition or []) + [
          GuardLiteral(cond, version, negated)]
      out.append(descr)
    return out

  # -- scratch tensors ----------------------------------------------------- #

  def _name(self, kind):
    name = f'_{kind}{self._scratch}'
    self._scratch += 1
    return name

  def _scratch_over(self, box, kind, datatype):
    tensor = Tensor(shape=[int(extent) for extent in box.upper()],
                    addressing=Addressing.PTR_BASED,
                    bbox=box,
                    alias=self._name(kind),
                    is_tmp=True,
                    datatype=datatype)
    return SubTensor(tensor, box)

  def _through_scratch(self, result, dest, kind, add):
    """A scratch tensor over `dest`'s box, and the multilinear that puts it
    into `result` afterwards: adding it on, or assigning it."""
    scratch = self._scratch_over(dest.bbox, kind,
                                 getattr(dest.tensor, 'datatype', None))
    # The scratch has the destination *view's* shape, so its axes are the
    # ones to state -- a rank-0 result is a view with an axis of extent one.
    axes = list(range(dest.bbox.rank()))
    return scratch, lambda: _multilinear(copy.copy(result), [scratch],
                                         [axes], add=axes if add else False)

  def _accumulator(self, d):
    """Where a descriptor writes that accumulates.  Neither builder adds onto
    its destination, so it writes a scratch, and a multilinear adds that on
    afterwards.  Returns the view to write and the descriptors that follow,
    as a callable: none where nothing accumulates."""
    if not d.add:
      return d.dest, lambda: []
    scratch, put = self._through_scratch(d.dest, d.dest, 'accum', add=True)
    return scratch, lambda: [put()]

  # -- an elementwise operation --------------------------------------------- #

  def _elementwise(self, d):
    out = []
    dest, accumulate = self._accumulator(d)
    args = self._conform(d, out)
    dest, cells, assign = self._assembled(d.dest, dest, args)
    for cell, cell_args in cells:
      out.append(ElementwiseDescr(d.op, cell, cell_args,
                                  strict_match=d.strict_match,
                                  prefer_align=d.prefer_align))
    out += self._scale(dest, d.alpha)
    out += assign()
    out += accumulate()
    return out

  def _conform(self, d, out):
    """Bring every operand onto the destination's axes.

    An elementwise operation applies one scalar operation cell by cell, so
    each operand has to be indexed by exactly the destination's axes, in the
    destination's order.  One stated on others -- fewer of them, or the same
    ones in another order, `t[i,j,k] = A[i,k] + B[k,j]` -- is copied into a
    scratch that is, by a multilinear over one operand with no axis
    contracted.  That is the same operation a broadcast already is, so it is
    spelled the same way rather than given a kind of its own.

    Judged on the axes and not on the extents: two operands of a square
    destination can have matching extents and still name their axes the
    other way round, and comparing shapes calls that a match.

    An operand whose box holds nothing is known to be zero everywhere
    (`0.0 * C` stores nothing), and is the number 0.

    Nothing to do where no axes are stated: every operand is then on the
    destination's.
    """
    if d.target is None:
      return list(d.srcs)
    rank = d.dest.bbox.rank()
    conformed = []
    for position, arg in enumerate(d.srcs):
      if _is_num(arg):
        conformed.append(arg)
        continue
      axes = d.target_of(position)
      if axes and _empty(arg):
        conformed.append(0)
        continue
      if axes == list(range(rank)) or (not axes
                                       and getattr(arg.tensor, 'rank0', False)):
        # The same axes, or none at all: an operand without axes is read
        # with an empty index and broadcast by the pointwise operation.
        conformed.append(arg)
        continue
      if any(not 0 <= axis < rank for axis in axes):
        raise NotImplementedError(
          f'an elementwise operand is indexed by axes {axes}, of which its '
          f'rank-{rank} destination does not carry the negative ones; an '
          f'axis that survives in no operand of a pointwise operation has '
          f'nothing to iterate.')
      conformed.append(self._conform_one(d, arg, axes, out))
    return conformed

  def _conform_one(self, d, arg, axes, out):
    """One operand, copied onto the destination's axes.

    The scratch takes the destination's box rather than a box of its own, so
    that the copy writes and the operation reads the same cells in the same
    coordinates.  Its datatype is the operand's: a copy does not convert, and
    a sum over booleans stays boolean.
    """
    dest = self._scratch_over(d.dest.bbox, 'conform',
                              getattr(arg.tensor, 'datatype', None))
    out.append(_multilinear(dest, [arg], [axes]))
    return dest

  def _assembled(self, result, dest, args):
    """Where the pieces `_cells` cuts an assignment into are written.

    An assignment to the tensor itself through a narrower window defines the
    whole tensor, zeros outside the window (`SubTensor.owed_zeros`), and each
    `ElementwiseDescr` keeps that promise on its own.  A piece of one would
    zero its siblings' parts with it.  So pieces that owe zeros are assembled
    in a scratch over the window, which owes nothing, and one multilinear
    assigns the scratch to the destination, zeros included -- the shape an
    accumulating one already takes (`_accumulator`).

    Returns the view to write, the pieces, and a callable returning the
    assignment, which is nothing where the pieces write the destination.
    """
    cells = _cells(dest, args)
    if len(cells) == 1:
      # one piece is the whole window (an operand's box reaching past it was
      # clamped to it): it is the destination, and owes what the destination
      # owes -- a piece marked as a slice would owe nothing
      return dest, [(dest, cells[0][1])], lambda: []
    if dest.owed_zeros() is None:
      return dest, cells, lambda: []
    scratch, assign = self._through_scratch(result, dest, 'pieces', add=False)
    return scratch, _cells(scratch, args), lambda: [assign()]

  # -- a function that somebody writes ------------------------------------ #

  def parts(self, d, apart=False):
    """The call `d` (`CallDescr`) as one operation a result, side by side
    (`CallPart`), with what goes ahead of them and behind them.

    An argument that is not there for every cell, or in another order of the
    axes than the cells and their rows behind them, is copied into a scratch
    that is; what its box leaves out is zero.  A result goes through one where
    it is in another order; where an argument is read from its tensor, since
    the other results are of what was there; where an element may leave it
    out, which would put the call under a condition for each; and with
    `apart` in any case, for whoever keeps some cells as they were."""
    d = _typed(d)
    if not d.cells and any(view.bbox.rank() for view in d.matrix_list()):
      raise NotImplementedError(f'{d}: a cell without axes that has rows')
    ahead, behind, calls = [], [], []
    args = [arg if _is_num(arg) else self._argument(d, arg, axes, rows, ahead)
            for arg, axes, rows in zip(d.args, d.target, d.rows)]
    read = {id(arg.tensor) for arg in args if not _is_num(arg)}
    for (member, view), axes in zip(d.results, d.into):
      rows = [int(view.bbox.upper()[axes.index(-1 - n)])
              for n in range(len(axes) - d.cells)]
      if (apart or id(view.tensor) in read or not d.fits(view, axes, rows)
          or view.tensor.optional and len(d.results) > 1):
        whole = view
        view = self._over_cells(d, rows, 'result', whole)
        behind.append(_multilinear(whole, [view], [
            [axes.index(axis) for axis in d.own(view)]]))
      calls.append(CallPart(d.function._replace(member=member), view, args,
                            d.cells))
    return self._under(d, ahead + calls + behind)

  def _argument(self, d, arg, axes, rows, ahead):
    """The argument `arg` of the call `d` with a number for every cell, and
    for each of its `rows` where it has some."""
    if not axes and (getattr(arg.tensor, 'rank0', False)
                     or arg.tensor.addressing is Addressing.SCALAR):
      return arg
    if d.fits(arg, axes, rows) and arg.tensor.is_dense():
      return arg
    fresh = self._over_cells(d, rows, 'argument', arg)
    ahead.append(_multilinear(fresh, [arg], [
        [axis if axis >= 0 else d.cells - axis - 1 for axis in axes]]))
    return fresh

  def _over_cells(self, d, rows, kind, like):
    """A scratch over the cells of the call `d` and `rows` behind them, for
    the numbers of the view `like`."""
    lower, upper = zip(*d.where(), *((0, n) for n in rows))
    return self._scratch_over(BoundingBox(list(lower), list(upper)), kind,
                              getattr(like.tensor, 'datatype', None))

  # -- a reduction -------------------------------------------------------- #

  def _reduction(self, d):
    dest, accumulate = self._accumulator(d)
    out = [ReductionDescr(dest, d.var, d.dims, d.op,
                          prefer_align=d.prefer_align, zeros=d.zeros)]
    out += self._scale(dest, d.alpha)
    out += accumulate()
    return out

  # -- a factor ------------------------------------------------------------ #

  @staticmethod
  def _scale(written, alpha):
    """`written` scaled in place, as an operation of its own.

    Neither an elementwise operation nor a reduction carries a factor, and
    folding one into a reduction would change what it starts from.  Applying
    it afterwards is a multilinear over what was written and the factor --
    for one that accumulates, the scratch, since the factor multiplies what
    was computed and not what it is added to.
    """
    if alpha is None:
      return []
    axes = list(range(written.bbox.rank()))
    return [_multilinear(written, [written, copy.copy(alpha)], [axes, []])]


def _cells(dest, args):
  """`dest` cut into boxes on which each operand is all or nothing.

  An operand's box marks where it can be non-zero -- a table storing three of
  eight entries has a box of three -- and a pointwise operation over the whole
  destination reads zero outside it: `exp` of it is one, `x + 0` is `x`,
  `0 > 0` is false.  An `ElementwiseDescr` runs one operation over one box and
  takes no operand of another shape.  So the destination is cut at every edge
  an operand's box has inside it; in each piece an operand either covers it
  and is read there, or misses it and is the number 0.  One piece, the
  destination itself, where every box agrees.
  """
  def boxed(arg):
    return (hasattr(arg, 'bbox') and arg.bbox.rank() > 0
            and arg.bbox.rank() == dest.bbox.rank())
  lower, upper = list(dest.bbox.lower()), list(dest.bbox.upper())
  boxes = [arg.bbox for arg in args if boxed(arg)]
  if all(list(box.lower()) == lower and list(box.upper()) == upper
         for box in boxes):
    return [(dest, args)]
  cuts = []
  for dim in range(len(lower)):
    points = {lower[dim], upper[dim]}
    for box in boxes:
      points.update(min(max(int(p), lower[dim]), upper[dim])
                    for p in (box.lower()[dim], box.upper()[dim]))
    points = sorted(points)
    cuts.append(list(zip(points, points[1:])))
  cells = []
  for pieces in itertools.product(*cuts):
    lo = [piece[0] for piece in pieces]
    hi = [piece[1] for piece in pieces]
    cell = copy.copy(dest)
    cell.bbox = BoundingBox(lo, hi)
    # a piece owns its part and nothing else: as the tensor itself through a
    # narrower window, it would owe zeros over its siblings' parts
    # (`SubTensor.owed_zeros`), which `_assembled` keeps for the whole
    cell.sliced = True
    cell_args = []
    for arg in args:
      if not boxed(arg):
        cell_args.append(arg)
      elif all(arg.bbox.lower()[k] <= lo[k] and hi[k] <= arg.bbox.upper()[k]
               for k in range(len(lo))):
        part = copy.copy(arg)
        part.bbox = BoundingBox(lo, hi)
        cell_args.append(part)
      else:
        cell_args.append(0)
    cells.append((cell, cell_args))
  return cells


# --------------------------------------------------------------------------- #
# A product over blocks of rows
# --------------------------------------------------------------------------- #

def _uses(descr_list) -> dict:
  """How many descriptors of the list name each tensor, by its `id`: read,
  written, or as a guard's condition."""
  uses = {}
  for descr in descr_list:
    named = set()
    for op in descr.operations():
      views = list(op.matrix_list()) + list(op.side_reads())
      named.update(id(view.tensor) for view in views
                   if getattr(view, 'tensor', None) is not None)
    for key in named:
      uses[key] = uses.get(key, 0) + 1
  return uses


def _check_result_of_all(d, uses) -> None:
  """Refuses, by name, a result of all the elements that an operation of the
  kernel names -- it is there once the launch is done -- and one that is no
  number of the kind it is made of."""
  result, operand = d.dest.tensor, d.var.tensor
  if uses[id(result)] > 1 or any(view.tensor is result for view in
                                 (*d.reads(), *d.side_reads())):
    raise NotImplementedError(
        f'{d}: an operation of the kernel names the result, which is there '
        f'once the launch is done')
  if None in (result.datatype, operand.datatype):
    return
  if (is_floating(result.datatype) != is_floating(operand.datatype)
      or not is_floating(result.datatype)
      and result.datatype not in (Datatype.I32, Datatype.I64)):
    raise NotImplementedError(
        f'{d}: {operand.datatype} into {result.datatype}; it is a number with '
        f'a point of such, or a 32- or 64-bit integer of integers')


def _whole(view, rank: int) -> bool:
  """Whether `view` is the whole of a tensor of `rank` axes, dense over a
  box from the origin, in no order a build gave it: one whose storage
  `_stacked_rows` may read in another shape."""
  tensor = getattr(view, 'tensor', None)
  if not isinstance(tensor, Tensor) or len(tensor.shape) != rank:
    return False
  origin, shape = [0] * rank, [int(extent) for extent in tensor.shape]
  box = tensor.get_bbox()
  return (list(map(int, box.lower())) == origin
          and list(map(int, box.upper())) == shape
          and list(map(int, view.bbox.lower())) == origin
          and list(map(int, view.bbox.upper())) == shape
          and not any(int(o) for o in view.offset) and not view.sliced
          and tensor.is_dense() and not tensor.is_tmp
          and not tensor.is_variant
          and int(getattr(tensor, 'stack', 1) or 1) == 1
          and tensor.storage_order is None and tensor.storage_parts == 1
          and tensor.row_blocks is None)


def _row_stack(d, uses):
  """`(A, C)` where `d` assigns `C[m,q,f] = A[m,f,k] B[k,q]`, a factor over
  no axis besides, `A` and `C` whole tensors (`_whole`) with as many rows
  and blocks each, named by no other descriptor of the list nor by `d`
  otherwise; else None.

  Named once: the rows `_stacked_rows` puts into blocks are this product's,
  and a tensor another descriptor reads or writes as it is would be two
  tensors over one buffer, in two shapes.  Assigned: an accumulation reads
  the destination back, and nothing reads a matrix in blocks yet."""
  if d.add:
    return None
  target = [list(t) for t in d.target]
  permute = [list(p) for p in d.permute]
  if (len(d.ops) < 2 or len(target) != len(d.ops)
      or len(permute) != len(d.ops)
      or target[:2] != [[0, 2, -1], [-1, 1]]
      or permute[:2] != [[0, 1, 2], [0, 1]]):
    return None
  if any(axes or order or getattr(factor, 'bbox', None) is None
         or factor.bbox.rank()
         for factor, axes, order in zip(d.ops[2:], target[2:], permute[2:])):
    return None
  a, c = d.ops[0], d.dest
  if not (_whole(a, 3) and _whole(c, 3)) or a.tensor is c.tensor:
    return None
  mine = (a.tensor, c.tensor)
  if any(uses.get(id(t)) != 1 for t in mine):
    return None
  if any(getattr(view, 'tensor', None) is t for t in mine
         for view in list(d.ops[1:]) + list(d.side_reads())):
    return None
  rows, blocks, _ = (int(x) for x in a.tensor.shape)
  if ((int(c.tensor.shape[0]), int(c.tensor.shape[2])) != (rows, blocks)
          or c.tensor.has_values()):
    return None
  return a.tensor, c.tensor


def _restated(tensor, shape, data) -> Tensor:
  """`tensor`'s storage read in `shape`: its alias, addressing and
  residence, so the same parameter and the same buffer -- `restates` says
  which tensor it stands for, to whoever keeps them by alias
  (`frontend.yateto.DescriptionReader.read`)."""
  twin = Tensor(shape=list(shape), addressing=tensor.addressing,
                alias=tensor.alias, is_tmp=tensor.is_tmp, data=data,
                datatype=tensor.datatype, alignment=tensor.alignment,
                residence=tensor.residence, attrs=tensor.attrs)
  twin.name = tensor.name
  twin.optional = tensor.optional
  twin.stands_for = tensor.stands_for
  twin.restates = tensor
  return twin


def _stacked_rows(d, a, c):
  """`d`, `C[m,q,f] = A[m,f,k] B[k,q]` (`_row_stack`), as the one matrix
  product `C'[r,q] = A'[r,k] B[k,q]` over the rows `r = m + rows f`.

  SeisSol's nodal face traces: the four faces' operators stacked along `f`
  times the element's degrees of freedom, each face's trace a block of
  rows of the result.  As one product the builders take it at its best --
  four products of a face each ran 1.1 to 1.55 times as long as the
  stacked one on GB200 and GH200 -- and the caller keeps each face's trace
  where it wants it, a block of its own.

  Neither tensor moves.  `A[m,f,k]` is at `m + rows f + rows blocks k`, row
  `m + rows f` of column `k` of `A'`, column-major: `A'` is `A`'s storage,
  its numbers reshaped in that order.  `C[m,q,f]` is at `m + rows q + rows
  columns f`, row `m + rows f` of column `q` of `C'` stored in blocks of
  `rows` rows (`Tensor.row_blocks`), which the kernel's stores address.
  Each keeps the tensor's alias and addressing: one parameter each, passed
  as before."""
  rows, blocks, depth = (int(x) for x in a.shape)
  columns = int(c.shape[1])
  data = (None if a.data is None else
          np.reshape(np.asarray(a.data), (rows * blocks, depth), order='F'))
  stacked = _restated(a, (rows * blocks, depth), data)
  blocked = _restated(c, (rows * blocks, columns), None)
  blocked.row_blocks = (rows, columns)
  out = MultilinearDescr(SubTensor(blocked),
                         [SubTensor(stacked)] + list(d.ops[1:]),
                         [[0, -1], [-1, 1]] + [list(t) for t in d.target[2:]],
                         [[0, 1], [0, 1]] + [list(p) for p in d.permute[2:]],
                         add=False, strict_match=False, prefer_align=False)
  out.condition = d.condition
  return out


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #

def _chosen(d, members):
  """`d` over members of the families that its operands choose from
  (`selection.member`): each without the axes that have a number of the
  element's own for an index.

  An index of extent one that no other operand has is what is left of such an
  axis, and it goes with it."""
  views = d.matrix_list()
  if isinstance(d, RepeatDescr) or not any(
      getattr(view, 'selectors', None) for view in views):
    return d
  if any(getattr(view, 'selectors', None) for view in d.written()):
    raise NotImplementedError(
        f'{d}: a result that each element puts elsewhere; an operand can be '
        f'chosen so')
  if not isinstance(d, MultilinearDescr):
    raise NotImplementedError(
        f'{d}: an operand that each element chooses is one of a product or a '
        f'sum; copy it first')
  ops, target, permute = [], [], []
  for view, axes, order in zip(d.ops, d.target, d.permute):
    if not view.selectors:
      ops.append(view)
      target.append(axes)
      permute.append(order)
      continue
    gone = [n for n, by in enumerate(view.selectors) if by is not None]
    if any(axes[n] >= 0 or sum(list(t).count(axes[n]) for t in d.target) != 1
           for n in gone):
      raise NotImplementedError(
          f'{d}: the axis {view.tensor} is chosen along is an index of the '
          f'result or of another operand')
    ops.append(member(view, members))
    target.append([axis for n, axis in enumerate(axes) if n not in gone])
    left = [p for p in order if p not in gone]
    permute.append([sorted(left).index(p) for p in left])
  left = sorted({axis for t in target for axis in t if axis < 0},
                reverse=True)
  names = {axis: -1 - n for n, axis in enumerate(left)}
  out = MultilinearDescr(
      d.dest, ops, [[names.get(axis, axis) for axis in t] for t in target],
      permute, add=d.add_dims if d.add_dims is not None else d.add)
  out.condition = d.condition
  return out


def _typed(d):
  """`d` with the numbers it names, operands and factor, in the type its
  tensors are computed in (`work_type`).

  A number has no type of its own, but it arrives as a tensor with one:
  yateto gives it the architecture's, and one without takes the context's.
  In a kernel of single precision tensors built for double precision a
  factor of -1 was a double so, and with it every product it scales, sums
  and all.  A number in single precision beside doubles is taken as the
  double it was written as.

  Left alone where a tensor has no type yet, and where that type does not
  have the number (`_holds`)."""
  tensors = [view for view in d.matrix_list() if not _is_literal(view)]
  factor = getattr(d, 'alpha', None)
  kinds = [view.tensor.datatype for view in tensors]
  if None in kinds:
    return d
  work = work_type(kinds, None)

  def typed(x):
    if (not _is_literal(x) or x.tensor.datatype is work
        or not _holds(work, x)):
      return x
    view = copy.copy(x)
    view.tensor = copy.copy(x.tensor)
    view.tensor.datatype = work
    view.tensor.restates = x.tensor
    return view

  operands = ('ops' if isinstance(d, MultilinearDescr)
              else 'args' if isinstance(d, CallDescr) else 'srcs')
  before = getattr(d, operands, [])
  after = [typed(x) for x in before]
  scaled = typed(factor)
  if scaled is factor and all(x is y for x, y in zip(before, after)):
    return d
  out = copy.copy(d)
  if before:
    setattr(out, operands, after)
  if factor is not None:
    out.alpha = scaled
  return out


# --------------------------------------------------------------------------- #
# Identities
# --------------------------------------------------------------------------- #

def _simplify(d):
  """`d` with a numeric operand dropped where an identity makes the
  operation the same function of every other operand -- signed zeros,
  infinities and NaN included.

  `x * 1` and `x / 1` are `x`, `x * -1` and `x / -1` are `-x`, and `1 / x`
  is the reciprocal.  `x ** 2` is `x * x`, a single instruction with a
  repeated operand; `x ** 1` is `x`, `x ** -1` is `1 / x`, and `1 ** y` is 1.
  Not the roots: `sqrt(-0.0)` is -0 and `sqrt` of -inf a NaN where `pow`
  gives +0 and +inf for the exponent 0.5, and `cbrt` is real for a negative
  `x` where `pow` with the double nearest 1/3 is a NaN.  A kernel that means
  a root asks for it.
  """
  if len(d.srcs) != 2:
    return d
  x, y = d.srcs

  def one(value):
    return _is_num(value) and value == 1

  def minus_one(value):
    return _is_num(value) and value == -1

  if d.op == Operation.MUL:
    for keep, other in ((1, 0), (0, 1)):
      if one(d.srcs[other]):
        return _rewritten(d, Operation.COPY, [keep])
      if minus_one(d.srcs[other]):
        return _rewritten(d, Operation.NEG, [keep])
  elif d.op == Operation.DIV:
    if one(x):
      return _rewritten(d, Operation.RCP, [1])
    if one(y):
      return _rewritten(d, Operation.COPY, [0])
    if minus_one(y):
      return _rewritten(d, Operation.NEG, [0])
  elif d.op == Operation.POW:
    if _is_num(y) and y == 2:
      return _rewritten(d, Operation.MUL, [0, 0])
    if minus_one(y):
      return _rewritten(d, Operation.RCP, [0])
    if one(y):
      return _rewritten(d, Operation.COPY, [0])
    if one(x):
      return _rewritten(d, Operation.COPY, [0])
  return d


def _rewritten(d, op, keep):
  """`d` as `op` over the operands at positions `keep`, all else kept."""
  target = None if d.target is None else [d.target[i] for i in keep]
  out = ElementwiseDescr(op, d.dest, [d.srcs[i] for i in keep],
                         strict_match=d.strict_match,
                         prefer_align=d.prefer_align, target=target,
                         add=d.add_mask(), alpha=d.alpha)
  out.condition = d.condition
  return out

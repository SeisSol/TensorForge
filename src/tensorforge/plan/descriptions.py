# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import copy
import re

import numpy as np

from tensorforge.common.exceptions import GenerationError, InternalError
from tensorforge.common.basic_types import DataFlowDirection
from tensorforge.common.operation import (Function, Operation,
                                          ReductionOperator)
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import Tensor, SubTensor
from tensorforge.common.basic_types import Addressing

from typing import List, Optional


def _note_write(tensor, add: bool):
  """An operation writes `tensor`: where it assigns rather than accumulates,
  the kernel's own value goes there (`Tensor.assigned`).  An output the
  kernel only accumulates into is one the caller hands in, whose element
  pointer `Options.coherent_pointers`' `auto` leaves to the read-only path
  (`ptr_manip`)."""
  if not add:
    tensor.assigned = True


class GuardLiteral:
  """One term of a guard: a rank-0 condition tensor, taken or negated.

  `version` distinguishes successive values of the same tensor. yateto writes
  a condition tensor and may write it again later, and two literals over the
  same tensor at different versions are different values -- without the
  version they would compare equal and a guard could be simplified away
  against a value it never had.
  """

  __slots__ = ('tensor', 'version', 'negated', 'bit')

  #: Whether the kernel reads the tensor to know.
  READ = True

  def __init__(self, tensor, version=0, negated=False, bit=None):
    self.tensor = tensor
    self.version = version
    self.negated = negated
    #: The bit of the number, the lowest 0, that says so; None where the
    #: number as a whole does, by not being zero.  Many conditions of an
    #: element are then one number, read once and held in one register.
    self.bit = bit
    # A condition is read, whether or not an operation also reads it: a
    # tensor only a guard names would otherwise have no direction, and its
    # parameter would come out writable where every other operand the kernel
    # only reads is `const`.
    # Written as well elsewhere in the kernel, it becomes SOURCESINK.
    underlying = getattr(tensor, 'tensor', tensor)
    if hasattr(underlying, 'set_data_flow_direction'):
      underlying.set_data_flow_direction(DataFlowDirection.SOURCE)

  def key(self):
    return (id(getattr(self.tensor, 'tensor', self.tensor)),
            self.version, self.negated, -1 if self.bit is None else self.bit)

  def holds(self, number):
    """Whether it holds where the tensor is `number`, or for each of an array
    of them -- integers, where it asks for a bit."""
    says = (number != 0 if self.bit is None
            else (number >> self.bit) & 1 != 0)
    return says != self.negated

  def __str__(self):
    name = getattr(getattr(self.tensor, 'tensor', None), 'alias', None) or str(self.tensor)
    bit = '' if self.bit is None else f'.{self.bit}'
    return f'{"!" if self.negated else ""}{name}{bit}@{self.version}'


class PlaceLiteral(GuardLiteral):
  """One term of a guard: that the element has a place for `tensor`, a view
  of an output it may leave out (`Tensor.optional`).

  What says so is the element's pointer, which is null or is not from the
  first operation to the last: the kernel reads nothing of the tensor for
  it, and there is one version."""

  __slots__ = ()

  READ = False

  def __init__(self, tensor):
    self.tensor = tensor
    self.version = 0
    self.negated = False
    self.bit = None

  def __str__(self):
    return f'a place for {self.tensor.tensor.alias}'


class OperationDescription:
  #: The guard this operation runs under: a conjunction of `GuardLiteral`,
  #: or None for one that always runs. An empty conjunction is also always.
  #:
  #: A field rather than a wrapping descriptor, because everything that walks
  #: a section -- `SectionPlan`, the builders, the temporaries -- asks each
  #: descriptor for its geometry through `reads`, `writes` and
  #: `effective_boxes` and deliberately does not know what kinds there are. A
  #: wrapper would have to be unwrapped by every one of those walks, and a
  #: walk that forgot would read a guarded write as an unconditional one,
  #: which is the failure that leaves no trace. Grouping neighbors that share
  #: a guard is then a pass over the list, which is where it belongs.
  condition = None

  def guarded(self):
    """Whether this operation runs under a guard that is not always true."""
    return bool(self.condition)

  def condition_reads(self) -> List:
    """The views the guard reads.

    Kept apart from `reads()`: those are the operation's operands and a
    builder resolves them as such, while these are read to decide whether the
    operation runs at all. A section still has to stage them, so whatever
    walks the section has to see both.

    Not an output that the guard asks for a place for (`PlaceLiteral`).
    """
    return [literal.tensor for literal in (self.condition or ())
            if literal.READ]

  def side_reads(self) -> List:
    """The views the kernel reads for this operation beside its operands:
    the guard's (`condition_reads`), and what the address of an operand is
    computed from that each element chooses for itself -- the number, and the
    family (`Tensor.selection`; before `legalize` the family is the operand,
    and the number one of the view's `selectors`).  Parameters like the
    operands, which no builder resolves."""
    out = self.condition_reads()
    for view in self.reads():
      selection = getattr(getattr(view, 'tensor', None), 'selection', None)
      if selection is not None:
        out += selection.reads()
      out += [number for number in getattr(view, 'selectors', None) or ()
              if number is not None]
    return out

  def renamed(self, old, new) -> 'OperationDescription':
    """The operation with the tensor `new` where it names `old`: itself where
    it does not."""
    def view(x):
      if getattr(x, 'tensor', None) is not old:
        return x
      out = copy.copy(x)
      out.tensor = new
      return out

    def literal(x):
      out = copy.copy(x)
      out.tensor = view(x.tensor)
      return out

    if all(x.tensor is not old
           for x in (*self.matrix_list(), *self.side_reads())):
      return self
    out = copy.copy(self)
    for one in ('dest', 'var'):
      if hasattr(out, one):
        setattr(out, one, view(getattr(out, one)))
    for some in ('ops', 'srcs'):
      if hasattr(out, some):
        setattr(out, some, [view(x) for x in getattr(out, some)])
    if out.condition:
      out.condition = [literal(x) for x in out.condition]
    return out

  def under(self, condition: Optional[List]) -> 'OperationDescription':
    """The operation under `condition` in place of its own."""
    out = copy.copy(self)
    out.condition = condition or None
    return out

  def barrier(self):
    return False

  def operations(self) -> List:
    """The operations this descriptor stands for, itself by default.

    A descriptor that holds others -- a loop over a body -- is not the unit
    whose geometry can be asked for: it reads and writes whatever its
    iterations do, and `writes()` has one destination to give.  So whoever
    needs the operations asks for them and gets them expanded, rather than
    learning which kinds contain which.
    """
    return [self]

  def reads(self) -> List:
    """The views this operation reads, tensor-carrying ones only.

    A scalar constant is not a read of anything, so it does not appear here
    even where a descriptor accepts one as an operand.
    """
    return []

  def writes(self):
    """The view this operation writes, or None if it writes nothing."""
    return None

  def written(self) -> List:
    """The views this operation writes, however many: those of a loop's body,
    or one for each result of a call."""
    view = self.writes()
    return [] if view is None else [view]

  def effective_boxes(self):
    """`(reads, write)` after any range narrowing, in tensor coordinates.

    `reads` maps tensor -> BoundingBox, `write` is the destination's box.
    `None` when the descriptor's shapes do not line up well enough to say.

    Declared and effective part company only where an operation derives its
    iteration range from its operands rather than from its destination, which
    is the contraction's case and nobody else's: a pointwise operation and a
    reduction both iterate exactly what they declare.  So this is the answer
    for everything except `MultilinearDescr`, which overrides it.
    """
    dest = self.writes()
    if dest is None:
      return None
    reads = {}
    for op in self.reads():
      tensor = getattr(op, 'tensor', None)
      if tensor is None:
        continue
      box = op.storage_box()
      prev = reads.get(tensor)
      reads[tensor] = box if prev is None else prev.unite(box)
    return reads, dest.storage_box()

#: Index letters for `summary`: output axes, then summed ones.
_OUT_INDICES = 'ijlmnoqr'
_SUM_INDICES = 'kpstuvwxyz'


def _ints(values):
  return [int(v) for v in values]


def operand_name(view) -> str:
  """The name a view's tensor has in the kernel (`m0`, `t1`, `v0`)."""
  tensor = getattr(view, 'tensor', None)
  if tensor is None:
    return str(view)
  return str(tensor.name or tensor.alias)


def _slice_note(view) -> str:
  """`@{..}` for the part of its tensor a view takes, or '' for all of it."""
  tensor = view.tensor
  try:
    whole = tensor.get_bbox()
    lower = [l + o for l, o in zip(view.bbox.lower(), view.offset)]
    upper = [u + o for u, o in zip(view.bbox.upper(), view.offset)]
    if _ints(lower) == _ints(whole.lower()) and _ints(upper) == _ints(whole.upper()):
      return ''
  except (AttributeError, TypeError):
    return ''
  return '@' + '×'.join(f'{{{l}..{u}}}' for l, u in zip(_ints(lower), _ints(upper)))


def view_dict(view, data=False, pack=False) -> dict:
  """One operand as data: the tensor it views and the part it takes.

  The fields `tools/host/dump_descriptors.py` writes, so that its files and
  the kernel's `tensorforge-meta` line describe an operand alike.
  `data` and `pack` are the values and the storage order, which are large and
  asked for only where they are needed.
  """
  t = view.tensor
  out = dict(name=t.name or t.alias, alias=t.alias,
             shape=_ints(t.shape),
             ashape=_ints(t.get_actual_shape()),
             tbbox=[_ints(t.bbox.lower()), _ints(t.bbox.upper())],
             bbox=[_ints(view.bbox.lower()), _ints(view.bbox.upper())],
             offset=_ints(view.offset),
             addressing=str(t.addressing),
             is_tmp=bool(t.is_tmp),
             storage=int(t.storage_volume()),
             sliced=bool(getattr(view, 'sliced', False)))
  if pack:
    out['pack'] = (list(t.storage_map()) if t.storage_map() is not None
                   else None)
  if data:
    out['data'] = (t.data.tolist() if getattr(t.data, 'tolist', None)
                   else (list(t.data) if t.data is not None else None))
  return out


def _index_letters(rank, targets):
  """A letter per index: the output's first, in its order, then the rest."""
  letters, out, summed = {}, iter(_OUT_INDICES), iter(_SUM_INDICES)
  ids = sorted({i for t in targets for i in t} | set(range(rank)),
               key=lambda i: (not 0 <= i < rank, i if i >= 0 else -i))
  for i in ids:
    pool = out if 0 <= i < rank else summed
    letters[i] = next(pool, None) or f'x{len(letters)}'
  return letters


class MultilinearDescr(OperationDescription):
  def __init__(self, dest: Tensor, ops: List[Tensor], target, permute, add: bool = False,
                strict_match: bool = False,
                prefer_align: bool = False):
    self.dest = dest
    self.ops = ops
    self.target = target
    self.permute = permute
    # `add` says whether this operation accumulates, and --- when it is a list
    # --- which of the destination's indices the tensor being added carries,
    # the way `target` does for an operand.  yateto states only the bool today,
    # so `True` means "all of them", which is what the destination read back
    # always has.  Keeping the two apart matters because a tensor with fewer
    # indices than the destination is a broadcast, and indexing it with the
    # ones it does not have reads somewhere else entirely.
    self.add_dims = list(add) if isinstance(add, (list, tuple)) else None
    self.add = bool(add) if not isinstance(add, (list, tuple)) else True

    self.dest.tensor.set_data_flow_direction(DataFlowDirection.SINK)
    _note_write(self.dest.tensor, self.add)
    for op in self.ops:
      op.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)

  def _analyze(self):
    pass

  def matrix_list(self):
    return [self.dest] + [op for op in self.ops]

  def reads(self):
    return list(self.ops)

  def writes(self):
    return self.dest

  def _ranges(self):
    """What the boxes of the operands and of the destination leave of every
    index, `{index: (lower, upper)}`; None where a shape does not line up
    with the indices stated for it."""
    ranges = {}

    def narrow(t, lo, hi):
      prev = ranges.get(t)
      ranges[t] = (max(prev[0], lo), min(prev[1], hi)) if prev else (lo, hi)

    ops = list(self.ops or [])
    targets = list(self.target or [])
    dest = self.dest
    if dest is None or len(ops) != len(targets):
      return None
    for op, target in zip(ops, targets):
      if getattr(op, 'bbox', None) is None or len(target) != op.bbox.rank():
        return None
      for j, t in enumerate(target):
        narrow(t, op.bbox.lower()[j], op.bbox.upper()[j])
    for j in range(dest.bbox.rank()):
      narrow(j, dest.bbox.lower()[j], dest.bbox.upper()[j])
    return ranges

  def sums_nothing(self) -> bool:
    """Is there an index this contraction has nothing to run over?

    A box marks where an operand can be non-zero.  Where the boxes that share
    an index do not meet -- row 1 of a result from an operator stored from
    row 2 on -- every product has a zero factor: an assignment writes zeros,
    an accumulation changes nothing.  It is built as that (`ZeroBuilder`),
    not over a range that ends before it begins."""
    ranges = self._ranges()
    return ranges is not None and any(lo >= hi for lo, hi in ranges.values())

  def effective_boxes(self):
    """The intersection `MultilinearInstruction._analyze` will perform.

    A declared operand box is an upper bound on what that operand contributes:
    `_analyze` intersects the boxes of everything sharing a target index, and
    the destination's, and iterates only that.  So an accumulation onto the
    whole destination from an operand spanning half of it writes half, and a
    read declared over the whole tensor from such an operand reads half.

    Comparing declared reads against actual writes therefore compares two
    different things, and the elastic ADER kernels are where that bites:
    `t += Q_face * c` declares the whole tensor on every term while each term
    covers only the rows its own face touches.  Replaying the intersection
    here is what makes both sides the same kind of statement.

    One that sums nothing (`sums_nothing`) reads none of its operands, and
    writes the box it declares.
    """
    ranges = self._ranges()
    if ranges is None:
      return None
    dest = self.dest
    if self.sums_nothing():
      return {}, dest.storage_box()

    reads = {}
    for op, target in zip(self.ops, self.target):
      tensor = getattr(op, 'tensor', None)
      if tensor is None:
        continue
      box = BoundingBox(
          [ranges[t][0] + op.offset[j] for j, t in enumerate(target)],
          [ranges[t][1] + op.offset[j] for j, t in enumerate(target)])
      prev = reads.get(tensor)
      reads[tensor] = box if prev is None else prev.unite(box)
    return reads, BoundingBox(
        [ranges[j][0] + dest.offset[j] for j in range(dest.bbox.rank())],
        [ranges[j][1] + dest.offset[j] for j in range(dest.bbox.rank())])

  def __str__(self):
    desttarget = [i for i in range(self.dest.bbox.rank())]
    return f'{self.dest}{desttarget} {"+" if self.add else ""}= {"×".join(f"{op}{optarget}" for op, optarget in zip(self.ops, self.target))}'

  def summary(self) -> str:
    """Index notation with the kernel's names: `m2[i,j] += m0[i,k] × m1[k,j]`.

    `__str__` stays as it is -- `tools/host/parse_generated.py` reads it back
    out of older kernels -- and this is what the kernel's comment block shows:
    which index is summed, and which part of a tensor a view takes, where
    `__str__` spells every box in full and every index as a number.
    """
    rank = self.dest.bbox.rank()
    letters = _index_letters(rank, self.target)
    def term(view, idx):
      if not hasattr(view, 'tensor'):
        return str(view)
      inner = ','.join(letters[i] for i in idx)
      return f'{operand_name(view)}[{inner}]{_slice_note(view)}'
    dest = term(self.dest, range(rank))
    ops = ' × '.join(term(op, t) for op, t in zip(self.ops, self.target))
    return f'{dest} {"+=" if self.add else "="} {ops}'

  def to_dict(self, data=False, pack=False) -> dict:
    keep = [(o, t, p) for o, t, p in zip(self.ops, self.target, self.permute)
            if hasattr(o, 'tensor')]
    return dict(kind='multilinear',
                dest=view_dict(self.dest, data, pack),
                ops=[view_dict(o, data, pack) for o, _, _ in keep],
                target=[_ints(t) for _, t, _ in keep],
                permute=[_ints(p) for _, _, p in keep],
                add=bool(self.add))

class ElementwiseDescr(OperationDescription):
  """One scalar operation applied pointwise: ``dest = op(*srcs)``.

  With a single operation the iteration space is not derived at all: elementwise
  means every tensor operand has the destination's shape, so the space *is*
  ``dest.bbox``.  Compound expressions become several instructions over
  temporaries, which has the side benefit that the intermediate is a ``Symbol``
  the allocator can see -- a writer-allocated name would be invisible to every
  pass.

  That is the form the builder takes.  A frontend may state more, and
  `generators.legalize` rewrites it into that form:

  ``target``
      For each operand, the destination axes its own axes are, in its own
      order, as `MultilinearDescr.target` states them; a negative number is
      an axis the destination does not carry.  An operand may then carry
      fewer of the destination's axes, or the same ones in another order,
      and its box marks where it can be non-zero -- it reads zero outside.
      ``None`` is every operand on the destination's axes, in its shape.
  ``add``
      Add onto the destination rather than overwrite it, as
      `MultilinearDescr.add`.
  ``alpha``
      A factor without axes, the result is scaled by.
  """

  # The arity of each operation, so that what a caller passes is checked here
  # rather than discovered at emit time.
  UNARY = frozenset({
      Operation.ABS, Operation.ACOS, Operation.ACOSH, Operation.ASIN,
      Operation.ASINH, Operation.ATAN, Operation.ATANH, Operation.CBRT,
      Operation.COS, Operation.COSH, Operation.EXP, Operation.EXPM1,
      Operation.LOG, Operation.LOG1P, Operation.NEG, Operation.NOT,
      Operation.RCBRT, Operation.RCP, Operation.ROUND, Operation.RSQRT,
      Operation.SIN, Operation.SINH, Operation.SQRT, Operation.TAN,
      Operation.TANH, Operation.COPY, Operation.CEIL, Operation.FLOOR,
      Operation.SIGN, Operation.TRUNC, Operation.ERF, Operation.GAMMA,
  })
  BINARY = frozenset({
      Operation.ADD, Operation.AND, Operation.DIV, Operation.EQ, Operation.GE,
      Operation.GT, Operation.LE, Operation.LT, Operation.MAX, Operation.MIN,
      Operation.MOD, Operation.MUL, Operation.NEQ, Operation.OR, Operation.POW,
      Operation.SUB, Operation.SHL, Operation.SHR, Operation.SHRS,
      Operation.XOR,
  })
  #: yes, no, condition -- in that order, as yateto sends `where`.
  TERNARY = frozenset({Operation.SELECT})

  def __init__(self,
               op: Operation,
               dest,
               srcs: List,
               strict_match: bool = False,
               prefer_align: bool = False,
               target: Optional[List] = None,
               add=False,
               alpha=None):
    self.op = op
    self.dest = dest
    # A source is either a tensor or a scalar constant.
    self.srcs = list(srcs)
    self.strict_match = strict_match
    self.prefer_align = prefer_align
    self.target = None if target is None else [
        None if axes is None else list(axes) for axes in target]
    self.add_dims = list(add) if isinstance(add, (list, tuple)) else None
    self.add = bool(add) if not isinstance(add, (list, tuple)) else True
    self.alpha = alpha

    expected = (len(self.srcs) if isinstance(op, Function)
                else 1 if op in self.UNARY else 2 if op in self.BINARY
                else 3 if op in self.TERNARY else None)
    if expected is None:
      raise InternalError(f'elementwise: unknown arity for {op}')
    if len(self.srcs) != expected:
      raise InternalError(
          f'elementwise: {op.name} takes {expected} operand(s), '
          f'got {len(self.srcs)}')
    if self.target is not None:
      if len(self.target) != len(self.srcs):
        raise InternalError(
            f'elementwise: {len(self.target)} axis lists for '
            f'{len(self.srcs)} operand(s)')
      for src, axes in zip(self.srcs, self.target):
        if hasattr(src, 'bbox') and len(axes or []) != src.bbox.rank():
          raise InternalError(
              f'elementwise: {len(axes or [])} axes stated for an operand of '
              f'rank {src.bbox.rank()}')

    if not self.legal():
      # What it stands for is built and states the data flow
      # (`generators.legalize`).
      return

    dest.tensor.set_data_flow_direction(DataFlowDirection.SINK)
    _note_write(dest.tensor, self.add)
    for src in self.tensor_srcs():
      src.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)

    for src in self.tensor_srcs():
      # An operand without axes is a broadcast: read with an empty index at
      # every point, like a constant source but from memory.
      if src.bbox.rank() and not self._fits(src):
        raise InternalError(
            f'elementwise: operand shape {list(src.bbox.sizes())} does not '
            f'match destination {list(dest.bbox.sizes())}; a shape-changing '
            f'operation is not elementwise')

  def _fits(self, src) -> bool:
    """Whether the operand `src` has a number for each cell."""
    return list(src.bbox.sizes()) == list(self.dest.bbox.sizes())

  def over(self, dest, srcs: List) -> 'ElementwiseDescr':
    """The same operation, legal as it is, on other operands."""
    return ElementwiseDescr(self.op, dest, srcs, self.strict_match,
                            self.prefer_align)

  def legal(self) -> bool:
    """Whether the builder takes this as it is: operands in the
    destination's shape, overwriting it, unscaled."""
    return self.target is None and not self.add and self.alpha is None

  def target_of(self, position: int) -> List[int]:
    """The destination axes operand `position` is stated on, in its own
    axis order."""
    if self.target is not None and self.target[position] is not None:
      return list(self.target[position])
    src = self.srcs[position]
    return list(range(src.bbox.rank())) if hasattr(src, 'bbox') else []

  def add_mask(self):
    """`add` as it was stated: a mask over the destination's axes, or a
    bool."""
    return self.add_dims if self.add_dims is not None else self.add

  def tensor_srcs(self) -> List:
    return [s for s in self.srcs if not isinstance(s, (int, float, np.integer,
                                                      np.floating))]

  def scalar_srcs(self) -> List:
    return [s for s in self.srcs if isinstance(s, (int, float, np.integer,
                                                  np.floating))]

  def reads(self):
    return self.tensor_srcs()

  def writes(self):
    return self.dest

  def matrix_list(self):
    # Sources first, destination last.  Operand *order* here determines the
    # launcher's parameter order via Generator._name_operands, so putting dest
    # first would silently rotate the kernel ABI.
    return self.tensor_srcs() + [self.dest]

  @staticmethod
  def _name(x):
    inner = getattr(x, 'tensor', None)
    return getattr(inner, 'alias', None) or getattr(x, 'alias', None) or str(x)

  def __str__(self):
    args = ', '.join(self._name(s) for s in self.srcs)
    return f'{self._name(self.dest)} = {self.op.name.lower()}({args})'

  def summary(self) -> str:
    return str(self)

  def to_dict(self, data=False, pack=False) -> dict:
    """Every operand has the destination's shape, so every axis lines up."""
    srcs = self.tensor_srcs()
    axes = list(range(len(self.dest.bbox.sizes())))
    return dict(kind='elementwise',
                op=self.op.name,
                dest=view_dict(self.dest, data, pack),
                ops=[view_dict(o, data, pack) for o in srcs],
                target=[list(axes) if o.bbox.rank() else [] for o in srcs],
                permute=[list(axes) if o.bbox.rank() else [] for o in srcs],
                scalars=[float(v) for v in self.scalar_srcs()],
                add=False)


def _cells_first(rank: int, cells: int) -> List[int]:
  """The axes of a view as a call takes them: those of the cells, and behind
  them the rows, of which -1 is the first."""
  return [axis if axis < cells else cells - axis - 1 for axis in range(rank)]


class CallDescr(OperationDescription):
  """A function of C++ that somebody writes, called for every cell:
  ``r = function(*args)``, and ``dest[cell] = r.member`` for each ``(member,
  dest)`` of `results`; without a member (None) what it gives back is the
  result.

  `function` is how it is called, with its namespace -- one function, one of
  several for the types they take, or a template that finds them -- and
  `header` declares it for the device.  It gives back a result and has no
  other effect, and the result depends on its arguments alone: a call may be
  moved, left out, made again, or made for a cell that another operation then
  passes over.  Only of a cell's numbers is it asked: a lane without a cell
  makes no call.

  `cells` is how many axes a cell has.  What an argument or a result has
  beside them are rows, all of them the function's: it takes an argument's as
  one `tensorforge::Numbers`, the first axis fastest, and gives a result's by
  a member with ``[i]``.  `target` and `into` say for each argument and each
  result which axis of the cells an axis of its own is, as
  `MultilinearDescr.target` does; a negative number is one of the rows, -1
  the first.  None: the cells' in their order, and the rows behind them.  An
  argument may lack axes of the cells, and is the same for all of these.  What
  the box of one leaves out is zero, and `extents` says for each how far its
  axes go, where they go further than the shape of its tensor says (None).  A
  number among the arguments goes in as one of the type that the tensors have.

  That is what a frontend states.  `generators.legalize` makes a `CallPart` of
  each result.
  """

  #: How a function is named: behind its namespace, and ahead of what a
  #: template is told.
  _NAME = re.compile(r'\w+(::\w+)*(<[\w:, ]+>)?')

  def __init__(self, function: str, header: str, results: List, args: List,
               cells: int, target: Optional[List] = None,
               into: Optional[List] = None, extents: Optional[List] = None):
    if not (self._NAME.fullmatch(function) and header):
      raise InternalError(
          f'a call of {function!r} in {header!r}: a function has a name, with '
          f'its namespace, and a header that declares it')
    self.function = Function(function, header)
    self.results = [(member, view) for member, view in results]
    self.args = list(args)
    self.cells = int(cells)
    self.target = ([self.own(arg) for arg in self.args] if target is None
                   else [list(axes or ()) for axes in target])
    self.into = ([self.own(view) for _, view in self.results] if into is None
                 else [list(axes) for axes in into])
    if not self.results:
      raise InternalError(f'{function}: a call that gives back nothing')
    for views, stated in ((self._views(self.args), self.target),
                          ([view for _, view in self.results], self.into)):
      if len(views) != len(stated):
        raise InternalError(
            f'{function}: {len(stated)} axis lists for {len(views)} operands')
      for view, axes in zip(views, stated):
        if view is not None:
          self._check(view, axes)
    for (_, view), axes in zip(self.results, self.into):
      if sorted(axis for axis in axes if axis >= 0) != list(range(self.cells)):
        raise InternalError(
            f'{function}: {operand_name(view)} is on the axes {axes}, and a '
            f'result has a number for every cell')
    boxes = [self.along(view, axes) for (_, view), axes in zip(
        self.results, self.into)]
    if any(box != boxes[0] for box in boxes):
      raise InternalError(
          f'{function}: its results are for different cells, {boxes}')
    extents = extents or [None] * len(self.args)
    #: How many rows each argument has along each of their axes.
    self.rows = [None if view is None else self._rows(view, axes, far)
                 for view, axes, far in zip(self._views(self.args),
                                            self.target, extents)]

  @staticmethod
  def _views(args) -> List:
    return [arg if hasattr(arg, 'bbox') else None for arg in args]

  def own(self, view) -> List[int]:
    return (_cells_first(view.bbox.rank(), self.cells)
            if hasattr(view, 'bbox') else [])

  @staticmethod
  def _rows(view, axes, far) -> List[int]:
    if far is None:
      # The first axis of a tensor may end in the padding of a column, and a
      # slice has axes of its own.
      far = _ints(view.tensor.shape if not view.sliced
                  else view.bbox.upper())
      if far and view.tensor.bbox.upper()[0] >= far[0]:
        far[0] = int(view.bbox.upper()[0])
    return [int(far[axes.index(-1 - n)])
            for n in range(sum(axis < 0 for axis in axes))]

  def _check(self, view, axes) -> None:
    rows = sorted(-1 - axis for axis in axes if axis < 0)
    if (len(axes) != view.bbox.rank() or len(set(axes)) != len(axes)
        or rows != list(range(len(rows)))
        or max(axes, default=-1) >= self.cells):
      raise InternalError(
          f'{self.function.callee}: {operand_name(view)}, of rank '
          f'{view.bbox.rank()}, is stated on the axes {axes} of a cell with '
          f'{self.cells}')

  def along(self, view, axes) -> List[tuple]:
    """The box of `view` along those of its `axes` that the cells have too:
    `(from, to)` for each axis of the cells, None where it lacks one."""
    box = list(zip(_ints(view.bbox.lower()), _ints(view.bbox.upper())))
    return [box[axes.index(cell)] if cell in axes else None
            for cell in range(self.cells)]

  def where(self) -> List[tuple]:
    """The cells: from where to where along each of their axes."""
    return self.along(self.results[0][1], self.into[0])

  def fits(self, view, axes, rows) -> bool:
    """Whether `view` has a number for each cell, in the order that a call
    reads or writes them, and all of its `rows` behind it."""
    box = list(zip(_ints(view.bbox.lower()), _ints(view.bbox.upper())))
    return (axes == self.own(view)
            and box == [*self.where(), *((0, int(n)) for n in rows)])

  def written(self) -> List:
    return [view for _, view in self.results]

  def reads(self) -> List:
    return [view for view in self._views(self.args) if view is not None]

  def matrix_list(self) -> List:
    return self.reads() + self.written()

  def renamed(self, old, new) -> 'CallDescr':
    out = super().renamed(old, new)
    if out is self:
      return self

    def view(x):
      if getattr(x, 'tensor', None) is not old:
        return x
      x = copy.copy(x)
      x.tensor = new
      return x

    out.args = [view(x) for x in out.args]
    out.results = [(member, view(x)) for member, x in out.results]
    return out

  def __str__(self):
    results = ', '.join(
        operand_name(view) + ('' if member is None else f' = .{member}')
        for member, view in self.results)
    args = ', '.join(map(operand_name, self.args))
    return f'{results} of {self.function.callee}({args})'


class CallPart(ElementwiseDescr):
  """One result of a function that somebody writes, for every cell:
  ``dest[cell] = function(*srcs).member``, `op` saying which (`CallDescr`).

  A pointwise operation, but that an operand or the result may have rows
  behind the first `cells` axes, which are the function's all at once.  The
  results of a call are a part each, side by side.  Each is right by itself,
  since of the same arguments the function makes the same; side by side they
  are built as one call (`called_once`).
  """

  def __init__(self, op: Function, dest, srcs: List, cells: int):
    self.cells = cells
    super().__init__(op, dest, srcs)

  def _fits(self, src) -> bool:
    return (list(src.bbox.sizes())[:self.cells]
            == list(self.dest.bbox.sizes())[:self.cells])

  def target_of(self, position: int) -> List[int]:
    src = self.srcs[position]
    return (_cells_first(src.bbox.rank(), self.cells)
            if hasattr(src, 'bbox') else [])

  def over(self, dest, srcs: List) -> 'CallPart':
    return CallPart(self.op, dest, srcs, self.cells)

  def __str__(self):
    args = ', '.join(self._name(s) for s in self.srcs)
    member = '' if self.op.member is None else f'.{self.op.member}'
    return f'{self._name(self.dest)} = {self.op.callee}({args}){member}'

  def to_dict(self, data=False, pack=False) -> dict:
    srcs = self.tensor_srcs()
    axes = [_cells_first(o.bbox.rank(), self.cells) for o in srcs]
    return {**super().to_dict(data, pack), 'kind': 'call',
            'op': self.op.callee, 'header': self.op.header,
            'member': self.op.member, 'cells': self.cells, 'target': axes}


class OneCall(OperationDescription):
  """The `parts` of one call (`CallPart`) that stand side by side in a list,
  as the builder takes them (`called_once`)."""

  def __init__(self, part: CallPart):
    self.parts = [part]
    self.condition = part.condition

  def takes(self, part: CallPart) -> bool:
    """Whether `part`, the operation behind these, is one of them: another
    result of the same function of the same numbers, none of which these
    write, under the same condition."""
    first = self.parts[0]
    return (first.op[:2] == part.op[:2] and first.cells == part.cells
            and len(first.srcs) == len(part.srcs)
            and all(_same_operand(a, b)
                    for a, b in zip(first.srcs, part.srcs))
            and not any(src.tensor is one.dest.tensor
                        for src in part.tensor_srcs() for one in self.parts)
            and {literal.key() for literal in self.condition or ()}
            == {literal.key() for literal in part.condition or ()})

  def operations(self) -> List:
    return self.parts

  def reads(self) -> List:
    return self.parts[0].reads()

  def written(self) -> List:
    return [part.dest for part in self.parts]

  def __str__(self):
    return '; '.join(map(str, self.parts))


def _same_operand(a, b) -> bool:
  """Whether two operands are the same numbers."""
  if not (hasattr(a, 'tensor') and hasattr(b, 'tensor')):
    return type(a) is type(b) and repr(a) == repr(b)
  return (a.tensor is b.tensor
          and _ints(a.bbox.lower()) == _ints(b.bbox.lower())
          and _ints(a.bbox.upper()) == _ints(b.bbox.upper())
          and _ints(a.offset) == _ints(b.offset))


def called_once(operations: List) -> List:
  """`operations` with the parts of a call that stand side by side as one
  (`OneCall`)."""
  out = []
  for op in operations:
    if isinstance(op, CallPart):
      if out and isinstance(out[-1], OneCall) and out[-1].takes(op):
        out[-1].parts.append(op)
        continue
      op = OneCall(op)
    out.append(op)
  return out


class ReductionDescr(OperationDescription):
  """``dest = reduce(op, var, dims)`` -- deliberately *not* an ElementwiseDescr.

  A reduction changes shape: its iteration space is the source's, while the
  destination's is that minus ``dims``.  Folding it into ElementwiseDescr would
  require unifying ranges across operands, which a pointwise operation does
  without, so it keeps its own descriptor carrying ``op`` and ``dims``.

  ``zeros`` says that the operand has entries along ``dims`` which its box
  leaves out.  They are zero, and the fold takes a zero for them: the largest
  of three negative numbers and a zero is zero.  A frontend that knows how far
  the axes go states it; otherwise the views do (`_leaves_out`).
  """

  def __init__(self, dest, var, dims: List[int], op: ReductionOperator,
               prefer_align: bool = False, add=False, alpha=None,
               zeros: Optional[bool] = None):
    self.dest = dest
    self.var = var
    self.dims = list(dims)
    self.op = op
    self.prefer_align = prefer_align
    #: Add onto the destination rather than overwrite it, and the factor the
    #: result is scaled by -- what the builder does not take, and
    #: `generators.legalize` rewrites (`ElementwiseDescr`).
    self.add = add is not False and add is not None
    self.alpha = alpha

    rank = var.bbox.rank()
    for d in self.dims:
      if not 0 <= d < rank:
        raise InternalError(
            f'reduction: axis {d} out of range for a rank-{rank} operand')
    if len(set(self.dims)) != len(self.dims):
      raise InternalError(f'reduction: repeated axis in {self.dims}')
    self.zeros = (self._leaves_out(var, self.dims) if zeros is None
                  else bool(zeros))

    kept = [var.bbox.size(i) for i in range(rank) if i not in self.dims]
    got = list(dest.bbox.sizes())
    # a full reduction may legitimately land in a rank-1 buffer of size 1
    if got not in (kept, [1]) and kept != []:
      raise InternalError(
          f'reduction: destination shape {got} does not match the source '
          f'shape {list(var.bbox.sizes())} with axes {self.dims} removed '
          f'({kept})')

    if not self.legal():
      return
    var.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)
    dest.tensor.set_data_flow_direction(DataFlowDirection.SINK)
    _note_write(dest.tensor, self.add)

  @staticmethod
  def _leaves_out(var, dims) -> bool:
    """Whether the box of `var` leaves out entries along one of `dims`: ahead
    of it, or up to the tensor's extent behind it.  Behind the box of a slice
    there may be some too, and nothing here says so."""
    lower, upper = var.bbox.lower(), var.bbox.upper()
    shape = [] if var.sliced else list(var.tensor.shape)
    return any(lower[d] > 0 or (d < len(shape) and upper[d] < shape[d])
               for d in dims)

  def legal(self) -> bool:
    """Whether the builder takes this as it is: overwriting, unscaled."""
    return not self.add and self.alpha is None

  def reads(self):
    return [self.var]

  def writes(self):
    return self.dest

  def matrix_list(self):
    return [self.var, self.dest]

  @staticmethod
  def _name(x):
    inner = getattr(x, 'tensor', None)
    return getattr(inner, 'alias', None) or getattr(x, 'alias', None) or str(x)

  def __str__(self):
    return (f'{self._name(self.dest)} = {self.op}'
            f'({self._name(self.var)}, dims={self.dims})')

  def summary(self) -> str:
    return str(self)

  def to_dict(self, data=False, pack=False) -> dict:
    """`dims` are axes of the operand; the ones that survive keep their
    order, so the operand maps onto the destination in order with the reduced
    axes numbered negative, the way a contraction states it."""
    kept, contracted = [], -1
    for axis in range(self.var.bbox.rank()):
      if axis in self.dims:
        kept.append(contracted)
        contracted -= 1
      else:
        kept.append(len([a for a in kept if a >= 0]))
    return dict(kind='reduction',
                op=str(self.op),
                dest=view_dict(self.dest, data, pack),
                ops=[view_dict(self.var, data, pack)],
                target=[kept],
                permute=[list(range(self.var.bbox.rank()))],
                add=False,
                **({'zeros': True} if self.zeros else {}))

class BatchReductionDescr(OperationDescription):
  """``dest = op(dest, op over the elements and dims of var)``: one result
  that all the elements of a launch have a part in -- the smallest time step,
  an energy.

  `dest` is a tensor that the elements share (`Addressing.NONE`), and nothing
  else in the kernel names it.  The launch goes on from what memory holds, so
  that the caller sets it ahead of the first one, to a number of its own or to
  the operator's neutral one, and one result may be that of several launches.
  An element that the launch masks, or for which the condition of the
  operation does not hold, has no part in it; a launch without elements leaves
  it as it is.

  The elements come to it in any order: a sum of numbers with a point is not
  the same to its last bit when it is formed again.
  """

  #: What memory takes from many threads at a time.
  OPERATORS = (Operation.ADD, Operation.MIN, Operation.MAX)

  #: It goes on from what is there.
  add = True

  def __init__(self, dest, var, dims: List[int], op: ReductionOperator,
               zeros: Optional[bool] = None):
    self.dest = dest
    self.var = var
    self.dims = sorted(dims)
    self.op = op
    if op.operation() not in self.OPERATORS:
      raise NotImplementedError(
          f'{self}: elements are reduced to a sum, a minimum or a maximum')
    rank = var.bbox.rank()
    if (len(set(self.dims)) != len(self.dims)
        or not all(0 <= axis < rank for axis in self.dims)):
      raise InternalError(f'{self}: axes {self.dims} of {rank}')
    #: As `ReductionDescr.zeros`: whether a zero of the operand's takes part
    #: that its box leaves out.
    self.zeros = (ReductionDescr._leaves_out(var, self.dims) if zeros is None
                  else bool(zeros))
    kept = [var.bbox.size(axis) for axis in self.kept()]
    if list(dest.bbox.sizes()) not in ([kept] if kept else [[], [1]]):
      raise InternalError(
          f'{self}: a result of {list(dest.bbox.sizes())} from an operand of '
          f'{list(var.bbox.sizes())} without the axes {self.dims}')
    if (dest.tensor.is_tmp or dest.tensor.addressing.kind
        is not Addressing.NONE or dest.tensor.has_values()):
      raise NotImplementedError(
          f'{self}: the result is one for all elements, a tensor that the '
          f'caller gives the launch and that they share')
    var.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)
    # Read as well: the launch goes on from what is there.
    dest.tensor.set_data_flow_direction(DataFlowDirection.SOURCESINK)
    _note_write(dest.tensor, True)

  def kept(self) -> List[int]:
    """The axes of the operand that the result has."""
    return [axis for axis in range(self.var.bbox.rank())
            if axis not in self.dims]

  def reads(self):
    return [self.var]

  def writes(self):
    return self.dest

  def matrix_list(self):
    return [self.var, self.dest]

  def __str__(self):
    return (f'{operand_name(self.dest)} = {self.op}({operand_name(self.dest)},'
            f' {operand_name(self.var)} over dims={self.dims} and all '
            f'elements)')

  def summary(self) -> str:
    return str(self)

  def to_dict(self, data=False, pack=False) -> dict:
    kept = self.kept()
    return dict(kind='batch_reduction',
                op=str(self.op),
                dest=view_dict(self.dest, data, pack),
                ops=[view_dict(self.var, data, pack)],
                target=[[kept.index(axis) if axis in kept
                         else -1 - self.dims.index(axis)
                         for axis in range(self.var.bbox.rank())]],
                **({'zeros': True} if self.zeros else {}))


class RepeatDescr(OperationDescription):
  """Operations that each cell runs again until it is done:
  ``if (!unless) do { body } while (!until && ++trips < limit)``.

  The cells are those of `until`, a boolean that the body computes on every
  trip, and each has a loop of its own: what one is left with depends neither
  on the cells beside it nor on how many of them a target runs together.  So
  the body is pointwise, and the first axes of whatever it writes are those of
  `until`.  What it reads ahead of writing it is the value of the trip
  before; on the first trip, what the tensor held ahead of the loop.  It may
  hold a loop over the same cells.  `limit` is a number, or an integer
  without axes that the kernel is given.

  That is what a frontend states.  `generators.legalize` makes it the form
  the builder takes (`legal`): `done` holds which cells are, and the body
  leaves those as they are.  A trip more then changes nothing, and when the
  loop is left is a question of time alone.
  """

  def __init__(self, body: List[OperationDescription], until, limit,
               unless=None, done=None):
    self.body = list(body)
    self.until = until
    self.limit = limit
    self.unless = unless
    self.done = done
    if not hasattr(limit, 'tensor') and int(limit) < 1:
      raise InternalError(f'a loop runs at least once, given {limit}')
    # A condition that is the same on every trip goes ahead of the loop where
    # that is made legal.
    if done is None and not any(view.tensor is until.tensor
                                for view in self.written()):
      raise InternalError(
          f'a loop that nothing ends: its operations do not write '
          f'{operand_name(until)}, which says when a cell is done')
    for view in self._head():
      # Read, and by the loop alone: the launcher takes a pointer to constants.
      view.tensor.set_data_flow_direction(DataFlowDirection.SOURCE)

  def written(self) -> List:
    return [view for op in self.body for view in op.written()]

  def _head(self) -> List:
    """What is read ahead of the first trip."""
    return [view for view in (self.limit, self.unless)
            if hasattr(view, 'tensor')]

  def legal(self) -> bool:
    """Whether the builder takes this as it is: a cell that is done stays as
    it is however often the body runs."""
    return self.done is not None

  def barrier(self):
    return any(op.barrier() for op in self.body)

  def operations(self) -> List:
    """Those of one trip."""
    return [one for op in self.body for one in op.operations()]

  def matrix_list(self) -> List:
    return self._head() + [view for op in self.body
                           for view in op.matrix_list()]

  def reads(self) -> List:
    return self._head() + [view for op in self.body for view in op.reads()]

  def side_reads(self) -> List:
    return self.condition_reads() + [view for op in self.body
                                     for view in op.side_reads()]

  def under(self, condition: Optional[List]) -> 'RepeatDescr':
    """The loop under `condition`, and with it all that it runs: whoever asks
    for the operations is told."""
    out = super().under(condition)
    out.body = [op.under(condition) for op in self.body]
    return out

  def renamed(self, old, new) -> 'RepeatDescr':
    out = super().renamed(old, new)
    if out is self:
      return self
    out.body = [op.renamed(old, new) for op in self.body]
    for name in ('until', 'unless', 'limit', 'done'):
      view = getattr(out, name)
      if getattr(view, 'tensor', None) is old:
        view = copy.copy(view)
        view.tensor = new
        setattr(out, name, view)
    return out

  def __str__(self):
    return (f'until {operand_name(self.until)}, at most {self._most()} '
            f'times: {len(self.body)} op(s)')

  def _most(self) -> str:
    return (operand_name(self.limit) if hasattr(self.limit, 'tensor')
            else str(self.limit))

  def to_dict(self, data=False, pack=False) -> dict:
    def stated(view):
      return view_dict(view, data, pack) if hasattr(view, 'tensor') else view
    return dict(kind='repeat',
                until=stated(self.until),
                limit=stated(self.limit),
                unless=stated(self.unless),
                body=[op.to_dict(data, pack) for op in self.body])

  def summary(self) -> str:
    return '\n'.join([f'until {operand_name(self.until)}, at most '
                      f'{self._most()} times:']
                     + [f'  {line}' for op in self.body
                        for line in op.summary().splitlines()])


class GemmDescr(MultilinearDescr):
  def __init__(self,
               trans_a,
               trans_b,
               a,
               b,
               c,
               alpha=1.0,
               beta=0.0,
               strict_match: bool = False,
               prefer_align: bool = False):
    # Transposition belongs in `target`, not in `permute`.
    #
    # `target[i][j]` says which loop index dimension j of operand i carries:
    # >= 0 is an output index, < 0 a contraction index.  That mapping is what
    # MultilinearInstruction._analyze reads to build the loop ranges --- and it
    # reads it *without* consulting `permute`.  Encoding a transpose only in
    # `permute` would therefore leave `_analyze` pairing the wrong dimensions:
    # for `trans_a` with a non-square operand it would take the output extent
    # for the contraction extent, so the sum would run over the wrong length
    # and the result come out short by whatever the two dimensions differ by.
    #
    # This is also the convention everything else uses:
    # `generate_tmp_matrix` writes `[-1, 0] if trans_a`, and yateto's
    # `factory.getIndices` derives `target` from the index letters while
    # emitting `permute` as the identity throughout.
    target_a = [-1, 0] if trans_a else [0, -1]
    target_b = [1, -1] if trans_b else [-1, 1]
    # `permute` still carries the transpose for the staging decisions
    # (GlbToShrLoader's `is_transpose`); deriving those from `target` too is a
    # separate step.
    permute_a = [1, 0] if trans_a else [0, 1]
    permute_b = [1, 0] if trans_b else [0, 1]
    # A multilinear either overwrites its destination or adds onto it, so
    # beta has two values it can express.  Any other scales C before the
    # product is added, which is an operation of its own ahead of this one.
    if beta not in (0, 1):
      raise GenerationError(
          f'GemmDescr: beta = {beta} is neither 0 (overwrite C) nor 1 (add '
          f'onto C); scale C with a MultilinearDescr of its own first.')
    add = beta == 1

    if alpha == 1.0:
      super(GemmDescr, self).__init__(c, [a, b], [target_a, target_b], [permute_a, permute_b], add, strict_match, prefer_align)
    else:
      # Inherit datatype from the destination so the synthetic scalar
      # always has a concrete type. Without this, Symbol.get_fptype()
      # would raise in every alpha != 1 case (see Symbol.get_fptype docstring).
      dest_dtype = getattr(c.tensor, 'datatype', None)
      alpha_tensor = SubTensor(Tensor(
          [], Addressing.SCALAR,
          # Shape `()`, not `(1,)`: the tensor is `[]`, and `value()` indexes
          # it with the empty tuple.
          data=(np.array(alpha, dtype=float)
                if isinstance(alpha, (float, int)) else None),
          datatype=dest_dtype,
      ))
      super(GemmDescr, self).__init__(c, [a, b, alpha_tensor], [target_a, target_b, []], [permute_a, permute_b, []], add, strict_match, prefer_align)

class BarrierDescription(OperationDescription):
  def barrier(self):
    return True

  def trueBarrier(self):
    return False

  def matrix_list(self):
    return []

class SiblingDescr(BarrierDescription):
  """A cut between sibling sections: independent work in one launch, each
  section over an element count and flags of its own, the next one started
  rotated (`Generator._section_traversal`) so that consecutive siblings do
  not take the same elements first.  Nothing orders them -- a section reads
  nothing a sibling of it writes.  What the grid fence was, under a name that
  promises no memory ordering: TensorForge's horizontal fusion of plan steps
  without an edge between them."""
  def __str__(self):
    return 'siblings'

  def trueBarrier(self):
    return False

class GridBarrierDescr(BarrierDescription):
  """A barrier across the grid: what the sections ahead of it write, the
  sections after it read.  The kernel is cut there into launches, issued one
  after the other on the stream (`Generator._launch_groups`) -- or, under
  `Options.cooperative_grid`, kept as one cooperative launch with a barrier
  of the whole grid between the sections."""
  def __str__(self):
    return 'barrier'

  def trueBarrier(self):
    return True

class BlockBarrierDescr(BarrierDescription):
  """A cut between two runs of the batch over the same elements.

  Every block takes the same elements on either side, so what the run before
  wrote to memory the run after reads past the block barrier at its head --
  no grid barrier and no cooperative launch.  The two share one element
  count.  What `Options.fission` cuts a kernel with, where nothing but its
  outputs is live across the cut."""
  def __str__(self):
    return 'block barrier'

  def trueBarrier(self):
    return False

  def blockBarrier(self):
    return True

class RegionDescription(OperationDescription):
  def __init__(self, name):
    self.name = name

  def matrix_list(self):
    return []

  def __str__(self):
    return f'region "{self.name}"'


def contraction_lengths(descrs) -> List[int]:
  """The extent of every contracted axis of a list, a merged run written
  out: one per multilinear operand axis that the destination does not have
  (`target` -1)."""
  out = []
  for d in (op for descr in descrs for op in descr.operations()):
    target = getattr(d, 'target', None)
    if target is None or len(getattr(d, 'ops', ())) < 2:
      continue
    for op, axes in zip(d.ops, target):
      box = getattr(op, 'bbox', None)
      if box is None:
        continue
      for axis, t in enumerate(axes):
        if t == -1 and axis < box.rank():
          out.append(int(box.size(axis)))
  return out

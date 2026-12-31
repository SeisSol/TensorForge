# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

from tensorforge.interface import YatetoInterface as yi
from tensorforge.analysis.cost import list_flops
from tensorforge.common.basic_types import Addressing, Datatype, DataFlowDirection, Residence
from tensorforge.common.basic_types import ElementAddressing, RUNTIME, element_addressing
from tensorforge.common.context import Context, Options
from tensorforge.common.options import of_a_kernel
from tensorforge.common.matrix.tensor import Tensor, SubTensor
from tensorforge.common.matrix.spp import FullSPP, ListSPP
from tensorforge.common.matrix.boundingbox import BoundingBox as BBox
from tensorforge.generators.generator import Generator as TensorForgeGenerator
from tensorforge.plan.descriptions import (
  BatchReductionDescr, CallDescr, ElementwiseDescr, GuardLiteral,
  MultilinearDescr, ReductionDescr, RepeatDescr)
from tensorforge.generators.legalize import legalize
from tensorforge.common.operation import Operation
from tensorforge.common.operation import AddOperator, MulOperator, MinOperator, MaxOperator, AndOperator, OrOperator, XorOperator

import itertools
import numpy as np
import re

from contextlib import contextmanager

class Reader:
  """What every reading of yateto's output has in common.

  yateto reaches this side in two ways -- a whole kernel as data, or one
  operation at a time as the objects its own codegen works with -- and what
  separates them is only how an operand is understood. Both meet a tensor
  once and name it from then on, both produce descriptors in the order the
  operations arrived, and both prefix everything with the region they are in.
  """

  def __init__(self):
    self._cache = {}
    self._descr_list = []

    # TODO: maybe remove again
    self._prefix = ""

  def result(self):
    """The descriptors read so far, and the tensors they name.

    The list itself rather than a copy: a reader handed one operation at a
    time is not finished when it is first asked for its result.
    """
    return self._descr_list, self._cache


class DescriptionReader(Reader):
  """Turns a kernel description into TensorForge tensors and descriptors.

  Split off from the emitting half because the two answer different
  questions and share only their result: this one knows what yateto means
  and nothing about how a kernel is built, `KernelEmitter` the other way
  round.
  """

  def __init__(self, arch, attrs=None):
    super().__init__()
    self._arch = arch
    #: The attributes yateto attached to this kernel, or None when yateto has
    #: no attribute channel to attach them with.  Passed on untouched; the
    #: Generator is what reads them.
    self._attrs = attrs
    #: What the kernel read last asks for in its build.
    self.options = Options()

  #: yateto names its operations after the class that implements them; the
  #: enum here is spelled differently and is not a superset.  What is missing
  #: is named in `add_operation_new` rather than mapped to something close.
  ELEMENTWISE_OPS = {
    'Sin': Operation.SIN, 'Cos': Operation.COS, 'Tan': Operation.TAN,
    'Asin': Operation.ASIN, 'Acos': Operation.ACOS, 'Atan': Operation.ATAN,
    'Sinh': Operation.SINH, 'Cosh': Operation.COSH, 'Tanh': Operation.TANH,
    'Asinh': Operation.ASINH, 'Acosh': Operation.ACOSH,
    'Atanh': Operation.ATANH,
    'Log': Operation.LOG, 'Exp': Operation.EXP,
    'Log1p': Operation.LOG1P, 'Expm1': Operation.EXPM1,
    'Sqrt': Operation.SQRT, 'Cbrt': Operation.CBRT, 'Abs': Operation.ABS,
    'Min': Operation.MIN, 'Max': Operation.MAX, 'Pow': Operation.POW,
    'Div': Operation.DIV, 'Add': Operation.ADD, 'Mul': Operation.MUL,
    'And': Operation.AND, 'Or': Operation.OR, 'Xor': Operation.XOR,
    'Not': Operation.NOT,
    'CmpEq': Operation.EQ, 'CmpNe': Operation.NEQ,
    'CmpLt': Operation.LT, 'CmpLe': Operation.LE,
    'CmpGt': Operation.GT, 'CmpGe': Operation.GE,
    # `where(condition, yes, no)`: yes, no, condition.  One whose condition
    # has no axes is two guarded statements instead (`legalize`).
    'Ternary': Operation.SELECT,
  }

  #: A reduction carries an operator object, not an enum member: the neutral
  #: element it starts from is type-dependent and only the operator knows it.
  REDUCTION_OPS = {
    'Add': AddOperator, 'Mul': MulOperator,
    'Min': MinOperator, 'Max': MaxOperator,
    'And': AndOperator, 'Or': OrOperator, 'Xor': XorOperator,
  }

  def convert_op(self, name, dest=None):
    """The elementwise operation yateto spelled as `name`.

    A cast is a copy. There is no enum member carrying a target type, and
    there does not need to be: yateto types the destination of a cast with
    exactly the type cast to, so writing the value into it converts it. The
    destination is checked rather than trusted, because a copy into the wrong
    type would silently be a different cast.
    """
    cast = re.fullmatch(r'Cast<(.+)>', name)
    if cast is not None:
      target = Datatype.ytt2enum(cast.group(1))
      actual = None if dest is None else getattr(self._cache.get(f'{self._prefix}{dest["name"]}'), 'datatype', None)
      if actual != target:
        raise NotImplementedError(
          f'a cast to {cast.group(1)} writing into a destination of type '
          f'{actual}: the conversion here is the one the store performs, so '
          f'the two have to agree.')
      return Operation.COPY
    if name not in self.ELEMENTWISE_OPS:
      raise NotImplementedError(
        f'yateto operation {name!r} has no counterpart here '
        f'({", ".join(sorted(self.ELEMENTWISE_OPS))}, LogicalNot and casts '
        f'do).')
    return self.ELEMENTWISE_OPS[name]

  def convert_reduction_op(self, name):
    """The reduction operator yateto spelled as `name`."""
    if name not in self.REDUCTION_OPS:
      raise NotImplementedError(
        f'yateto reduces over {name!r}, which is not one of the operators a '
        f'reduction can start from here ({", ".join(sorted(self.REDUCTION_OPS))}).')
    return self.REDUCTION_OPS[name]()

  def convert_condition(self, condition):
    """A guard, as yateto exports it: a conjunction of literals, or nothing.

    `None` is the guard that never holds -- yateto has already decided the
    statement is dead. An empty list is the guard that always holds. Every
    other list is a conjunction, each literal naming a rank-0 condition
    tensor, the version of it that is meant, whether it is negated, and
    maybe the bit of it that is asked for.
    """
    if condition is None:
      return None
    return [GuardLiteral(self.tensor_ref(literal['tensor']),
                         literal['version'],
                         literal['negated'], self._bit(literal))
            for literal in condition]

  def _bit(self, literal):
    """The bit that a guard's literal asks its number for (`YatetoFrontend.
    INTERFACE_VERSION`, 11), or None."""
    bit = literal.get('bit')
    if bit is None:
      return None
    if self._version < 11:
      raise NotImplementedError(
        f'interface version {self._version} has no condition that is a bit '
        f'of a number, and this description states one.')
    tensor = self.tensor_ref(literal['tensor']).tensor
    bits = {Datatype.I8: 8, Datatype.I16: 16, Datatype.I32: 32,
            Datatype.I64: 64}.get(tensor.datatype, 0)
    if not 0 <= bit < bits:
      raise NotImplementedError(
        f'a condition is bit {bit} of {tensor.alias}, a number of type '
        f'{tensor.datatype}.')
    return bit

  #: Operations that a multilinear describes exactly. A pointwise product is
  #: a multilinear over which no axis is contracted, and a sum over one axis
  #: is a multilinear with a single operand over which that axis is. Both go
  #: that way rather than to their own descriptor: the multilinear path
  #: carries the optimizations, and it broadcasts an operand of lower rank,
  #: which the elementwise one does not.
  AS_MULTILINEAR = {('elementwise', 'Mul'), ('reduction', 'Add')}

  def _linear_layout(self, result, args):
    """Where each operand's axes land, in the numbering a multilinear uses.

    Non-negative numbers are axes of the result, in its own order; negative
    ones are axes contracted away, numbered as they are met. This is the
    numbering yateto builds for the operations it already sends as
    multilinear, so an operation converted here is indistinguishable from one
    that arrived that way.
    """
    axis = {index: position for position, index in enumerate(result['indices'])}
    contracted = -1
    for arg in args:
      for index in arg['indices']:
        if index not in axis:
          axis[index] = contracted
          contracted -= 1
    target = [[axis[index] for index in arg['indices']] for arg in args]
    permute = [list(range(len(arg['indices']))) for arg in args]
    return target, permute

  def _reduction_dims(self, result, arg):
    """The axes of `arg` that the reduction removes.

    yateto keeps the surviving axes in the operand's own order, so the axes
    it dropped are enough to describe the reduction -- no permutation comes
    with it. Checking that here means a change on the far side surfaces as a
    message rather than as transposed results.
    """
    src = list(arg['indices'])
    dst = list(result['indices'])
    dims = [i for i, index in enumerate(src) if index not in dst]
    kept = [index for index in src if index in dst]
    if kept != dst:
      raise NotImplementedError(
        f'the reduction keeps axes {kept} but its result is indexed {dst}; '
        f'a reduction that also permutes is not expressible as a '
        f'ReductionDescr.')
    return dims

  @staticmethod
  def _leaves_out(view, dims, extents):
    """Whether a reduction over `dims` meets entries of its operand that the
    box of `view` leaves out, all of them zero (`ReductionDescr.zeros`).

    `extents` is how far the operand's axes go, where the description states
    it.  Where not, its tensor's shape is, with two exceptions.  A slice has
    axes of its own, and the shape says nothing of them.  And a first axis
    that is stored to its end may end in the padding of a column, which is no
    entry: a maximum over negative rows must not become zero for it.
    """
    lower, upper = view.bbox.lower(), view.bbox.upper()
    if extents is None:
      extents = list(upper if view.sliced else view.tensor.shape)
      if extents and not view.sliced and view.tensor.bbox.upper()[0] >= extents[0]:
        extents[0] = upper[0]
    return any(lower[axis] > 0 or upper[axis] < extents[axis] for axis in dims)

  def _add_loop(self, d):
    """A loop that each cell leaves for itself (`RepeatDescr`): its
    operations read as the kernel's own are, into a list of their own."""
    if self._version < 12:
      raise NotImplementedError(
        f'interface version {self._version} has no loop among its operations, '
        f'and this description states one.')
    condition = self.convert_condition(d['condition'])
    if condition is None:
      return
    around, self._descr_list = self._descr_list, []
    for operation in d['body']:
      self.add_operation_new(operation)
    body, self._descr_list = self._descr_list, around
    limit, unless = d['limit'], d['unless']
    loop = RepeatDescr(
      body, self.tensor_ref(d['until']),
      self.tensor_ref(limit) if isinstance(limit, dict) else limit,
      None if unless is None else self.tensor_ref(unless))
    loop.condition = condition
    self._descr_list.append(loop)

  def _add_call(self, d):
    """A function of C++ that somebody writes, called for every cell
    (`CallDescr`): the cells are the indices `cells`, in this order, and what
    else indexes an argument or a result are its rows, in the tensor's."""
    if self._version < 14:
      raise NotImplementedError(
        f'interface version {self._version} has no function of C++ among its '
        f'operations, and this description calls one.')
    condition = self.convert_condition(d['condition'])
    if condition is None:
      return
    cells = list(d['cells'])

    def axes(ref):
      rows = itertools.count(1)
      return [cells.index(index) if index in cells else -next(rows)
              for index in ref['indices']]

    given = [isinstance(arg, dict) for arg in d['args']]
    call = CallDescr(
      d['function'], d['header'],
      [(result['member'], self.tensor_ref(result['tensor']))
       for result in d['results']],
      [self.tensor_ref(arg) if tensor else arg
       for arg, tensor in zip(d['args'], given)],
      len(cells),
      target=[axes(arg) if tensor else []
              for arg, tensor in zip(d['args'], given)],
      into=[axes(result['tensor']) for result in d['results']],
      extents=d.get('extents'))
    call.condition = condition
    self._descr_list.append(call)

  def _result_of_all(self, d, result, args) -> BatchReductionDescr:
    """A result that all the elements of a launch have a part in: stated as a
    reduction is, of a tensor that the elements share."""
    if self._version < 13:
      raise NotImplementedError(
        f'interface version {self._version} has no result of all the '
        f'elements among its operations, and this description states one.')
    if (d.get('linear') or {}).get('alpha') is not None:
      raise NotImplementedError(
        'a result of all the elements with a factor of its own: a factor is '
        'the operand\'s')
    dims = self._reduction_dims(d['result'], d['args'][0])
    return BatchReductionDescr(
      result, args[0], dims, self.convert_reduction_op(d['optype']),
      zeros=self._leaves_out(args[0], dims, d.get('extents')))

  def add_operation_new(self, d):
    kind = d['type']
    if kind == 'repeat':
      return self._add_loop(d)
    if kind == 'call':
      return self._add_call(d)
    result = self.tensor_ref(d['result'])
    args = [self.tensor_ref(arg) for arg in d['args']]
    condition = self.convert_condition(d['condition'])

    if condition is None:
      # the guard never holds; yateto kept the statement only so that the
      # tensors it names stay in the kernel's signature
      return 0
    linear = d.get('linear') or {}
    # `add` is a mask over the destination's axes, or False. Not a bool: the
    # empty mask means a destination without axes is accumulated onto, and
    # `bool([])` says the opposite.
    add = linear.get('add', False)
    # the guard covers every descriptor this operation turns into, and
    # `legalize` puts what one stands for under the same guard
    first = len(self._descr_list)

    if kind == 'multilinear':
      target = [list(t) for t in d['target']]
      permute = [list(p) for p in d['permute']]
      # A factor other than one becomes one more operand over no axis, taken
      # from `alpha`: interface 7 never appends it to `args` -- in every
      # recorded description the factor is in `alpha` alone.  Asked by name,
      # so a yateto that does append it is not scaled twice.  Not where the
      # result stores nothing -- `0.0 * C` comes as a temporary whose box is
      # empty, and a factor over no cells would become a zero-length register
      # array.
      alpha = linear.get('alpha')
      empty = any(int(size) == 0 for size in result.bbox.sizes())
      if (self._is_named_scalar(alpha) and not empty
          and alpha['name'] not in [ref['name'] for ref in d['args']]):
        args = args + [self.tensor_ref(alpha)]
        target.append([])
        permute.append([])
      self._descr_list.append(MultilinearDescr(result,
                                               args,
                                               target,
                                               permute,
                                               add=add,
                                               strict_match=False,
                                               prefer_align=False))
    elif (kind, d.get('optype')) in self.AS_MULTILINEAR:
      argrefs = list(d['args'])
      if self._is_named_scalar(linear.get('alpha')):
        # a multilinear takes its factor as one more operand over no axis,
        # which is how yateto sends a scaled contraction as well
        argrefs = argrefs + [linear['alpha']]
        args = args + [self.tensor_ref(linear['alpha'])]
      target, permute = self._linear_layout(d['result'], argrefs)
      self._descr_list.append(MultilinearDescr(result,
                                               args,
                                               target,
                                               permute,
                                               add=add,
                                               strict_match=False,
                                               prefer_align=False))
    elif kind == 'elementwise':
      # As stated: on the axes yateto names, accumulating and scaled as it
      # says.  `legalize` brings it into the form the builder takes.
      target = [self._axes(d['result'], ref) for ref in d['args']]
      if d.get('optype') == 'LogicalNot':
        # `!x` as `x == 0`: the logical negation, where `Not` is the bitwise
        # one (`~true` is -2, and true again as a condition).
        op, args, target = Operation.EQ, args + [0], target + [None]
      else:
        op = self.convert_op(d['optype'], d['result'])
      self._descr_list.append(ElementwiseDescr(op, result, args,
                                               strict_match=False,
                                               prefer_align=False,
                                               target=target, add=add,
                                               alpha=self._factor(linear)))
    elif kind == 'reduction':
      assert len(args) == 1
      dims = self._reduction_dims(d['result'], d['args'][0])
      self._descr_list.append(ReductionDescr(result,
                                             args[0],
                                             dims,
                                             self.convert_reduction_op(d['optype']),
                                             prefer_align=False,
                                             add=add,
                                             alpha=self._factor(linear),
                                             zeros=self._leaves_out(args[0], dims, d.get('extents'))))
    elif kind == 'batch_reduction':
      self._descr_list.append(self._result_of_all(d, result, args))
    else:
      raise NotImplementedError(f'yateto exported an operation of type {kind!r}')

    for descr in self._descr_list[first:]:
      descr.condition = condition

    return 0# self._descr_list[-1].get_flops()

  @staticmethod
  def _axes(result, arg):
    """Where `arg`'s axes land among `result`'s: the position there, or a
    negative number, counting down from -1, for one the result does not
    carry -- the numbering `_linear_layout` gives a multilinear over this one
    operand."""
    axis = {index: position for position, index in enumerate(result['indices'])}
    contracted = -1
    out = []
    for index in arg['indices']:
      if index not in axis:
        axis[index] = contracted
        contracted -= 1
      out.append(axis[index])
    return out

  def _factor(self, linear):
    """The factor an operation's result is scaled by, or None for one."""
    alpha = linear.get('alpha')
    return self.tensor_ref(alpha) if self._is_named_scalar(alpha) else None

  def _is_named_scalar(self, alpha):
    """Whether `alpha` is a runtime argument rather than the constant one.

    yateto always sends a scale, and a reference to it carries only a name --
    the values came with `add_tensor`, so the answer is in the cache. A scale
    that is literally one is the same as no scale at all.
    """
    if alpha is None:
      return False
    tensor = self._cache.get(f'{self._prefix}{alpha["name"]}')
    data = None if tensor is None else getattr(tensor, 'data', None)
    if data is None:
      return True
    values = list(data.values()) if isinstance(data, dict) else list(np.ravel(data))
    return values != [1] and values != [1.0]

  def tensor_ref(self, d):
    """One occurrence of a tensor, as the operation names it.

    Three things belong to the occurrence and not to the tensor, and all
    three are kept here: the box the equivalent sparsity pattern
    marks out -- which is the range the operation runs over, and regularly
    much smaller than the storage -- the shift that a slicing operand
    imposes, and whether it is a slice at all.

    Coordinates: the box is in the space the operand names, the shift maps
    that space onto the storage, and the two stay apart. Boxes are
    intersected across operands further down, which only means anything if
    every operand contributes its box in the same space; the shift is a pure
    addressing constant and is applied where an address is formed.
    """
    name = f'{self._prefix}{d["name"]}'

    assert(name in self._cache)
    tensor = self._cache[name]

    box = d.get('bbox')
    # An all-zero pattern marks out no box at all, and a description from a
    # yateto that predates the field states none either.
    bbox = tensor.bbox if box is None else BBox(list(box[0]), list(box[1]))
    offset = list(d.get('offset') or [0] * bbox.rank())

    # An offset that is only known once the kernel runs: along such an axis
    # each element chooses one of the matrices of a family, a tensor with one
    # axis more (`selection.member`), by an integer without axes.
    selectors = [self._number(name, by) if by else None
                 for by in d.get('offset_from') or ()]

    return SubTensor(tensor, bbox, offset, sliced=bool(d.get('sliced')),
                     selectors=selectors)

  def _number(self, name, by):
    """The number `by` that an occurrence of the tensor `name` is offset
    by."""
    number = self._cache.get(f'{self._prefix}{by}')
    if number is None:
      raise NotImplementedError(
        f'tensor {name} is offset by {by}, which the description has no '
        f'tensor for.')
    return SubTensor(number)

  #: The keys of a binding, each with the value the bare formula means.
  BINDING_DEFAULTS = {'stride': None, 'offset': 0, 'slots': 1, 'slot': 0}

  #: The interface version of the description being read, set by `read`.
  _version = None

  @classmethod
  def _bound(cls, name, addressing, binding):
    """`addressing` with the parameters its description binds (version 8).

    Every key, defaults where a key does not apply, for a formula that names
    an element; `null` for one that does not.  Absent in a version 7
    description, which states no parameters because it can state none, and
    whose formulas all mean the defaults -- so absent is read as `null`.
    `'runtime'` is a kernel argument (`RUNTIME`).  What the kind does not
    take, or a value it does not admit, is refused by name: read past, it
    would address the data at the default and not where the caller put it.
    """
    if binding is None:
      return addressing
    if not addressing.per_element():
      raise NotImplementedError(
        f'tensor {name}: the description binds {binding} to {addressing} '
        f'addressing, which reaches no element of the batch and takes no '
        f'parameters.')
    if not isinstance(binding, dict) or set(binding) != set(cls.BINDING_DEFAULTS):
      raise NotImplementedError(
        f'tensor {name}: a binding states exactly '
        f'{", ".join(sorted(cls.BINDING_DEFAULTS))}; given {binding!r}.')
    def value(key):
      given = binding[key]
      if given == str(RUNTIME):
        return RUNTIME
      return given
    try:
      return ElementAddressing(addressing, stride=value('stride'),
                               offset=value('offset'), slots=value('slots'),
                               slot=value('slot')).normalized()
    except ValueError as error:
      raise NotImplementedError(
        f'tensor {name}: the binding {binding} for {addressing} addressing: '
        f'{error}.') from None

  def add_tensor(self, d):
    name = d['name']
    name = f'{self._prefix}{name}'

    datatype = Datatype.ytt2enum(d['datatype'])

    shape = d['storage']['shape']
    storagetype = d['storage']['type']

    residence = Residence.str2residence(d['residence'])

    addressingStr = d['addressing']
    if addressingStr == '&':
      addressing = Addressing.NONE
    elif addressingStr == 'n*N+o&':
      addressing = Addressing.STRIDED
    elif addressingStr == 'n&+o&':
      addressing = Addressing.PTR_BASED
    elif addressingStr == 'i*N+o&':
      addressing = Addressing.INDEXED
    elif addressingStr == 'i*K+k&+o&':
      addressing = Addressing.INDEXED_POINTER
    elif addressingStr == '':
      addressing = Addressing.SCALAR
    elif addressingStr is None and residence in (Residence.CODE,
                                                 Residence.ARGUMENT):
      # There is no formula because there is no address: the numbers are in
      # the code, or passed as they are. `NONE` is still what the operand
      # *is* -- one and the same datum for every batch element -- and the
      # paths that ask read the residence for the rest.
      addressing = Addressing.NONE
    else:
      # Refused by name: an unhandled spelling would leave `addressing`
      # unbound, and the first read of it would blame a line that has nothing
      # to do with it.
      raise NotImplementedError(
        f'tensor {name}: the description states addressing '
        f'{addressingStr!r} with residence {residence}, which this frontend '
        f'has no reading for.')

    if 'binding' not in d and self._version != 7:
      # Version 8 states it for every tensor, `null` included: a description
      # without it would have its strides read at their defaults.
      raise NotImplementedError(
        f'tensor {name}: interface version {self._version} states a '
        f'binding for every tensor, and this one has none.')
    addressing = self._bound(name, addressing, d.get('binding'))

    if storagetype == 'full':
      spp = FullSPP(shape)
      bbox = None
    if storagetype == 'bbox':
      # empty for a tensor without axes, and so is its box
      starts = d['storage']['start']
      sizes = d['storage']['sizes']
      lower = list(starts)
      upper = [start + size for start, size in zip(starts, sizes)]
      bbox = BBox(lower, upper)
      spp = FullSPP(shape)#BoundingBoxSPP(bbox)
    if storagetype == 'spp':
      bbox = None
      # NOTE: ListSPP numbers the entries in the order they arrive, and that
      #       numbering is the address; yateto sends them in its storage order.
      spp = ListSPP([tuple(entry) for entry in d['storage']['entries']], shape)

    values = self._values(d['values'])
    is_temporary = d['flags']['temporary']
    if 'optional' not in d['flags'] and self._version in (9, 10):
      # They state it for every tensor.
      raise NotImplementedError(
        f'tensor {name}: interface version {self._version} states whether '
        f'an element may leave a tensor out, and this one does not.')

    self._cache[name] = Tensor(shape, addressing, bbox, name, is_temporary, spp,
                               values, datatype, d.get('alignment', 0),
                               residence=residence,
                               attrs=self._tensor_attrs(name, d.get('attrs')))
    self._cache[name].start_alignment = self._starts_on(d, datatype)
    self._cache[name].optional = bool(d['flags'].get('optional', False))

  def _starts_on(self, d, datatype) -> int:
    """What each element of a tensor starts on, in bytes: the base of the
    layout rule the build follows (`YatetoFrontend.device_layout_rule`), and
    0 -- nothing said -- for a build without one or a tensor that does not
    align.  A description does not tell a tensor that aligns from one whose
    columns happen to be as long, and those are small, so a column has to be
    as long as the base."""
    rule = getattr(self._arch, 'layoutRule', None)
    storage = d['storage']
    if (rule is None or storage['type'] != 'bbox' or not storage['sizes']
            or d.get('alignment', 0) < rule.columns
            or storage['sizes'][0] * datatype.size() < rule.base):
      return 0
    return rule.base

  #: The tensor attributes this side reads, and the values it reads them as.
  #:
  #: yateto puts only attributes that permit among a tensor's `attrs`: each
  #: allows an optimization and asks for none, so the kernel built as if it
  #: were absent is correct (yateto's `ExportGenerator`, `TensorAttributes`).
  #: Being there is what lists a key as safe to ignore, so a key this side
  #: does not read -- or a value it does not -- is skipped, rather than a
  #: newer yateto refused for something that may be ignored.  What must not
  #: be ignored travels otherwise: a field of its own under a new interface
  #: version, which `read` refuses until this side speaks it, and which it
  #: then honors or refuses by tensor.
  #:
  #: `temporal: 'invariant'` says the data does not change over the time
  #: loop.  It is read onto the tensor (`Tensor.time_invariant`), for a
  #: prologue to find the operands it may read; nothing reads it yet.
  #:
  #: `padded: 32` says that each element of the tensor starts on so many
  #: bytes, and that what lies behind its last number up to the next multiple
  #: of them is nobody's (`Tensor.padded`): a kernel may write over it, and
  #: so write in whole blocks what ends inside one.  An address that takes its
  #: stride at run time or a pointer is trusted to keep it.
  TENSOR_ATTRIBUTES = {'temporal': ('invariant',),
                       'padded': (16, 32, 64, 128)}

  @classmethod
  def _tensor_attrs(cls, name, attrs):
    """What the description claims about a tensor's data, as far as read here.

    Absent is no claim, and so is what a yateto that predates the field
    sends.  Something other than a mapping of names is refused: that is a
    description this side cannot read, not an attribute it may skip.
    """
    if attrs is None:
      return {}
    if not isinstance(attrs, dict) or not all(isinstance(key, str) for key in attrs):
      raise NotImplementedError(
        f'tensor {name}: the description states attrs {attrs!r}, which is not '
        f'a mapping of attribute names to values.')
    return {key: value for key, value in attrs.items()
            if value in cls.TENSOR_ATTRIBUTES.get(key, ())}

  @staticmethod
  def _values(values):
    """The constant data a tensor carries, if it carries any.

    Two shapes reach here and `Tensor` wants a different thing for each: a
    dense run of values as an array, and a handful of named entries as a
    map from coordinate to value. Neither is a list, which `Tensor` refuses
    on purpose.
    """
    if values is None:
      return None
    if values['kind'] == 'flat':
      return np.asarray(values['data'])
    if values['kind'] == 'entries':
      return {tuple(index): value for index, value in values['data']}
    raise NotImplementedError(f'unknown value kind {values["kind"]!r}')

  def read(self, description):
    """Read a whole kernel: every tensor first, then every operation.

    Tensors first because an operation names them, and the description
    lists them in the order they were met, so nothing forward-references.
    """
    version = description.get('version')
    if version not in YatetoFrontend.READABLE_VERSIONS:
      raise NotImplementedError(
        f'the description states interface version {version}, this side '
        f'reads {", ".join(map(str, YatetoFrontend.READABLE_VERSIONS))}.')
    self._version = version
    self.options = self._options(description)
    for tensor in description['tensors']:
      self.add_tensor(tensor)
    for operation in description['operations']:
      self.add_operation_new(operation)
    descrs, cache = self.result()
    descrs = legalize(descrs)
    # and the scratch tensors legalizing introduced, which the descriptors
    # name as well -- and a tensor it read in another shape in place of the
    # one it stands for (`legalize._stacked_rows`): the same parameter, whose
    # storage a build decides on the tensor the descriptors name, which is
    # what `YatetoFrontend.layout_offerings` has to find under the name
    # (not one that each element chooses of a family, which nobody passes)
    for descr in descrs:
      for view in descr.matrix_list():
        tensor = view.tensor
        if tensor.selection is not None:
          continue
        held = cache.get(tensor.alias)
        if held is None or held is getattr(tensor, 'restates', None):
          cache[tensor.alias] = tensor
    return descrs, cache

  def _options(self, description) -> Options:
    """What the kernel asks for in its build (`YatetoFrontend.
    INTERFACE_VERSION`, 10)."""
    if ('options' in description if self._version < 10 else
        self._version == 10 and 'options' not in description):
      raise NotImplementedError(
        f'interface version {self._version} '
        + ('states what a kernel asks for in its build, `options`, and this '
           'description does not.' if self._version >= 10 else
           'has no options of a kernel, and this description states them.'))
    return of_a_kernel(description.get('options', {}))


class TermReader(Reader):
  """Turns yateto's own term objects into TensorForge tensors and descriptors.

  This is the route a yateto takes that sends one operation at a time as the
  objects its codegen works with, rather than a kernel as data. A term states
  its indices, its memory layout and its equivalent sparsity pattern, and
  everything a description states outright is derived from those here: the
  box an occurrence runs over, the shift a slicing operand imposes, whether
  it is a slice at all, and what alignment may be claimed for it.

  yateto is never imported. A term is whatever was handed over, and the few
  places that have to tell one kind of layout from another ask for the type's
  name.
  """

  def __init__(self, arch):
    super().__init__()
    self._arch = arch
    self._tmp_matrices = {}

  def add_operation(self, dest, ops, target, permute, add):
    """One contraction, product, permutation or copy, as a multilinear.

    Every operation that arrives this way is linear in its operands, so
    there is one descriptor kind to build and the return value is the flop
    count yateto adds up -- nothing counts them here yet.
    """
    self._cache_matrices(dest, ops, target, permute)
    can_be_aligned = self._can_be_aligned(dest, ops, target, permute)
    destdims = [i for i in range(len(dest.indices))]
    self._descr_list.append(
      MultilinearDescr(self.get_tensor(dest, can_be_aligned, destdims),
                       [self.get_tensor(op, can_be_aligned, optarget)
                        for op, optarget in zip(ops, target)],
                       target, permute, add=add,
                       strict_match=False,
                       prefer_align=can_be_aligned))
    return 0

  @staticmethod
  def is_scalar(op):
    """Whether this operand is a named scalar rather than a tensor.

    Asked of the object, since recognizing yateto's `Scalar` by type would
    mean importing yateto. It carries no memory layout, and a factor that is
    a literal arrives as a number instead.
    """
    return not hasattr(op, 'memoryLayout') and not isinstance(op, (float, int))

  def _datatype(self, source):
    if hasattr(source, 'datatype'):
      stype = Datatype.ytt2enum(source.datatype)
    else:
      stype = None
    if hasattr(self._arch, 'typename'):
      fptype = Datatype.str2enum(self._arch.typename)
    else:
      fptype = None

    assert not (stype is None and fptype is None)

    return stype if stype is not None else fptype

  def _can_be_aligned(self, dest, ops, target, permute):
    # TODO: useful?
    aligned = dest.memoryLayout.alignedStride()
    for i, op in enumerate(ops):
      if 0 in target[i]:
        aligned &= dest.memoryLayout.alignedStride() and permute[i][0] == 0

    return aligned

  def get_tensor(self, op, can_be_aligned, dims):
    if isinstance(op, (float, int)):
      return SubTensor(tensor = Tensor([], Addressing.SCALAR, data = np.array(op)))
    elif self.is_scalar(op):
      return SubTensor(self._cache[f'{self._prefix}{op.name()}'])
    else:
      tensor = self._cache[f'{self._prefix}{op.name}']
      currentPreShape = BBox([s for s, _ in op.eqspp.nnzbounds()], [e+1 for _, e in op.eqspp.nnzbounds()])

      # Two shifts act on a yateto tensor, in opposite directions, and they must
      # not be conflated:
      #
      #   * the memory bounding box (`tml.bbox()`) restricts what is *stored*.
      #     It lives in storage coordinates and is subtracted when an address is
      #     formed (see Symbol.access_address).
      #   * a MemoryLayoutView adds a slicing offset: the view's own index space
      #     is [0, end-start), mapped to the base by `relidx`.
      #
      # `currentPreShape` is derived from eqspp, which is defined over the
      # *view* shape --- so it is already in logical coordinates and stays
      # there.  Bounding boxes become loop ranges and are intersected across
      # operands (MultilinearInstruction._analyze); that intersection is only
      # meaningful if every operand contributes it in the same, shared logical
      # index space.  The offset is a pure addressing constant and is applied at
      # the access site only.
      tml = op.memoryLayout
      offset = [0] * currentPreShape.rank()
      # a view means the operand names a slice, not the tensor; see
      # SubTensor.sliced.  The offset alone does not carry it: `subslice` from
      # index 0 produces a view with a zero shift.
      sliced = type(tml).__name__ == 'MemoryLayoutView'
      while type(tml).__name__ == 'MemoryLayoutView':
        # relidx() adds this view's `start` in the one dimension it slices;
        # nested views compose, so this accumulates the full logical->storage shift
        offset = list(tml.relidx(offset))
        tml = tml.base
      tml = tml.storage()

      if can_be_aligned and currentPreShape.rank() > 0 and tml.alignedStride():
        # Alignment is a property of the *address*, so snap in storage
        # coordinates and pull the result back into logical ones.  Widening is
        # sound because the entries gained are zero by eqspp; it must not,
        # however, reach past what is actually stored.
        storeRange = tml.bbox()[0]
        newLower = max(self._arch.alignedLower(currentPreShape._lower[0] + offset[0]),
                       storeRange.start)
        newUpper = min(self._arch.alignedUpper(currentPreShape._upper[0] + offset[0]),
                       storeRange.stop)

        currentPreShape._lower = tuple([newLower - offset[0]] + list(currentPreShape._lower[1:]))
        currentPreShape._upper = tuple([newUpper - offset[0]] + list(currentPreShape._upper[1:]))

      # invariant tying the two coordinate systems together: bbox + offset must
      # land inside what the storage layout actually holds
      storeBox = tml.bbox()
      for j, (lo, hi) in enumerate(zip(currentPreShape.lower(), currentPreShape.upper())):
        assert lo >= hi or (storeBox[j].start <= lo + offset[j] and hi + offset[j] <= storeBox[j].stop), \
            f'{op.name}: logical bbox [{lo},{hi}) + offset {offset[j]} escapes ' \
            f'storage [{storeBox[j].start},{storeBox[j].stop}) in dim {j}'

      return SubTensor(tensor, currentPreShape, offset, sliced=sliced)

  def make_tensor(self, op, can_be_aligned, dims):
    if isinstance(op, (float, int)):
      return Tensor([], Addressing.SCALAR, data = np.array(op))
    if self.is_scalar(op):
      entry = self._add_scalar(op)
      entry_name = op.name()
    else:
      entry = self._get_tensorforge_matrix(op)
      entry_name = op.name

    entry_name = f'{self._prefix}{entry_name}'

    if not (entry_name in self._cache and entry.is_same(self._cache[entry_name])):
      self._cache[entry_name] = entry

  def _cache_matrices(self, dest, ops, target, permute):
    can_be_aligned = self._can_be_aligned(dest, ops, target, permute)

    # no add onto a matrix that doesn't exist (TODO: check if that's always the case)
    assert not(dest.is_temporary and dest in ops)

    for op, optarget in zip(ops, target):
      self.make_tensor(op, can_be_aligned, optarget)

    self.make_tensor(dest, can_be_aligned, [i for i in range(len(dest.indices))])

    if dest.is_temporary: # (dest is never a scalar---for the time being)
      self._tmp_matrices[f'{self._prefix}{dest.name}'] = self._cache[f'{self._prefix}{dest.name}']

  def _add_scalar(self, scalar):
    name = f'{self._prefix}{scalar.name()}'
    tensor = Tensor([], Addressing.SCALAR, alias=name, datatype=self._datatype(scalar.datatype))
    self._tmp_matrices[name] = tensor
    return self._tmp_matrices[name]

  @staticmethod
  def _deduce_addressing(term):
    if term.is_compute_constant:
      return Addressing.NONE
    if term.is_temporary:
      return Addressing.STRIDED
    else:
      return Addressing.PTR_BASED

  @staticmethod
  def _storage(tml):
    if type(tml).__name__ == 'MemoryLayoutView':
      return tml.storage()
    return tml

  def _get_tensorforge_matrix(self, tensor):
    tml = self._storage(tensor.memoryLayout)

    shape=[rng.stop for rng in tml.bbox()]
    bboxrange=tml.bbox()

    addr_mode = self._deduce_addressing(tensor) if tensor.addressing is None else tensor.addressing
    if tensor.is_temporary and tensor.name in self._tmp_matrices:
      return self._tmp_matrices[tensor.name]

    if type(tml).__name__ == 'DenseMemoryLayout':
      pattern = None
    else:
      # from zero rather than from the box's lower corner: `entries` numbers
      # what it returns relative to the ranges it is given, and the pattern
      # has to be stated over the shape, which is what `ListSPP` indexes
      ranges = [range(0, shape[i]) for i in range(len(shape))]
      pattern = tml.entries(*ranges)

    alignment = 16 if len(tensor.memoryLayout.shape()) > 0 and tensor.memoryLayout.alignedStride() else 0

    return yi.gen_matrix(shape,
                         bboxrange,
                         addressing=addr_mode,
                         name=f'{self._prefix}{tensor.name}',
                         is_tmp=tensor.is_temporary,
                         permute=None,
                         pattern=pattern,
                         values = tensor.values,
                         datatype = self._datatype(tensor.datatype),
                         alignment = alignment)


#: What a kernel is built with whose caller never learns how the kernel wants
#: its operands stored (`YatetoFrontend.layout_offerings`): every operand is
#: read as it was described.  Two options and not one: preparing gives an
#: operand the order of the instruction that reads it, packing leaves out the
#: cells its numbers do not fill, and whoever fills the buffer would have to
#: know of either.  Asked for by name, so that `TF_OPTIONS` changes neither.
AS_DESCRIBED = {'prepare_operands': False, 'pack_operands': 'off'}


class KernelEmitter:
  """Runs TensorForge over what the reader built and writes the call site.

  `options` are what the caller's side of the interface asks of the build
  (`DescriptionReader.options`, `AS_DESCRIBED`); None asks for nothing.
  """

  def __init__(self, arch, attrs, descr_list, cache, options=None):
    #: What the generated routine ends up being called. Only known once it
    #: has been generated, since it is derived from what was generated.
    self.base_name = None
    self._arch = arch
    self._attrs = attrs
    self._descr_list = descr_list
    self._cache = cache
    self._options = options

  def generate(self, cpp, routineCache):
    if hasattr(self._arch, 'typename'):
      fptype = Datatype.str2enum(self._arch.typename)
    else:
      fptype = None

    context = Context(arch=self._arch.name,
                      backend=self._arch.backend,
                      fp_type=fptype,
                      options=self._options)

    tensorforge_generator = TensorForgeGenerator(self._descr_list, context,
                                                attrs=self._attrs)
    tensorforge_generator.generate()

    cpp(f'{self._gen_call_site(tensorforge_generator)}')
    routine_name = tensorforge_generator.get_base_name()
    self.base_name = routine_name

    # The generator's headers: the PVC table may build it with options of its
    # own (`pvc_table`), DPAS among them, whose header this context lacks.
    routineCache.addRoutine(routine_name, TensorForgeWriter(
        tensorforge_generator, tensorforge_generator.get_target_headers()))

  def tensors(self):
    """The operands this kernel was built from, by the name it was given them.

    Read after `generate`, when what the instructions decided about them is
    on them.
    """
    return self._cache

  def descriptors(self):
    """The operations this kernel was built from, as they were described."""
    return list(self._descr_list)

  def _gen_call_site(self, generator):
    mat_name_map = {}
    offset_name_map = {}
    param_name_map = {}
    for name, matrix in self._cache.items():
      if matrix.direction == DataFlowDirection.SOURCE and matrix.addressing != Addressing.SCALAR:
        datatype = matrix.datatype
        assert datatype is not None
        ptr_type = f'const {datatype}{matrix.addressing.to_pointer()}'
        mat_name_map[name] = f'const_cast<{ptr_type}>({name})'
      else:
        mat_name_map[name] = name

      if matrix.is_tmp or matrix.addressing == Addressing.NONE:
        offset_name_map[name] = '0'
      else:
        parts = name.split('.')
        assert len(parts) <= 2
        member = lambda prefix: (f'{parts[0]}.{prefix}_{parts[-1]}'
                                 if len(parts) == 2 else
                                 f'{prefix}_{parts[-1]}')
        offset_name_map[name] = member('extraOffset')
        # The members yateto's kernel struct has for the address parameters
        # bound at run time, named as the extra offset is.
        element = element_addressing(matrix.addressing)
        if element is not None:
          param_name_map[name] = {role: member(role)
                                  for role in ('stride', 'slot')
                                  if element.runtime(role)}

    return generator.generate_call_site(mat_name_map,
                                        offset_name_map,
                                        param_name_map)

class TensorForgeWriter:
  def __init__(self, tensorforge_generator, headers):
    self._headers = list(headers) + list(tensorforge_generator.get_helper_headers())
    self._generator = tensorforge_generator
    self._basename = self._generator.get_base_name()

  def target(self):
    return 'gpu'

  def __eq__(self, other):
    # The routine cache keys on the name and asks this when a name arrives
    # twice.  Comparing names would make the answer yes by construction --
    # the name is how the question got here -- so the second routine would be
    # dropped whatever it contained.  Comparing the source makes it a real
    # question, and the two kernels are interchangeable exactly when a
    # compiler cannot tell them apart.
    if isinstance(other, TensorForgeWriter):
      return (self._basename == other._basename
              and self._generator.unnamed_source()
                  == other._generator.unnamed_source())
    else:
      return False

  def header(self, cpp):
    cpp.includes(self._headers)

  def __call__(self, routineName, fileName):
    launcher = self._generator.get_launcher()
    kernel = self._generator.get_kernel()

    with open(fileName, 'a', encoding='utf-8') as file:
      file.write(kernel)
      file.write(launcher)

    return self._generator.get_header()

class Recorded:
  """One kernel, as `capture` hands it over.

  `name` is a property rather than a value because it is not known when the
  kernel arrives: it is derived from what gets generated, so it stays `None`
  for a kernel that never does.
  """

  __slots__ = ('description', 'descrs', 'emitter')

  def __init__(self, description):
    #: What yateto sent, when it sent a description at all. `None` for a
    #: kernel that arrived as terms, one operation at a time -- there is no
    #: description of it to keep, only what was built.
    self.description = description
    #: What was built from it, once it has been read. `None` for a
    #: description that could not be read at all.
    self.descrs = None
    self.emitter = None

  @property
  def name(self):
    return None if self.emitter is None else self.emitter.base_name


class YatetoFrontend:
  #: The version of yateto's export interface this reads. yateto refuses an
  #: exporter that speaks an older one, because the fields added since would
  #: be dropped silently rather than missed loudly.
  #:
  #: 8: a tensor's `binding` -- a stride, an offset, slots and a slot of its
  #:    own, numbers or `'runtime'` -- and the formulas of the indexed kinds
  #:    (`Addressing.INDEXED`, `INDEXED_POINTER`).
  #: 9: among a tensor's `flags`, `optional`: an output that an element may
  #:    leave out, by a null pointer in the array of them
  #:    (`Tensor.optional`).  A kernel that ignored it would store through
  #:    that pointer.
  #: 10: `options`, what the kernel asks for in its build and no other one
  #:    does: the generator's options by name (`common.options.of_a_kernel`),
  #:    none where it asks for nothing.
  #: 11: a term of a condition may name the `bit` of its number that says so
  #:    (`GuardLiteral.bit`).  And what does not say anything may be left out:
  #:    that a tensor is not `optional`, and that a kernel asks for no
  #:    `options`.
  #: 12: an operation of type `repeat`, a loop that each cell leaves for
  #:    itself (`plan.descriptions.RepeatDescr`): the operations of a trip,
  #:    `body`; the condition, a number a cell, that they compute and that
  #:    ends it, `until`; how often it runs at most, `limit`, a number or an
  #:    integer without axes that the kernel is given; and the condition
  #:    under which a cell runs none, `unless`, or null.
  #: 13: an operation of type `batch_reduction`, one result for all the
  #:    elements of a launch (`plan.descriptions.BatchReductionDescr`):
  #:    stated as a reduction is, into a tensor that the elements share, and
  #:    onto what is there.
  #: 14: an operation of type `call`, a function of C++ that somebody writes,
  #:    called for every cell (`plan.descriptions.CallDescr`): its name with
  #:    the namespace, `function`; the `header` that declares it for the
  #:    device; the indices that are the `cells`; its arguments, `args`, each
  #:    a tensor or a number; and its `results`, each a `tensor` and the
  #:    `member` of what the function gives back, or null for that itself.
  #:    What indexes a tensor besides is given and taken as a whole.
  #:    `extents`, where it is stated, says of each argument how far its
  #:    axes go.
  INTERFACE_VERSION = 14

  #: The versions a description may state.  7 as well as 8: a version 7
  #: description has no binding because it could state none, and every
  #: formula it has means the defaults, which is what an absent binding is
  #: read as (`DescriptionReader._bound`) -- so the recordings made against
  #: it read as they always did.  So do those of version 8, in which every
  #: element has every output, of version 9, in which no kernel asks for
  #: options of its own, of version 10, in which every condition is a number
  #: of its own, of version 11, which has no loops, of version 12, in which
  #: each element has results of its own, and of version 13, which calls
  #: nobody's functions.  Anything else is refused.
  READABLE_VERSIONS = (7, 8, 9, 10, 11, 12, 13, 14)

  #: The kernels built here read their operands as the device holds them.
  #:
  #: yateto gives a tensor a host layout and a device layout, the host's
  #: unless one is set (`Tensor.deviceLayout`), and generates a device kernel
  #: against the device layouts only for an exporter that says so
  #: (`ExportGenerator.DEVICE_LAYOUTS`).  Every other kernel reads the host
  #: layouts: those for the host, and those for the device that yateto's own
  #: generators build.  Saying so takes nothing to read: a description states
  #: the layouts its kernel is generated against -- `storage`, `alignment`,
  #: `binding` -- and this side reads those as it always has, which is why it
  #: comes with no interface version.  What it takes on is that the caller
  #: holds the device data that way.
  #:
  #: On the class, because yateto asks before any kernel is handed over:
  #: the layouts are settled when it optimizes the kernels.
  DEVICE_LAYOUTS = True

  #: The device layout rule's parameters, in bytes (`device_layout_rule`).
  #:
  #: Columns padded to 16 bytes: one 16-byte access, the widest a lane reads
  #: in one instruction on every target but NVIDIA's from sm_100 on, which has
  #: 32 (`Target.widest_access`).  Padding for it as well costs more than it
  #: gives; the columns of order 6 and 8, and in double precision of order 4
  #: and up, are multiples of 32 bytes without.  Elements starting on 64 bytes:
  #: what PVC's 2D block messages want of a base, and what tells which columns
  #: start on 32 (`Tensor.start_alignment`).
  LAYOUT_COLUMNS = 16
  LAYOUT_BASE = 64

  @classmethod
  def device_layout_rule(cls, arch):
    """How a build that opts into it lays out its tensors for the kernels
    built here: `{'columns': bytes, 'base': bytes}`.

    yateto asks for it of what is registered (its
    `ExportFactory.layoutRuleOf`), and a build that opts in hands it to its
    architecture before it declares a tensor.  The columns of a tensor that
    aligns are then padded to `columns` bytes and each of its elements
    starts on `base` bytes, on the host and on the device alike.  A build
    that does not opt in keeps the layouts it had: the rule is stated, not
    imposed.

    The same for every target so far (`arch` is asked nothing yet); the
    measurements of the padding job decide whether NVIDIA and AMD want
    other numbers.
    """
    return {'columns': cls.LAYOUT_COLUMNS, 'base': cls.LAYOUT_BASE}

  def __init__(self, arch, attrs=None):
    """The routine exporter yateto instantiates, once per kernel.

    ``attrs`` carries the per-kernel switches from ``Generator.add``.  A
    yateto that does not know about them calls this with ``arch`` alone, and
    the default then selects the kernel surface that predates the channel --
    a flag mask on every kernel, checked against ``nullptr``.
    """
    self._arch = arch
    self._attrs = attrs
    self._description = None
    self._emitter = None
    #: Set once a kernel arrives as terms; see `add_linear_operation`.
    self._terms = None
    self._recorded = None

  #: Set by `capture()`. Every kernel that goes through here is offered to
  #: it, once it has been built and therefore has a name.
  _sink = None

  #: The kernel that last re-encoded an operand and has not had its
  #: arrangement collected, or `None`.
  #:
  #: On the class, because yateto makes one of these per kernel, and the
  #: thing being watched spans two of them: a caller that never calls
  #: `layout_offerings` is only visible at the *next* kernel.
  #:
  #: Why it is watched at all.  Re-encoding an operand moves work onto
  #: whoever fills the buffer, and yateto deliberately keeps the asking out
  #: of its interface version -- a caller that does not ask gets the
  #: arrangement the tensor gives itself, "which degrades to the right
  #: thing".  That holds while re-encoding is something a caller turns on.
  #: As a default it stops holding: a caller that does not ask would get a
  #: kernel reading an order nobody wrote, which is wrong numbers and not a
  #: slower kernel.  So the one thing this cannot do silently is pass.
  _unclaimed = None

  @classmethod
  @contextmanager
  def capture(cls, sink):
    """Record every kernel handed over inside this block.

    `sink(recorded)` gets a `Recorded`: the description yateto sent, the
    descriptors built from it, and what the routine ends up being called.
    A supported way in, so that tooling wanting to see a codegen run does
    not have to patch a method belonging to another class -- a patch sees
    only the kinds of descriptor it happens to know about.

    It fires as the kernel arrives, not once it is built, so a kernel that
    fails to build is recorded too. Those are the ones worth having: a
    failure needs the input that produced it. The name is only known once
    there is a generated routine to name, so it reads as `None` until then.
    """
    previous = cls._sink
    cls._sink = sink
    try:
      yield
    finally:
      cls._sink = previous

  def _record(self, description):
    """Offer this kernel to whoever is capturing, if anyone is."""
    sink = type(self)._sink
    if sink is None:
      return None
    recorded = Recorded(description)
    sink(recorded)
    return recorded

  def add_kernel(self, description):
    """The whole kernel, as data, in one call."""
    # Recorded before it is read, so that a description this cannot read is
    # recorded too -- that is precisely the one worth having.
    recorded = self._record(description)

    reader = DescriptionReader(self._arch, self._attrs)
    descr_list, cache = reader.read(description)
    self._description = description
    self._emitter = KernelEmitter(self._arch, self._attrs, descr_list, cache,
                                  reader.options)

    if recorded is not None:
      recorded.descrs = descr_list
      recorded.emitter = self._emitter

  def add_linear_operation(self, dest, ops, target, permute, add):
    """One operation of a kernel that arrives as terms rather than as data.

    Nothing announces such a kernel -- the first operation is what starts
    it, and it is complete only once `generate` asks for it -- so the reader
    is made here and kept.

    What is recorded is the descriptor list itself, which the reader goes on
    appending to, so a capture fills in as the rest of the kernel arrives.
    """
    if self._terms is None:
      self._terms = TermReader(self._arch)
      self._recorded = self._record(None)
      if self._recorded is not None:
        self._recorded.descrs, _ = self._terms.result()
    return self._terms.add_operation(dest, ops, target, permute, add)

  def layout_offerings(self):
    """How this kernel wants its batch-constant operands held in memory.

    Asked after `generate`, which is when the instructions have decided.
    Where one of them settled on a storage order -- a fragment image, a
    vectorisable run of slots, a packing (`matrix.packing`) -- the operand is
    no longer the bounding box in F-order, and whoever fills the buffer has
    to write it the way the kernel reads it. So the numbers go back in that
    order, and what stores them stores them as they come.

    A packing makes the buffer *shorter* than the box, which is the one thing
    about this list that is not merely a permutation: the cells it leaves out
    are the ones the operand's own numbers say are zero, and the kernel holds
    its reads of them off the lanes concerned.  Nothing here says so -- the
    length is the statement, and `data` is as long as the kernel's buffer.

    Silent about an operand whose elements are spread over several slots:
    what those slots hold is arithmetic on a cell's value, and until
    something computes it there is nothing to offer.

    An offering has one key per kind of request, and the one kind made here
    is `data` -- with `parts` and `planar` saying how it is packed; yateto
    also knows `order`.  It runs the other way from a tensor's `attrs`, and
    so does its rule: an attribute only permits, and a reader may skip one
    it does not know, while an offering asks for a buffer in another
    format, so a side that cannot grant one kind refuses the whole offering
    by name (yateto's `_grantOffering`).  A new kind therefore gets a key of
    its own; `_format_offering` is where those for buffers the caller fills
    would be made.
    """
    type(self)._unclaimed = None
    if self._emitter is None:
      return {}
    offerings = {}
    for name, tensor in self._emitter.tensors().items():
      offer = self._format_offering(name, tensor)
      if offer is not None:
        offerings[name] = offer
        continue
      if tensor.addressing is not Addressing.NONE:
        continue
      if getattr(tensor, 'storage_order', None) is None:
        continue
      values = tensor.storage_values()
      if values is None:
        continue
      offerings[name] = {'data': [float(v) for v in values],
                         'parts': int(tensor.storage_parts),
                         'planar': bool(tensor.storage_planar)}
    return offerings

  def _format_offering(self, name, tensor):
    """Another format for a buffer the caller fills, offered; or None.

    Where such an offer would be made, and none is yet.  The formats in view
    -- elements held in blocks of several, values scaled by powers of two, a
    narrower storage type -- change what the caller writes, where `data` is
    a constant yateto stores for itself.  So the kernel may only read such a
    format, and this may only offer it, where the caller has said that it
    takes it: a tensor attribute, one that permits, so that a side ignoring
    it builds today's kernel.  No caller can say so yet, and None keeps the
    format the tensor gives itself.

    Each format is a kind of its own -- `blocks`, `scale`, `precision` --
    never a new meaning of `data` or `order`, so that a side that does not
    know it refuses it by name rather than grants something else.  And every
    kernel naming the buffer has to offer the same, since the caller fills
    one buffer for all of them: yateto sees them all and is where that is
    checked.  Collected like the rest -- `_rearranged` counts an offer made
    here, so a caller that never collects one is stopped.
    """
    return None

  def flop_report(self):
    """The arithmetic this kernel's operations contain, per batch element.

    yateto asks for it once the kernel is generated and files it as the
    kernel's hardware flops, which without an answer would be zero. Counted
    by the static cost model (`analysis.cost`): the multiplications and
    additions of the operations as written, over the boxes they run on, which
    is what a roofline divides by. Transcendentals and comparisons stay out,
    as they do there.

    Filed as plain arithmetic, in the operations' own type, which is what the
    FMA paths issue. Where the matrix path multiplies in another precision --
    TF32, split into parts -- that is a different kind of arithmetic, and this
    does not yet say so; with tensor cores off, the default, there is none.
    """
    if self._emitter is None:
      return {}
    flops = list_flops(self._emitter.descriptors())
    return {'plain': flops} if flops else {}

  def generate(self, cpp, cache):
    if self._emitter is None and self._terms is not None:
      descr_list, tensors = self._terms.result()
      # A yateto that sends terms is older than the question how a kernel
      # wants its operands stored, and fills every buffer as it described it.
      self._emitter = KernelEmitter(self._arch, self._attrs, descr_list,
                                    tensors, Options(**AS_DESCRIBED))
      if self._recorded is not None:
        self._recorded.emitter = self._emitter
    if self._emitter is None:
      raise NotImplementedError(
        'generate() before a kernel arrived: there is nothing to build.')
    self._claim_check()
    self._emitter.generate(cpp, cache)
    if self._rearranged():
      # Armed for the *next* kernel to check: the arrangement is collected
      # after this returns, so now is too early to tell.
      type(self)._unclaimed = self._emitter.base_name or '<unnamed>'

  def _rearranged(self) -> bool:
    """Whether this kernel reads an operand in an order of its own.

    The same condition `layout_offerings` lists one under, asked without
    materialising the numbers -- and without clearing the flag, which that
    one does.
    """
    if self._emitter is None:
      return False
    return any(self._format_offering(name, tensor) is not None
               or (tensor.addressing is Addressing.NONE
                   and getattr(tensor, 'storage_order', None) is not None
                   and tensor.storage_values() is not None)
               for name, tensor in self._emitter.tensors().items())

  def _claim_check(self):
    """Stop if the last kernel's arrangement was never collected.

    One kernel late, which is as early as it can be known, and early enough:
    a build generates many.  Raising rather than falling back, because the
    fallback would be a kernel whose numbers are wrong in a way nothing
    downstream can see -- the buffer has the right size and the right
    values, in the wrong order.
    """
    pending = type(self)._unclaimed
    if pending is None:
      return
    type(self)._unclaimed = None
    raise RuntimeError(
      f'{type(self).__name__}: kernel {pending} re-encoded a batch-constant '
      f'operand and nothing collected layout_offerings(), so whoever fills '
      f'that buffer will write it in the tensor\'s own order and the kernel '
      f'will read it in another. Either use a yateto that collects the '
      f'arrangement (`ExportFactory.layoutOfferings`), or turn the '
      f're-encoding off: '
      f'TF_OPTIONS=prepare_operands=0,pack_operands=off.')

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A description's operations in NumPy, element by element.

`tensorforge.reference.descriptors.apply` evaluates a product the way yateto
means it -- the boxes of its operands intersected, an assignment defining the
whole of its destination, zeros included.  This runs a whole list of
operations by it and adds the kinds SeisSol's damage model sends besides:
operations applied cell by cell, comparisons, selections and reductions --
and the guard an operation may run under, as those of SeisSol's plasticity
in one kernel do.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Union

import numpy as np

from tensorforge.common.matrix.selection import cell
from tensorforge.common.operation import Operation
from tensorforge.plan.descriptions import (BarrierDescription,
                                           BatchReductionDescr, CallPart,
                                           ElementwiseDescr,
                                           MultilinearDescr,
                                           ReductionDescr, RepeatDescr)
from tensorforge.reference import descriptors


class Unevaluable(Exception):
    """An operation this has no meaning for, named."""


#: What the operations of a description come to.  Each is the function of its
#: name, and only on a device: see `TOTAL`.
FUNCTIONS: Mapping[Operation, Callable] = {
    Operation.COPY: np.copy,
    Operation.NEG: np.negative,
    Operation.ABS: np.abs,
    Operation.SQRT: np.sqrt,
    Operation.EXP: np.exp,
    Operation.LOG: np.log,
    Operation.SIN: np.sin,
    Operation.COS: np.cos,
    Operation.TANH: np.tanh,
    Operation.ADD: np.add,
    Operation.SUB: np.subtract,
    Operation.MUL: np.multiply,
    Operation.DIV: np.divide,
    Operation.POW: np.power,
    # The maximum of a number and NaN is the number, as `fmax` has it.
    Operation.MIN: np.fmin,
    Operation.MAX: np.fmax,
    Operation.NOT: np.logical_not,
    Operation.AND: np.logical_and,
    Operation.OR: np.logical_or,
    Operation.XOR: np.logical_xor,
    Operation.EQ: np.equal,
    Operation.NEQ: np.not_equal,
    Operation.LT: np.less,
    Operation.LE: np.less_equal,
    Operation.GT: np.greater,
    Operation.GE: np.greater_equal,
    # yateto's operand order: yes, no, condition.
    Operation.SELECT: lambda yes, no, condition: np.where(
        np.asarray(condition, dtype=bool), yes, no),
}

#: The same as the host oracle has them (`kernel_eval.Interp`): a root, a
#: logarithm and a power defined for every operand, so that a kernel run from
#: arbitrary numbers leaves none that compares equal to nothing.
TOTAL: Mapping[Operation, Callable] = {
    **FUNCTIONS,
    Operation.SQRT: lambda x: np.sqrt(np.abs(x)),
    Operation.LOG: lambda x: np.log(np.where(x > 0, x, np.abs(x) + 1e-9)),
    Operation.POW: lambda a, b: np.power(np.abs(a), b),
}

_FOLDS = {
    Operation.ADD: np.add, Operation.MUL: np.multiply,
    Operation.MIN: np.fmin, Operation.MAX: np.fmax,
    Operation.AND: np.logical_and, Operation.OR: np.logical_or,
    Operation.XOR: np.logical_xor,
}


def _row(view) -> dict:
    """A view as `descriptors.apply` takes it, under its tensor's alias."""
    return {'name': view.tensor.alias,
            'bbox': [[int(x) for x in view.bbox.lower()],
                     [int(x) for x in view.bbox.upper()]],
            'offset': [int(x) for x in view.offset],
            'tbbox': [[int(x) for x in view.tensor.bbox.lower()],
                      [int(x) for x in view.tensor.bbox.upper()]],
            'sliced': bool(getattr(view, 'sliced', False)),
            'is_tmp': bool(view.tensor.is_tmp)}


def _cells(row: dict) -> tuple:
    """The part of its tensor a view is, as an index of the array."""
    lower, upper = row['bbox']
    return tuple(slice(lo + o, hi + o)
                 for lo, hi, o in zip(lower, upper, row['offset']))


def _product(d: MultilinearDescr):
    row = {'dest': _row(d.dest), 'ops': [_row(o) for o in d.ops],
           'target': [[int(i) for i in t] for t in d.target],
           'add': bool(d.add)}
    # `apply` contracts by `target`; a permutation of an operand's own would
    # be a second statement about the same axes.
    if any(list(p) != sorted(p) for p in d.permute):
        raise Unevaluable('a permuted operand')
    return lambda arrays: descriptors.apply(row, arrays)


def _assign(dest: dict, value, arrays) -> None:
    """`=`: the whole of what the destination names, zero where the
    operation computes nothing (`descriptors.promised_box`)."""
    target = arrays[dest['name']]
    box = descriptors.promised_box({'dest': dest, 'add': False})
    target[tuple(slice(lo, hi) for lo, hi in zip(*box))] = 0
    target[_cells(dest)] = value


def _elementwise(d: ElementwiseDescr, functions):
    if not d.legal():
        raise Unevaluable(f'{d.op.name} with axes, a factor or a sum of its '
                          f'own')
    if d.op not in functions:
        raise Unevaluable(f'the operation {d.op.name}')
    function, dest = functions[d.op], _row(d.dest)
    sources = [_row(s) if hasattr(s, 'tensor') else float(s) for s in d.srcs]

    def run(arrays):
        _assign(dest, function(*(
            s if isinstance(s, float) else arrays[s['name']][_cells(s)]
            for s in sources)), arrays)
    return run


def _call(d: CallPart, functions):
    """One result of a function that somebody writes, cell by cell: of Python
    in `functions`, by the name that it has in C++.  It takes and gives a
    number, or a list of a cell's rows, the first axis fastest."""
    function = functions.get(d.op.callee)
    if function is None:
        raise Unevaluable(f'the function {d.op.callee}')
    dest = _row(d.dest)
    sources = [_row(s) if hasattr(s, 'tensor') else float(s) for s in d.srcs]

    def of(x, cell):
        if isinstance(x, float):
            return x
        rows = x[cell]
        return ([float(v) for v in np.ravel(rows, order='F')]
                if np.ndim(rows) else float(rows))

    def run(arrays):
        # One number for every cell stands in an array of its own (`extent`).
        given = [s if isinstance(s, float)
                 else arrays[s['name']][_cells(s)] if s['offset']
                 else float(arrays[s['name']].flat[0]) for s in sources]
        value = np.zeros([hi - lo for lo, hi in zip(*dest['bbox'])])
        for cell in np.ndindex(*value.shape[:d.cells]):
            got = function(*(of(x, cell) for x in given))
            value[cell] = np.reshape(
                got if d.op.member is None else getattr(got, d.op.member),
                np.shape(value[cell]), order='F')
        _assign(dest, value, arrays)
    return run


def _reduction(d: ReductionDescr):
    if not d.legal():
        raise Unevaluable('a reduction with a factor or a sum of its own')
    fold = _FOLDS.get(d.op.operation())
    if fold is None:
        raise Unevaluable(f'a reduction by {d.op}')
    dest, source, axes = _row(d.dest), _row(d.var), tuple(d.dims)

    def run(arrays):
        value = fold.reduce(arrays[source['name']][_cells(source)], axis=axes)
        if d.zeros:
            value = fold(value, 0)
        # A full reduction may land in a buffer of one entry.
        _assign(dest, np.reshape(value, [
            hi - lo for lo, hi in zip(*dest['bbox'])]), arrays)
    return run


def _batch_reduction(d: BatchReductionDescr):
    """One result for all the elements, which `evaluate` takes to it one after
    the other."""
    fold = _FOLDS[d.op.operation()]
    dest, source, axes = _row(d.dest), _row(d.var), tuple(d.dims)

    def run(arrays):
        value = fold.reduce(arrays[source['name']][_cells(source)], axis=axes)
        if d.zeros:
            value = fold(value, 0)
        so_far = arrays[dest['name']][_cells(dest)]
        so_far[...] = fold(so_far, np.reshape(value, so_far.shape))
    return run


def _guarded(d, step):
    """`step` where every condition of the operation's guard holds, and where
    one does not nothing: what it would have written stays, the zeros of an
    assignment included.  Asked when the operation's turn comes, so that a
    condition written again is read as it is by then.  Whether an element has
    a place for an output is an array of its own, named for what it says."""
    literals = [(literal.tensor.tensor.alias if literal.READ else str(literal),
                 literal) for literal in d.condition]

    def run(arrays):
        if all(literal.holds(_whole(literal, arrays[name].flat[0]))
               for name, literal in literals):
            step(arrays)
    return run


def _whole(literal, number):
    """`number` as an integer, where `literal` asks for a bit of it."""
    return number if literal.bit is None else int(number)


def _member(tensor, arrays) -> np.ndarray:
    """The member of a family that the element's numbers name
    (`selection.Selection`), out of the element's arrays."""
    by = tensor.selection.by
    at = [choice.first + int(arrays[choice.number.tensor.alias][
        cell(choice.number) or (0,)]) for choice in by]
    if not all(0 <= n < choice.members for n, choice in zip(at, by)):
        raise Unevaluable(f'{tensor.alias} at {at}, which its family has not')
    return arrays[tensor.selection.family.alias][(..., *at)].reshape(
        extent(tensor))


def _choosing(d, step):
    """`step` with every member of a family that the operation reads, as it is
    when the operation's turn comes."""
    members = {view.tensor.alias: view.tensor for view in d.reads()
               if view.tensor.selection is not None}
    if not members:
        return step
    return lambda arrays: step({**arrays, **{
        alias: _member(tensor, arrays) for alias, tensor in members.items()}})


def _operation(d, functions):
    step = _choosing(d, _unguarded(d, functions))
    return _guarded(d, step) if d.guarded() else step


def _unguarded(d, functions):
    if isinstance(d, MultilinearDescr):
        return _product(d)
    if isinstance(d, CallPart):
        return _call(d, functions)
    if isinstance(d, ElementwiseDescr):
        return _elementwise(d, functions)
    if isinstance(d, ReductionDescr):
        return _reduction(d)
    if isinstance(d, BatchReductionDescr):
        return _batch_reduction(d)
    raise Unevaluable(f'a {type(d).__name__}')


def _repeated(d: RepeatDescr, functions):
    """A loop as the builder takes it (`generators.repeated`): a trip more
    leaves every cell that is done as it is, so all run until the last one
    is."""
    if not d.legal():
        raise Unevaluable('a loop whose cells do not keep what they have')
    trip, done = _steps(d.body, functions), _row(d.done)

    def run(arrays):
        most = (arrays[d.limit.tensor.alias].flat[0]
                if hasattr(d.limit, 'tensor') else d.limit)
        trips = 0
        while True:
            for step in trip:
                step(arrays)
            trips += 1
            if trips >= most or arrays[done['name']][_cells(done)].all():
                break
    return run


def _steps(descrs, functions) -> list:
    """What `descrs` do to an element's arrays, one after another."""
    out = []
    for d in descrs:
        if isinstance(d, RepeatDescr):
            out.append(_repeated(d, functions))
        else:
            out += [_operation(op, functions) for op in d.operations()
                    if not isinstance(op, BarrierDescription)]
    return out


def _refuse_stale(ops) -> None:
    """Refuse a guard on a value its condition no longer holds.

    yateto counts the values a condition is given and names the one it means
    (`GuardLiteral.version`), while a step here reads what the tensor holds
    when its turn comes: the same value, unless an operation under the guard
    comes behind one that writes the condition again."""
    asked, over = set(), set()
    for op in ops:
        for literal in op.condition or ():
            value = literal.tensor.tensor.alias, literal.version
            if value in over:
                raise Unevaluable(f'a guard on {value[0]} as it was before '
                                  f'it was written again')
            asked.add(value)
        written = op.writes().tensor.alias
        over |= {value for value in asked if value[0] == written}


def extent(tensor) -> tuple:
    """The shape of the array that holds a tensor: one without axes is an
    array of one number, a view of which can be written through."""
    return tuple(int(n) for n in tensor.shape) or (1,)


def _temporaries(ops) -> Dict[str, tuple]:
    """The shapes of the temporaries' arrays: what the operations name of
    each, which is not always what the tensor is declared to be.  SeisSol's
    damage model has one declared as quadrature points by strains that is
    written and read as strains by quadrature points."""
    shapes: Dict[str, tuple] = {}
    for op in ops:
        for view in op.matrix_list():
            if not view.tensor.is_tmp:
                continue
            named = [int(hi) + int(o)
                     for hi, o in zip(view.bbox.upper(), view.offset)] or [1]
            shapes[view.tensor.alias] = tuple(map(max, zip(
                shapes.get(view.tensor.alias, extent(view.tensor)), named)))
    return shapes


def evaluate(descrs, arrays: Dict[str, np.ndarray],
             functions: Mapping[Union[Operation, str], Callable] = FUNCTIONS
             ) -> None:
    """Run the operations of `descrs` on `arrays`, in place.

    `arrays` holds every tensor that is not a temporary by alias, over its
    whole index space, the elements first: `(batch, *shape)`, or `(1, *shape)`
    for one the batch shares.  `functions` says what an operation computes,
    and by its name what a function does that somebody writes (`_call`).
    Raises `Unevaluable` before anything ran where the list holds an operation
    without a meaning here.
    """
    steps = _steps(descrs, functions)
    ops = [op for d in descrs for op in d.operations()
           if not isinstance(op, BarrierDescription)]
    _refuse_stale(ops)
    temporaries = _temporaries(ops)
    batch = max((len(a) for a in arrays.values()), default=0)
    for e in range(batch):
        element = {alias: a[e if len(a) > 1 else 0]
                   for alias, a in arrays.items()}
        element.update((alias, np.zeros(shape))
                       for alias, shape in temporaries.items())
        # A selection has both of its sides computed, and the one it leaves
        # out may be beyond every number.
        with np.errstate(all='ignore'):
            for step in steps:
                step(element)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Small lists of operations, stated twice: as the generator takes them and as
NumPy computes them.

    ops = Operations(flags='c')
    ops.product('C', 'A', 'B', when='c')
    ops.product('D', 'A', 'B', when='!c')
    assert not ops.wrong('sm_90')

`wrong` builds the list, runs the kernel on the host oracle
(`tensorforge.reference.kernel_eval`) over a batch in which every combination
of the conditions occurs, and says which tensors differ from NumPy's in which
elements.  `tools/host/corpus_check.py` does the same for a recorded kernel
and knows no conditions.

A name in capitals is a matrix of `N` by `N` and one in small letters a vector
of `N`, unless `shapes` says otherwise.  Everything is one per element of the
batch, but for the constants, which every element reads alike.
"""

from __future__ import annotations

import contextlib
import functools
import io
import itertools

import numpy as np

import sycl_oracle
from harness import oracle
from tensorforge.common.basic_types import (Addressing, Datatype,
                                             ElementAddressing, Residence)
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import ListSPP
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import MaxOperator, Operation
from tensorforge.generators.generator import Generator
from tensorforge.plan.descriptions import (BatchReductionDescr, CallDescr,
                                           ElementwiseDescr,
                                           GuardLiteral,
                                           MultilinearDescr,
                                           ReductionDescr, RepeatDescr)
from tensorforge.reference import kernel_eval

N = 8
SEED = 3

#: What NumPy computes for an operation by cells.
CELLWISE = {
    Operation.COPY: lambda a: a, Operation.ADD: np.add,
    Operation.SUB: np.subtract, Operation.MUL: np.multiply,
    Operation.DIV: np.divide, Operation.MAX: np.maximum,
    Operation.MIN: np.minimum, Operation.ABS: np.abs,
    Operation.EXP: np.exp, Operation.LOG: np.log, Operation.SQRT: np.sqrt,
    Operation.LT: np.less, Operation.GT: np.greater,
    Operation.OR: np.logical_or, Operation.AND: np.logical_and,
    Operation.SELECT: lambda yes, no, where: np.where(where, yes, no)}


class Operations:
    """`flags` are the conditions, one number an element, `temporaries` what
    the kernel keeps to itself and `constants` what the batch shares; all by
    blanks.  `shapes` gives a name another shape, `stored` the box of it that
    memory holds, as (lower, upper), and `cells` the entries of it that
    memory holds, in the order it holds them: the rest is zero.  `numbers`
    are those of a constant that the generator is told, and `alignment` the
    bytes it is told the buffers' addresses are multiples of.  `choices` are
    integers, each with the number that all of its entries are below, and
    `optional` outputs that some elements of the batch leave out.  `bits`
    states a flag as a bit of an integer: (its name, the bit), or as the
    integer's not being zero where the bit is None.  `padded` gives the bytes
    that each element of a tensor starts on a multiple of, the room up to the
    next one its own (`Tensor.padded`).  `residence` says of a constant that
    the caller passes its numbers, or that they are in the code
    (`Residence`).  `by_cells` are conditions of the kernel's own with a
    number a cell, which say where a loop ends (`repeated`).  `shared` are
    results that all the elements have a part in (`over_all`), and `types`
    gives a tensor another type."""

    def __init__(self, flags='', temporaries='', shapes=None, stored=None,
                 cells=None, datatype=Datatype.F64, constants='',
                 numbers=None, alignment=0, choices=None, optional='',
                 bits=None, padded=None, residence=None, by_cells='',
                 shared='', types=None):
        self.flags = flags.split() + by_cells.split()
        self.bits = bits or {}
        self.words = sorted({word for word, _ in self.bits.values()})
        self.optional = optional.split()
        self.shared = shared.split()
        self.types = types or {}
        self.padded = padded or {}
        self.residence = residence or {}
        self.choices = choices or {}
        self.temporaries = temporaries.split() + by_cells.split()
        self.constants = constants.split()
        self.numbers = numbers or {}
        self.shapes = {**{f: () for f in (*self.flags, *self.words,
                                          *self.choices)},
                       **(shapes or {})}
        self.stored = stored or {}
        self.cells = cells or {}
        self.datatype = datatype
        self.alignment = alignment
        self.tensors = {}
        self.versions = dict.fromkeys(self.flags, 0)
        self.descriptions = []
        self.computed = []           # (what NumPy does, under which literals)
        self.functions = {}          # what is called, by its C++ name
        self.trips = 0               # of the longest loop that NumPy ran

    # -- the operations --------------------------------------------------- #

    def product(self, dest, a, b, add=False, when='', at=None, of=None,
                permuted=(), rows=None, factor=None):
        """`dest[i, j] (+)= a[i, k] b[k, j]`, a vector being one column, or
        one row where it is `a`.
        `at` = (first row, first column, rows, columns) writes that slice of
        `dest` alone, and `of` reads that slice of `b` alone, the sum over as
        many steps as it has rows; `permuted` names operands that are
        transposed, as `GemmDescr` says it.  `rows`: the product has that
        many rows of `a` alone, and `dest`, or its slice, is zero in the
        others.  `factor`: (matrix, (row, column)), the entry the product is
        scaled by."""
        operands = [self._view(a), self._view(b, of)]
        written = self._view(dest, at)
        if rows is not None:
            operands[0] = self._first(a, rows)
            if at is None:
                written = self._first(dest, rows)
        first = operands[0].bbox.rank() - 1             # the columns' index
        places = [[0, -1][1 - first:], [-1, first][:operands[1].bbox.rank()]]
        swapped = [name in permuted for name in (a, b)]
        scaled = [] if factor is None else [self._entry(*factor)]
        self._note(MultilinearDescr(
            written, operands + scaled,
            [p[::-1] if s else p for p, s in zip(places, swapped)]
            + [[] for _ in scaled],
            [[1, 0] if s else list(range(len(p)))
             for p, s in zip(places, swapped)] + [[] for _ in scaled],
            add=add), when)

        def compute(now):
            left, right = now[a], now[b] if of is None else now[b][_window(of)]
            left, right = [x.T if s else x
                           for x, s in zip((left, right), swapped)]
            product = left[..., :len(right)][:rows] @ right
            if factor is not None:
                product = product * now[factor[0]][factor[1]]
            self._put(now, dest, product, add, at)
        self.computed.append((compute, self._literals(when)))
        self._written(dest)

    def by_modes(self, dest, matrix, source, modes, rows, add=False,
                 when='', factor=None, numbers=None):
        """`dest[n, m] (+)= matrix[n, q] source[r, q]`, `m` from the first of
        `modes` to its second and `r` from that of `rows` on, times `factor`,
        a constant of one number: the numbers of a mode side by side, and as
        a description has it for one mode after another.  `n` runs over all
        rows of the matrix or, from the first to the second, `numbers`."""
        (first, last), (row, end) = modes, rows
        height, columns = self._shape(matrix)
        low, high = numbers or (0, height)
        at = (low, first, high - low, last - first)
        scaled = [] if factor is None else [self._view(factor)]
        self._note(MultilinearDescr(
            self._view(dest, at),
            [self._view(matrix, numbers and (low, 0, high - low, columns)),
             self._view(source, (row, 0, end - row, columns)), *scaled],
            [[0, -1], [1, -1], *([] for _ in scaled)],
            [[0, 1], [0, 1], *([] for _ in scaled)], add=add), when)

        def compute(now):
            product = now[matrix][low:high] @ now[source][row:end].T
            if factor is not None:
                product = product * now[factor]
            self._put(now, dest, product, add, at)
        self.computed.append((compute, self._literals(when)))
        self._written(dest)

    def chosen(self, dest, *operands, add=False, when=''):
        """`dest (+)=` the product of `operands`, a matrix each, or a number
        that scales it: its name, or (name, number, ...) for the member of a
        family that each element chooses, by the last axes of `name`.  Such a
        number is one of `choices`, or (choice, entry) for one of several, or
        (choice, entry, member) counted from that member on; or it is the
        member's, the same for every element."""
        operands = [operand if isinstance(operand, tuple) else (operand,)
                    for operand in operands]
        operands = [(name, *((*n, ()) if len(n) == 1 else n for n in (
            number if isinstance(number, tuple) else (number,)
            for number in numbers))) for name, *numbers in operands]
        axes = [len(self._shape(name)) - len(numbers)
                for name, *numbers in operands]
        matrices, links = axes.count(2), iter(range(len(operands)))
        views, places, free = [], [], -matrices
        for (name, *numbers), kept in zip(operands, axes):
            place = []
            if kept:
                n = next(links)
                place = [-n, 1 if n == matrices - 1 else -n - 1]
            place += [free - n for n in range(len(numbers))]
            free -= len(numbers)
            places.append(place)
            self._view(name)
            lower, upper = self._box(name)
            at = [n[0] if isinstance(n[0], int) else 0 for n in numbers]
            views.append(SubTensor(
                self.tensors[name], BoundingBox(
                    [*lower[:kept]] + at,
                    [*upper[:kept]] + [n + 1 for n in at]),
                [0] * kept + [sum(number[2:]) for number in numbers],
                selectors=[None] * kept + [
                    None if isinstance(number[0], int)
                    else self._entry(*number[:2]) for number in numbers]))
        self._note(MultilinearDescr(
            self._view(dest), views, places,
            [list(range(len(p))) for p in places], add=add), when)

        def value(now, operand):
            name, *numbers = operand
            return now[name][(..., *(
                n[0] if isinstance(n[0], int)
                else int(now[n[0]][n[1]]) + sum(n[2:]) for n in numbers))]

        def compute(now):
            product = functools.reduce(
                lambda a, b: a @ b if np.ndim(a) and np.ndim(b) else a * b,
                [value(now, operand) for operand in operands])
            self._put(now, dest, product, add, None)
        self.computed.append((compute, self._literals(when)))
        self._written(dest)

    def chained(self, dest, *factors, add=False):
        """`dest (+)= A B C`: the product of the matrices `factors`, as many
        as there are, in one operation."""
        places = [[-n, -n - 1] for n in range(len(factors))]
        places[0][0], places[-1][1] = 0, 1
        self._note(MultilinearDescr(
            self._view(dest), [self._view(name) for name in factors],
            places, [[0, 1] for _ in factors], add=add), '')
        self._compute(dest, lambda now: functools.reduce(
            np.matmul, [now[name] for name in factors])
            + (now[dest] if add else 0), '')

    def scaled(self, dest, a, factor=None, at=None, add=False, rows=None,
               when=''):
        """`dest (+)= a factor[at]`: times one entry of the matrix `factor`,
        or as it is; of its first `rows` rows alone, and `dest` is zero in
        the others."""
        self.windowed(dest, a, rows=None if rows is None else (0, rows),
                      factor=None if factor is None else (factor, at),
                      add=add, when=when)

    def windowed(self, dest, a, b=None, rows=None, columns=None, inner=None,
                 factor=None, add=False, when='', to=None):
        """`dest[rows, columns] (+)= a[rows, inner] b[inner, columns]`, or
        `a[rows, columns]` alone, times the entry `factor`, (matrix, (row,
        column)): the windows (first, end), or None for what memory holds of
        `a` and `b`.  Unless it adds, `dest` is zero elsewhere.  `to`: the
        column of `dest` that the first of `columns` goes to, a slice, which
        leaves the others as they are."""
        stored = [tuple(zip(*self._box(name)))
                  for name in (a, a if b is None else b)]
        rows, columns = rows or stored[0][0], columns or stored[1][1]
        inner = columns if b is None else inner or stored[1][0]
        here = slice(*rows), slice(*columns)
        written, into = self._part(dest, rows, columns), here
        if to is not None:
            written = SubTensor(written.tensor, written.bbox,
                                [0, to - columns[0]], sliced=True)
            into = here[0], slice(to, to + columns[1] - columns[0])
        operands = [self._part(a, rows, inner)]
        if b is not None:
            operands.append(self._part(b, inner, columns))
        scaled = [] if factor is None else [self._entry(*factor)]
        self._note(MultilinearDescr(
            written, operands + scaled,
            ([[0, 1]] if b is None else [[0, -1], [-1, 1]])
            + [[] for _ in scaled],
            [[0, 1] for _ in operands] + [[] for _ in scaled], add=add), when)

        def compute(now):
            value = now[a][here[0], slice(*inner)]
            if b is not None:
                value = value @ now[b][slice(*inner), here[1]]
            if factor is not None:
                value = value * now[factor[0]][factor[1]]
            whole = (now[dest].copy() if add or to is not None
                     else np.zeros(self._shape(dest)))
            whole[into] = value + (whole[into] if add else 0)
            now[dest] = self._held(dest, whole)
        self.computed.append((compute, self._literals(when)))
        self._written(dest)

    def maximum(self, dest, a, b, when='', at=None):
        """`dest = max(a, b)`, cell by cell."""
        self._note(ElementwiseDescr(
            Operation.MAX, self._view(dest, at),
            [self._view(a, at), self._view(b, at)]), when)
        self._compute(dest, lambda now: np.maximum(now[a], now[b]), when, at)

    def largest(self, dest, a, when=''):
        """`dest[i] = max over j of a[i, j]`."""
        self.folded(dest, a, 1, MaxOperator(), when)

    def folded(self, dest, a, axis, operator, when='', add=False):
        """`dest (+)=` the fold of `a` by `operator` along `axis`, which may
        be several."""
        fold = {'max': np.max, 'min': np.min, 'mul': np.prod}[operator.irop()]
        axes = list(axis) if isinstance(axis, tuple) else [axis]
        self._note(ReductionDescr(self._view(dest), self._view(a), axes,
                                  operator, add=add), when)
        self._compute(dest, lambda now: fold(now[a], axis=axis) + (
            now[dest] if add else 0), when)

    def over_all(self, dest, a, operator, kept=(), when=''):
        """`dest = operator(dest, a)` over the elements and all axes of `a`
        but the `kept` ones."""
        fold, meet = {'add': (np.sum, np.add), 'max': (np.max, np.maximum),
                      'min': (np.min, np.minimum)}[operator.irop()]
        axes = [axis for axis in range(len(self._shape(a)))
                if axis not in kept]
        self._note(BatchReductionDescr(self._view(dest), self._view(a), axes,
                                       operator), when)
        self._compute(dest, lambda now: meet(
            now[dest], fold(now[a], axis=tuple(axes))), when)

    def cellwise(self, dest, operation, *sources, add=False):
        """`dest (+)= operation(*sources)` cell by cell, of numbers and of
        tensors: a name, whose axes are the first of `dest`, or (name, axes)
        with those of `dest` that it has."""
        sources = [(s, tuple(range(len(self._shape(s)))))
                   if isinstance(s, str) else s for s in sources]
        self._note(ElementwiseDescr(
            operation, self._view(dest),
            [self._view(s[0]) if isinstance(s, tuple) else s for s in sources],
            target=[list(s[1]) if isinstance(s, tuple) else []
                    for s in sources], add=add), '')

        def along(value, axes):
            missing = [a for a in range(len(self._shape(dest)))
                       if a not in axes]
            return np.expand_dims(value.transpose(np.argsort(axes)), missing)

        def value(now):
            given = [along(now[s[0]], s[1]) if isinstance(s, tuple) else s
                     for s in sources]
            out = np.broadcast_to(np.asarray(CELLWISE[operation](*given),
                                             dtype=float), self._shape(dest))
            return out + now[dest] if add else out.copy()
        self._compute(dest, value, '')

    def called(self, function, results, args, cells=1, when='', target=None,
               into=None, extents=None):
        """`function` for every cell: of Python here, and for the kernel one
        of that name in the namespace `law` that somebody writes in C++.
        `results` is where the number goes that it gives back, or by member
        of what it gives back where each does; `args` are names and numbers.
        What has axes behind the `cells` of a cell is a list for it, the first
        of them fastest, and `target` and `into` say which axis is which where
        that is not their order (`CallDescr`)."""
        results = ([(None, results)] if isinstance(results, str)
                   else list(results.items()))
        call = CallDescr(
            f'law::{function.__name__}', 'law.h',
            [(member, self._view(name)) for member, name in results],
            [self._view(x) if isinstance(x, str) else x for x in args], cells,
            target=target, into=into, extents=extents)
        self._note(call, when)
        self.functions[call.function.callee] = function

        def of(axes, cell):
            return tuple(cell[axis] if axis >= 0 else slice(None)
                         for axis in axes)

        def rows(axes):
            """The tensor's axes that are no cell's, as the function's."""
            return np.argsort([-axis for axis in axes if axis < 0])

        def compute(now):
            left = {name: np.zeros(self._shape(name)) for _, name in results}
            shape, axes = self._shape(results[0][1]), call.into[0]
            for cell in np.ndindex(*(shape[axes.index(axis)]
                                     for axis in range(cells))):
                given = []
                for x, axes in zip(args, call.target):
                    if isinstance(x, str):
                        x = np.asarray(now[x][of(axes, cell)], dtype=float)
                        x = ([float(v) for v in np.ravel(
                            x.transpose(rows(axes)), order='F')]
                             if x.ndim else float(x))
                    given.append(x)
                got = function(*given)
                for (member, name), axes in zip(results, call.into):
                    value = got if member is None else getattr(got, member)
                    order, here = rows(axes), of(axes, cell)
                    if len(order):
                        value = np.reshape(
                            value, np.take(left[name][here].shape, order),
                            order='F').transpose(np.argsort(order))
                    left[name][here] = value
            now.update({name: self._held(name, value)
                        for name, value in left.items()})
        self.computed.append((compute, self._literals(when)))
        for _, name in results:
            self._written(name)

    @contextlib.contextmanager
    def repeated(self, until, limit, unless=None, when=''):
        """What is stated within runs again for every cell of `until`, a
        condition by cells, until that holds or it has run `limit` times: the
        cell then stays as it is, and where `unless` holds from the start.
        `limit` is a number or one of `choices`."""
        around = self.descriptions, self.computed
        self.descriptions, self.computed = [], []
        yield
        body, trip = self.descriptions, self.computed
        self.descriptions, self.computed = around
        self._note(RepeatDescr(
            body, self._view(until),
            self._view(limit) if isinstance(limit, str) else limit,
            None if unless is None else self._view(unless)), when)

        def compute(now):
            done = (np.zeros(self._shape(until), bool) if unless is None
                    else now[unless] != 0)
            most = int(now[limit]) if isinstance(limit, str) else limit
            for trips in range(1, max(1, most) + 1):
                before = dict(now)
                for step, _ in trip:
                    step(now)
                for name, value in now.items():
                    if value is not before[name]:
                        kept = done.reshape(done.shape + (1,) * (
                            value.ndim - done.ndim))
                        now[name] = np.where(kept, before[name], value)
                done = done | (now[until] != 0)
                if done.all():
                    break
            self.trips = max(self.trips, trips)
        self.computed.append((compute, self._literals(when)))

    def decide(self, flag, a, b, when=''):
        """`flag = a > b`, of two numbers."""
        self._note(ElementwiseDescr(Operation.GT, self._view(flag),
                                    [self._view(a), self._view(b)]), when)
        self._compute(flag, lambda now: np.array(float(now[a] > now[b])),
                      when)

    def _compute(self, dest, value, when, at=None):
        def compute(now):
            rows = value(now)
            self._put(now, dest, rows if at is None else rows[_window(at)],
                      False, at)
        self.computed.append((compute, self._literals(when)))
        self._written(dest)

    def _note(self, descr, when):
        descr.condition = [self._literal(*each)
                           for each in self._literals(when)]
        self.descriptions.append(descr)

    def _literal(self, name, version, negated):
        word, bit = self.bits.get(name, (name, None))
        return GuardLiteral(self._view(word), version, negated, bit)

    def _literals(self, when):
        return [(name.lstrip('!'), self.versions[name.lstrip('!')],
                 name.startswith('!')) for name in when.split()]

    def _written(self, dest):
        if dest in self.versions:
            self.versions[dest] += 1

    def _shape(self, name):
        return self.shapes.get(name, (N, N) if name.isupper() else (N,))

    def _box(self, name):
        """What memory holds of `name`, as (lower, upper)."""
        shape = self._shape(name)
        return self.stored.get(name, ([0] * len(shape), shape))

    def _view(self, name, at=None):
        shape = self._shape(name)
        lower, upper = self._box(name)
        if name not in self.tensors:
            pattern = ({'spp': ListSPP(self.cells[name], list(shape))}
                       if name in self.cells else {})
            residence = self.residence.get(name, Residence.MEMORY)
            addressing = (Addressing.SCALAR if not shape
                          and residence is Residence.ARGUMENT
                          else Addressing.NONE
                          if name in self.constants or name in self.shared
                          else Addressing.PTR_BASED if name in self.optional
                          else Addressing.STRIDED)
            if name in self.padded and name not in self.optional:
                addressing = ElementAddressing(
                    Addressing.STRIDED, stride=self._apart(name))
            self.tensors[name] = Tensor(
                list(shape), addressing,
                BoundingBox(list(lower), list(upper)), alias=name,
                is_tmp=name in self.temporaries, **pattern,
                data=self.numbers.get(name), alignment=self.alignment,
                attrs=({'padded': self.padded[name]}
                       if name in self.padded else None),
                residence=residence,
                datatype=(Datatype.BOOL if name in self.flags
                          else Datatype.I32
                          if name in self.choices or name in self.words
                          else self.types.get(name, self.datatype)))
            self.tensors[name].optional = name in self.optional
        if at is not None:
            row, column, rows, columns = at
            return SubTensor(self.tensors[name],
                             BoundingBox([0, 0], [rows, columns]),
                             [row, column], sliced=True)
        return SubTensor(self.tensors[name],
                         BoundingBox(list(lower), list(upper)))

    def _apart(self, name):
        """The numbers from one element's `name` to the next one's."""
        lower, upper = self._box(name)
        count = int(np.prod([b - a for a, b in zip(lower, upper)]))
        unit = self.padded.get(name, 0) // self.datatype.size() or 1
        return -(-count // unit) * unit

    def _entry(self, name, at):
        """One entry of a matrix: a view over no axis."""
        return SubTensor(self._view(name).tensor, BoundingBox([], []),
                         list(at), sliced=True)

    def _part(self, name, rows, columns):
        """`name` over these rows and columns, in its own coordinates."""
        return SubTensor(self._view(name).tensor, BoundingBox(
            [rows[0], columns[0]], [rows[1], columns[1]]))

    def _first(self, name, rows):
        """`name` over its first `rows` rows, in its own coordinates."""
        box = self._view(name).bbox
        return SubTensor(self.tensors[name], BoundingBox(
            list(box.lower()), [rows, *box.upper()[1:]]))

    # -- NumPy ------------------------------------------------------------ #

    def _put(self, now, dest, value, add, at):
        if at is None:
            whole = now[dest].copy() if add else np.zeros(self._shape(dest))
            whole[tuple(slice(n) for n in value.shape)] += value
            now[dest] = self._held(dest, whole)
            return
        here, part = _window(at), np.zeros(at[2:])
        value = value[:at[2], :at[3]]
        part[tuple(slice(n) for n in value.shape)] = value
        now[dest] = now[dest].copy()
        now[dest][here] = now[dest][here] + part if add else part

    def _held(self, name, value):
        """`value` as memory holds it: zero where it holds nothing."""
        held = value if name not in self.stored and name not in self.cells \
            else np.zeros(self._shape(name))
        if name in self.stored:
            box = tuple(slice(lo, hi) for lo, hi in zip(*self.stored[name]))
            held[box] = value[box]
        for cell in self.cells.get(name, ()):
            held[cell] = value[cell]
        return held

    def expected(self, given):
        """What the operations leave of the tensors `given` in one
        element."""
        now = dict(given)
        now.update({name: np.zeros(self._shape(name))
                    for name in self.temporaries})
        for compute, literals in self.computed:
            if all(bool(now[c]) != negated for c, _, negated in literals):
                compute(now)
        return now

    # -- the kernel -------------------------------------------------------- #

    def room_behind(self, name, element):
        """What the last kernel that ran (`wrong_in`) left behind the numbers
        of an element's `name` in its room (`padded`), None where it wrote
        nothing."""
        own = name in self.optional
        buffer = self.tensors[name].name + (f'@{element}' if own else '')
        first, apart = (0 if own else element * self._apart(name),
                        self._apart(name))
        return [self.left.get((buffer, first + n)) for n in range(
            int(self.tensors[name].storage_volume()), apart)]

    def build(self, arch='sm_90', backend='cuda', **options):
        """The generator that built the kernel.  What `ir_debug` finds between
        the passes is an error."""
        generator = Generator(self.descriptions, Context(
            arch=arch, backend=backend, fp_type=self.datatype,
            options=Options(**options)))
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            generator.generate()
        found = [line for line in said.getvalue().splitlines()
                 if line.startswith('pir: ')]
        assert found == [], '\n'.join(found)
        return generator

    def wrong(self, arch='sm_90', races=None, batch=2, masked=(), blocks=1,
              **options):
        """name -> the elements of the batch in which the kernel leaves
        something else in that tensor than NumPy does; and under `shared
        memory` what it reaches there that the launch does not ask for, and
        what the device refuses of the launch.  Of `batch` elements, or as
        many as the conditions have combinations -- three times as many where
        an output may be left out, which the first of these do not, the
        second all do and the third do at random -- all but the `masked`
        ones, which are to stay as they are.  Of a tensor that all have a part
        in, `['all']`.  One block takes them, or as many as `blocks` says."""
        options.setdefault('backend',
                           'hip' if arch.startswith('gfx') else 'cuda')
        return self.wrong_in(self.build(arch, **options), races, batch,
                             masked, blocks=blocks)

    def wrong_in(self, generator, races=None, batch=2, masked=(),
                 within=1e-10, blocks=1):
        """`wrong` of a kernel that `build` has built, over `within` of the
        tensor's largest number: a kernel that splits its factors for the
        tensor cores rounds to its own type (`plan.element_group`)."""
        given = [f for f in self.flags
                 if (f in self.tensors
                     or self.bits.get(f, ('', None))[1] is not None)
                 and f not in self.temporaries]
        taken = list(itertools.product([1, 0], repeat=len(given)))
        elements = max(batch, len(taken) * (3 if self.optional else 1))
        flags = {f: [taken[e % len(taken)][k] for e in range(elements)]
                 for k, f in enumerate(given)}
        # Neighbors choose differently, and two choices not alike.
        draw = np.random.default_rng(SEED)
        flags.update({name: [int(x) for x in draw.integers(
            0, below, elements * max(1, int(np.prod(self._shape(name)))))]
            for name, below in self.choices.items() if name in self.tensors})
        flags.update({name: [int(x) for x in np.ravel(
            self.numbers[name], order='F')]
            for name in self.choices if name in self.numbers})
        absent = {name: {e for e in range(elements)
                         if (e // len(taken) == 1 or e // len(taken) > 1
                             and draw.integers(0, 2))}
                  for name in self.optional if name in self.tensors}
        for word in self.words:
            # Its other bits are whatever they are, and none where a flag
            # asks for the number as a whole and has had its elements of both.
            mine = {bit: f for f, (one, bit) in self.bits.items()
                    if one == word}
            whole = mine.pop(None, None)
            flags[word] = [_signed(sum(
                1 << bit for bit in range(32)
                if (flags[mine[bit]][e] if bit in mine
                    else (whole is None or e // len(taken) % 2)
                    and draw.integers(0, 2)))) for e in range(elements)]
            if whole is not None:
                flags[whole] = [int(number != 0) for number in flags[word]]
        lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
        text = generator.get_kernel()
        if 'sycl::queue' in text:
            text = sycl_oracle.restated(text, lanes)
        names = {name: t.name for name, t in self.tensors.items()
                 if name not in self.temporaries}
        start = kernel_eval.Slot(SEED)

        def constant(name):
            """What the caller puts into a constant's buffer."""
            tensor = self.tensors[name]
            if name in self.numbers:
                return [float(v) for v in tensor.storage_values()]
            return [0.0 if cell is None else start.read(names[name], slot)
                    for slot, cell in enumerate(_stored_cells(tensor))]
        strays = []
        memory = kernel_eval.evaluate_wave(
            text, lanes, seed=SEED, mults=mults, block=True, grid=blocks,
            elements=elements, globals_only=True, races=races, strays=strays,
            shared=kernel_eval.launch_shared(generator.get_launcher()),
            wave=generator._context.target.hw.vec_unit_length,
            starts=dict.fromkeys(names.values(), max(
                1, self.alignment // self.datatype.size())),
            nulls={names[name]: left_out
                   for name, left_out in absent.items()},
            scalars={kernel_eval.python_name(name): function
                     for name, function in self.functions.items()},
            preset={'flags0': [e not in masked for e in range(elements)],
                    **{names[f]: flags[f] for f in flags if f in names},
                    # Nothing of an operator the kernel does not take but
                    # reads from a copy in its file (`Residence.MODULE`).
                    **{names[c]: constant(c) for c in self.constants
                       if names.get(c) and c not in flags}})
        self.left = memory

        def read(name, element, behind):
            if name in self.flags and name in flags and not behind:
                return np.array(float(flags[name][element]))
            tensor, whole = self.tensors[name], np.zeros(self._shape(name))
            if name in self.numbers:
                return self._held(name, np.asarray(self.numbers[name]))
            own = name in self.optional
            first = (0 if own or name in self.constants or name in self.shared
                     else element * (self._apart(name) if name in self.padded
                                     else int(tensor.storage_volume())))
            for slot, cell in enumerate(_stored_cells(tensor)):
                if cell is None:
                    continue
                at = (names[name] + (f'@{element}' if own else ''),
                      first + slot)
                before = (flags[name][first + slot] if name in flags
                          else start.read(*at))
                whole[cell] = memory.get(at, before) if behind else before
            return whole
        strays += oracle.refused(generator)
        out = {'shared memory': [str(s) for s in strays]} if strays else {}
        for name in self.padded:
            # Past the room behind the last element's numbers.
            own = name in self.optional
            room = self._apart(name) * (1 if own else elements)
            behind = [at for at in memory
                      if at[0].split('@')[0] == names.get(name)
                      and at[1] >= room]
            if behind:
                out[f'behind {name}'] = sorted(behind)
        so_far = {name: read(name, 0, False) for name in names
                  if name in self.shared}

        def compare(name, element, want):
            largest = max(np.abs(want).max(), 1e-30)
            off = np.abs(read(name, 0 if element == 'all' else element, True)
                         - want).max()
            if not off <= within * largest:
                out.setdefault(name, []).append(element)
        for element in range(elements):
            want = {name: read(name, element, False) for name in names}
            want.update(so_far)
            want.update({f: flags[f][element] for f in self.bits
                         if f in flags})
            if element not in masked:
                want = {name: want[name] if element in absent.get(name, ())
                        else now for name, now in self.expected(want).items()}
            so_far = {name: want[name] for name in so_far}
            for name in names:
                if name not in so_far:
                    compare(name, element, want[name])
        for name, total in so_far.items():
            compare(name, 'all', total)
        return out


def _signed(word):
    """The 32-bit integer whose bits those of `word` are."""
    return word - 2 ** 32 if word >= 2 ** 31 else word


def _window(at):
    row, column, rows, columns = at
    return slice(row, row + rows), slice(column, column + columns)


def _stored_cells(tensor):
    """The cells of `tensor` in the order memory holds them, None for a
    place that holds none: a matrix path fills its own order up with zeros
    (`Tensor.storage_order`)."""
    sizes = tuple(int(n) for n in tensor.get_actual_shape())
    if not sizes:
        return [()]
    lower = [int(n) for n in tensor.bbox.lower()]
    order = tensor.storage_map()
    return [None if at < 0 else tuple(lo + int(c) for lo, c in zip(
        lower, np.unravel_index(int(at), sizes, order='F')))
        for at in (range(int(np.prod(sizes))) if order is None else order)]


def transfers(generator, tensor):
    """The copies of `tensor` into shared memory that the kernel makes."""
    from tensorforge.backend.instructions.memory.load import GlbToShrLoader

    def walk(instructions):
        for instruction in instructions:
            if (isinstance(instruction, GlbToShrLoader)
                    and instruction._tensor is tensor):
                yield instruction
            for region in instruction.regions():
                yield from walk(region)
    return [t for section in generator.built._sections
            for t in walk(section.ir)]

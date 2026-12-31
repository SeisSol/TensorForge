# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Small lists of operations, stated twice: as the generator takes them and as
NumPy computes them.

    ops = Operations(temporaries='T')
    ops.product('T', 'A', 'X')
    ops.product('X', 'B', 'T', add=True)
    assert not ops.wrong('sm_90')

`wrong` builds the list, runs the kernel on the host oracle
(`tensorforge.reference.kernel_eval`) for two elements of a batch, and says
which tensors differ from NumPy's in which elements.

A name in capitals is a matrix of `N` by `N` and one in small letters a vector
of `N`, unless `shapes` says otherwise.  Everything is one per element of the
batch.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import AddOperator, Operation
from tensorforge.generators.descriptions import (ElementwiseDescr,
                                                 MultilinearDescr,
                                                 ReductionDescr)
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

N = 8
SEED = 3
ELEMENTS = 2


class Operations:
    """`temporaries` are what the kernel keeps to itself, by blanks.  `shapes`
    gives a name another shape, and `stored` the box of it that memory holds,
    as (lower, upper): the rest is zero."""

    def __init__(self, temporaries='', shapes=None, stored=None,
                 datatype=Datatype.F64):
        self.temporaries = temporaries.split()
        self.shapes = shapes or {}
        self.stored = stored or {}
        self.datatype = datatype
        self.tensors = {}
        self.descriptions = []
        self.computed = []           # what NumPy does

    # -- the operations --------------------------------------------------- #

    def product(self, dest, a, b, add=False, at=None, of=None, permuted=()):
        """`dest[i, j] (+)= a[i, k] b[k, j]`, a vector being one column.
        `at` = (first row, first column, rows, columns) writes that slice of
        `dest` alone, and `of` reads that slice of `b` alone; `permuted`
        names operands that are transposed, as `GemmDescr` says it."""
        operands = [self._view(a), self._view(b, of)]
        places = [[0, -1], [-1, 1][:operands[1].bbox.rank()]]
        swapped = [name in permuted for name in (a, b)]
        self.descriptions.append(MultilinearDescr(
            self._view(dest, at), operands,
            [p[::-1] if s else p for p, s in zip(places, swapped)],
            [[1, 0] if s else list(range(len(p)))
             for p, s in zip(places, swapped)], add=add))

        def compute(now):
            left, right = now[a], now[b] if of is None else now[b][_window(of)]
            left, right = [x.T if s else x
                           for x, s in zip((left, right), swapped)]
            self._put(now, dest, left @ right, add, at)
        self.computed.append(compute)

    def maximum(self, dest, a, b, at=None):
        """`dest = max(a, b)`, cell by cell."""
        self.descriptions.append(ElementwiseDescr(
            Operation.MAX, self._view(dest, at),
            [self._view(a, at), self._view(b, at)]))
        self._compute(dest, lambda now: np.maximum(now[a], now[b]), at)

    def total(self, dest, a):
        """`dest[i] = sum over j of a[i, j]`."""
        self.descriptions.append(ReductionDescr(
            self._view(dest), self._view(a), [1], AddOperator()))
        self._compute(dest, lambda now: now[a].sum(axis=1))

    def _compute(self, dest, value, at=None):
        def compute(now):
            rows = value(now)
            self._put(now, dest, rows if at is None else rows[_window(at)],
                      False, at)
        self.computed.append(compute)

    def _shape(self, name):
        return self.shapes.get(name, (N, N) if name.isupper() else (N,))

    def _view(self, name, at=None):
        shape = self._shape(name)
        lower, upper = self.stored.get(name, ([0] * len(shape), shape))
        if name not in self.tensors:
            self.tensors[name] = Tensor(
                list(shape), Addressing.STRIDED,
                BoundingBox(list(lower), list(upper)), alias=name,
                is_tmp=name in self.temporaries, datatype=self.datatype)
        if at is not None:
            row, column, rows, columns = at
            return SubTensor(self.tensors[name],
                             BoundingBox([0, 0], [rows, columns]),
                             [row, column], sliced=True)
        return SubTensor(self.tensors[name],
                         BoundingBox(list(lower), list(upper)))

    # -- NumPy ------------------------------------------------------------ #

    def _put(self, now, dest, value, add, at):
        if at is None:
            whole = now[dest].copy() if add else np.zeros(self._shape(dest))
            whole[tuple(slice(n) for n in value.shape)] += value
            now[dest] = self._held(dest, whole)
            return
        here = _window(at)
        now[dest] = now[dest].copy()
        now[dest][here] = now[dest][here] + value if add else value

    def _held(self, name, value):
        """`value` as memory holds it: zero where it holds nothing."""
        if name not in self.stored:
            return value
        held = np.zeros(self._shape(name))
        box = tuple(slice(lo, hi) for lo, hi in zip(*self.stored[name]))
        held[box] = value[box]
        return held

    def expected(self, given):
        """What the operations leave of the tensors `given` in one
        element."""
        now = dict(given)
        now.update({name: np.zeros(self._shape(name))
                    for name in self.temporaries})
        for compute in self.computed:
            compute(now)
        return now

    # -- the kernel -------------------------------------------------------- #

    def build(self, arch='sm_90', backend='cuda', **options):
        generator = Generator(self.descriptions, Context(
            arch=arch, backend=backend, fp_type=self.datatype,
            options=Options(**options)))
        with contextlib.redirect_stdout(io.StringIO()):
            generator.generate()
        return generator

    def wrong(self, arch='sm_90', races=None, **options):
        """name -> the elements of the batch in which the kernel leaves
        something else in that tensor than NumPy does."""
        generator = self.build(arch, **options)
        lanes, mults = kernel_eval.launch_geometry(generator.get_launcher())
        names = {name: t.name for name, t in self.tensors.items()
                 if name not in self.temporaries}
        memory = kernel_eval.evaluate_wave(
            generator.get_kernel(), lanes, seed=SEED, mults=mults, block=True,
            elements=ELEMENTS, globals_only=True, races=races,
            preset={'flags0': [1] * ELEMENTS})
        start = kernel_eval.Slot(SEED)

        def read(name, element, behind):
            tensor, whole = self.tensors[name], np.zeros(self._shape(name))
            first = element * int(tensor.storage_volume())
            for slot, cell in enumerate(_stored_cells(tensor)):
                at = (names[name], first + slot)
                before = start.read(*at)
                whole[cell] = memory.get(at, before) if behind else before
            return whole
        out = {}
        for element in range(ELEMENTS):
            want = self.expected({name: read(name, element, False)
                                  for name in names})
            for name in names:
                largest = max(np.abs(want[name]).max(), 1e-30)
                off = np.abs(read(name, element, True) - want[name]).max()
                if not off <= 1e-10 * largest:
                    out.setdefault(name, []).append(element)
        return out


def _window(at):
    row, column, rows, columns = at
    return slice(row, row + rows), slice(column, column + columns)


def _stored_cells(tensor):
    """The cells of `tensor` in the order memory holds them."""
    sizes = tuple(int(n) for n in tensor.get_actual_shape())
    lower = [int(n) for n in tensor.bbox.lower()]
    return [tuple(lo + int(c) for lo, c in zip(
        lower, np.unravel_index(at, sizes, order='F')))
        for at in range(int(np.prod(sizes)))]

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""A function that somebody writes, called for every cell
(`plan.descriptions.CallDescr`).
"""

from itertools import product
from typing import List, Optional, Sequence, Tuple, Union

from tensorforge.backend.instructions.abstract_instruction import (
    _explicit_simd)
from tensorforge.backend.symbol import (LeadLoop, Loop, SymbolView, add_offset,
                                        write_loops)
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import work_type
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.common.operation import Function

from . import ComputeInstruction
from .elementwise import ElementwiseInstruction, ScalarLike


class CallInstruction(ComputeInstruction):
    """One call a cell: `args`, views and numbers, go in, and of what the
    function gives back each of `members` into its view of `dests`.

    The first `cells` axes of a view are the cell's; those behind them, its
    rows, go in and come out all at once.  An argument has the type of its
    tensor, a number that of the numbers with a point among them."""

    def __init__(self, context: Context, function: Function,
                 members: Sequence[Optional[str]], dests: Sequence[SymbolView],
                 args: Sequence[Union[SymbolView, int, float]], cells: int,
                 num_threads: int):
        super().__init__(context)
        if _explicit_simd(context):
            raise NotImplementedError(
                f'{function.callee}: a function of C++ that is called for a '
                f'cell, under the explicit vector, whose values are rows of '
                f'cells')
        self._function = function
        self._members = list(members)
        self._dests = list(dests)
        self._args = list(args)
        self._cells = cells
        self._num_threads = num_threads
        self._is_ready = True

        for dest in self._dests:
            self.claim_destination(dest)
        views = self._views() + self._dests
        self.check_addressable(views, 'call')
        self._lead_dim = self.shared_lead_dim(views, 'call')
        if cells and self._lead_dim >= cells:
            raise InternalError(
                f'{function.callee}: the lanes hold axis {self._lead_dim}, '
                f'and a cell has {cells}')
        for symbol in {id(view.symbol): view.symbol
                       for view in views}.values():
            symbol.add_user(self)

    def _views(self) -> List[SymbolView]:
        return [x for x in self._args if not isinstance(x, ScalarLike)]

    # -- data flow ------------------------------------------------------- #

    def defs(self):
        return tuple(dest.symbol for dest in self._dests)

    def partial_defs(self):
        return tuple(symbol for dest in self._dests
                     for symbol in self.partial_shared(dest))

    def uses(self):
        return tuple(view.symbol for view in self._views())

    def get_operands(self):
        return [view.symbol for view in self._views()]

    def get_headers(self) -> List[str]:
        return super().get_headers() + [self._function.header]

    # -- emission -------------------------------------------------------- #

    def gen_code_inner(self, writer: Writer):
        box = self._dests[0].bbox
        loops = [LeadLoop(f'k{i}', 0, box.size(i), self._num_threads, 1,
                          unroll=False) if i == self._lead_dim
                 else Loop(f'k{i}', 0, box.size(i), 1, unroll=False)
                 for i in range(self._cells)]
        write_loops(self._context, writer, loops,
                    lambda cell: self._call(writer, cell))

    def _rows(self, view: SymbolView) -> List[Tuple[int, ...]]:
        """The rows of a cell in `view`, the first axis fastest: one without
        an index where the view has none."""
        sizes = view.bbox.sizes()[self._cells:]
        return [row[::-1] for row in product(
            *(range(int(size)) for size in reversed(sizes)))]

    def _has_rows(self, view: SymbolView) -> bool:
        return view.bbox.rank() > self._cells

    def _index(self, view: SymbolView, cell, row: Tuple[int, ...]) -> List:
        return [add_offset(at, first) for at, first in zip(
            [*cell, *row], ElementwiseInstruction._origin(view))]

    def _call(self, writer: Writer, cell) -> None:
        from tensorforge.backend.pir.core import ScalarType, base_elem

        types = [base_elem(view.symbol) for view in self._views()
                 + self._dests]
        number = ScalarType(work_type(types, self._context.fp_type))
        values, rows = [], []
        for x in self._args:
            if isinstance(x, ScalarLike):
                values.append(writer.const(float(x), number))
                rows.append(0)
                continue
            for row in self._rows(x):
                value = x.symbol.load(writer, self._context, None,
                                      self._index(x, cell, row), False)
                if value is None:
                    raise InternalError(
                        f'{self._function.callee}: nothing is stored of '
                        f'{x.symbol.name} there, and a call takes a number')
                values.append(value)
            rows.append(len(self._rows(x)) if self._has_rows(x) else 0)

        places, reads, results = [], [], []
        for member, dest in zip(self._members, self._dests):
            # A boolean or an integer is held as a number of the kernel's
            # type, as what an operation compares or counts is.
            held = ScalarType(work_type([base_elem(dest.symbol)],
                                        self._context.fp_type))
            name = '' if member is None else f'.{member}'
            for at, row in enumerate(self._rows(dest)):
                places.append((dest, row))
                reads.append(name + (f'[{at}]' if self._has_rows(dest)
                                     else ''))
                results.append(held)
        given = writer.function(self._function.callee, values, rows, results,
                                reads, hint='f')
        for value, (dest, row) in zip(given, places):
            dest.symbol.store(writer, self._context, value,
                              self._index(dest, cell, row), False)

    def __str__(self):
        args = ', '.join(x.symbol.name if isinstance(x, SymbolView) else str(x)
                         for x in self._args)
        results = ', '.join(
            dest.symbol.name + ('' if member is None else f' = .{member}')
            for member, dest in zip(self._members, self._dests))
        return f'{results} of {self._function.callee}({args})'

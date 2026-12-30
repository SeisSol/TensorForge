# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the lanes of the slot form take by rows ahead of their columns, or
behind them (`element_group.RowPart`): the warp's elements' rows of a face
spread over its lanes, each lane its row computed from the element's tensors
(`_LaneRow`) and left in the warp's shared memory, where the lanes of the
quantities read their column of it (`_Areas`) -- or computed from what those
left there, and stored."""

from __future__ import annotations

from typing import Dict, List, NamedTuple

from tensorforge.backend.instructions.compute.multi_element.access import (
    _element_pointer, _entry, _index, _scalar)
from tensorforge.backend.pir.core import (BOOL, INDEX, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan.element_group import RowEntry, RowFactor, RowNumbers


class _Number(NamedTuple):
    """A value the lane has, and whether it is of its row -- or of its
    element's alone, the same for every row of it."""

    value: object
    rowwise: bool


class _LaneRow:
    """What a lane computes of one row of one of the warp's elements: the
    values of the plan's numbers (`element_group.RowNumbers`), each once."""

    def __init__(self, trip, part, element, row, first, writes=None):
        self.trip, self.part = trip, part
        #: Whether the row is the lane's to write into the element's tensors:
        #: only then does it read what those hold, which another lane writes.
        self.writes = writes
        #: The element, one of the warp's, and the row: a lane's own; and the
        #: first of the lanes that hold the element's quantities.
        self.element, self.first = element, first
        self.rows: Dict[tuple, object] = {(): row}
        self.entries: Dict[tuple, object] = {}
        self.given = {id(tensor): standing for tensor, standing in part.given}
        self.places: Dict[int, object] = {}
        self.values: Dict[int, _Number] = {}
        self.pointers: Dict[int, object] = {}
        self.asked: Dict[int, object] = {}
        self.wide: Dict[tuple, object] = {}
        self.factors: Dict[tuple, object] = {}

    def value(self, number) -> _Number:
        """The value of a `RowEntry`, a `RowFactor` or a `RowSum`."""
        if isinstance(number, RowFactor):
            return _Number(self.factor(number.way), True)
        if id(number) not in self.values:
            if isinstance(number, RowEntry):
                made = self.loaded(number.tensor, number.index)
            else:
                made = None
                for term in number.terms:
                    made = self.added(made, [
                        x if isinstance(x, float) else self.value(x)
                        for x in term])
            self.values[id(number)] = made
        return self.values[id(number)]

    def row(self, way: tuple):
        """The row at the end of `way`: the one before it, or the one its
        constant takes for that."""
        if way not in self.rows:
            taken = self.part.taken[way[-1]]
            self.rows[way] = (
                self.row(way[:-1]) if taken.plain() else
                self.listed(taken.rows, Datatype.I32, self.entry(way), INDEX,
                            'r'))
        return self.rows[way]

    def entry(self, way: tuple):
        """Where the lists of the constant at the end of `way` (`Taken`) have
        what it takes for the row before it: at that row, and of a constant
        that each element chooses behind those of the members ahead of the
        element's."""
        taken, before = self.part.taken[way[-1]], self.row(way[:-1])
        if taken.chosen is None:
            return before
        if way not in self.entries:
            from tensorforge.backend.instructions.ptr_manip import member_of
            b = self.trip.builder
            self.entries[way] = b.op('add', INDEX, b.op(
                'mul', INDEX, member_of(b, self.trip.context, taken.chosen,
                                        self.element), taken.each, hint='r'),
                before, hint='r')
        return self.entries[way]

    def factor(self, way: tuple):
        """What the constant at the end of `way` multiplies the row it takes
        by: by a bit of a row where every one is one or minus one."""
        key = 'factor', way
        if key not in self.factors:
            b, fp = self.trip.builder, self.trip.fp
            factors, row = self.part.taken[way[-1]].factors, self.entry(way)
            if len(factors) <= 32 and set(factors) <= {1.0, -1.0}:
                bits = sum(1 << r for r, x in enumerate(factors) if x < 0)
                odd = b.rawexpr(f'((0x{bits:x}u >> {{0}}) & 1u) != 0u', row,
                                type_=BOOL, pure=True, movable=True,
                                hint='in')
                self.factors[key] = b.op(
                    'select', fp, odd, b.const(-1.0, fp), b.const(1.0, fp),
                    hint='c')
            else:
                self.factors[key] = self.listed(
                    factors, self.trip.section.dtype, row, fp, 'c')
        return self.factors[key]

    def listed(self, numbers, dtype, at, type_, hint):
        """The number `at` of `numbers`, from a table of the generated
        file."""
        from tensorforge.plan.tables import module_table_name
        trip = self.trip
        name = module_table_name('mes', dtype, numbers)
        trip.int_tables[name] = (dtype, numbers)
        trip.context.module_tables[name] = numbers
        return trip.builder.rawexpr(f'{name}[{{0}}]', at, type_=type_,
                                    pure=True, movable=True, hint=hint)

    def loaded(self, tensor, index: tuple) -> _Number:
        """An entry of a tensor of the element's, from its memory: at the
        lane's row where the index has one, one behind the other with the
        rows of its neighbors, else as wide as the access is one
        (`_LaneTrip.tile`) -- what all rows of the element read.  A factor
        that the kernel is handed is the same for every element."""
        b, trip, fp = self.trip.builder, self.trip, self.trip.fp
        if id(tensor) in self.given:
            return _Number(b.load(
                trip.areas.memory(trip), self.place(
                    self.given[id(tensor)], index[1], self.row(index[0])),
                type_=fp, uniform=Uniformity.LANE, hint='e'), True)
        if tensor.addressing.kind is Addressing.SCALAR:
            return _Number(_scalar(trip, SubTensor(tensor)), False)
        source = self.pointer(tensor)
        if index and isinstance(index[0], tuple):
            held = {} if not self.written(tensor) else {
                'predicate': self.stores(tensor), 'other': 0.0}
            return _Number(b.load(
                source, self.address(tensor, index[1], self.row(index[0])),
                type_=fp, uniform=Uniformity.LANE, hint='e', **held), True)
        first, width, claim = (index[0], 1, None)
        if index and tensor.is_dense():
            first, width, claim = trip.tile(tensor, index[0])
        key = id(tensor), first, width, index[1:]
        if key not in self.wide:
            self.wide[key] = b.load(
                source, _entry(tensor, (first, *index[1:])),
                type_=ScalarType(trip.section.dtype, width) if width > 1
                else fp, align=claim, uniform=Uniformity.LANE, hint='e')
        value = self.wide[key]
        return _Number(b.extract(value, index[0] - first, hint='e')
                       if width > 1 else value, False)

    def place(self, tensor, column, row):
        """Where `row` of the element's `column` of `tensor`, which the lanes
        of the quantities write or read by columns, lies in the warp's shared
        memory."""
        b, area = self.trip.builder, self.trip.areas.areas[id(tensor)]
        key = area.pitch, id(row)
        if key not in self.places:
            self.places[key] = b.op('add', INDEX, b.op(
                'mul', INDEX, self.first, area.pitch, hint='c'), row,
                hint='a')
        return _index(b, 'add', self.places[key],
                      area.place + (column - area.first) * area.pitch, 'a')

    def address(self, tensor, column, row):
        """Where `row` of `column` lies behind the element's pointer to
        `tensor`."""
        low = int(tensor.bbox.lower()[0])
        return _index(self.trip.builder, 'add', row,
                      _entry(tensor, (low, column)) - low, 'a')

    def stores(self, tensor):
        """Whether the lane stores its row of `tensor`, and reads what that
        holds: where the element has a place for it, if it may leave it out
        (`Tensor.optional`)."""
        if not tensor.optional:
            return self.writes
        if id(tensor) not in self.asked:
            from tensorforge.backend.instructions.ptr_manip import is_place
            b = self.trip.builder
            self.asked[id(tensor)] = b.op(
                'and', BOOL, self.writes, is_place(b, self.pointer(tensor)),
                hint='in')
        return self.asked[id(tensor)]

    def written(self, tensor) -> bool:
        return any(tensor is t for t in self.part.results)

    def pointer(self, tensor):
        """The lane's element's pointer to `tensor`."""
        if id(tensor) not in self.pointers:
            trip = self.trip
            writes = self.written(tensor)
            self.pointers[id(tensor)] = _element_pointer(
                trip.builder, trip.context, trip.symbols[id(tensor)],
                self.element, trip.section.dtype, writes=writes,
                hinted=not writes)
        return self.pointers[id(tensor)]

    def added(self, total, factors: List[object]):
        """`total` and the product of `factors`: those the description has
        and the element's own multiplied first, once for every sum that
        takes them together."""
        b, fp = self.trip.builder, self.trip.fp
        scale = 1.0
        for x in factors:
            if isinstance(x, float):
                scale *= x
        values = [x for x in factors if not isinstance(x, float)]
        if not values:
            if total is None or isinstance(total, float):
                return (total or 0.0) + scale
            return _Number(b.op('add', fp, total.value, b.const(scale, fp),
                                hint='t'), total.rowwise)
        values.sort(key=lambda x: x.rowwise)
        *others, last = values
        x, other = last.value, self.product(scale, others)
        rowwise = last.rowwise
        if isinstance(total, float):
            total = _Number(b.const(total, fp), False)
        if total is None:
            if not isinstance(other, float):
                x = b.op('mul', fp, x, other, hint='t')
            elif other < 0:
                x = b.op('neg', fp, x, hint='t')
            return _Number(x, rowwise)
        rowwise = rowwise or total.rowwise
        if isinstance(other, float):
            return _Number(b.op('add' if other > 0 else 'sub', fp,
                                total.value, x, hint='t'), rowwise)
        return _Number(b.op('fma', fp, x, other, total.value, hint='t',
                            attrs=self.trip.fma_attrs), rowwise)

    def product(self, scale: float, values: List[_Number]):
        """`scale` times `values`, computed once: a float where that is one
        or minus one and there are no `values`, else a value."""
        b, fp = self.trip.builder, self.trip.fp
        if not values:
            return scale if scale in (1.0, -1.0) else b.const(scale, fp)
        key = scale, tuple(sorted(id(x.value) for x in values))
        if key not in self.factors:
            out = values[0].value
            for x in values[1:]:
                out = b.op('mul', fp, out, x.value, hint='c')
            if scale == -1.0:
                out = b.op('neg', fp, out, hint='c')
            elif scale != 1.0:
                out = b.op('mul', fp, out, b.const(scale, fp), hint='c')
            self.factors[key] = out
        return self.factors[key]


def _by_rows(trip, part) -> None:
    """The operations of `part` ahead of the lanes' columns, or behind them:
    the rows of the warp's elements one behind the other over its lanes, as
    many at a time as it has -- of 21 rows and three elements two times 32, a
    lane without one --, every face of the row computed and put into its place
    in shared memory, the row of each column (`_Areas.column`), or into the
    element's.

    The warp meets ahead of that, since its lanes read what lies there on the
    last trip, or have written what these read, and behind it.  A row of an
    element that is masked, or past the batch's last, is computed from the
    group's first: its columns' lanes write nothing, and no more does its
    own."""
    if part is None:
        return
    from tensorforge.backend.instructions.batch_loop import (BatchLoop,
                                                             GROUP_KEY,
                                                             MASK_KEY)
    from tensorforge.backend.pir.core import SIZE
    b, fp = trip.builder, trip.fp
    bound = BatchLoop.indices_in(b)
    if not bound or GROUP_KEY not in bound:
        raise InternalError('rows of a group\'s elements outside the lanes\' '
                            'loop')
    group, numbers = bound[GROUP_KEY], RowNumbers(part)
    lanes, elements = trip.mapping.width, trip.mapping.elements
    columns, rows = trip.mapping.lanes, part.rows
    buffer = trip.areas.memory(trip)
    b.barrier(Participants.WAVE)
    for start in range(0, elements * rows, lanes):
        at, inside = _index(b, 'add', trip.lane, start, 'n'), None
        if start + lanes > elements * rows:
            inside = b.op('lt', BOOL, at, elements * rows, hint='in')
            at = b.op('min', INDEX, at, elements * rows - 1, hint='n')
        mine = b.op('div', INDEX, at, rows, hint='e')
        row = b.op('sub', INDEX, at, b.op('mul', INDEX, mine, rows, hint='r'),
                   hint='r')
        element = b.op('add', SIZE, group, mine, hint='e')
        active = writes = bound[MASK_KEY](b, element)
        if part.results and inside is not None:
            writes = b.op('and', BOOL, inside, active, hint='in')
        lane = _LaneRow(trip, part, b.op('select', SIZE, active, element,
                                         group, hint='e'), row,
                        b.op('mul', INDEX, mine, columns, hint='c'), writes)

        def value(number):
            return (b.const(number or 0.0, fp)
                    if number is None or isinstance(number, float)
                    else lane.value(number).value)
        for tensor, standing in part.handed:
            first = trip.areas.areas[id(standing)].first
            for q in range(first, first + columns):
                b.store(buffer, value(numbers.of(tensor, ((), q))),
                        lane.place(standing, q, row), predicate=inside)
        for tensor in part.results:
            stores = lane.stores(tensor)
            for q in range(int(tensor.bbox.lower()[1]),
                           int(tensor.bbox.upper()[1])):
                number = numbers.result(tensor, q)
                if number is not None:
                    b.store(lane.pointer(tensor), value(number),
                            lane.address(tensor, q, row), predicate=stores)
    b.barrier(Participants.WAVE)

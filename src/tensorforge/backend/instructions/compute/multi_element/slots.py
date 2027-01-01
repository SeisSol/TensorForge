# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The slot form (`element_group.SlotMapping`): a lane one column of its
element, a mixing product's other columns brought by shuffles (`_SlotTrip`,
`_slot_column`); what it carries from one pass to the next in registers
(`_Carried`) and in shared memory (`_Areas`)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
from typing import Dict, Optional, Set

from tensorforge.backend.instructions.compute.multi_element.access import (
    WORD, _address, _as_word, _bound, _index, _of_word, _sparse_read)
from tensorforge.backend.instructions.compute.multi_element.lanes import (
    _LaneTrip, _lane, _scaled, _write)
from tensorforge.backend.instructions.compute.multi_element.rowpart import (
    _by_rows)
from tensorforge.backend.instructions.compute.multi_element.turns import (
    _Turns)
from tensorforge.backend.instructions.ptr_manip import GetChosenPtr
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import (Addressing, Datatype,
                                            GeneralLexicon)
from tensorforge.common.operation import Operation
from tensorforge.common.exceptions import InternalError


class _SlotTrip(_LaneTrip):
    """A trip of the lanes form's slot form (`element_group.Lanes.mapping`,
    `Options.multi_element_fma` `slots`): a lane holds one column of its
    element -- the output's, and the same quantity of the operands its
    products mix -- and a mixing product's other columns come from the
    lanes holding them, by the shuffles planned at generation
    (`element_group.Exchange`, the `shfl` relayout over the lead's warp,
    `SlotMapping.width`): at each row of the
    mixed operand, the lane's own entry, read from its element's memory,
    and each shuffle of it from the lane the plan's table names.

    A term's coefficient is the lane's own: its element's small operand at
    (the quantity the term brings, the lane's column), read where the
    operand is stored -- a dense box, or the cells SeisSol's GPU layout
    keeps (`_sparse_read`) -- once a trip, held across the rows, and zero
    where the lane receives nothing.  So the small operand reaches the
    kernel as SeisSol stores it.  The rest is the lanes form's walk
    (`_LaneTrip`): the operators' nonzeros as literals, the column's rows
    sixteen bytes at a time, the output written back under the lane's
    mask.  An operand's column that need not start on sixteen bytes is read
    by the accesses that cover it, where it is long enough (`covered`).

    What the lanes of a chained section's phase hold of the phases before is
    in `carried` (`_slot_chained`), and what they know of the conditions its
    passes run under in `votes` (`asked`)."""

    #: What holds values of a pass, or of several: those made under a
    #: condition are gone behind it (`under`).
    HELD = ('small', 'sources', 'kept', 'columns', 'holding', 'narrow',
            'here', 'times', 'tiles', 'covers', 'whole_tiles', 'lent',
            'anchor', 'last')

    def __init__(self, builder, context, group, symbols, carried=None,
                 votes=None):
        super().__init__(builder, context, group, symbols)
        from tensorforge.plan import element_group
        plan = group.lanes
        self.condition = element_group.condition
        self.carried = carried
        self.mapping, self.exchange = plan.mapping, plan.exchange
        self.slot_terms = element_group.slot_terms
        self.slot_leaves = element_group.slot_leaves
        self.widths = element_group.slot_widths(self.section, context)
        self.width = self.widths[0]
        #: Whether a tile assigned in part is stored by halves
        #: (`element_group.slot_halves`).
        self.halves = element_group.slot_halves(context)
        #: From how many rows on a column is read by the accesses that cover
        #: it (`element_group.slot_cover`), 0 for none, and the tensors that
        #: are not: those the section writes, which such a read is in no
        #: order with (`Lexic.covering`).
        self.least = element_group.slot_cover(context)
        self.written = {id(step.dest) for step in self.section.steps}
        self.writes = self.widths + tuple(
            n for n in (4, 2) if self.halves and n < self.widths[-1])
        b = builder
        #: The lane, its quantity in its element and its element's first
        #: lane; the output's first column, and the one the lane holds.
        self.lane = b.thread_id('x')
        self.quantity = b.op('rem', INDEX, self.lane, self.mapping.lanes,
                             hint='q')
        self.first = b.op('sub', INDEX, self.lane, self.quantity, hint='f')
        self.origin = (self.cones.cols[0] if plan.first is None
                       else plan.first)
        self.column = _index(b, 'add', self.quantity, self.origin, 'p')
        if plan.first is not None:
            # The output has some of the lanes' columns: the others compute
            # what no element takes.
            self.across = plan.first, plan.first + self.mapping.lanes
            for op, edge, end in zip(('ge', 'lt'), self.cones.cols,
                                     (self.across[0], self.across[1])):
                if edge != end:
                    here = b.op(op, BOOL, self.column, edge, hint='in')
                    self.inside = here if self.inside is None else b.op(
                        'and', BOOL, self.inside, here, hint='in')
        #: By `id`, how many columns further on than the lanes' the output
        #: lies that the section's steps write (`element_group.Product.
        #: shift`): of a chained section the whole one's (`_slot_chained`).
        self.moved: Dict[int, int] = {}
        #: Of each condition what the lanes know: that it holds for their
        #: element (`asked`), and that it does for one of the warp's
        #: (`some`).
        self.votes = {} if votes is None else votes
        #: The pointers a pass under a condition reads through where an
        #: element may have none (`base`); whether the lane reads for itself
        #: alone (`alone`); and the tensors that every element has.
        self.lent: Dict[object, object] = {}
        self.single = False
        self.common: Optional[Set[int]] = None
        #: Where the pass works its rows a few at a time (`_parts`): the rows
        #: it reads of the lane's columns, by tensor, and the tiles read of
        #: them, held for the parts behind; None elsewhere.
        self.whole: Optional[Dict[int, Set[int]]] = None
        self.whole_tiles: Dict[tuple, object] = {}
        #: Of each pass to come whether it reads again what one ahead of it
        #: has read (`element_group.read_again`): a fence goes ahead of it;
        #: and the outputs whose elements it closes (`close`).
        self.again, self.tails = iter(()), iter(())
        #: Which member of a family each lane's element is at, where the pass
        #: is there for all of them (`_each_in_turn`), or None.
        self.turns = None
        #: In a loop over a series (`_in_series`): the rows that the trip has
        #: in registers of what it reads, `(tensor, {row: value})`; and what
        #: it has computed of the pass's output, by row.  None elsewhere.
        self.order = None
        self.formed: Optional[Dict[int, object]] = None
        #: Each shuffle's source lane, read from its table (`source`).
        self.sources: Dict[int, object] = {}
        #: Each mixing product's terms (`element_group.slot_terms`).
        self.terms: Dict[int, list] = {}
        #: Every FMA a statement where it is computed, the column's
        #: accumulations among them: a row's, right behind its shuffles and
        #: sums, as the lanes prototype wrote them.  Inlined into one
        #: expression at the write, the sums of every row stayed live to the
        #: end -- 229 registers at o4 in F64 on sm_90a, where the prototype
        #: takes 148.
        self.fma_attrs = tuple(dict(self.fma_attrs, no_inline=True).items())

    def placed(self, tensor, col):
        """As `_LaneTrip.placed`."""
        if id(tensor) not in self.moved:
            return col
        key = ('placed', id(tensor))
        if key not in self.narrow:
            self.narrow[key] = _index(self.builder, 'add', col,
                                      self.moved[id(tensor)], 'p')
        return self.narrow[key]

    def flag(self, flag):
        """The number that `flag` asks (`element_group.Flag`), read once a
        trip."""
        key = 'flag', id(flag.view.tensor), flag.bit is not None
        if key not in self.votes:
            self.votes[key] = _flag(self, flag)
        return self.votes[key]

    def hear(self, section) -> None:
        """Every such number of `section` read at the head of its trip, all at
        once, and a fence behind them.  A pass that reads its own waits for
        memory ahead of what it does, and the next one behind it; and ptxas
        moves a read down to what takes it first, but not across a fence."""
        from tensorforge.backend.pir.engines import FenceKind
        for product in section.products:
            for flag in product.when:
                self.flag(flag)
        if section.flags and self.context.target.backend == 'cuda':
            self.builder.fence(FenceKind.SCHEDULE)

    def asked(self, when):
        """Whether `when`, the condition of a pass, holds for the lane's
        element, its mask included."""
        key = self.condition(when)
        if key not in self.votes:
            from tensorforge.backend.instructions.control.conditional import (
                together)
            mask = [] if self.mask is None else [(self.mask, False, None)]
            self.votes[key] = together(self.builder, (*mask, *(
                (self.flag(flag), flag.negated, flag.bit) for flag in when)))
        return self.votes[key]

    def some(self, when):
        """Whether `when` holds for one of the warp's elements."""
        key = 'some', self.condition(when)
        if key not in self.votes:
            self.votes[key] = self.any(self.asked(when))
        return self.votes[key]

    def any(self, live):
        """Whether `live` holds in one of the warp's lanes."""
        return self.builder.all_reduce(
            self.context.target.lexic.reduction(
                '{0}', Operation.OR, Datatype.BOOL, self.mapping.width),
            live, type_=BOOL, hint='some')

    @contextlib.contextmanager
    def apart(self):
        """The values read and computed in it are not there behind it
        (`HELD`)."""
        held = {name: getattr(self, name) for name in self.HELD}
        for name, value in held.items():
            if isinstance(value, dict):
                setattr(self, name, {
                    key: dict(each) if isinstance(each, dict) else each
                    for key, each in value.items()})
        yield
        for name, value in held.items():
            setattr(self, name, value)

    @contextlib.contextmanager
    def region(self, runs):
        """What is written in it runs where `runs`, `apart`."""
        with self.apart(), self.builder.if_(runs):
            yield

    @contextlib.contextmanager
    def under(self, when, single=False):
        """What is written in it is for the elements that `when` holds for:
        it runs where that is one of the warp's -- or, `single`, wherever it
        says that the lane does something for itself (`alone`) --, and stores
        for those.  In a loop over a family's members one of the warp's is at
        one of them anyway."""
        if not when:
            yield
            return
        self.live = self.asked(when)
        if single or self.turns is not None:
            yield
        else:
            if self.areas is not None:
                # Declared for the passes behind this one as well.
                self.areas.memory(self)
                used = set(self.areas.used)
            with self.region(self.some(when)):
                yield
            if self.areas is not None:
                # Where none ran, the warp has not met in it.
                self.areas.used |= used
        self.live = None

    @contextlib.contextmanager
    def alone(self, tensor):
        """What is written in it the lane does where it stores to `tensor`,
        and there alone: no lane meets another."""
        with self.region(self.stores(tensor)):
            self.single = True
            yield
        self.single = False

    def base(self, tensor):
        """As `_LaneTrip.base`.  An element that a pass does not run for need
        not have what the pass alone reads: its lanes read that of one it
        does run for, which nothing takes from them."""
        own = super().base(tensor)
        if (self.live is None or self.single or self.common is None
                or id(tensor) in self.common
                or not tensor.addressing.kind.by_pointer()):
            return own
        if id(tensor) not in self.lent:
            b, key = self.builder, 'lender'
            if key not in self.lent:
                self.lent[key] = b.all_reduce(
                    self.context.target.lexic.reduction(
                        '{0}', Operation.MAX, Datatype.I32,
                        self.mapping.width),
                    b.op('select', INDEX, self.live, self.lane, 0, hint='n'),
                    type_=INDEX, hint='n')
            word = b.rawexpr('reinterpret_cast<int64_t>({0})', own,
                             type_=WORD, hint='p', pure=True, movable=True)
            other = b.relayout('shfl', {'width': self.mapping.width}, word,
                               self.lent[key], type_=WORD, hint='p')
            self.lent[id(tensor)] = _of_word(
                self, tensor, b.op('select', WORD, self.live, word, other,
                                   hint='p'), hinted=True)
        return self.lent[id(tensor)]

    def there(self, tensor):
        """As `_LaneTrip.there`: of what the section writes a lane whose
        column it has not reads nothing.  The one it would read is another
        lane's, which may be writing it.  Nor does one whose element has no
        place for it (`Tensor.optional`)."""
        span = self.span(tensor) if id(tensor) in self.written else None
        inside = None if span is None else self.narrow.get(
            ('in', *span, self.slot))
        if not tensor.optional:
            return inside
        from tensorforge.backend.instructions.ptr_manip import has_place
        place = has_place(self.builder, self.symbols[id(tensor)])
        return place if inside is None else self.builder.op(
            'and', BOOL, inside, place, hint='in')

    def own(self, tensor, row, col):
        """As `_LaneTrip.own`, or the value the lane holds (`_Carried`, and
        in a loop over a series `order`)."""
        if tensor.is_tmp:
            return super().own(tensor, row, col)
        if (self.order is not None and tensor is self.order[0]
                and row in self.order[1]):
            return self.order[1][row]
        if self.turns is not None and self.turns.has(tensor):
            return self.turns.take(self, tensor, row)
        if id(tensor) in self.moved:
            return super().own(tensor, row, col)
        col = self.narrowed(tensor, col)
        value = None if self.carried is None else self.carried.get(tensor,
                                                                   row)
        if value is not None:
            return value
        from tensorforge.plan.element_group import unread
        if unread(tensor) and (self.areas is None
                               or not self.areas.holds(tensor)):
            raise InternalError(f'the slot form reads row {row} of '
                                f'{tensor.alias}, which nothing stores, no '
                                f'register holds and no shared memory')
        if (self.whole is None or col is not self.column
                or row not in self.whole.get(id(tensor), ())):
            value = self.read(tensor, row, col)
        else:
            tiles, reading = self.tiles, self.reading
            self.tiles, self.reading = self.whole_tiles, self.whole[id(
                tensor)]
            value = self.read(tensor, row, col)
            self.tiles, self.reading = tiles, reading
        if self.carried is not None:
            self.carried.put(tensor, row, value)
        return value

    def read(self, tensor, row, col):
        """As `_LaneTrip.own`, or out of the output's place in shared memory
        (`_Areas`)."""
        if self.areas is not None and self.areas.holds(tensor):
            return self.areas.get(self, tensor, row)
        return super().own(tensor, row, col)

    def covered(self, tensor, row, col):
        """The entry at `row` of the lane's column of an operand whose columns
        start at any number of an access of sixteen bytes, for all the layout
        says -- a face's trace, 21 numbers a column at o6, one column behind
        the other and one face behind the other: out of the accesses that
        cover the column, moved by where the column starts in the first, a
        select for each bit of that.  The last of them is the one that holds
        the column's last number: for a lane whose column ends ahead of it
        the one ahead once more, so that each holds a number of the column.
        None where the column is read a number at a time
        (`element_group.slot_cover`)."""
        height = int(tensor.bbox.sizes()[0])
        if (not 0 < self.least <= height
                or not any(col is c
                           for c in (self.column, *self.narrow.values()))
                or id(tensor) in self.written
                or getattr(tensor, 'row_blocks', None) is not None):
            return None
        b, dtype = self.builder, self.section.dtype
        width = 16 // dtype.size()
        # The numbers every column's start is a multiple of; the bits of the
        # place it starts at.
        grain = min(height & -height, self.symbols[
            id(tensor)].start_align_bytes() // dtype.size())
        bits = [n for n in (1, 2) if grain <= n < width]
        lexic = self.context.target.lexic
        if not bits or lexic.covering('', dtype, width, 0) is None:
            return None
        memory = self.base(tensor)
        lower = int(tensor.bbox.lower()[0])
        key = (id(tensor), 'start')
        if key not in self.covers:
            start = _address(b, tensor, lower, col)
            place = b.rawexpr(lexic.place_in_access('&{0}[{1}]', width),
                              memory, start, type_=INDEX, pure=True,
                              movable=True, hint='s')
            self.covers[key] = start, [
                b.op('ne', BOOL, b.op('bitand', INDEX, place, n, hint='s'), 0,
                     hint='o') for n in bits]
        start, moved = self.covers[key]

        def access(j):
            key = (id(tensor), 'access', j)
            if key not in self.covers:
                at = start
                if j * width >= height:
                    at, j = _index(b, 'add', start, height - 1, 'a'), 0
                self.covers[key] = b.rawexpr(
                    lexic.covering('&{0}[{1}]', dtype, width, j), memory, at,
                    type_=ScalarType(dtype, width), pure=True, movable=True,
                    hint='e')
            return self.covers[key]

        def entry(i, n):
            """The number `i` behind the start of the first access, moved by
            the bits from the `n`th on."""
            if n == len(bits):
                return b.extract(access(i // width), i % width, hint='e')
            key = (id(tensor), i, n)
            if key not in self.covers:
                self.covers[key] = b.op(
                    'select', self.fp, moved[n], entry(i + bits[n], n + 1),
                    entry(i, n + 1), hint='e')
            return self.covers[key]
        return entry(row - lower, 0)

    def ask(self, section, plans) -> None:
        """The sectors of the lanes' columns L2 is asked for at the head of a
        trip of `section` (`element_group.slot_asks`)."""
        from tensorforge.plan.element_group import slot_asks
        b = self.builder
        for ask in slot_asks(
                section, plans, self.context,
                lambda t: self.symbols[id(t)].start_align_bytes(),
                () if self.areas is None else self.areas.all):
            col = _index(b, 'add', self.quantity, ask.first, 'p')
            b.prefetch(_bound(b, self.symbols[id(ask.tensor)]),
                       _address(b, ask.tensor, ask.row, col), level='l2',
                       predicate=self.stores(ask.tensor))

    def close(self) -> None:
        """Behind a pass zeros behind the last number of each element of the
        outputs it is the last to write (`element_group.slot_tails`): by the
        lane that holds the last column."""
        b, dtype = self.builder, self.section.dtype
        for tensor, count in next(self.tails, ()):
            symbol = self.symbols[id(tensor)]
            last = b.op('eq', BOOL, self.placed(tensor, self.column),
                        int(tensor.bbox.upper()[1]) - 1, hint='in')
            live = self.stores(tensor)
            widest = min(self.width,
                         symbol.start_align_bytes() // dtype.size())
            with b.if_(last if live is None else b.op(
                    'and', BOOL, live, last, hint='in')):
                for at, width in _pieces(int(tensor.storage_volume()), count,
                                         widest):
                    b.store(_bound(b, symbol), _zeros(b, dtype, width), at,
                            align=width * dtype.size() if width > 1 else None)

    def advance(self) -> None:
        """The end of a pass (`element_group.slot_passes`)."""
        if self.carried is not None:
            self.carried.advance()
        if self.areas is not None:
            self.areas.advance(self)

    def reread(self) -> None:
        """A fence of the schedule ahead of a pass that reads what an earlier
        one has read or written.  ptxas takes two reads of one place for one,
        however far apart they are, and holds the first in registers to the
        second -- the element's degrees of freedom, which a predictor's first
        pass reads and its last adds to -- but not across a fence."""
        from tensorforge.backend.pir.engines import FenceKind
        if self.context.target.backend == 'cuda':
            self.builder.fence(FenceKind.SCHEDULE)

    def source(self, shuffle: int):
        """The lane shuffle `shuffle` reads for this one: under broadcasts
        the element's first lane plus the quantity it brings
        (`element_group.Exchange.broadcast`), else its entry of the
        shuffle's table, a table of the generated file (`int_tables`)."""
        if shuffle not in self.sources and self.exchange.broadcast:
            self.sources[shuffle] = _index(self.builder, 'add', self.first,
                                           shuffle, 'src')
        if shuffle not in self.sources:
            from tensorforge.plan.tables import module_table_name
            numbers = tuple(int(n) for n in self.exchange.sources[shuffle])
            name = module_table_name('mes', Datatype.I32, numbers)
            self.int_tables[name] = (Datatype.I32, numbers)
            self.context.module_tables[name] = numbers
            self.sources[shuffle] = self.builder.rawexpr(
                f'{name}[{{0}}]', self.lane, type_=INDEX, pure=True,
                movable=True, hint='src')
        return self.sources[shuffle]

    def brought(self, tensor, row: int, term: int):
        """`tensor`'s entry at `row` in the column `term` brings: the lane's
        own (-1), or shuffle `term`'s from its source lane."""
        key = ('brought', id(tensor), row, term)
        if key not in self.here:
            if term < 0:
                self.here[key] = self.own(tensor, row, self.column)
            else:
                self.here[key] = self.builder.relayout(
                    'shfl', {'width': self.mapping.width},
                    self.brought(tensor, row, -1), self.source(term),
                    type_=self.fp, hint='r')
        return self.here[key]

    def coefficient(self, product, term: int):
        """The lane's coefficient of `term` in `product`: its element's small
        operand at the quantity the term brings and the lane's column; zero
        where a shuffle brings the lane nothing (`Exchange.received`), or a
        column that the product leaves out (`element_group.slot_leaves`).
        Under broadcasts the quantity is the term's, the same in every lane:
        the row a number, the read at an offset of the column's."""
        small = product.second.tensor
        key = ('coefficient', id(small), term, product.depth)
        if key not in self.small:
            b, fp = self.builder, self.fp
            valid = None
            if term < 0:
                row = self.column
            elif self.exchange.broadcast:
                row = term + self.origin
            else:
                source = self.source(term)
                got = b.op('sub', INDEX, source, self.first, hint='g')
                row = _index(b, 'add', got, self.origin, 'g')
                if not self.exchange.full(term, self.mapping):
                    valid = b.op('ne', BOOL, source, self.lane, hint='v')
            if self.slot_leaves(self.group.lanes, product, self.origin,
                                term):
                summed = b.op('lt', BOOL, row, product.depth[1], hint='v')
                row = b.op('select', INDEX, summed, row, self.origin,
                           hint='g')
                valid = summed if valid is None else b.op(
                    'and', BOOL, valid, summed, hint='v')
            index = self.anchored(_address(b, small, row, self.narrowed(
                small, self.column)))
            memory = self.base(small)
            if small.is_dense():
                value = b.load(memory, index, type_=fp,
                               uniform=Uniformity.LANE, hint='c')
            else:
                value = _sparse_read(b, self.context, self.int_tables, memory,
                                     small, index, fp,
                                     uniform=Uniformity.LANE, hint='c')
            if valid is not None:
                value = b.op('select', fp, valid, value, b.const(0.0, fp),
                             hint='c')
            self.small[key] = value
        return self.small[key]

    def coefficients(self) -> None:
        """Every coefficient of the trip read now."""
        for p in self.section.products:
            if p.kind is self.kinds.MIXING:
                for term in self.slot_terms(self.group.lanes, p,
                                            self.origin):
                    self.coefficient(p, term)

    def ahead(self) -> None:
        """Every coefficient of the trip read now (`element_group.
        slot_ahead`), behind them a fence: ptxas moves a read down to what
        takes it first, but not across one."""
        from tensorforge.backend.pir.engines import FenceKind
        self.coefficients()
        self.builder.fence(FenceKind.SCHEDULE)

    def mixed(self, step, row):
        """A mixing step's destination at `row` of the lane's column, or None
        where none of its products adds into the row: each product's terms
        (`element_group.slot_terms`), the entry each brings times the lane's
        coefficient of it."""
        b, fp = self.builder, self.fp
        total = None
        for p in step.products:
            if not p.rows[0] <= row < p.rows[1]:
                continue
            if id(p) not in self.terms:
                self.terms[id(p)] = self.slot_terms(self.group.lanes, p,
                                                    self.origin)
            part = None
            for term in self.terms[id(p)]:
                x = self.brought(p.first.tensor, row, term)
                c = self.coefficient(p, term)
                if p.scalar is not None:
                    # A scaled product: its factor in the lane's
                    # coefficient, once a trip.
                    key = ('scaled', id(p), term)
                    if key not in self.small:
                        self.small[key] = b.op('mul', fp, c, self.factor(p),
                                               hint='c')
                    c = self.small[key]
                part = (b.op('mul', fp, x, c, hint='t') if part is None
                        else b.op('fma', fp, x, c, part, hint='t',
                                  attrs=self.fma_attrs))
            if part is None:
                continue
            part = self.windowed(part, p, step)
            total = part if total is None else b.op('add', fp, total, part,
                                                    hint='t')
        return total


def _slot_column(trip) -> None:
    """The slot form's output column at the plan's rows: its steps added in
    turn into sums from zero, the sums added to the output's tiles and
    written back under the lane's mask -- a tile of sixteen bytes the column
    writes in part read and written whole, its other rows as they were
    read, one access each way (the lanes prototype's read-modify-write of a
    column), but for one the lane holds or assigns by halves
    (`_SlotTrip.halves`) or into shared memory, and one of an output that
    some elements leave out, which none reads.
    The tiles are read ahead of the walk, or behind it in one
    block with the adds and the stores under the lane's mask
    (`Options.slot_output_read`).

    Not behind the walk with nothing around them: the tiles then fed only
    the masked stores, and ptxas (sm_90a, CUDA 13.3 and 13.4) took the
    reads and their adds into the stores' branch -- the first tile read and
    added ahead of the lane's branch, the other four read behind it, two
    round trips one after the other at the end of every trip.  On GH200 the
    volume at o4 in F32 ran at 3.40 ns an element so, every load of the trip
    waiting about three times as long and DRAM at 28 % of its peak; ahead,
    1.14 ns and 85 %, the lanes prototype's 1.18; masked, 1.13 (Vista
    1161114).  Ahead ptxas still places the reads, in the walk rather than
    at its start, and holds them: 168 registers become 244 at o6 in F32 on
    sm_90a, and the o6 volume's spill in F64 grows from 104 B to 624 B."""
    b, fp = trip.builder, trip.fp
    cones = trip.cones
    steps = cones.outputs
    tensor = steps[0].dest
    lo, hi = cones.rows
    write = cones.written(
        [i for i in range(*trip.rows) if lo <= i < hi])
    carried = trip.carried
    staged = _staged(trip, tensor)
    # Out of shared memory it goes with zeros in its other rows (`_Areas`).
    lined = trip.areas is not None and trip.areas.holds(tensor)
    kept = set()
    for i in write:
        first, width, claim = trip.tile(tensor, i, write)
        mine = range(first, first + width)
        if (claim is None or tensor.optional
                or (steps[0].assigns and (trip.halves or lined))
                or (carried is not None and not steps[0].assigns
                    and all(carried.get(tensor, r) is not None
                            for r in mine if r in write))):
            continue
        kept |= {r for r in mine if r not in write}
    rows = sorted(set(write) | kept)
    reads = [i for i in rows if not (steps[0].assigns and i in write)]
    # Masked only where nothing reads the column as written behind it (a
    # phase's scaled copies, `_scaled`, or a later phase in registers): the
    # block's values stay in it.
    from tensorforge.plan.element_group import at_once, slot_read
    masked = (slot_read(trip.section, trip.context) == 'masked'
              and trip.mask is not None and not trip.fused
              and not (carried is not None and carried.holds(tensor))
              and not staged)
    # What some elements alone have the lanes of the others do not read, nor
    # those whose column the output has not what another lane writes.
    single = ((trip.live is not None or trip.inside is not None)
              and bool(reads) and not staged)

    def read():
        trip.tiles, trip.slot, trip.reading = {}, 0, set(reads)
        old = {i: trip.own(tensor, i, trip.col) for i in reads}
        trip.tiles, trip.reading = {}, None
        return old

    spelled = trip.context.target.lexic.kept_value('{0}', trip.section.dtype)

    def back(value):
        """A row written back as it was read."""
        return (value if spelled is None else
                b.rawexpr(spelled, value, type_=fp, hint='q', pure=True,
                          movable=True))

    def added(old):
        values = {}
        for i in rows:
            part = trip.acc.get((i, 0))
            values[(i, 0)] = (part if i not in old
                              else back(old[i]) if part is None
                              else b.op('add', fp, old[i], part, hint='q'))
        return values

    old = {} if masked or single else read()
    trip.tiles, trip.slot = {}, 0
    trip.acc = {(i, 0): None for i in write}
    # Each row written where it is computed, and dropped.
    rowwise = (trip.group.lanes.part > 0 and at_once(trip.section)
               and not (reads or staged or trip.fused)
               and not (carried is not None and carried.holds(tensor)))
    if trip.formed is not None:
        steps = ()
        trip.acc = {(i, 0): trip.formed.get(i) for i in write}
    for _ in _parts(trip):
        for step in steps:
            _lane(trip, step)
        if rowwise:
            mine = [i for i in rows if trip.rows[0] <= i < trip.rows[1]]
            _write(trip, tensor, mine, {
                (i, 0): trip.acc.pop((i, 0)) for i in mine})
    trip.tiles = {}
    if rowwise:
        return
    if single:
        with trip.alone(tensor):
            _write(trip, tensor, rows, added(read()), masked=False)
        trip.acc = {}
        return
    if masked:
        with b.if_(trip.stores(tensor)):
            _write(trip, tensor, rows, added(read()), masked=False)
        trip.acc = {}
        return
    values = added(old)
    _write(trip, tensor, rows, values)
    # What a scaled copy of the output then reads where the pass holds it
    # (`_scaled`): the column as written.
    trip.acc = values


def _parts(trip):
    """The pass's rows a few at a time (`element_group.Lanes.part`), where all
    its steps mix intermediates: the rows of the intermediates that a few
    rows of the output take are computed, shuffled and dropped, and what
    they are computed from is held from its first reading on -- where each
    row is written by itself (`element_group.at_once`), in an order in which
    that is the shortest."""
    from tensorforge.plan.element_group import (
        at_once, rows_in_turn, rows_read)
    count = trip.group.lanes.part
    if not count:
        yield
        return
    rows, need, kept = trip.rows, trip.need, trip.kept
    trip.whole = rows_read(trip.section, trip.cones, range(*rows))
    trip.whole_tiles = {}
    parts = [(first, min(first + count, rows[1]))
             for first in range(*rows, count)]
    if at_once(trip.section):
        parts = [(i, i + 1) for i in rows_in_turn(
            trip.section, trip.cones, range(*rows))]
    for part in parts:
        trip.rows = part
        trip.need, trip.kept = trip.cones.need(range(*part)), {}
        yield
    trip.rows, trip.need, trip.kept, trip.whole = rows, need, kept, None


def _begun(trip) -> None:
    """The trip at the head of its passes: the rows of its output, the column
    its lanes hold, and what it has of the small operands."""
    trip.rows = trip.group.lanes.ranges[0]
    trip.need = trip.cones.need(range(*trip.rows))
    trip.cols, trip.slot = [trip.column], 0
    trip.small, trip.kept = {}, {}
    if trip.carried is not None:
        trip.small, trip.sources = trip.carried.columns(trip)


def _slots(trip) -> None:
    """A trip of the slot form: each lane its element's column of the
    output at the plan's one range of rows (`element_group.slots_plan`),
    the warps of the block each its own elements -- no loop over columns,
    no guard of a share -- and in a chained section's phase the scaled
    copies after it (`_slot_chained`).  Passes under one condition, one right
    behind the other, ask for it once (`_SlotTrip.under`)."""
    from tensorforge.plan import element_group
    _begun(trip)
    passes = [(step.when, step, functools.partial(_copied, trip, step))
              for step in trip.fused]
    if trip.computes:
        last = trip.cones.outputs[0]
        passes.insert(0, (last.when, last, functools.partial(
            _slot_column, trip)))
    if (trip.carried is None and not trip.section.flags
            and element_group.slot_ahead(trip.section, trip.context)):
        trip.ahead()
    for _, run in itertools.groupby(
            passes, key=lambda each: element_group.condition(each[0])):
        run = list(run)
        found = dict(trip.acc)
        single = all(
            step.kind is trip.kinds.SCALE and not _staged(trip, step.dest)
            for _, step, _ in run)
        again = [next(trip.again, False) for _ in run]
        if single and any(again):
            # No lane waits for another in what each does for itself.
            trip.reread()
        with trip.under(run[0][0], single=single):
            for (_, _, compute), reread in zip(run, again):
                if reread and not single:
                    trip.reread()
                compute()
                trip.close()
                trip.advance()
        if run[0][0]:
            # Behind a condition the copies find of the output what they
            # found ahead of it, but for the rows it may have written.
            gone = {i for _, step, _ in run if step.dest is trip.holds
                    for i in range(*step.rows)}
            trip.acc = {cell: value for cell, value in found.items()
                        if cell[0] not in gone}


def _pieces(first: int, count: int, widest: int):
    """`count` numbers from the place `first` on, each access a power of two
    of them up to `widest` that starts on a multiple of itself: the place and
    the numbers of one."""
    while count:
        width = widest
        while first % width or width > count:
            width //= 2
        yield first, width
        first, count = first + width, count - width


def _zeros(b, dtype, width: int):
    """So many zeros as one value."""
    zero = b.const(0.0, ScalarType(dtype))
    return (b.pack(ScalarType(dtype, width), *([zero] * width), hint='q')
            if width > 1 else zero)


def _staged(trip, tensor) -> bool:
    """Whether the warp holds the output `tensor` in shared memory."""
    return trip.areas is not None and trip.areas.holds(tensor)


def _copied(trip, step) -> None:
    """A scaled copy (`_scaled`), which under a condition each lane does for
    itself, and into an output that has some of the lanes' columns, but for
    one into the warp's shared memory: there the lanes meet."""
    if (trip.live is None and trip.inside is None
            or _staged(trip, step.dest)):
        _scaled(trip, step)
        return
    with trip.alone(step.dest):
        _scaled(trip, step, masked=False)


def _flag(trip, flag):
    """The number that `flag` asks whether an element's steps run
    (`element_group.Flag`): the element's own, or the one the kernel is
    handed; whether it is zero alone where the flag is none of its bits."""
    tensor = flag.view.tensor
    b, symbol = trip.builder, trip.symbols[id(tensor)]
    kind = BOOL if flag.bit is None else ScalarType(tensor.datatype)
    if tensor.addressing is Addressing.SCALAR:
        bound = symbol.pir_scalar(b)
        return bound if bound is not None else b.rawexpr(
            symbol.name, type_=kind, hint='g', pure=True, movable=True)
    return b.load(_bound(b, symbol), 0, type_=kind, uniform=Uniformity.LANE,
                  hint='g')


class _Carried:
    """What a lane of a chained section's slot form holds in registers as its
    passes run (`element_group.Carry`): values by cell, `(number of the
    tensor, row)`."""

    def __init__(self, plan):
        self.plan = plan
        #: The pass that runs.
        self.at = 0
        self.number = {id(t): n for n, t in enumerate(plan.tensors)}
        self.values: Dict[tuple, object] = {}
        #: The cells written that memory is not given yet.
        self.owed: Set[tuple] = set()
        #: The small operands' columns and the lanes the shuffles read.
        self.shared: Dict[tuple, tuple] = {}

    def get(self, tensor, row):
        return self.values.get((self.number.get(id(tensor)), row))

    def put(self, tensor, row, value) -> None:
        """`value`, read or computed for the cell, held where a later pass
        reads it."""
        cell = self.number.get(id(tensor)), row
        self.values.pop(cell, None)
        if cell in self.plan.keep[self.at]:
            self.values[cell] = value

    def holds(self, tensor) -> bool:
        """Whether the pass finds a row of the column held, or hands one
        on."""
        n = self.number.get(id(tensor))
        return any(cell[0] == n for cells in (
            self.values, self.plan.keep[self.at]) for cell in cells)

    def settle(self, trip, tensor, rows, values):
        """The rows of the column memory is given now, and the values, where
        the pass writes `values` at `rows` (`_write`): not those a later pass
        adds to (`Carry.late`), but those an earlier one left to this.  Of
        what nothing stores (`element_group.unstored`) every one, for its
        place in shared memory where it has one (`_Areas`)."""
        from tensorforge.plan.element_group import unstored
        n = self.number.get(id(tensor))
        if unstored(tensor):
            for i in rows:
                if (i, 0) in values:
                    value = values[(i, 0)]
                    self.put(tensor, i, trip.builder.const(0.0, trip.fp)
                             if value is None else value)
            return rows, values
        if n is None:
            return rows, values
        fresh = {i: values[(i, 0)] for i in rows if (i, 0) in values}
        for m, i in sorted(self.owed):
            if m == n:
                fresh.setdefault(i, self.values[(m, i)])
        late = {i for i in fresh if (n, i) in self.plan.late[self.at]}
        self.owed = ({cell for cell in self.owed if cell[0] != n}
                     | {(n, i) for i in late})
        for i, value in fresh.items():
            self.put(tensor, i, trip.builder.const(0.0, trip.fp)
                     if value is None else value)
        now = sorted(set(fresh) - late)
        return now, {(i, 0): fresh[i] for i in now}

    def advance(self) -> None:
        """On to the next pass, with what is held into it."""
        keep = self.plan.keep[self.at]
        if self.owed - keep:
            raise InternalError(f'the slot form drops rows it has not '
                                f'written: {sorted(self.owed - keep)}')
        self.values = {cell: value for cell, value in self.values.items()
                       if cell in keep}
        self.at += 1

    def columns(self, trip) -> tuple:
        """The small operands' columns and the source lanes read so far, for
        the trips whose shuffles are the same."""
        return self.shared.setdefault((trip.exchange, trip.origin),
                                      ({}, {}))

    @contextlib.contextmanager
    def apart(self):
        """What is read in it of the small operands is not there behind it."""
        shared = self.shared
        self.shared = {key: tuple(map(dict, both))
                       for key, both in shared.items()}
        yield
        self.shared = shared


class _Areas:
    """What a warp of the slot form holds in shared memory
    (`element_group.slot_areas`): a lane its column there as the passes
    compute it (`put`), where a later one reads it back (`get`), and of an
    output, behind the last of them (`advance`), every lane the next access of
    the elements' columns, one element behind the other (`flush`)."""

    def __init__(self, areas):
        self.all = tuple(areas)
        self.areas = {id(area.tensor): area for area in areas}
        #: The warp's shared memory, from the first write on, and the outputs
        #: that have been written there.
        self.buffer = None
        self.begun: Set[int] = set()
        #: The pass that runs, and the places the lanes have written or read
        #: since the warp last met: another output's may be the same bytes.
        self.at, self.used = 0, set()

    def holds(self, tensor) -> bool:
        return id(tensor) in self.areas

    def writes(self, tensor) -> bool:
        """Whether the elements' memory gets `tensor` from its place here."""
        return self.areas[id(tensor)].last >= 0

    @staticmethod
    def column(trip, area, row):
        """Where `row` of the lane's column lies: of a lane past the
        elements', which computes nothing, in one behind theirs."""
        b, columns = trip.builder, trip.mapping.lanes
        used = trip.mapping.elements * columns
        lane = (b.op('min', INDEX, trip.lane, used, hint='n')
                if used < trip.mapping.width else trip.lane)
        first = b.op('mul', INDEX, lane, area.pitch, hint='c')
        if area.tail and trip.mapping.elements > 1:
            # Behind the zeros of the elements ahead of the lane's.
            first = b.op('add', INDEX, first, b.op(
                'mul', INDEX, b.op('div', INDEX, lane, columns, hint='g'),
                area.tail, hint='g'), hint='c')
        lower = int(area.tensor.bbox.lower()[0])
        if not isinstance(row, int):
            first, row = _index(b, 'add', first, row, 'a'), 0
        return _index(b, 'add', first, area.place + row - lower, 'a')

    def advance(self, trip) -> None:
        """The end of a pass: what it wrote last goes out."""
        done = [area for area in self.all if area.last == self.at]
        self.at += 1
        if not done:
            return
        trip.builder.barrier(Participants.WAVE)
        for area in done:
            self.flush(trip, area)
        trip.builder.barrier(Participants.WAVE)
        self.used = set()

    def memory(self, trip):
        """The warp's shared memory, all areas' places in it."""
        if self.buffer is None:
            # The warp meets ahead of the stores to memory and behind them:
            # nothing for the block's barriers to order.
            self.buffer = trip.builder.alloc(
                trip.section.dtype,
                (max(each.place + each.room for each in self.all),),
                MemSpace.SHARED, arena=GeneralLexicon.TOTAL_SHR_MEM,
                hint='a', place_align=max(each.grain for each in self.all),
                handed=True)
        return self.buffer

    def put(self, trip, tensor, write, values) -> None:
        """`values` at the rows `write` of the lane's column, into its place
        -- and with the first of them zeros at those the assignment leaves."""
        b, fp = trip.builder, trip.fp
        area = self.areas[id(tensor)]
        size = trip.section.dtype.size()
        lower = int(tensor.bbox.lower()[0])
        buffer = self.memory(trip)
        fresh = id(tensor) not in self.begun
        if fresh:
            self.begun.add(id(tensor))
            if any(each.place < area.place + area.room
                   and area.place < each.place + each.room
                   for each in map(self.areas.get, self.used)):
                b.barrier(Participants.WAVE)
                self.used = set()
            rest = {i for i in range(lower, lower + area.height)
                    if i not in area.rows}
            write = sorted(rest.union(write))
            values = {**values, **{(i, 0): None for i in rest}}
        self.used.add(id(tensor))
        # Of no use where the element has no place for it and none reads it.
        live = trip.takes() if area.read else trip.stores(tensor)
        done: Set[int] = set()
        for i in write:
            if i in done or (i, 0) not in values:
                continue
            width = area.unit
            while True:
                first = i - (i - lower) % width
                rows = range(first, first + width)
                if all((r, 0) in values and r not in done for r in rows):
                    break
                width //= 2
            parts = [b.const(0.0, fp) if values[(r, 0)] is None
                     else values[(r, 0)] for r in rows]
            b.store(buffer,
                    b.pack(ScalarType(trip.section.dtype, width), *parts,
                           hint='q') if width > 1 else parts[0],
                    self.column(trip, area, first), predicate=live,
                    align=width * size if width > 1 else None)
            done.update(rows)
        if fresh and area.tail:
            # The elements' zeros, by the lane of the last column.
            columns = trip.mapping.lanes
            last = b.op('eq', BOOL, trip.quantity, columns - 1, hint='in')
            ahead = (columns - 1) * area.height
            for at, width in _pieces(ahead + area.height, area.tail,
                                     area.width):
                b.store(buffer, _zeros(b, trip.section.dtype, width),
                        self.column(trip, area, lower + at - ahead),
                        predicate=last if live is None else b.op(
                            'and', BOOL, live, last, hint='in'),
                        align=width * size if width > 1 else None)

    def get(self, trip, tensor, row):
        """The number at `row` of the lane's column, out of its place."""
        b = trip.builder
        area = self.areas[id(tensor)]
        if not isinstance(row, int):
            # One that the lane chooses.
            self.used.add(id(tensor))
            return b.load(self.buffer, self.column(trip, area, row),
                          type_=trip.fp, uniform=Uniformity.LANE, hint='e')
        lower = int(tensor.bbox.lower()[0])
        width, first = area.unit, row
        while width > 1:
            first = row - (row - lower) % width
            if first + width <= lower + area.height:
                break
            width, first = width // 2, row
        key = (id(tensor), 'area', first)
        if key not in trip.tiles:
            self.used.add(id(tensor))
            dtype = trip.section.dtype
            trip.tiles[key] = b.load(
                self.buffer, self.column(trip, area, first),
                type_=ScalarType(dtype, width) if width > 1 else trip.fp,
                align=width * dtype.size() if width > 1 else None,
                uniform=Uniformity.LANE, hint='e')
        whole = trip.tiles[key]
        return b.extract(whole, row - first, hint='e') if width > 1 else whole

    def flush(self, trip, area) -> None:
        """`area`'s tensor out of its place into the elements' memory: of one
        that an element may leave out, where any of the warp's has a place
        for it."""
        b, mine = trip.builder, _as_word(trip, area.tensor, trip.live)
        if not area.tensor.optional:
            self.write_out(trip, area, mine)
            return
        with b.if_(trip.any(b.op('ne', BOOL, mine, 0, hint='in'))):
            self.write_out(trip, area, mine)

    def write_out(self, trip, area, mine) -> None:
        """The group's elements of `area`'s tensor out of its place into their
        memory: store `n` of them all in lane `n mod warp`, through the
        pointer of the element it lies in, which that one's first lane hands
        on, `mine` the lane's; none where the element is masked, has no place
        for it, or leaves it as it is (`element_group.SlotArea.asked`)."""
        b, tensor = trip.builder, area.tensor
        some = tensor.optional or area.asked
        warp, elements = trip.mapping.width, trip.mapping.elements
        columns, width = trip.mapping.lanes, area.width
        stores, column = area.stores(columns), area.height // width
        total, gap = elements * stores, area.pitch - area.height
        wide, align = trip.fp, None
        if width > 1:
            wide = ScalarType(trip.section.dtype, width)
            align = width * trip.section.dtype.size()
        words = {}

        def word(element):
            if element not in words:
                words[element] = b.relayout(
                    'shfl', {'width': warp}, mine, element * columns,
                    type_=WORD, hint='p')
            return words[element]

        def load(place, ahead):
            return b.load(self.buffer, _index(b, 'add', place, ahead, 'a'),
                          type_=wide, align=align, uniform=Uniformity.LANE,
                          hint='l')
        lane = b.op('mul', INDEX, trip.lane, width, hint='n')
        begin = _address(b, tensor, int(tensor.bbox.lower()[0]), area.first)
        for start in range(0, total, warp):
            # The place of the lane's store: the ones ahead of it, and the
            # gaps behind their columns.
            place, ahead = lane, area.place + start * width
            if gap:
                behind = b.op('div', INDEX, _index(
                    b, 'add', trip.lane, start % column, 'n'), column,
                    hint='g')
                place = b.op('add', INDEX, lane, b.op(
                    'mul', INDEX, behind, gap, hint='g'), hint='a')
                ahead += start // column * gap
            source = place, ahead
            value = None if some else load(*source)
            # Of the elements the warp's stores lie in here, the lane's.
            last = (min(start + warp, total) - 1) // stores
            at, pointer = start - last * stores, word(last)
            for element in reversed(range(start // stores, last)):
                ahead = b.op('lt', BOOL, trip.lane,
                             (element + 1) * stores - start, hint='in')
                at = b.op('select', INDEX, ahead, start - element * stores,
                          at, hint='n')
                pointer = b.op('select', WORD, ahead, word(element), pointer,
                               hint='p')
            index = _index(b, 'add', _index(b, 'add', lane, _index(
                b, 'mul', at, width, 'n'), 'n'), begin, 'n')
            live = b.op('ne', BOOL, pointer, 0, hint='in')
            if start + warp > total:
                live = b.op('and', BOOL, live, b.op(
                    'lt', BOOL, trip.lane, total - start, hint='in'),
                    hint='in')
            target = _of_word(trip, tensor, pointer, hinted=True)
            if some:
                # Most elements may have none: nothing is read for them.
                with b.if_(live):
                    b.store(target, load(*source), index, align=align)
            else:
                b.store(target, value, index, predicate=live, align=align)


def _slot_areas(context, group, symbols) -> Optional[_Areas]:
    """What the warp writes of the group's outputs out of shared memory, or
    None where every lane writes its own."""
    from tensorforge.plan.element_group import slot_areas
    areas = slot_areas(group.section, group.lanes, context,
                       lambda t: symbols[id(t)].start_align_bytes())
    return _Areas(areas) if areas else None


def _slot_tails(group, symbols, areas):
    """Of each pass of the group the outputs it closes (`_SlotTrip.close`)."""
    from tensorforge.plan.element_group import slot_tails
    return iter(slot_tails(
        group.section, group.lanes.phases or (group.lanes,),
        lambda t: symbols[id(t)].start_align_bytes(),
        () if areas is None else areas.all))


def _each_in_turn(trips, turns) -> None:
    """The phases of a family (`_Turns`), `trips` of the loop's body: where an
    element of the warp takes part in one of its members, each goes through
    them for one of its own after the other, until none has any left."""
    head, b, areas = trips[0], turns.builder, trips[0].areas
    left = turns.wanted(head)
    some = b.op('ne', BOOL, left, 0, hint='some')
    again = [next(head.again, False) for trip in trips
             for _ in range(trip.computes + len(trip.fused))]
    used: Set[int] = set()
    if areas is not None:
        # Declared for the passes behind the loop as well, and the warp may
        # have met in none of its trips (`under`).
        areas.memory(head)
        used = set(areas.used)
    carried = head.carried
    with head.region(head.any(some)):
        if any(again):
            head.reread()
        head.live = some
        turns.read(head)
        head.live, head.lent = None, {}
        loop = b.while_(left, hint='left', uniform=Uniformity.LANE,
                        most=len(turns.alike.whens))
        with (contextlib.nullcontext() if carried is None
              else carried.apart()), loop:
            turns.begin(loop.induction)
            here = b.op('ne', BOOL, loop.induction, 0, hint='in')
            for trip in trips:
                trip.turns, trip.again = turns, iter(())
                trip.votes = {trip.condition(turns.alike.whens[0]): here}
                _slots(trip)
            rest = b.op('bitxor', INDEX, loop.induction, turns.at,
                        hint='left')
            loop.exit_when(b.op('eq', BOOL, head.any(b.op(
                'ne', BOOL, rest, 0, hint='some')), 0, hint='done'))
            loop.yield_(rest)
    if areas is not None:
        areas.used |= used


def _in_series(trips, series, again: bool) -> None:
    """The phases of a series (`element_group.Series`), a trip of `trips`
    each, as the trips of one loop: the walk of the first (`_walked`), and
    behind it what each does with its sums, under a condition that says
    which it is and that goes for all lanes.

    From one trip to the next go in registers the rows of its output that the
    next one reads, and what the trips add to of other tensors
    (`element_group.Carry.round`): the first finds those that the passes ahead
    left, or reads them ahead of the loop.  `again`: it reads rows that a
    pass ahead of it has read or written, and no trip but it: held from there
    on they would be so for all of them (`_SlotTrip.reread`)."""
    head = trips[0]
    b, fp, carried = head.builder, head.fp, head.carried
    for trip in trips:
        for step in trip.fused:
            if step.when:
                trip.asked(step.when)
    if head.areas is not None:
        # Declared for the passes behind the loop as well.
        head.areas.memory(head)
    _begun(head)
    head.coefficients()
    head.tiles, head.reading = {}, set(series.rows)
    first = [head.own(series.operand, k, head.column) for k in series.rows]
    head.tiles, head.reading = {}, None
    if again:
        head.reread()
    cells = sorted(carried.plan.round)
    outside, count = dict(carried.values), len(series.rows)
    inits = [*first, *(outside[cell] for cell in cells)]
    loop = b.for_(0, series.trips, 1, inits, (fp,) * len(inits),
                  hint='order', rolled=True, unroll=1)
    with carried.apart(), head.apart(), loop:
        carried.values.update(zip(cells, loop.iter_args[count:]))
        head.order = series.operand, dict(zip(series.rows, loop.iter_args))
        sums = _walked(trips, series, loop.induction)
        head.order = None
        latest = dict(zip(cells, loop.iter_args[count:]))
        for n, trip in enumerate(trips):
            trip.formed = {i: value for (i, _), value in sums.items()}
            latest.update(_leaves(trip, b.op(
                'eq', BOOL, loop.induction, n, hint='in'), series.trips))
            trip.formed = None
        zero = b.const(0.0, fp)
        loop.yield_(*(zero if sums.get((k, 0)) is None else sums[(k, 0)]
                      for k in series.rows),
                    *(latest[cell] for cell in cells))
    found = dict(zip(cells, loop.results[count:]))
    carried.values = {cell: found.get(cell, outside.get(cell))
                      for cell in carried.values}


def _walked(trips, series, at) -> Dict[tuple, object]:
    """The sums of a trip of the loop over a `series`, the trip number `at`:
    the first one's walk, each part of it for the trips whose operand has its
    rows (`element_group.Part`).  A trip that leaves one out has zero at the
    rows it adds to and none ahead of it does, where the trip writes them;
    what no trip takes from there is the register that is free by then."""
    head = trips[0]
    b, fp, step = head.builder, head.fp, head.cones.outputs[0]
    zero = b.const(0.0, fp)
    rows = [i for i in range(*head.rows) if step.rows[0] <= i < step.rows[1]]
    sums = {(i, 0): None for i in rows}
    for part in series.parts:
        within, cells = range(part.low, part.high), [(i, 0) for i in part.rows]
        if part.trips == series.trips:
            sums = head.walk(step, rows, sums, within)
            continue
        written = {i for trip in trips[part.trips:]
                   for i in range(*trip.group.lanes.ranges[0])}
        arms = b.if_else(b.op('lt', BOOL, at, part.trips, hint='in'),
                         (fp,) * len(cells),
                         attrs=_trips_active(part.trips, series.trips))
        with arms.then(), head.apart():
            taken = head.walk(step, rows, dict(sums), within)
            arms.yield_(*(zero if taken[cell] is None else taken[cell]
                          for cell in cells))
        with arms.otherwise():
            arms.yield_(*(
                sums[(i, 0)] if sums[(i, 0)] is not None
                else zero if i in written else head.order[1].get(i, zero)
                for i in part.rows))
        sums.update(zip(cells, arms.results))
    return sums


def _trips_active(active: int, of: int) -> tuple:
    """The attribute of a condition that `active` of a loop's `of` trips
    pass, which the emitter's count of the work reads."""
    return (('trips_active', (active, of)),)


def _leaves(trip, runs, trips: int) -> Dict[tuple, object]:
    """The passes of a phase of a series behind its walk, where the lanes are
    at it (`runs`), one of the loop's `trips`: what of the values that go
    round the loop it leaves changed, by cell.  What it computes besides is
    not there behind it."""
    b, fp, carried = trip.builder, trip.fp, trip.carried
    outside, votes = dict(carried.values), trip.votes
    last = carried.at + trip.computes + len(trip.fused) - 1
    kept = carried.plan.keep[last]
    cells = sorted({(carried.number.get(id(step.dest)), i)
                    for step in trip.fused for i in range(*step.rows)}
                   & carried.plan.round & kept)
    trip.votes, left = dict(votes), {}
    if cells:
        arms = b.if_else(runs, (fp,) * len(cells),
                         attrs=_trips_active(1, trips))
        with arms.then(), carried.apart(), trip.apart():
            _slots(trip)
            arms.yield_(*(carried.values[cell] for cell in cells))
        with arms.otherwise():
            arms.yield_(*(outside[cell] for cell in cells))
        left = dict(zip(cells, arms.results))
    else:
        with (b.if_(runs, attrs=_trips_active(1, trips)), carried.apart(),
              trip.apart()):
            _slots(trip)
    trip.votes, trip.acc = votes, {}
    carried.values = {cell: left.get(cell, value)
                      for cell, value in outside.items() if cell in kept}
    return left


def _of_the_member(builder, context, symbols, pointers, turns) -> dict:
    """The symbols of the family's tensors, by the `id` of the first member's,
    for the one that each lane is at: `pointers` are the bindings of all."""
    out = {}
    for tensor, members in turns.alike.own.items():
        symbol = symbols[tensor].clone()
        symbol.name = f'{symbol.name}_{builder.next_index()}'
        GetChosenPtr(context, [pointers[id(member)] for member in members],
                     symbol, turns.spelled).gen_ir(builder)
        out[tensor] = symbol
    return out


def _slot_chained(builder, context, group, symbols, pointers) -> list:
    """A trip of a chained section in the slot form
    (`element_group.Lanes.phases`): its phases one after another in each
    warp, a lane its column of each -- reading back its column of the order
    before as it wrote it, or finding it in registers
    (`element_group.Lanes.carry`), and the other columns by the phase's
    shuffles of
    theirs -- the scaled copies of a phase's output from the column the
    lane holds, and a phase of copies alone each lane its columns of them.
    Those that are there for each member of a family in a loop over them
    (`_each_in_turn`), which chooses among the `pointers` of its tensors.  The
    phases' trips, for their tables."""
    from tensorforge.plan import element_group
    section = group.section
    trips = []
    carry, series = group.lanes.carry, group.lanes.series
    carried = None if carry is None else _Carried(carry)
    areas = _slot_areas(context, group, symbols)
    votes: Dict[object, tuple] = {}
    # A pass that some elements alone have is worth no register of the others:
    # what it reads again it does read again.
    reread = [] if series is None and not section.flags else [*map(
        bool, element_group.read_again(section, group.lanes.phases, carry))]
    again = iter(reread if section.flags else ())
    tails = _slot_tails(group, symbols, areas)
    common = {id(t) for step in section.steps
              for t in (step.dest, *(() if step.when else step.reads()))}
    common.update(id(t) for part in section.by_rows
                  for t in (*part.inputs(), *part.results))

    def made(phase, plan, symbols):
        """The trip of a phase."""
        if phase.main:
            sub = dataclasses.replace(
                group, section=section.phase_section(phase), lanes=plan)
        else:
            outputs = []
            for step in phase.scales:
                if not any(o is step.dest for o in outputs):
                    outputs.append(step.dest)
            copies = dataclasses.replace(section, steps=phase.scales,
                                         outputs=tuple(outputs))
            rows = element_group.Cones(copies).rows
            sub = dataclasses.replace(group, section=copies, lanes=(
                dataclasses.replace(group.lanes, ranges=(rows,),
                                    phases=())))
        trip = _SlotTrip(builder, context, sub, symbols, carried, votes)
        trip.written = {id(step.dest) for step in section.steps}
        trip.moved = {id(step.dest): step.shift
                      for step in section.steps if step.shift}
        trip.areas, trip.common = areas, common
        trip.again, trip.tails = again, tails
        trip.fused = tuple(phase.scales)
        if not trips:
            trip.hear(section)
            trip.ask(section, group.lanes.phases)
            _by_rows(trip, section.rows)
        trips.append(trip)
        return trip
    read = [t for step in section.steps for t in step.reads()]
    sought = {each.turn: each.sought for each in element_group.slot_passes(
        section, group.lanes.phases)} if section.alike else {}
    phases = section.phases()
    looped = [] if series is None else [phases[n] for n in series.phases]

    def loop(each):
        """The loop that a phase is a trip of, or None."""
        return (series if any(each[0] is phase for phase in looped)
                else section.in_turn(each[0]))
    for over, run in itertools.groupby(zip(phases, group.lanes.phases),
                                       key=loop):
        if over is None:
            for phase, plan in run:
                _slots(made(phase, plan, symbols))
            continue
        if over is series:
            _in_series([made(phase, plan, symbols) for phase, plan in run],
                       series, reread[carried.at])
            continue
        turns = _Turns(builder, over, read,
                       sought[section.alike.index(over)])
        here = {**symbols, **_of_the_member(builder, context, symbols,
                                            pointers, turns)}
        _each_in_turn([made(phase, plan, here) for phase, plan in run], turns)
    _by_rows(trips[-1], section.tail)
    return trips

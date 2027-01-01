# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The lanes form (`element_group.Lanes`): a lane an element, evaluated
backwards from the output's columns (`_LaneTrip`, `_lane`), nothing staged
and no barrier."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional

from tensorforge.backend import elementmask
from tensorforge.backend.instructions.compute.multi_element.access import (
    _address, _bound, _index, _scalar, _sparse_read)
from tensorforge.backend.instructions.compute.multi_element.steps import (
    _lanes_active)
from tensorforge.backend.pir.core import BOOL, INDEX, ScalarType, Uniformity
from tensorforge.common.exceptions import InternalError


class _LaneTrip:
    """What the lanes form's lowering of a trip shares (`element_group.
    Lanes`): the lane's element -- its own pointers and its mask, as the
    traversal binds them, a lane each -- the column the warp computes and
    the rows of its range, and what of the column it holds.

    The section is evaluated backwards from the output, a column at a
    time: an operator step's intermediate is computed into registers where
    a product is about to read it (`walk`), a mixing step's entry where it
    is read (`mixed`), and an element's own operand is read from its memory
    (`entry`).  An operator's nonzero is a literal or read from the
    operator's memory (`number`)."""

    def __init__(self, builder, context, group, symbols):
        from tensorforge.plan import element_group
        self.kinds = element_group.Kind
        self.builder = builder
        self.context = context
        self.group = group
        self.section = group.section
        self.fp = ScalarType(self.section.dtype)
        self.symbols = symbols
        self.cones = element_group.Cones(self.section)
        #: Where the operators' nonzeros come from: `literal`, `memory` or
        #: `table` (`element_group.lane_values`).
        self.values = element_group.lane_values(context)
        #: The walk's anchor (`element_group.lane_anchors`): a zero the
        #: compiler cannot see through, added into the addresses the walk
        #: reads, or None; what a new one is made of (`reanchor`): the pass's
        #: column, None where the target takes none, and a count.
        self.anchor = None
        self.anchor_seed = None
        self.anchor_count = 0
        #: Where a walk holds a column an operator step computes -- the flux
        #: kernels' faces -- each tile of rows it reads is read at an anchor
        #: of the arithmetic before it, as the target spells one
        #: (`Lexic.chained_zero`, `rechain`), and `last` the arithmetic's
        #: latest value.  Not where no column is held: the volume took 60
        #: VGPRs more at o4 on gfx942 with its tiles chained.
        held = any(self.materialized(p) for step in self.section.steps
                   for p in step.products)
        self.chain = (context.target.lexic.chained_zero('{0}') if held
                      else None)
        self.last = None
        #: A chained section's phase (`_chained`): the scaled copies after
        #: each column (`_scaled`), whether the pass computes an output first
        #: (`_column`) -- not in a phase of copies alone -- and the output
        #: whose column `acc` then holds.
        self.fused: tuple = ()
        self.computes = any(s.kind is not self.kinds.SCALE
                            for s in self.section.steps)
        self.holds = (self.cones.outputs[0].dest if self.computes else None)
        #: The `table` form's numbers, in the order the column multiplies by
        #: them, by table: name -> numbers (`module_tables`); the table of
        #: the range being written and its block of a warp's width read last.
        self.tables: Dict[str, tuple] = {}
        #: The tables of a sparse operand's cells' places, by name:
        #: (Datatype.I32, numbers) (`_sparse_read`).
        self.int_tables: Dict[str, tuple] = {}
        self.table = None
        self.sequence: List[float] = []
        self.block = None
        #: What the FMAs carry where the target spells an FMA as the one
        #: operation it is (`Lexic.fused_fma`): that they are (`fused`), and
        #: that each is a statement of its own where it is computed
        #: (`no_inline`).  A compiler that may reassociate would otherwise
        #: move the accumulator chains away from the reads they consume,
        #: and a chain written as one expression at its last use puts them
        #: there before it does.
        self.fma_attrs = ((('fused', True), ('no_inline', True))
                          if context.target.lexic.fused_fma('a', 'b', 'c')
                          is not None else ())
        # The lane's element's mask, a lane's own here.
        mask, name = elementmask.active()
        if mask is None and name is not None:
            mask = builder.extern_value(name, BOOL, uniform=Uniformity.LANE,
                                        hint='active')
        self.mask = mask
        #: The columns the warp computes in this pass (values,
        #: `element_group.Lanes.columns` of them) and the one being written
        #: (`slot`); its rows, and the rows of every tensor upstream they
        #: need (`Cones.need`).
        self.cols: List[object] = []
        self.slot = 0
        self.rows = (0, 0)
        self.need: Dict[int, set] = {}
        #: Operator columns held in registers, by the step that writes
        #: them (`Cones.source`): (row, slot) -> value.
        self.columns: Dict[int, Dict[tuple, object]] = {}
        #: The columns the slot form holds of the intermediates a mixing
        #: product shuffles (`hold`), by the tensor: (row, slot) -> value.
        self.holding: Dict[int, Dict[tuple, object]] = {}
        #: The values several products read, by the step that computes them
        #: (`Cones.readers`), held from the first to the last (`value`);
        #: None where each product computes its operand for itself.
        self.kept: Optional[Dict[int, Dict[tuple, object]]] = None
        #: The small operands' columns, by `(tensor, row, slot)`, for this
        #: pass.
        self.small: Dict[tuple, object] = {}
        #: The column read of a tensor that has not all of the output's
        #: (`narrowed`), by the first and the last it has and the slot.
        self.narrow: Dict[tuple, object] = {}
        #: Entries read or computed at one contraction index.
        self.here: Dict[tuple, object] = {}
        #: A walk's operands of scaled products times their factors, by
        #: `(product, index, slot)` (`scaled`).
        self.times: Dict[tuple, object] = {}
        #: The output's columns at the warp's rows, as its steps add into
        #: them (`_column`): (row, slot) -> value, None for zero.
        self.acc: Dict[tuple, object] = {}
        #: Rows of a column a lane reads in one access (`own`), the widest
        #: first: 16 bytes, and more in the slot form (`_SlotTrip`).
        self.widths = (max(1, 16 // self.section.dtype.size()),)
        self.width = self.widths[0]
        #: Those it writes in one (`_write`): the same, and halves of them in
        #: the slot form (`_SlotTrip`).
        self.writes = self.widths
        #: What the lanes hold of the passes before (`_Carried`), or None.
        self.carried = None
        #: What the warp holds in shared memory of its outputs (`_Areas`), or
        #: None.
        self.areas = None
        #: The rows the walk is about to read of its operands (`tile`), or
        #: None.
        self.reading = None
        #: Those reads, by `(tensor, first row, column)`, while their rows
        #: are being used.
        self.tiles: Dict[tuple, object] = {}
        #: The accesses that cover a column, and the entries out of them, for
        #: one walk (`_SlotTrip.covered`).
        self.covers: Dict[tuple, object] = {}
        #: The columns the lanes hold, whichever of them the output has.
        self.across = self.cones.cols
        #: Whether the lane's column is one of the output's, None where that
        #: goes for all of them; and whether the condition of the pass holds
        #: for its element (`_SlotTrip.under`), its mask included, None where
        #: there is no condition.
        self.inside = None
        self.live = None

    @property
    def col(self):
        """The column of the slot being written (`slot`)."""
        return self.cols[self.slot]

    def takes(self):
        """Whether the element takes what the lane computes: its mask, the
        condition of the pass and that the lane's column is one of the
        output's.  None where every one does."""
        out = self.mask if self.live is None else self.live
        if self.inside is not None:
            out = self.inside if out is None else self.builder.op(
                'and', BOOL, out, self.inside, hint='in')
        return out

    def stores(self, tensor):
        """Whether the lane stores to `tensor`: that its element takes it
        (`takes`), and where one may leave it out (`Tensor.optional`) that
        this one has a place for it.  None where every lane does."""
        out = self.takes()
        if not tensor.optional:
            return out
        from tensorforge.backend.instructions.ptr_manip import has_place
        place = has_place(self.builder, self.symbols[id(tensor)])
        return place if out is None else self.builder.op(
            'and', BOOL, out, place, hint='in')

    def base(self, tensor):
        """Where the lane reads its element's `tensor`."""
        return _bound(self.builder, self.symbols[id(tensor)])

    def placed(self, tensor, col):
        """The column of the element's `tensor` for the one the lane holds,
        `col`: where a pass writes it at others (`_SlotTrip.placed`)."""
        return col

    def tile(self, tensor, row, rows=None):
        """The rows of a column of `tensor` around `row` that are one access:
        the first, their number and its alignment (`claim`), the widest of
        `widths` that is one -- and wider than the narrowest only where each
        part of it as long as that holds one of `rows`, those the caller
        takes.  `(row, 1, None)` where the row is an access of its own."""
        lower = int(tensor.bbox.lower()[0])
        least = self.widths[-1]
        for width in self.widths:
            first = row - (row - lower) % width
            if width > least and rows is not None and not all(
                    any(r in rows for r in range(part, part + least))
                    for part in range(first, first + width, least)):
                continue
            claim = self.claim(tensor, first, width)
            if claim is not None:
                return first, width, claim
        return row, 1, None

    def claim(self, tensor, row, width) -> Optional[int]:
        """The alignment, in bytes, of `width` rows of a column of
        `tensor` from `row` -- or None where they are not one access: past
        the column's box, or proving less than the access needs.  What the
        element starts on (`Symbol.start_align_bytes`), the row's offset into
        the column and the column's stride bound it.  None of what nothing
        stores (`element_group.unstored`)."""
        from tensorforge.plan.element_group import unstored
        if unstored(tensor):
            return None
        lower = int(tensor.bbox.lower()[0])
        height = int(tensor.bbox.sizes()[0])
        if width < 2 or (row - lower) % width or row + width > lower + height:
            return None
        if not tensor.is_dense() or tensor.row_blocks is not None:
            # Its rows are not where a box would put them.
            return None
        elem = self.section.dtype.size()

        def bound(nbytes):
            return nbytes & -nbytes if nbytes else 1 << 20

        claim = min(self.symbols[id(tensor)].start_align_bytes(),
                    bound((row - lower) * elem), bound(height * elem))
        return claim if claim >= width * elem else None

    def own(self, tensor, row, col):
        """`(row, col)` of the lane's element's own `tensor`, from its
        memory -- a lane's own value: `width` rows of the column at a time
        where they are one aligned access (`claim`), an element where not, or
        where `row` is a value of the lane's as well.
        Of an intermediate the slot form mixes, the column the lane holds
        of it (`hold`), zero at a row it does not reach."""
        b = self.builder
        if tensor.is_tmp:
            value = self.holding[id(tensor)].get((row, self.slot))
            return b.const(0.0, self.fp) if value is None else value
        col = self.narrowed(tensor, self.placed(tensor, col))
        source = self.base(tensor)
        if not tensor.is_dense():
            return _sparse_read(b, self.context, self.int_tables, source,
                                tensor, self.anchored(
                                    _address(b, tensor, row, col)),
                                self.fp, uniform=Uniformity.LANE, hint='e')
        first, width, claim = (self.tile(tensor, row, self.reading)
                               if isinstance(row, int) else (row, 1, None))
        there = self.there(tensor)
        if claim is None:
            value = (self.covered(tensor, row, col) if isinstance(row, int)
                     else None)
            if value is not None:
                return value
            return b.load(source, self.anchored(_address(b, tensor, row, col)),
                          type_=self.fp, uniform=Uniformity.LANE, hint='e',
                          predicate=there)
        key = (id(tensor), first, width,
               col if isinstance(col, int) else ('col', self.slot))
        if key not in self.tiles:
            # The anchor is zero: the claim is the address's without it.
            self.tiles[key] = b.load(
                source, self.anchored(_address(b, tensor, first, col)),
                type_=ScalarType(self.section.dtype, width), align=claim,
                uniform=Uniformity.LANE, hint='e', predicate=there)
        return b.extract(self.tiles[key], row - first, hint='e')

    def span(self, tensor):
        """The columns of the lanes' that `tensor` has, as `(first, end)`, or
        None where it has them all."""
        c0, c1 = self.across
        first, end = (max(c0, int(tensor.bbox.lower()[1])),
                      int(tensor.bbox.upper()[1]))
        return None if first == c0 and end >= c1 else (first, end)

    def there(self, tensor):
        """Whether the lane reads the column of `tensor` that `narrowed`
        gives it, None where every lane does (`_SlotTrip.there`)."""
        return None

    def narrowed(self, tensor, col):
        """The column a lane reads of a tensor that has not all of the
        output's: its own, or the first of them that the tensor has where it
        has none for the lane -- numbers of the element's that nothing takes
        from it (`windowed`, `element_group.plan_exchange`)."""
        span = self.span(tensor)
        if col is not self.col or span is None:
            return col
        key = (*span, self.slot)
        if key not in self.narrow:
            b, (first, end) = self.builder, span
            inside = b.op('lt', BOOL, col, end, hint='n')
            if first > self.across[0]:
                inside = b.op('and', BOOL, inside, b.op(
                    'ge', BOOL, col, first, hint='n'), hint='n')
            self.narrow[('in', *key)] = inside
            self.narrow[key] = b.op('select', INDEX, inside, col, first,
                                    hint='p')
        return self.narrow[key]

    def covered(self, tensor, row, col):
        """An entry of a column that is no aligned access, out of those that
        cover it: the slot form's (`_SlotTrip.covered`), else None."""
        return None

    def anchored(self, index):
        """`index` plus the walk's anchor, where there is one."""
        if self.anchor is None:
            return index
        return _index(self.builder, 'add', index, self.anchor, 'a')

    def rechain(self) -> None:
        """A new anchor for the next tile of rows the walk reads, formed after
        the arithmetic so far (`chain`, `last`): the AMDGPU backend's
        instruction selection otherwise puts every read of a block ahead of
        its FMAs -- the walk's rows all at once -- and no scheduling barrier
        moves them back."""
        if self.chain is None or self.last is None or self.anchor is None:
            return
        # A zero, whatever each lane holds in the value it is formed after.
        self.anchor = self.builder.rawexpr(
            self.chain, self.last, type_=INDEX, hint='anc', pure=False,
            movable=False, alike=True)

    def reanchor(self) -> None:
        """A new anchor for what follows (`element_group.lane_anchors`): a
        zero the compiler cannot see through, of the pass's column and of how
        many anchors the pass has had, so that no two are one value.  At every
        walk: two walks reading the same rows of the element -- the faces of
        `localFluxAll` -- read them at addresses the compiler cannot tell are
        the same, and reads them in each walk again rather than once for all
        of them, held from the first to the last."""
        if self.anchor_seed is None:
            return
        b = self.builder
        spelled = self.context.target.lexic.opaque_zero('{0}')
        seed = _index(b, 'add', self.anchor_seed, self.anchor_count, 'sd')
        self.anchor_count += 1
        self.anchor = b.rawexpr(
            spelled, *(() if '{0}' not in spelled else (seed,)),
            type_=INDEX, hint='anc', pure=False, movable=False,
            crosslane='{0}' in spelled, alike=True)

    def number(self, product, row, k, value):
        """The operator's nonzero `(row, k)` of `product` (`values`):
        `value`, the description's number, as a literal; the number the
        kernel is handed, read from the operator's memory at an address
        every lane shares, which the compiler reads once for the wave (a
        scalar load on AMD); or `value` from the range's table, read a
        warp's width at a time, an element a lane, and handed to every lane
        from the lane that holds it."""
        b = self.builder
        if self.values == 'literal':
            return b.const(value, self.fp)
        if self.values == 'memory':
            tensor = product.first.tensor
            # An operator stored sparse, at the place it stores the nonzero
            # (`Tensor.linear_index`): the nodal branch's reflection of a
            # face's trace, stored by its entries.
            at = (_address(b, tensor, row, k) if tensor.is_dense()
                  else int(tensor.linear_index((row, k))))
            return b.load(_bound(b, self.symbols[id(tensor)]),
                          self.anchored(at), type_=self.fp, hint='k')
        lanes = self.group.elements
        at = len(self.sequence)
        self.sequence.append(value)
        first = at - at % lanes
        if self.block is None or self.block[0] != first:
            # A block read where the target has one -- one message for the
            # sub-group, at an address all of it shares -- and otherwise
            # each lane its element of the block.
            run = self.context.target.lexic.sub_group_run(
                self.fp.base.ctype(), 1, f'{self.table} + {{0}}')
            if run is not None:
                read = b.rawexpr(f'{run[1]}[0]', self.anchored(first),
                                 type_=self.fp, hint='kt', pure=True,
                                 movable=False, crosslane=True,
                                 uniform=Uniformity.LANE)
            else:
                index = _index(b, 'add', b.thread_id('x'), first, 't')
                read = b.rawexpr(f'{self.table}[{{0}}]', self.anchored(index),
                                 type_=self.fp, hint='kt', pure=True,
                                 movable=False, uniform=Uniformity.LANE)
            self.block = (first, read)
        return b.lane_broadcast(self.block[1], at - first, lanes, hint='k')

    def begin_table(self, rows) -> None:
        """The `table` form's table for the range `rows`: named by what
        decides its numbers -- the section, the range, the warp's width and
        the operators' nonzeros -- before they are known, since every read
        names it (`end_table`)."""
        if self.values != 'table':
            return
        from tensorforge.plan.tables import module_table_name
        # In the section's order of its products: an `id` says nothing
        # another process would repeat.
        nonzeros = tuple(
            tuple((i, tuple(ks)) for i, ks in
                  sorted(self.cones.nonzeros[id(p)].items()))
            for step in self.section.steps for p in step.products
            if p.kind is self.kinds.OPERATOR)
        key = (self.section.shape(), tuple(rows), self.group.elements,
               self.cones.cols, nonzeros)
        self.table = module_table_name('mel', self.section.dtype, key)
        self.sequence = []
        self.block = None

    def end_table(self) -> None:
        """The range's table, padded to the warp's width: what the last
        block's lanes past its numbers read."""
        if self.values != 'table' or self.table is None:
            return
        if not self.sequence:
            # A range that read no number -- a phase of copies alone.
            self.table, self.block = None, None
            return
        lanes = self.group.elements
        numbers = tuple(self.sequence) + (0.0,) * (-len(self.sequence)
                                                   % lanes)
        known = self.tables.get(self.table)
        if known is not None and known != numbers:
            raise InternalError(f'{self.table}: two sequences of the lanes '
                                f'form\'s numbers under one name')
        self.tables[self.table] = numbers
        self.context.module_tables[self.table] = numbers
        self.table, self.block = None, None

    def entry(self, product, row):
        """An operator product's operand at `row` of the column, or None
        where it is zero: held, computed by the mixing step that writes it,
        or read from the element's memory (`Cones.source`)."""
        source = self.cones.source(product)
        if source is None:
            # At the lane's own column: `mixed` names those it reads.
            key = (id(product.second.tensor), row, ('col', self.slot))
            if key not in self.here:
                self.here[key] = self.own(product.second.tensor, row,
                                          self.col)
            return self.here[key]
        held = self.columns.get(id(source))
        if held is not None:
            return held.get((row, self.slot))
        if source.kind is not self.kinds.MIXING:
            raise InternalError(f'{source.dest.alias} at row {row} read by '
                                f'the lanes form before it holds it')
        key = (id(source), row, self.slot)
        if key not in self.here:
            self.here[key] = self.mixed(source, row)
        return self.here[key]

    def mixed(self, step, row):
        """A mixing step's destination at `row` of the column, or None where
        none of its products adds into the row: each product's row of the
        element's operand times the column of its small one."""
        b, fp = self.builder, self.fp
        total = None
        for p in step.products:
            if not p.rows[0] <= row < p.rows[1]:
                continue
            part = None
            for q in range(*p.depth):
                key = (id(p.first.tensor), row, q)
                if key not in self.here:
                    self.here[key] = self.own(p.first.tensor, row, q)
                g = self.here[key]
                key = (id(p.second.tensor), q, self.slot)
                if key not in self.small:
                    self.small[key] = self.own(p.second.tensor, q, self.col)
                s = self.small[key]
                if p.scalar is not None:
                    # A scaled product: its factor in the small operand's
                    # column, once a pass.
                    key = ('scaled', id(p), q, self.slot)
                    if key not in self.small:
                        self.small[key] = b.op('mul', fp, s, self.factor(p),
                                               hint='s')
                    s = self.small[key]
                part = (b.op('mul', fp, g, s, hint='t') if part is None
                        else b.op('fma', fp, g, s, part, hint='t',
                                  attrs=self.fma_attrs))
            part = self.windowed(part, p, step)
            total = part if total is None else b.op('add', fp, total, part,
                                                    hint='t')
        return total

    def windowed(self, value, product, step):
        """`value`, or zero where the column is outside the product's
        columns -- a product adding into a window of what the step's lanes
        hold (`Cones.breadth`)."""
        if product.cols == self.cones.breadth(step):
            return value
        b = self.builder
        c0, c1 = product.cols
        inside = b.op('and', BOOL, b.op('ge', BOOL, self.col, c0, hint='in'),
                      b.op('lt', BOOL, self.col, c1, hint='in'), hint='in')
        return b.op('select', self.fp, inside, value,
                    b.const(0.0, self.fp), hint='w')

    def factor(self, product):
        """A scaled product's factor (`element_group.Product.scalar`): its
        number where the description has it, else the value the kernel is
        handed (`_scalar`) -- once a pass."""
        key = ('factor', id(product.scalar.tensor),
               *map(int, product.scalar.offset))
        if key not in self.small:
            self.small[key] = _scalar(self, product.scalar)
        return self.small[key]

    def folds(self, product) -> bool:
        """Whether a scaled operator product's factor is folded into its
        operator's numbers -- a number the description holds, and the
        numbers literals (`number`) -- rather than multiplied into its
        operand (`scaled`)."""
        return (product.scalar.tensor.has_values()
                and self.values == 'literal')

    def scaled(self, product, k, x):
        """`x`, a scaled operator product's operand at contraction index `k`
        of the column being written, times the product's factor: once a
        walk, for every row the index's numbers add into (`walk`)."""
        key = (id(product), k, self.slot)
        if key not in self.times:
            self.times[key] = self.builder.op('mul', self.fp, x,
                                              self.factor(product), hint='a')
        return self.times[key]

    def materialized(self, product) -> bool:
        """Whether an operator step or a scaled copy writes the product's
        operand: a column the walk holds while the product reads it."""
        source = self.cones.source(product)
        return source is not None and source.kind is not self.kinds.MIXING

    def mixes_held(self, product) -> bool:
        """Whether an operator product's operand is a mixing step's that
        mixes an intermediate -- the slot form's (`element_group.
        slots_plan`), the corrector's flux of a face's jump: the product
        runs alone, the intermediate's column held while it does (`hold`),
        its other columns shuffled from the lanes that hold them."""
        source = self.cones.source(product)
        return (source is not None and source.kind is self.kinds.MIXING
                and any(q.first.tensor.is_tmp for q in source.products))

    def value(self, step, rows):
        """The column of `step`'s value at `rows` -- (row, slot) -> value,
        None for zero -- that a product holds while it reads it (`walk`) or
        the slot form shuffles (`hold`): onto the value of the step it adds
        onto (`Cones.prior`), an operator step's walk, a scaled copy's rows
        (`copied`).  Computed once where several read it and the form holds it
        (`kept`): the layers of a Bernstein lift, each added into the volume's
        and the next one's operand."""
        if self.kept is not None and self.cones.readers.get(id(step), 0) > 1:
            if id(step) not in self.kept:
                need = set(rows) | set(self.need.get(id(step), ()))
                self.kept[id(step)] = self.computed(step, sorted(need))
            whole = self.kept[id(step)]
            return {(i, j): whole[(i, j)] for i in rows
                    for j in range(len(self.cols))}
        return self.computed(step, rows)

    def computed(self, step, rows):
        """`value`, computed."""
        slots = range(len(self.cols))
        prior = self.cones.prior(step)
        acc = (self.value(prior, rows) if prior is not None
               else {(i, j): None for i in rows for j in slots})
        if step.kind is self.kinds.OPERATOR:
            return self.walk(step, rows, acc)
        if step.kind is self.kinds.SCALE:
            return self.copied(step, rows, acc)
        raise InternalError(f'{step.dest.alias}, a mixing step\'s, held by '
                            f'the lanes form')

    def copied(self, step, rows, acc):
        """`acc` plus a scaled copy into an intermediate at `rows` of the
        pass's columns: its source's rows within its window times its
        factor -- the element's own, read from its memory, or a value the
        lane computes (`value`) -- or an operator step's value walked into
        `acc` where the copy takes it unscaled and alone
        (`Cones.walks_into`): the corrector's jump, a face's own trace and
        the neighbour's reflected, one column of the face's rows."""
        b, fp = self.builder, self.fp
        slots = range(len(self.cols))
        for p in step.products:
            low = int(p.first.bbox.lower()[0])
            high = int(p.first.bbox.upper()[0])
            mine = [i for i in rows if low <= i < high]
            source = self.cones.source(p)
            if source is not None and self.cones.walks_into(step, p):
                acc = self.walk(source, mine, acc)
                continue
            held = None if source is None else self.value(source, mine)
            scale = None if p.second is None else _scalar(self, p.second)
            self.tiles, self.covers = {}, {}
            for j in slots:
                self.slot = j
                for i in mine:
                    x = (self.own(p.first.tensor, i, self.col)
                         if held is None else held.get((i, j)))
                    if x is None:
                        continue
                    old = acc.get((i, j))
                    if scale is None:
                        acc[(i, j)] = (x if old is None else b.op(
                            'add', fp, old, x, hint='y'))
                    else:
                        acc[(i, j)] = (
                            b.op('mul', fp, x, scale, hint='y') if old is None
                            else b.op('fma', fp, x, scale, old, hint='y',
                                      attrs=self.fma_attrs))
            self.tiles, self.covers, self.slot = {}, {}, 0
        return acc

    def hold(self, step) -> list:
        """The column a lane holds of each intermediate the mixing `step`
        mixes, at the rows the cone needs of it (`value`): what the slot
        form's shuffles bring the other lanes of the element (`own`,
        `_SlotTrip.brought`) -- the corrector's jump of a face, 21 rows at
        o6.  The tensors held, for `release`."""
        held = []
        for p in step.products:
            tensor = p.first.tensor
            if not tensor.is_tmp or id(tensor) in self.holding:
                continue
            source = self.cones.source(p)
            self.holding[id(tensor)] = self.value(
                source, sorted(self.need.get(id(source), ())))
            held.append(id(tensor))
        return held

    def release(self, held) -> None:
        """The columns `hold` took, dropped."""
        for key in held:
            del self.holding[key]

    def walk(self, step, rows, acc, within=None):
        """`acc` -- (row, slot) -> value, None for zero -- plus an operator
        step's products at `rows` of the pass's columns, by the operators'
        nonzeros (`number`): each number taken once for all the columns.
        `within`: at those contraction indices of the products that run
        together alone.

        A product whose operand an operator step or a scaled copy computes
        runs alone: the operand's needed rows into registers (`value`), the
        product, the registers dropped -- and so does one whose operand
        mixes an intermediate in the slot form (`mixes_held`), that
        intermediate's column held.  The others run together by contraction
        index, so that an index's entries -- a row of the element's operand,
        the entry a mixing step computes from it -- are read once for all of
        them."""
        b, fp = self.builder, self.fp
        nonzeros = self.cones.nonzeros
        slots = range(len(self.cols))
        # A walk reads the element's operands for itself: one walk's reads
        # held through the next would be every row of them at once, which the
        # IR would share otherwise (`load_cse`).  Not a fence of the schedule
        # as well: a `__syncwarp()` under the warp's guard of its range has
        # ptxas write the code out twice.
        b.begin_operation(force=True)
        self.reanchor()
        self.times, self.covers = {}, {}

        def add(row, v, x, product, j):
            if x is None:
                return
            x = self.windowed(x, product, step)
            old = acc.get((row, j))
            acc[(row, j)] = (b.op('mul', fp, v, x, hint='x') if old is None
                             else b.op('fma', fp, v, x, old, hint='x',
                                       attrs=self.fma_attrs))
            self.last = acc[(row, j)]

        def each(product, i, k, value, operand):
            """The number `(i, k)` of `product`, once, into every column's
            row `i`, times the column's operand at `k` (`operand`) -- a
            scaled product's factor folded into the number where it is a
            literal one (`folds`), else into the operand, once an index
            (`scaled`)."""
            v = None
            scaled = product.scalar is not None
            folded = scaled and self.folds(product)
            for j in slots:
                self.slot = j
                x = operand(j)
                if x is None:
                    continue
                if scaled and not folded:
                    x = self.scaled(product, k, x)
                if v is None:
                    v = self.number(product, i, k, value * _factor_value(
                        product) if folded else value)
                add(i, v, x, product, j)

        held = [p for p in step.products if self.materialized(p)]
        for p in held:
            source = self.cones.source(p)
            need = sorted(self.need.get(id(source), ()))
            self.columns[id(source)] = self.value(source, need)
            column = self.columns[id(source)]
            for i in rows:
                for k, value in nonzeros[id(p)].get(i, ()):
                    each(p, i, k, value,
                         lambda j, k=k, column=column: column.get((k, j)))
            del self.columns[id(source)]
            b.begin_operation(force=True)
            self.reanchor()
        # A product whose operand mixes an intermediate (`mixes_held`) runs
        # alone too: the intermediate's column held, the product by
        # contraction index -- each index's mixed entry, its shuffles, once
        # for every row it adds to -- the column dropped.
        alone = [p for p in step.products if self.mixes_held(p)]
        for p in alone:
            kept = self.hold(self.cones.source(p))
            indices: Dict[int, list] = {}
            for i in rows:
                for k, value in nonzeros[id(p)].get(i, ()):
                    indices.setdefault(k, []).append((i, value))
            for k in sorted(indices):
                self.here = {}
                for i, value in indices[k]:
                    each(p, i, k, value, lambda j, p=p, k=k: self.entry(p, k))
            self.release(kept)
            self.here, self.tiles = {}, {}
            b.begin_operation(force=True)
            self.reanchor()
        together: Dict[int, list] = {}
        for p in step.products:
            if any(p is h for h in held + alone):
                continue
            for i in rows:
                for k, value in nonzeros[id(p)].get(i, ()):
                    if within is None or k in within:
                        together.setdefault(k, []).append((p, i, value))
        tile, self.reading = None, set(together)
        for k in sorted(together):
            self.here = {}
            if k // self.width != tile:
                # A tile of rows read is held while its rows are used, and
                # read after the tile before is computed (`rechain`).
                if tile is not None:
                    self.rechain()
                tile, self.tiles = k // self.width, {}
            for p, i, value in together[k]:
                each(p, i, k, value, lambda j, p=p, k=k: self.entry(p, k))
        self.here, self.tiles, self.reading = {}, {}, None
        self.covers, self.slot = {}, 0
        return acc


def _lane(trip, step) -> None:
    """The lanes form's step into the output: its products added into the
    column's registers (`_LaneTrip.acc`) at the warp's rows, a lane for its
    own element (`_lanes`)."""
    b, fp = trip.builder, trip.fp
    rows = [i for i in range(*trip.rows) if step.rows[0] <= i < step.rows[1]]
    if step.kind is trip.kinds.OPERATOR:
        trip.acc = trip.walk(step, rows, trip.acc)
        return
    # The slot form's mixing of an intermediate into the output: its column
    # held while the rows are mixed (`_LaneTrip.hold`).
    kept = trip.hold(step)
    for i in rows:
        trip.here = {}
        for j in range(len(trip.cols)):
            trip.slot = j
            part = trip.mixed(step, i)
            if part is not None:
                old = trip.acc.get((i, j))
                trip.acc[(i, j)] = (part if old is None
                                    else b.op('add', fp, old, part,
                                              hint='q'))
    trip.release(kept)
    trip.here, trip.slot = {}, 0


def _column(trip) -> None:
    """The output's columns of the pass at the warp's rows: the rows its
    steps write read once where they accumulate -- every row where the
    first assigns -- each step added in turn (`_lane`), and written
    back through the lane's pointers under its mask, column by column.

    A sum the output takes once (`element_group.GroupSection.gathered`)
    starts from zero, the output's rows read and added behind it."""
    b = trip.builder
    cones = trip.cones
    steps = cones.outputs
    tensor = steps[0].dest
    lo, hi = cones.rows
    write = cones.written(
        [i for i in range(*trip.rows) if lo <= i < hi])
    slots = range(len(trip.cols))
    trip.tiles, trip.acc = {}, {}
    late = trip.section.gathered and not steps[0].assigns
    for j in slots:
        trip.slot = j
        for i in write:
            trip.acc[(i, j)] = (None if steps[0].assigns or late
                                else trip.own(tensor, i, trip.col))
    trip.tiles, trip.slot = {}, 0
    for step in steps:
        _lane(trip, step)
    if late:
        trip.tiles = {}
        for j in slots:
            trip.slot = j
            for i in write:
                old = trip.own(tensor, i, trip.col)
                part = trip.acc[(i, j)]
                trip.acc[(i, j)] = (old if part is None else b.op(
                    'add', trip.fp, old, part, hint='q'))
        trip.tiles, trip.slot = {}, 0
    # What is written under the lane's mask, held where it is computed, where
    # the target says how (`Lexic.opaque_value`), a walk holds a column an
    # operator step computes -- the flux kernels' faces -- and the numbers
    # are literals: AMD's compiler otherwise sinks each value, and the FMAs
    # it takes, into its write's guard, and the column's reads of the element
    # came out every row at once.  Where no step's column is held -- the
    # volume -- the sunk sums read registers that hold anyway, and held they
    # cost: 248 VGPRs and no AGPRs for the o6 F32 volume on gfx942 as they
    # are, 256 and 176 held.  Numbers read from memory are scalar loads,
    # which the backend then gathers ahead of the held arithmetic: the o4 F64
    # localFluxAll on gfx942 traded 3.7 kB of VGPR spill for 1228 SGPRs.
    # Where `_write` holds every value on its own (`_holds`), the tile it
    # packs is not held again: each of its values is held where it is
    # computed already.
    held_columns = any(trip.materialized(p) for step in trip.section.steps
                       for p in step.products)
    spelled = (trip.context.target.lexic.opaque_value('{0}')
               if (trip.mask is not None and held_columns
                   and trip.values == 'literal'
                   and _holds(trip) is None) else None)

    def held(value, type_):
        if spelled is None:
            return value
        return b.rawexpr(spelled, value, type_=type_, hint='w', pure=False,
                         movable=False)

    _write(trip, tensor, write, trip.acc, held)


def _holds(trip) -> Optional[str]:
    """How the target holds a value where it is computed
    (`Lexic.opaque_value`, a template over `{0}`), where `_write` hands
    every value it writes through it (`element_group.lane_holds`): AMD at
    F32 with packed FP32 arithmetic, whose vectorizer pairs the walk's FMA
    chains behind a written tile otherwise.  None elsewhere."""
    from tensorforge.plan.element_group import lane_holds
    if not lane_holds(trip.context):
        return None
    return trip.context.target.lexic.opaque_value('{0}')


def _write(trip, tensor, write, values, held=None, masked=True) -> None:
    """`values` -- `(row, slot)` -> a value, None for zero -- at rows
    `write` of the pass's columns of `tensor`, through the lane's pointers
    under its mask -- not `masked` where the caller writes under it: a whole
    tile one access where it is one (`claim`), what is left of one by halves
    where the trip stores so (`writes`).  What a later pass adds to waits for
    it (`_Carried.settle`).  `held` hands a value
    through what keeps it where it is computed.  Where the target's
    vectorizer would pair the FMA chains behind what is written (`_holds`),
    every value is handed through the target's hold on its own, ahead of
    the tile it is packed into: the vectorizer's tree ends there."""
    b, fp = trip.builder, trip.fp
    if trip.carried is not None:
        write, values = trip.carried.settle(trip, tensor, write, values)
    if trip.areas is not None and trip.areas.holds(tensor):
        trip.areas.put(trip, tensor, write, values)
        if trip.areas.writes(tensor):
            return
    from tensorforge.plan.element_group import unstored
    if unstored(tensor):
        return
    target = _bound(b, trip.symbols[id(tensor)])
    lower = int(tensor.bbox.lower()[0])
    held = held or (lambda value, type_: value)
    spelled = _holds(trip)

    def each(value):
        if value is None:
            return b.const(0.0, fp)
        if spelled is None:
            return value
        return b.rawexpr(spelled, value, type_=fp, hint='w', pure=False,
                         movable=False)

    predicate = trip.stores(tensor) if masked else None
    for j in range(len(trip.cols)):
        col = trip.placed(tensor, trip.cols[j])
        done = set()
        for i in write:
            if i in done or (i, j) not in values:
                continue
            for width in trip.writes:
                first = i - (i - lower) % width
                tile = list(range(first, first + width))
                claim = trip.claim(tensor, first, width)
                if claim is not None and all((r, j) in values and r not in done
                                             for r in tile):
                    break
            else:
                claim = None
            if claim is not None:
                # A whole tile written: one access.
                parts = [each(values[(r, j)]) for r in tile]
                vector = ScalarType(trip.section.dtype, width)
                b.store(target, held(b.pack(vector, *parts, hint='q'),
                                     vector),
                        _address(b, tensor, first, col),
                        predicate=predicate, align=claim)
                done.update(tile)
                continue
            b.store(target, held(each(values[(i, j)]), fp),
                    _address(b, tensor, i, col), predicate=predicate)
            done.add(i)


def _scaled(trip, step, masked=True) -> None:
    """A scaled copy at the pass's columns (`element_group.Kind.SCALE`):
    `dest (+)= first * s` at each row of `first`'s window -- the phase's
    output where the pass holds the row (`acc`), else read from the element's
    memory -- and written back as the pass's output is (`_write`).  Rows of
    an accumulation whose part is a known zero are not touched.

    What a copy makes of the phase's output is what the pass holds of it from
    there on: the next copy may read it.  Not where the caller writes under
    the lane's mask (`masked`), which is the only place then that has it."""
    b, fp = trip.builder, trip.fp
    for p in step.products:
        source, dest = p.first.tensor, p.dest.tensor
        scale = None if p.second is None else _scalar(trip, p.second)
        rows = range(int(p.first.bbox.lower()[0]),
                     int(p.first.bbox.upper()[0]))
        held = trip.holds is not None and trip.holds is source
        values = {}
        trip.tiles = {}
        for j in range(len(trip.cols)):
            trip.slot = j
            for i in rows:
                x = (trip.acc[(i, j)] if held and (i, j) in trip.acc
                     else trip.own(source, i, trip.col))
                if x is None:
                    if not p.add:
                        values[(i, j)] = None
                    continue
                if p.add:
                    old = trip.own(dest, i, trip.col)
                    values[(i, j)] = (
                        b.op('add', fp, old, x, hint='y') if scale is None
                        else b.op('fma', fp, x, scale, old, hint='y',
                                  attrs=trip.fma_attrs))
                else:
                    values[(i, j)] = (x if scale is None else
                                      b.op('mul', fp, x, scale, hint='y'))
        trip.tiles, trip.slot = {}, 0
        _write(trip, dest, list(rows), values, masked=masked)
        if dest is trip.holds and masked:
            trip.acc.update(values)
        elif dest is trip.holds:
            for cell in values:
                trip.acc.pop(cell, None)


def _factor_value(product) -> float:
    """A scaled product's factor as the description holds it."""
    from tensorforge.plan.element_group import known_number
    return known_number(product.scalar)


def _lanes(trip) -> None:
    """A trip of the lanes form: warp `w` takes the output's columns of
    class `w % classes`, one after another, at the rows of range
    `w / classes`, each lane for its own element (`element_group.Lanes`).

    The loop over a class's columns has constant bounds and the ranges
    are guards that say what share of the threads takes them
    (`lanes_active`), so that the emitter counts the average warp's
    work (`analysis.pipeline.executed_flops`)."""
    b = trip.builder
    plan = trip.group.lanes
    c0, c1 = trip.cones.cols
    width = c1 - c0
    classes = plan.classes
    warp = b.thread_id('y')
    kind = (b.op('rem', INDEX, warp, classes, hint='cls') if classes > 1
            else 0)
    part = (b.op('div', INDEX, warp, classes, hint='part')
            if len(plan.ranges) > 1 else 0)
    trips = -(-width // classes)
    # A pass takes `columns` of a class's columns at once; the plan has them
    # divide its trips, and every class's columns exist where they are more
    # than one (`element_group.lanes_plan`).
    columns = plan.columns
    passes = trips // columns

    from tensorforge.plan import element_group
    anchors = element_group.lane_anchors(trip.context)
    lexic = trip.context.target.lexic

    def range_body(rows):
        trip.rows = rows
        trip.need = trip.cones.need(range(*rows))
        trip.begin_table(rows)
        # Rolled: the columns could be written out, and what one reads of the
        # element is read again by the next rather than held across all of
        # them (`passes.licm`) -- by the compiler too, which would otherwise
        # write the few trips out and overlap the columns (`unroll=1`).
        with b.for_(0, passes, 1, hint='c', rolled=True, unroll=1) as loop:
            first = b.op('mul', INDEX, loop.induction, columns * classes,
                         hint='p')
            cols = [_index(b, 'add', _index(b, 'add', first, kind, 'p'),
                           c0 + j * classes, 'p') for j in range(columns)]
            spelled = lexic.opaque_zero('{0}') if anchors else None
            trip.anchor = None
            trip.anchor_seed = (None if spelled is None
                                else loop.induction)
            trip.anchor_count = 0
            trip.reanchor()

            def column():
                trip.cols, trip.slot = cols, 0
                trip.small, trip.narrow = {}, {}
                if trip.computes:
                    _column(trip)
                for step in trip.fused:
                    _scaled(trip, step)

            if width % classes == 0:
                column()
            else:
                with b.if_(b.op('lt', BOOL, cols[0], c1, hint='in'),
                           attrs=_lanes_active(width, classes * trips)):
                    column()
        trip.anchor, trip.anchor_seed = None, None
        trip.end_table()

    if len(plan.ranges) == 1:
        range_body(plan.ranges[0])
        return
    for n, rows in enumerate(plan.ranges):
        with b.if_(b.op('eq', BOOL, part, n, hint='part'),
                   attrs=_lanes_active(1, len(plan.ranges))):
            range_body(rows)


def _copies(group, scales):
    """`group` cut to the scaled copies `scales` alone: a pass of its own
    over their columns, each read from the element's memory (`_chained`)."""
    from tensorforge.plan import element_group
    outputs = []
    for step in scales:
        if not any(o is step.dest for o in outputs):
            outputs.append(step.dest)
    copies = dataclasses.replace(group.section, steps=tuple(scales),
                                 outputs=tuple(outputs))
    rows = element_group.Cones(copies).rows
    return dataclasses.replace(group, section=copies,
                               lanes=element_group.Lanes(1, (rows,), 0))


def _chained(builder, context, group, symbols) -> list:
    """A trip of a chained section in the lanes form
    (`element_group.Lanes.phases`): its phases one after another, each over
    all its output's columns in the one warp -- a lane reads back what it
    wrote in the phases before -- the scaled copies of a phase's output in
    its column pass, from the registers that hold it, and a phase of copies
    alone a pass of its own.  A scaled copy into what the phase's own steps
    read (`late`) is a pass of its own after the phase's: a column pass
    mixes every column of what it reads, so a column added into ahead of
    the next pass would be read back by it changed -- the nodal branch's
    fused predictor, whose first order reads `Q` and adds into it
    (`element_group.read_then_added`).  The phases' trips, for their
    tables."""
    section = group.section
    trips = []
    for phase, plan in zip(section.phases(), group.lanes.phases):
        read = {id(t) for s in phase.main for t in s.reads()}
        late = tuple(s for s in phase.scales if id(s.dest) in read)
        fused = tuple(s for s in phase.scales if all(s is not x for x in late))
        if phase.main:
            sub = dataclasses.replace(
                group, section=section.phase_section(phase), lanes=plan)
        else:
            sub = _copies(group, fused)
        passes = [(sub, fused)]
        if late:
            passes.append((_copies(group, late), late))
        for sub, scales in passes:
            trip = _LaneTrip(builder, context, sub, symbols)
            trip.fused = scales
            _lanes(trip)
            trips.append(trip)
    return trips

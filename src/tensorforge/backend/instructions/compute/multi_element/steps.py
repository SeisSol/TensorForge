# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the lowerings of a trip share (`_Trip`), and those that keep one
round of the block's warps: the FMA forms (`_fma`, `_per_output`, `_mix`) and
the synchronous matrix engine (`_matrix`), with the writes of an output's box
(`_output_put`, `_bulk_output`)."""

from __future__ import annotations

import contextlib
from typing import Dict

from tensorforge.backend import elementmask
from tensorforge.backend.instructions.compute.multi_element.access import (
    UNROLL, WORD, _address, _as_float, _as_word, _bound, _box_index, _index,
    _of_word, _split_address)
from tensorforge.backend.instructions.compute.multi_element.roles import (
    _rowless)
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Participants,
                                          ScalarType, Uniformity)
from tensorforge.common.basic_types import GeneralLexicon
from tensorforge.common.exceptions import InternalError


class _Trip:
    """What the lowerings of one trip share: the warp's element and its
    mask, the group's buffers, and how to read and write an operand."""

    def __init__(self, builder, context, group, symbols, operators,
                 tables=None):
        self.builder = builder
        self.context = context
        self.group = group
        self.section = group.section
        self.fp = ScalarType(self.section.dtype)
        #: No branch by a lane whose two arms both give a value, which
        #: Intel's compiler breaks (`Options.split_predicated_load`).
        self.unbranched = context.get_user_options().split_predicated_load
        self.lane = builder.thread_id('x')
        # The warp's element where a warp is one; in the tile's layouts
        # (`_rowless`), where the warps are their roles' members, its place
        # among the block's warps -- the modulo would put a warp past the
        # elements in another's place: tcgen05's star warps past the
        # elements in the first band's, its A's full side short of their
        # arrivals and the block hung.
        self.slot = (builder.thread_id('y') if _rowless(self.section) else
                     builder.op('rem', INDEX, builder.thread_id('y'),
                                group.elements, hint='slot'))
        self.symbols = symbols
        self.operators = operators
        #: A sparse step's tables, by its terms (`MultiElementOperators`).
        self.tables = tables or {}
        #: The block's tensor memory, where a step is tcgen05's
        #: (`MultiElementOperators.tmem`).
        self.tmem = None
        #: The trip's stage of D for its tcgen05 steps (`_d_stage`), once the
        #: first of them asks for it.
        self.dstage = None
        #: The prepared rings of the steps whose B streams prepared, by the
        #: step's `id` (`MultiElementOperators.rings`), and the block's count
        #: of its trips, once a ring asks for it (`_trip_count`).
        self.rings: Dict[int, object] = {}
        self.trips = None
        #: The high-order tile's I in chunks, where it streams them
        #: (`MultiElementOperators.chunks`, `_InputChunks`).
        self.chunks = None
        #: The shared memory of wgmma's folded star step's ring of A, by the
        #: step's `id` (`_wgmma_star`).
        self.stars: Dict[int, object] = {}
        #: The staged columns of a step's output for its bulk reductions,
        #: by the step's `id` (`_output_box`).
        self.boxes: Dict[int, object] = {}
        #: Whom the lowerings' barriers meet: the block, or the element
        #: warps' role where a producer fills the inputs (`_ring`).
        self.meet = Participants.BLOCK
        self.buffers: Dict[int, object] = {}
        #: The block's pointer tables, by output (`publish`).
        self.pointers: Dict[int, object] = {}
        # The warp's element's mask, which every write of an output runs
        # under.  The element group's traversal is text, and its mask a
        # name: the warp's own, since a warp is its element.
        mask, name = elementmask.active()
        if mask is None and name is not None and self.section.outputs:
            mask = builder.extern_value(name, BOOL, uniform=Uniformity.MULT,
                                        hint='active')
        self.mask = mask

    def at(self, buffer, row, col):
        """The index of `(row, col)` of the warp's element in `buffer`."""
        b = self.builder
        base = b.op('mul', INDEX, self.slot, buffer.per_element, hint='b')
        return _index(b, 'add', base, _box_index(
            b, row, col, (buffer.rows[0], buffer.cols[0]), buffer.pitch),
            'a')

    def read(self, sub, row, col):
        """`(row, col)` of an operand of a product: the staged operator, or
        the warp's element's rows of a buffer."""
        tensor = sub.tensor
        staged = self.operators.get((id(tensor), None))
        if staged is not None:
            return self.builder.load(staged,
                                     _address(self.builder, tensor, row,
                                              col),
                                     type_=self.fp, hint='k')
        buffer = self.section.buffer(tensor)
        return self.builder.load(self.buffers[id(tensor)],
                                 self.at(buffer, row, col), type_=self.fp,
                                 hint='g')

    def write(self, step, row, col, total) -> None:
        """The warp's element's `(row, col)` of the step's destination: its
        intermediate's buffer, or its output in memory under its mask --
        added to what is there where the step accumulates."""
        b = self.builder
        tensor = step.dest
        if tensor.is_tmp:
            target = self.buffers[id(tensor)]
            at = self.at(self.section.buffer(tensor), row, col)
            predicate = None
        else:
            target = _bound(b, self.symbols[id(tensor)])
            at = _address(b, tensor, row, col)
            predicate = self.mask
        if not step.assigns:
            old = b.load(target, at, type_=self.fp, hint='q')
            total = b.op('add', self.fp, old, total, hint='q')
        b.store(target, total, at, predicate=predicate)

    def publish(self, tensor) -> None:
        """The warp's element's pointer to the output `tensor`, into the
        block's table at the warp's slot, by one lane: null where the
        element is masked, so that nothing is written through it."""
        b = self.builder
        b.store(self.pointers[id(tensor)], _as_word(self, tensor), self.slot,
                predicate=b.op('eq', BOOL, self.lane, 0, hint='in'))

    def pointer(self, tensor, element):
        """Element `element`'s pointer to the output `tensor`, from the
        block's table (`publish`), and whether it has one -- null where the
        element is masked.  Read as the binding it is, a pointer to the
        output (`IRBuilder.decl_expr`)."""
        b = self.builder
        word = b.load(self.pointers[id(tensor)], element, type_=WORD,
                      hint='p')
        return _of_word(self, tensor, word), b.op('ne', BOOL, word, 0,
                                                  hint='in')


def _product(trip, product, row, col):
    """`sum_k first(row, k) second(k, col)` over the product's contraction:
    written out where it is short, a loop where it is not."""
    b = trip.builder
    lo, hi = product.depth
    if hi - lo <= UNROLL:
        total = None
        for k in range(lo, hi):
            a = trip.read(product.first, row, k)
            x = trip.read(product.second, k, col)
            total = (b.op('mul', trip.fp, a, x, hint='x') if total is None
                     else b.op('fma', trip.fp, a, x, total, hint='x'))
        return total
    with b.for_(lo, hi, 1, inits=(0.0,), types=(trip.fp,),
                hint='l') as inner:
        k = inner.induction
        a = trip.read(product.first, row, k)
        x = trip.read(product.second, k, col)
        inner.yield_(b.op('fma', trip.fp, a, x, inner.iter_args[0],
                          hint='x'))
    return inner.result


def _lanes_active(active: int, of: int) -> tuple:
    """A guard's statement of how many of `of` lane slots take it, which the
    emitter's flop count reads (`BuildMetrics.emitted_flops`)."""
    return (('lanes_active', (active, of)),)


def _chunks(trip, count: int, body) -> None:
    """`body(o)` for the outputs `o < count`, a lane an output: the warp's
    lanes in chunks, a loop of constant bounds over them -- which the
    emitter counts the trips of, as it cannot a loop from the lane -- and
    in the last chunk the lanes past the end held off."""
    b = trip.builder
    lanes = trip.group.threads
    chunks = -(-count // lanes)
    with b.for_(0, chunks, 1, hint='c') as loop:
        o = b.op('add', INDEX, trip.lane,
                 b.op('mul', INDEX, loop.induction, lanes, hint='o'),
                 hint='o')
        if count % lanes == 0:
            body(o)
            return
        with b.if_(b.op('lt', BOOL, o, count, hint='in'),
                   attrs=_lanes_active(count, chunks * lanes)):
            body(o)


def _per_output(trip, step) -> None:
    """The FMA forms: the warp of an element computes the element's outputs
    of the step, a lane an output, summing the step's products -- each only
    in its own window of the destination, and reading nothing outside it.
    An operator product reads its operator as stored, every entry of its
    window; a step whose operators' nonzeros are known walks those instead
    (`_sparse`)."""
    b = trip.builder
    rows, cols = step.rows, step.cols
    height = rows[1] - rows[0]
    count = height * (cols[1] - cols[0])

    def outputs(index):
        row = _index(b, 'add', b.op('rem', INDEX, index, height,
                                    hint='i'), rows[0], 'i')
        col = _index(b, 'add', b.op('div', INDEX, index, height,
                                    hint='j'), cols[0], 'j')
        total = None
        for product in step.products:
            if (product.rows, product.cols) == (rows, cols):
                contrib = _product(trip, product, row, col)
            else:
                inside = None
                for value, (lo, hi), whole in (
                        (row, product.rows, rows), (col, product.cols, cols)):
                    if (lo, hi) == whole:
                        continue
                    edge = b.op('and', BOOL,
                                b.op('ge', BOOL, value, lo, hint='in'),
                                b.op('lt', BOOL, value, hi, hint='in'),
                                hint='in')
                    inside = edge if inside is None else b.op(
                        'and', BOOL, inside, edge, hint='in')
                window = ((product.rows[1] - product.rows[0])
                          * (product.cols[1] - product.cols[0]))
                if trip.unbranched:
                    # A lane outside the window computes its first output,
                    # which is stored, and drops it.
                    held = [b.op('select', INDEX, inside, value, lo, hint=name)
                            for value, (lo, _), name in (
                                (row, product.rows, 'i'),
                                (col, product.cols, 'j'))]
                    contrib = b.op('select', trip.fp, inside,
                                   _product(trip, product, *held),
                                   b.const(0.0, trip.fp), hint='x')
                else:
                    guard = b.if_else(inside, types=(trip.fp,),
                                      attrs=_lanes_active(window, count))
                    with guard.then():
                        guard.yield_(_product(trip, product, row, col))
                    with guard.otherwise():
                        guard.yield_(b.const(0.0, trip.fp))
                    contrib = guard.result
            total = contrib if total is None else b.op(
                'add', trip.fp, total, contrib, hint='q')
        trip.write(step, row, col, total)

    _chunks(trip, count, outputs)


def _mix(trip, steps) -> None:
    """Mixing steps of one group operand, block-wide (`element_group`'s
    `mix`): `X_d = G S_d` for each step `d` -- `G` the group operand, `S_d`
    an element's small operand, SeisSol's star for each direction -- a
    thread a row `m = e * width + p` of the products as the matrix tiling
    numbers the group's rows (`_matrix`): element `e`'s column `p`.

    A thread holds column `p` of every step's `S_d` in registers -- the
    star's 27 numbers -- and computes 16 bytes of rows of its column of
    every `X_d` at a time: `G`'s rows read 16 bytes for each `q` of the
    contraction, where its pitch allows (`element_group._pitched`), and each
    `X_d`'s written in one access where the consumer's pitch does -- rows of
    the group 16 bytes times an odd number apart, eight threads' rows on
    eight bank groups.  Rows past the window are written zero: the
    destination's padding, which the tiling's padded K reads.  Where the
    tiling reads a destination in TF32 halves (`element_group.Buffer.
    halves`), each value is split as the tiling would split it, and both
    halves are written, each 16 bytes at a time where the pitch allows.
    The block's threads past the group's rows take more of them: `sets`
    threads a row, each every `sets`-th group of rows."""
    b, fp = trip.builder, trip.fp
    section, group = trip.section, trip.group
    lead = steps[0].products[0]
    source = section.buffer(lead.first.tensor)
    rows, cols, depth = lead.rows, lead.cols, lead.depth
    width = cols[1] - cols[0]
    height = rows[1] - rows[0]
    threads = group.threads * group.elements
    count = group.elements * width
    sets = threads // count
    vec = 16 // section.dtype.size()
    blocks = -(-height // vec)
    rounds = -(-blocks // sets)
    vector = ScalarType(section.dtype, vec)

    def fits(buffer, first):
        # A block's rows one 16-byte access: aligned, and inside the column
        # -- past the window only into its padding.
        lo = first - buffer.rows[0]
        return (vec > 1 and buffer.pitch % vec == 0 and lo % vec == 0
                and lo + blocks * vec <= buffer.pitch
                and (rows[1] == buffer.rows[1] or height % vec == 0))

    tid = _index(b, 'add', b.op('mul', INDEX, b.thread_id('y'),
                                group.threads, hint='t'), trip.lane, 't')
    m = b.op('rem', INDEX, tid, count, hint='m')
    lot = b.op('div', INDEX, tid, count, hint='s')
    e = b.op('div', INDEX, m, width, hint='e')
    col = _index(b, 'add', b.op('rem', INDEX, m, width, hint='p'), cols[0],
                 'p')

    def index(buffer, row, column):
        # Element `e`'s `(row, column)` of `buffer`.
        base = b.op('mul', INDEX, e, buffer.per_element, hint='b')
        return _index(b, 'add', base, _box_index(
            b, row, column, (buffer.rows[0], buffer.cols[0]), buffer.pitch),
            'a')

    with b.if_(b.op('lt', BOOL, lot, sets, hint='in'),
               attrs=_lanes_active(sets * count, threads)):
        # The thread's column of every step's small operand.
        numbers = []
        for step in steps:
            small = section.buffer(step.products[0].second.tensor)
            numbers.append([b.load(trip.buffers[id(small.tensor)],
                                   index(small, q, col), type_=fp, hint='s')
                            for q in range(*depth)])
        loads, stores = fits(source, rows[0]), [
            fits(section.buffer(step.dest), rows[0]) for step in steps]
        last = height - (blocks - 1) * vec

        def block(g):
            first = b.op('mul', INDEX, g, vec, hint='l')
            # Which of the block's rows are the window's: all but in the
            # last block, where `last` are.
            live = [None if v < last else b.op(
                'lt', BOOL, first, height - v, hint='in')
                for v in range(vec)]
            acc = [[None] * vec for _ in steps]
            row = _index(b, 'add', first, rows[0], 'l')
            for k, q in enumerate(range(*depth)):
                at = index(source, row, q)
                if loads:
                    x = b.load(trip.buffers[id(source.tensor)], at,
                               type_=vector, align=16, hint='x')
                    xs = [b.extract(x, v, hint='x') for v in range(vec)]
                else:
                    xs = []
                    for v in range(vec):
                        cell = _index(b, 'add', at, v, 'a')
                        if live[v] is not None:
                            cell = b.op('select', INDEX, live[v], cell, at,
                                        hint='a')
                        xs.append(b.load(trip.buffers[id(source.tensor)],
                                         cell, type_=fp, hint='x'))
                for d in range(len(steps)):
                    w = numbers[d][k]
                    for v in range(vec):
                        acc[d][v] = (b.op('mul', fp, w, xs[v], hint='y')
                                     if acc[d][v] is None else
                                     b.op('fma', fp, w, xs[v], acc[d][v],
                                          hint='y'))
            for d, step in enumerate(steps):
                dest = section.buffer(step.dest)
                target = trip.buffers[id(step.dest)]
                at = index(dest, row, col)
                values = [acc[d][v] if live[v] is None else b.op(
                    'select', fp, live[v], acc[d][v], b.const(0.0, fp),
                    hint='y') for v in range(vec)]
                writes = [(at, values)]
                if dest.halves:
                    # The tiling reads the destination split
                    # (`element_group.Buffer.halves`): each value's TF32
                    # halves, the upper at its cell and the lower past the
                    # group's upper ones -- the split the tiling would make
                    # at every read of the value, made once.
                    from tensorforge.backend.instructions.compute.primitives \
                        import nvidia
                    split = nvidia.tfconvert(b, values)
                    writes = [(at, [_as_float(b, u) for u, _ in split]),
                              (_index(b, 'add', at,
                                      dest.half_offset(group.elements), 'a'),
                               [_as_float(b, l) for _, l in split])]
                for cell, data in writes:
                    if stores[d]:
                        b.store(target, b.pack(vector, *data, hint='y'),
                                cell, align=16)
                        continue
                    for v in range(vec):
                        b.store(target, data[v],
                                _index(b, 'add', cell, v, 'a'),
                                predicate=live[v])

        with b.for_(0, rounds, 1, hint='g') as loop:
            g = _index(b, 'add', b.op('mul', INDEX, loop.induction, sets,
                                      hint='g'), lot, 'g')
            if blocks % sets == 0:
                block(g)
            else:
                with b.if_(b.op('lt', BOOL, g, blocks, hint='in'),
                           attrs=_lanes_active(blocks, rounds * sets)):
                    block(g)


def _step_reads(section, step) -> list:
    """What a step reads, as the barriers between the steps count it: its
    operands -- and, where the star step is folded into it, what the star
    step reads, which it reads now."""
    from tensorforge.plan.element_group import folded, star_mixes
    reads = list(step.reads())
    if folded(section, step):
        for mix in star_mixes(section, step):
            reads += mix.reads()
    return reads


def _units(steps) -> list:
    """The section's steps as they are lowered: a run of `mix` steps of one
    group operand and window together (`_mix`) -- none reading what another
    writes -- every other step alone."""
    def key(step):
        p = step.products[0]
        return (id(p.first.tensor), p.rows, p.cols, p.depth)

    units: list = []
    for step in steps:
        run = units[-1] if units else None
        if (step.lowering == 'mix' and run and run[0].lowering == 'mix'
                and key(run[0]) == key(step)
                and not any(id(t) in {id(s.dest) for s in run}
                            for t in step.reads())):
            run.append(step)
        else:
            units.append([step])
    return units


def _sparse(trip, step) -> None:
    """The `fma` form over the operators' nonzeros (`element_group.Terms`):
    a lane an output, as `_per_output`, each product's operator read only
    where it is not zero.

    The lanes take the outputs in the terms' order -- output `o` is column
    `o % width` of row `order[o / width]`, the rows sorted by how many
    nonzeros they have -- a warp's chunk at a time, written out, since what
    each chunk costs is its own.  For a product, a chunk walks as many steps
    as the longest of its rows has nonzeros there, a loop of constant
    bounds; step `t` adds the `t`-th of the lane's row, `value * G(k, col)`
    with the value and the contraction index `k` from the step's tables,
    and holds off the lanes whose row has fewer.  So a lane executes its
    row's nonzeros and no more, and the guard says how many lanes take it
    (`lanes_active`), which is what the emitter's count reads."""
    b = trip.builder
    section = trip.section
    terms = step.terms
    values, cols, info = trip.tables[id(terms)]
    lanes = trip.group.threads
    c0, c1 = step.cols
    width = c1 - c0
    count = len(terms.order) * width
    fp = trip.fp
    for first in range(0, count, lanes):
        live = min(lanes, count - first)
        o = _index(b, 'add', trip.lane, first, 'o')
        # The chunk's lanes, as the terms' row and the column each takes.
        mine = [divmod(first + lane, width) for lane in range(live)]

        def chunk():
            s = b.op('div', INDEX, o, width, hint='s')
            col = _index(b, 'add', b.op('rem', INDEX, o, width, hint='j'),
                         c0, 'j')
            at = b.op('mul', INDEX, s, terms.stride, hint='r')
            row = b.load(info, at, type_=INDEX, hint='i')
            total = b.const(0.0, fp)
            for p, product in enumerate(step.products):
                p0, p1 = product.cols
                held = [terms.counts[p][r] for r, j in mine
                        if p0 <= c0 + j < p1]
                steps = max(held, default=0)
                if not steps:
                    continue
                first_term = b.load(info, _index(b, 'add', at, 1 + 2 * p,
                                                 'r'), type_=INDEX, hint='f')
                terms_here = b.load(info, _index(b, 'add', at, 2 + 2 * p,
                                                 'r'), type_=INDEX, hint='n')
                group = section.buffer(product.second.tensor)
                source = trip.buffers[id(product.second.tensor)]
                # The lane's column of the group operand, from its row 0:
                # a term reads it at its contraction index.
                base = _index(b, 'sub', trip.at(group, group.rows[0], col),
                              group.rows[0], 'b')
                inside = None
                if (p0, p1) != (c0, c1):
                    inside = b.op('and', BOOL,
                                  b.op('ge', BOOL, col, p0, hint='in'),
                                  b.op('lt', BOOL, col, p1, hint='in'),
                                  hint='in')
                with b.for_(0, steps, 1, inits=(total,), types=(fp,),
                            unroll=True, hint='t') as walk:
                    t = walk.induction
                    held_here = b.op('lt', BOOL, t, terms_here, hint='in')
                    if inside is not None:
                        held_here = b.op('and', BOOL, held_here, inside,
                                         hint='in')

                    def added(**held_off):
                        e = b.op('add', INDEX, first_term, t, hint='e')
                        k = b.load(cols, e, type_=INDEX, hint='l', **held_off)
                        g = b.load(source, b.op('add', INDEX, base, k,
                                                hint='a'),
                                   type_=fp, hint='g', **held_off)
                        return b.op('fma', fp,
                                    b.load(values, e, type_=fp, hint='k',
                                           **held_off),
                                    g, walk.iter_args[0], hint='x')

                    if trip.unbranched:
                        # A lane whose row has fewer terms adds a zero.
                        walk.yield_(added(predicate=held_here, unstored=True))
                    else:
                        guard = b.if_else(held_here, types=(fp,),
                                          attrs=_lanes_active(sum(held),
                                                              steps * live))
                        with guard.then():
                            guard.yield_(added())
                        with guard.otherwise():
                            guard.yield_(walk.iter_args[0])
                        walk.yield_(guard.result)
                total = walk.result
            trip.write(step, row, col, total)

        if live < lanes:
            with b.if_(b.op('lt', BOOL, o, count, hint='in'),
                       attrs=_lanes_active(live, lanes)):
                chunk()
        else:
            chunk()


def _fma(trip, step) -> None:
    """An operator step on the FMA units: over its operators' nonzeros where
    they are known (`_sparse`), over their windows where not."""
    (_sparse if step.terms is not None else _per_output)(trip, step)


def _atom(lowering: str, shape, dtype):
    """The `nvidia.MMAInstr` a matrix step issues: of `shape`, over TF32
    halves for `mma_sync`, in full for `dmma`."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    mode = (nvidia.MMAMode.TF32 if lowering == 'mma_sync'
            else nvidia.MMAMode.DIRECT)
    for atom in nvidia.INSTRS:
        if ((atom.m, atom.n, atom.k) == tuple(shape) and atom.d is dtype
                and atom.mode == mode):
            return atom
    raise InternalError(f'no {lowering} instruction of shape {shape} for '
                        f'{dtype}')


def _a_lane_cells(atom):
    """`slot -> (row, column)` of lane 0's A registers, the rest of A's
    layout a shift: lane `l` holds the cell `l / 4` rows and `l % 4`
    columns past lane 0's (`nvidia.a_fragment_bits`), checked for every
    lane and register rather than assumed."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    cells = nvidia._fragment_cells(atom)
    first = {slot: cell for (slot, lane), cell in cells.items() if lane == 0}
    for (slot, lane), (row, col) in cells.items():
        row0, col0 = first[slot]
        if (row, col) != (row0 + lane // 4, col0 + lane % 4):
            raise InternalError(
                f'the A layout of {atom.name} puts register {slot} of lane '
                f'{lane} at {(row, col)}, which is not a shift of lane 0\'s')
    return dict(sorted(first.items()))


def _matrix(trip, step) -> None:
    """The matrix tiling of an operator step on `MATRIX_MAC`.

    The step's products are one product over the group: M the group's rows
    -- `m = e * width + j`, element `e`'s column `j` of the destination,
    element after element -- N the destination's rows, K each product's
    contraction, the products one after another (`element_group.Step`).  A
    is the group operand's buffer as it stands, row `m` of it an element's
    column, the contraction contiguous -- in F32 its values' TF32 halves
    where its producer wrote those (`element_group.Buffer.halves`), else
    split here; B the product's stage, zero outside its window and in the
    padding, split there or here.  A warp takes the tiles of D in turn, D
    in registers across the products, and hands each to the destination:
    the intermediate's buffer, or the output, straight from the
    accumulators -- a lane's cells through the pointers of their rows'
    elements (`_Trip.pointer`), one reduction a cell where the step
    accumulates, so that each output gets one add of the step whichever
    warp holds it, a store where it assigns, and nothing where the element
    is masked."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    from tensorforge.common.target import sm_of
    from tensorforge.plan.element_group import matrix_shape
    b = trip.builder
    section = trip.section
    fp = trip.fp
    shape = matrix_shape(step.lowering, sm_of(trip.context))
    atom = _atom(step.lowering, shape, section.dtype)
    m_, n_, k_ = shape
    rows, cols = step.rows, step.cols
    width = cols[1] - cols[0]
    height = rows[1] - rows[0]
    M = trip.group.elements * width
    a_cells = _a_lane_cells(atom)
    d_cells = nvidia.d_lane_cells(atom)
    kregs = k_ // 4
    dest = target = None
    if step.dest.is_tmp:
        dest = section.buffer(step.dest)
        target = trip.buffers[id(step.dest)]
    quad = b.op('div', INDEX, trip.lane, 4, hint='q')
    inquad = b.op('rem', INDEX, trip.lane, 4, hint='q')
    # A by ldmatrix where the step is F32 and its group operands' buffers
    # are pitched for it (`element_group._pitched`): lane `l` names row
    # `l % 8 + 8 ((l / 8) % 2)` of the tile at column `4 (l / 16)`, and the
    # four registers are A's in the instruction's order (`ldmatrixX4`).
    ldmatrix = step.lowering == 'mma_sync' and all(
        section.buffer(p.second.tensor).stride for p in step.products)
    if not ldmatrix and any(section.buffer(p.second.tensor).halves
                            for p in step.products):
        raise InternalError(f'{step.dest.alias}: A held in TF32 halves '
                            f'where it is read lane by lane')
    if ldmatrix:
        if [a_cells[slot] for slot in sorted(a_cells)] != [
                (0, 0), (8, 0), (0, 4), (8, 4)]:
            raise InternalError(f'the A layout of {atom.name} is not the '
                                f'one ldmatrix.x4 loads')
        lrow = b.op('add', INDEX, b.op('rem', INDEX, trip.lane, 8, hint='l'),
                    b.op('mul', INDEX, b.op('rem', INDEX, b.op(
                        'div', INDEX, trip.lane, 8, hint='l'), 2, hint='l'),
                        8, hint='l'), hint='l')
        lcol = b.op('mul', INDEX, b.op('div', INDEX, trip.lane, 16,
                                       hint='l'), 4, hint='l')

    def rows_of(m, buffer, col_lo, row):
        """The index in `buffer` of row `row` of the group's row `m`: element
        `m / width`, the element's column `col_lo + m % width`."""
        e = b.op('div', INDEX, m, width, hint='e')
        j = _index(b, 'add', b.op('rem', INDEX, m, width, hint='j'),
                   col_lo - buffer.cols[0], 'j')
        base = b.op('mul', INDEX, e, buffer.per_element, hint='b')
        return _index(b, 'add', base, _box_index(
            b, row, j, (buffer.rows[0], 0), buffer.pitch), 'a')

    from tensorforge.common.target import sm_of
    from tensorforge.plan.element_group import tile_units
    units = tile_units(section, step, trip.group.elements,
                       sm_of(trip.context))
    slots, together = units.slots, units.group
    count = len(step.products)
    # The walk's tables (`element_group.TileUnits`): a warp's units, a
    # unit's M tiles and the N tiles of its slots, and by unit and product
    # the range of the entries -- a k-block, and a slot's stored tile.
    firsts, starts, entries = [0], [0], []
    for taken in units.warps:
        firsts.append(firsts[-1] + len(taken))
    for walked in units.entries:
        for listed in walked:
            entries += listed
            starts.append(starts[-1] + len(listed))
    t_warp = trip.table('mtw', firsts)
    t_unit = trip.table('mtu', [u for taken in units.warps for u in taken])
    t_range = trip.table('mtm', [x for lo, hi, _ in units.units
                                 for x in (lo, hi)])
    t_slot = trip.table('mtn', [nt for _, _, nts in units.units
                                for nt in nts])
    t_first = trip.table('mte', starts)
    t_block = trip.table('mtk', [kt for kt, _ in entries])
    t_tile = trip.table('mto', [o for _, offsets in entries
                                for o in offsets])
    # Where the N grid starts below the step's rows (`Stage.n0`): the rows
    # of a tile the step does not have are left out of D.
    grid = section.stage(step.products[0].first.tensor,
                         (step.products[0].rows, step.products[0].depth)).n0
    shift = rows[0] - grid

    def read(name, index, hint):
        return b.rawexpr(f'{name}[{{0}}]', index, type_=INDEX, pure=True,
                         movable=True, hint=hint)

    def at_(index, scale, offset, hint):
        return _index(b, 'add', b.op('mul', INDEX, index, scale, hint=hint),
                      offset, hint)

    def a_tile(mt, buffer, source, kt, k_lo, depth, offset=0):
        """A's registers of M tile `mt` at K `kt` of a product: by ldmatrix
        -- the padding and the clamped rows past the group read numbers,
        zeros or rows whose D is not written -- from the cells `offset`
        further on where that is given (a buffer's lower TF32 halves), or
        lane by lane, zero past the group and past the product's depth."""
        m0 = b.op('mul', INDEX, mt, m_, hint='m')
        if ldmatrix:
            lm = b.op('add', INDEX, m0, lrow, hint='m')
            if M % m_:
                lm = b.op('select', INDEX, b.op('lt', BOOL, lm, M, hint='in'),
                          lm, 0, hint='m')
            at = _index(b, 'add', rows_of(lm, buffer, cols[0], _index(
                b, 'add', b.op('add', INDEX, lcol, kt, hint='k'), k_lo,
                'k')), offset, 'a')
            return list(b.matrix_load(source, at, count=4, type_=fp,
                                      origins=[a_cells[slot] for slot
                                               in sorted(a_cells)],
                                      hint='a'))
        a = []
        for r0, c0 in a_cells.values():
            m = b.op('add', INDEX, m0, _index(b, 'add', quad, r0, 'm'),
                     hint='m')
            live = b.op('lt', BOOL, m, M, hint='in') if M % m_ else None
            kk = b.op('add', INDEX, _index(b, 'add', inquad, c0, 'k'), kt,
                      hint='k')
            if depth % k_:
                deep = b.op('lt', BOOL, kk, depth, hint='in')
                live = deep if live is None else b.op('and', BOOL, live,
                                                      deep, hint='in')
            at = rows_of(m, buffer, cols[0], _index(b, 'add', kk, k_lo, 'k'))
            if live is None:
                a.append(b.load(source, at, type_=fp, hint='a'))
                continue
            at = b.op('select', INDEX, live, at, 0, hint='a')
            value = b.load(source, at, type_=fp, hint='a')
            a.append(b.op('select', fp, live, value, b.const(0.0, fp),
                          hint='a'))
        return a

    def b_tile(staged, stage, place):
        """B's registers of the stored tile `place`, a lane's side by side:
        one load (`element_group.Stage`); its TF32 halves where split."""
        at = b.op('mul', INDEX, b.op('add', INDEX, b.op(
            'mul', INDEX, place, 32, hint='f'), trip.lane, hint='f'),
            stage.regs, hint='f')
        if stage.regs == 1:
            regs = [b.load(staged, at, type_=fp, hint='b')]
        else:
            vec = b.load(staged, at, type_=ScalarType(
                section.dtype, stage.regs), hint='b',
                align=stage.regs * section.dtype.size())
            regs = [b.extract(vec, r, hint='b') for r in range(stage.regs)]
        if stage.split:
            return None, [(nvidia._as_tf32(b, regs[j]),
                           nvidia._as_tf32(b, regs[kregs + j]))
                          for j in range(kregs)]
        return regs, None

    def epilogue(accs, m0, n0):
        """D, to the intermediate's buffer, or to the output from the
        accumulators: the cells of the group's rows and the step's rows,
        the padding's left out."""
        pointers = {}
        for slot, (r0, c0) in d_cells.items():
            m = b.op('add', INDEX, m0, _index(b, 'add', quad, r0, 'm'),
                     hint='m')
            n = b.op('add', INDEX, n0, _index(b, 'add', b.op(
                'mul', INDEX, inquad, 2, hint='n'), c0 - shift, 'n'),
                hint='n')
            live = b.op('lt', BOOL, n, height, hint='in')
            if shift:
                live = b.op('and', BOOL, live, b.op('ge', BOOL, n, 0,
                                                    hint='in'), hint='in')
            if M % m_:
                live = b.op('and', BOOL, live,
                            b.op('lt', BOOL, m, M, hint='in'), hint='in')
            if box is not None:
                # Into the staged columns of the output its bulk reductions
                # add (`_bulk_output`): the element's mask is theirs.
                _output_put(trip, step, box, b.op(
                    'select', INDEX, live, m, 0, hint='m'), b.op(
                    'select', INDEX, live, n, 0, hint='n'), accs[slot],
                    live)
                continue
            if target is None:
                # The row's element's pointer and its column; a row past
                # the group reads the first entry and writes nothing.
                if r0 not in pointers:
                    e = b.op('div', INDEX, m, width, hint='e')
                    if M % m_:
                        e = b.op('select', INDEX, b.op(
                            'lt', BOOL, m, M, hint='in'), e, 0, hint='e')
                    col = _index(b, 'add', b.op('rem', INDEX, m, width,
                                                hint='j'), cols[0], 'j')
                    pointers[r0] = trip.pointer(step.dest, e) + (col,)
                pointer, held, col = pointers[r0]
                b.store(pointer, accs[slot], _address(
                    b, step.dest, _index(b, 'add', n, rows[0], 'i'), col),
                    predicate=b.op('and', BOOL, live, held, hint='in'),
                    atomic=not step.assigns)
                continue
            at = b.op('select', INDEX, live, rows_of(
                m, dest, cols[0], _index(b, 'add', n, rows[0], 'i')), 0,
                hint='a')
            value = accs[slot]
            if step.dest.is_tmp and not step.assigns:
                value = b.op('add', fp, b.load(target, at, type_=fp,
                                               hint='q'), value, hint='q')
            b.store(target, value, at, predicate=live)

    # The staged columns of the output where the step adds D by bulk
    # reductions (`_bulk_output`), ahead of the walk that fills them.
    box = _output_box(trip, step) if step.output else None

    # A warp's units in turn; a unit's M tiles `together` at a time, D of
    # them and of its slots' N tiles in registers; a product's entries, A
    # read once an M tile and k-block, B once a slot -- a tile of zeros
    # neither read nor multiplied.
    w = trip.slot
    with b.for_(read(t_warp, w, 'u'), read(t_warp, _index(b, 'add', w, 1,
                                                          'u'), 'u'), 1,
                hint='u', uniform=Uniformity.MULT) as walk:
        unit = read(t_unit, walk.induction, 'u')
        lo = read(t_range, at_(unit, 2, 0, 'u'), 'm')
        hi = read(t_range, at_(unit, 2, 1, 'u'), 'm')
        nts = [read(t_slot, at_(unit, slots, s, 'u'), 'n')
               for s in range(slots)]
        last = _index(b, 'add', hi, -1, 'g')
        with b.for_(lo, hi, together, hint='g',
                    uniform=Uniformity.MULT) as tiles:
            g = tiles.induction
            # The group's M tiles, those past the unit clamped to its last:
            # what they multiply again, their D does not keep.
            mts = [g] + [b.op('select', INDEX, b.op(
                'lt', BOOL, _index(b, 'add', g, q, 'g'), hi, hint='in'),
                _index(b, 'add', g, q, 'g'), last, hint='g')
                for q in range(1, together)]
            accs = {(q, s): [b.declare(fp, hint='c', uniform=Uniformity.LANE)
                             for _ in d_cells]
                    for q in range(together) for s in range(slots)}
            for p, product in enumerate(step.products):
                buffer = section.buffer(product.second.tensor)
                source = trip.buffers[id(product.second.tensor)]
                stage = section.stage(product.first.tensor,
                                      (product.rows, product.depth))
                staged = trip.operators[(id(stage.tensor), stage.window)]
                k_lo = product.depth[0]
                depth = product.depth[1] - k_lo
                first = at_(unit, count, p, 'e')
                with b.for_(read(t_first, first, 'e'),
                            read(t_first, _index(b, 'add', first, 1, 'e'),
                                 'e'), 1, hint='e',
                            uniform=Uniformity.MULT) as walked:
                    e = walked.induction
                    kt = b.op('mul', INDEX, read(t_block, e, 'k'), k_,
                              hint='k')
                    a = [a_tile(mt, buffer, source, kt, k_lo, depth)
                         for mt in mts]
                    if buffer.halves:
                        # A as its producer split it (`element_group.
                        # Buffer.halves`): the upper halves where the values
                        # would be, the lower ones from their block, as the
                        # instruction's operands -- nothing converted.
                        lower = buffer.half_offset(trip.group.elements)
                        halves = [[(nvidia._as_tf32(b, u),
                                    nvidia._as_tf32(b, l))
                                   for u, l in zip(x, a_tile(
                                       mt, buffer, source, kt, k_lo, depth,
                                       lower))]
                                  for mt, x in zip(mts, a)]
                    else:
                        halves = ([nvidia.tfconvert(b, x) for x in a]
                                  if atom.mode == nvidia.MMAMode.TF32
                                  else None)
                    for s in range(slots):
                        place = read(t_tile, at_(e, slots, s, 'o'), 'o')
                        # A slot's tile where it holds one: always, with
                        # one slot, whose entries are its kept tiles.
                        with (contextlib.nullcontext() if slots == 1 else
                              b.if_(b.op('ge', BOOL, place, 0, hint='in'))):
                            regs, split = b_tile(staged, stage, place)
                            for q in range(together):
                                products = atom.products(
                                    b, a[q], regs, b_split=split,
                                    a_split=None if halves is None
                                    else halves[q])
                                for term, (fa, fb) in enumerate(products):
                                    atom.asmcall(b, accs[(q, s)], fa, fb,
                                                 accs[(q, s)],
                                                 term=atom.term(term),
                                                 plan=atom.plan)
            for q in range(together):
                mq = _index(b, 'add', g, q, 'g')
                for s in range(slots):
                    with b.if_(b.op('and', BOOL, b.op(
                            'lt', BOOL, mq, hi, hint='in'), b.op(
                            'ge', BOOL, nts[s], 0, hint='in'), hint='in')):
                        epilogue(accs[(q, s)],
                                 b.op('mul', INDEX, mq, m_, hint='m'),
                                 b.op('mul', INDEX, nts[s], n_, hint='n'))
    if box is not None:
        _bulk_output(trip, step, box)


def _group_index(b, m, width, buffer, col_lo, row):
    """The index in `buffer` of row `row` of the group's row `m`: element
    `m / width`, the element's column `col_lo + m % width` (`_matrix`'s
    rows)."""
    e = b.op('div', INDEX, m, width, hint='e')
    j = _index(b, 'add', b.op('rem', INDEX, m, width, hint='j'),
               col_lo - buffer.cols[0], 'j')
    base = b.op('mul', INDEX, e, buffer.per_element, hint='b')
    return _index(b, 'add', base, _box_index(
        b, row, j, (buffer.rows[0], 0), buffer.pitch), 'a')


def _d_writer(trip, step):
    """How the asynchronous lowerings hand a cell `(m, n)` of D to the
    step's destination, as `_matrix` hands its own: into the
    intermediate's buffer, added to it where the step accumulates; or to
    the output through the pointer of the row's element (`_Trip.pointer`),
    one reduction a cell where the step accumulates and a store where it
    assigns, nothing where the element is masked -- and nothing for a row
    past the group or a column past the step's rows.  `key` names a row
    whose pointer is read once for all its cells.  `split` is `n` as
    `(base, offset, bound)`, `base + offset` with `base` below `bound`, for
    an output in blocks of rows (`_split_address`)."""
    b = trip.builder
    section = trip.section
    fp = trip.fp
    rows, cols = step.rows, step.cols
    width = cols[1] - cols[0]
    height = rows[1] - rows[0]
    M = trip.group.elements * width
    target = trip.buffers[id(step.dest)] if step.dest.is_tmp else None
    dest = section.buffer(step.dest) if step.dest.is_tmp else None
    pointers = {}

    def write(m, n, value, key, padded: bool, split=None) -> None:
        live = None
        if not isinstance(n, int):
            live = b.op('lt', BOOL, n, height, hint='in')
        elif n >= height:
            return
        if padded:
            inside = b.op('lt', BOOL, m, M, hint='in')
            live = inside if live is None else b.op('and', BOOL, live,
                                                    inside, hint='in')
        if target is None:
            if key not in pointers:
                e = b.op('div', INDEX, m, width, hint='e')
                if padded:
                    e = b.op('select', INDEX, b.op('lt', BOOL, m, M,
                                                   hint='in'), e, 0,
                             hint='e')
                col = _index(b, 'add', b.op('rem', INDEX, m, width,
                                            hint='j'), cols[0], 'j')
                pointers[key] = trip.pointer(step.dest, e) + (col,)
            pointer, held, col = pointers[key]
            keep = held if live is None else b.op('and', BOOL, live, held,
                                                  hint='in')
            b.store(pointer, value, _address(
                b, step.dest, _index(b, 'add', n, rows[0], 'i'), col)
                if split is None else _split_address(
                    b, step.dest, split[0], split[1] + rows[0], split[2],
                    col),
                predicate=keep, atomic=not step.assigns)
            return
        at = _group_index(b, m, width, dest, cols[0],
                          _index(b, 'add', n, rows[0], 'i'))
        if live is not None:
            at = b.op('select', INDEX, live, at, 0, hint='a')
        if not step.assigns:
            value = b.op('add', fp, b.load(target, at, type_=fp, hint='q'),
                         value, hint='q')
        b.store(target, value, at, predicate=live)
    return write


def _output_box(trip, step):
    """The trip's staged columns of a step's output for its bulk
    reductions (`element_group.Step.output`): for each row of the group --
    a column of an element's output -- the rows the reductions add, `stride`
    apart (`element_group.output_geometry`); one a step.  On the sixteen
    bytes every shared buffer starts on (`pir.allocate.SHARED_ALIGN_BYTES`),
    which the reductions need and the plan counts (`shared_bytes`)."""
    from tensorforge.plan.element_group import output_geometry
    boxes = trip.boxes
    found = boxes.get(id(step))
    if found is None:
        _, _, stride = output_geometry(trip.section, step)
        rows = trip.group.elements * (step.cols[1] - step.cols[0])
        found = boxes[id(step)] = trip.builder.alloc(
            trip.fp.base, (rows * stride,), MemSpace.SHARED,
            arena=GeneralLexicon.TOTAL_SHR_MEM, hint='dbox')
    return found


def _output_put(trip, step, box, m, n, value, live) -> None:
    """D's cell `(m, n)` -- row `m` of the group, the step's row `n` --
    into the staged columns of the output (`_output_box`): row `m`'s
    column, the step's first row `rows[0]` where the column holds it."""
    from tensorforge.plan.element_group import output_geometry
    b = trip.builder
    lo, _, stride = output_geometry(trip.section, step)
    shift = step.rows[0] - int(step.dest.bbox.lower()[0]) - lo
    at = _index(b, 'add', b.op('mul', INDEX, m, stride, hint='d'),
                _index(b, 'add', n, shift, 'd'), 'd')
    b.store(box, value, at, predicate=live)


def _bulk_output(trip, step, box, zeroed: bool = False) -> None:
    """A step's D added into its output by bulk reductions
    (`element_group.Step.output`), D's cells already in the staged columns
    (`_output_put`): each element warp zeroes the rows of its element's
    columns the step's windows leave out -- they add exactly +0.0; where
    the columns were written whole, those zeros among them, `zeroed`
    (`_tcgen05_output`), it does not -- and fences its stores for the
    async proxy; the element warps meet; then
    each warp adds its own element's columns through its own pointer --
    `bulk` a lane a column, `box` its first lane the element's whole box --
    nothing where the element is masked, and waits for the reductions to
    have read the staged columns, which the next trip writes again.  One
    reduction a column (or an element) a launch: the only step that adds
    into the output (`element_group.output_refusal`)."""
    from tensorforge.backend.pir.engines import FenceKind
    from tensorforge.plan.element_group import output_geometry
    b, fp = trip.builder, trip.fp
    tensor = step.dest
    width = step.cols[1] - step.cols[0]
    lo, hi, stride = output_geometry(trip.section, step)
    first = int(tensor.bbox.lower()[0])
    begin, end = step.rows[0] - first - lo, step.rows[1] - first - lo
    zero = b.const(0.0, fp)
    lane, mine = trip.lane, b.op('lt', BOOL, trip.lane, width, hint='col')
    column = b.op('add', INDEX, b.op('mul', INDEX, trip.slot, width,
                                     hint='c'), lane, hint='c')
    if not zeroed:
        with b.if_(mine):
            base = b.op('mul', INDEX, column, stride, hint='c')
            for r in list(range(0, begin)) + list(range(end, hi - lo)):
                b.store(box, zero, _index(b, 'add', base, r, 'z'))
    b.fence(FenceKind.PROXY)
    b.barrier(trip.meet)
    pointer = _bound(b, trip.symbols[id(tensor)])
    if step.output == 'box':
        issue = b.op('eq', BOOL, lane, 0, hint='first')
        elems, src = width * stride, b.op('mul', INDEX, trip.slot,
                                           width * stride, hint='c')
        dst = _address(b, tensor, first, step.cols[0])
    else:
        issue, elems = mine, hi - lo
        src = b.op('mul', INDEX, column, stride, hint='c')
        dst = _address(b, tensor, first + lo, _index(
            b, 'add', lane, step.cols[0], 'j'))
    if trip.mask is not None:
        issue = b.op('and', BOOL, issue, trip.mask, hint='issue')
    token = b.reduce_bulk(pointer, box, elems=elems, issue=issue,
                          dst_index=(dst,), src_index=(src,))
    b.wait(token)

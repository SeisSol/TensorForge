# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""From the descriptions of a kernel to a section of the layout: `classify`
sorts operands and products, or says what the layout has no form for."""

from __future__ import annotations

import copy
import dataclasses
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.plan.descriptions import PlaceLiteral
from tensorforge.plan.element_group.engines import _staged
from tensorforge.plan.element_group.model import (
    SMALL_EXTENT, Buffer, Flag, GroupSection, Kind, Product, Range, Role,
    Step, _covers, _range, _stand_in, _union, condition, unread, unstored,
    why_unread)
from tensorforge.plan.element_group.order import in_order
from tensorforge.plan.element_group.rowpart import (split_results,
                                                    split_rows)
from tensorforge.plan.element_group.sums import (begun_by_what_was,
                                                 computed_by_each,
                                                 ended_in_memory,
                                                 formed_in_the_result)
from tensorforge.plan.element_group.turned import by_modes


def _operations(descrs: Sequence) -> list:
    out = []
    for descr in descrs:
        ops = getattr(descr, 'operations', None)
        out.extend(ops() if ops is not None else [descr])
    return [_over_common_steps(op) for op in out]


def _over_common_steps(op):
    """The operation; a product of which one operand has steps of the sum that
    the other leaves out, with both cut to what they have in common: the
    others are zero."""
    if [list(t) for t in getattr(op, 'target', None) or ()][:2] != [
            [0, -1], [-1, 1]]:
        return op
    spans = _range(op.ops[0], 1), _range(op.ops[1], 0)
    both = max(first for first, _ in spans), min(end for _, end in spans)
    if spans[0] == spans[1] or both[0] >= both[1]:
        return op
    out = copy.copy(op)
    out.ops = [_cut(op.ops[0], 1, both), _cut(op.ops[1], 0, both),
               *op.ops[2:]]
    return out


def _cut(sub, axis: int, span: Range):
    """The view with `span` of its `axis` alone."""
    lower, upper = list(sub.bbox.lower()), list(sub.bbox.upper())
    lower[axis], upper[axis] = span
    out = copy.copy(sub)
    out.bbox = BoundingBox(lower, upper)
    return out


def _addressed(tensor) -> Optional[Role]:
    """The role a tensor's kind gives it before the products say which an
    element's own one plays: None for an element's own."""
    if tensor.is_tmp:
        return Role.INTERMEDIATE
    if tensor.addressing.kind is Addressing.NONE:
        return Role.OPERATOR
    return None


def _window(sub) -> Tuple[Range, Range]:
    """The rows and the columns of a view, a matrix's."""
    return _range(sub, 0), _range(sub, 1)


def _within(spans: Sequence[Tuple[Range, Range]], window) -> bool:
    """Whether one of `spans`, the windows written of a tensor, has all of
    `window` of it."""
    return any(_covers(rows, window[0]) and _covers(cols, window[1])
               for rows, cols in spans)


def _written(product) -> Tuple[Range, Range]:
    """The window `product` writes of its result: a copy's is its source's,
    of whose rows alone it adds something."""
    rows, (low, high) = _window(product.first if product.kind is Kind.SCALE
                                else product.dest)
    return rows, (low + product.shift, high + product.shift)


def _by_columns(read, dest) -> Tuple[object, object, int, str]:
    """The views of an operation that takes columns of `read` each to one of
    `dest`, by the columns that `read`'s tensor has them at, which the lanes
    hold; how many further on those of the result lie, and why the lanes do
    not take the operation, or ''."""
    if not any(getattr(sub, 'sliced', False) for sub in (read, dest)):
        return read, dest, 0, ''
    for sub in (read, dest):
        if sub.offset[0] or sub is dest and sub.tensor.is_tmp:
            return read, dest, 0, (f'{sub.tensor.alias} is read or written '
                                   f'as a slice')
    ahead = int(read.offset[1])

    def moved(sub):
        (low, first), (high, end) = sub.bbox.lower(), sub.bbox.upper()
        return SubTensor(sub.tensor, BoundingBox(
            [low, first + ahead], [high, end + ahead]))
    out = moved(dest)
    out.sliced = dest.sliced
    return moved(read), out, int(dest.offset[1]) - ahead, ''


def _whole(sub) -> bool:
    """Whether a view is its tensor's whole box."""
    box = sub.tensor.bbox
    return (tuple(int(x) for x in sub.bbox.lower())
            == tuple(int(x) for x in box.lower())
            and tuple(int(x) for x in sub.bbox.upper())
            == tuple(int(x) for x in box.upper()))


def _owes_zeros(sub) -> bool:
    """Whether of what an assignment to a view leaves of its tensor's box,
    zero as the list states it (`SubTensor.owed_zeros`), somebody may read
    anything: all but the rows that the columns are padded with, at their end
    and fewer than their alignment has (`Tensor.alignment`)."""
    tensor, box = sub.tensor, sub.owed_zeros()
    if box is None:
        return False
    (first, last), columns = _window(sub)
    behind = int(box.upper()[0]) - last
    return (first != int(box.lower()[0])
            or columns != (int(box.lower()[1]), int(box.upper()[1]))
            or behind * tensor.datatype.size() >= tensor.alignment)


def own_number(view) -> bool:
    """Whether a factor -- a view over no axis -- is one number of a matrix
    each element has of its own, at the view's offset: the geometry the
    derivatives along the reference axes are taken to the physical ones by."""
    tensor = view.tensor
    return (len(view.bbox.lower()) == 0 and tensor.bbox is not None
            and len(tensor.bbox.lower()) == len(view.offset) > 0
            and _addressed(tensor) is None and tensor.is_dense())


def known_number(view) -> float:
    """A factor's number, where the description holds it: its tensor's, or of
    a matrix the entry at the view's offset."""
    import numpy as np
    values = np.asarray(view.tensor.get_values())
    at = tuple(int(x) for x in view.offset)
    return float(values[at] if at and len(at) == values.ndim
                 else values.reshape(-1)[0])


def _scaled(op) -> Optional[Tuple[object, object]]:
    """A scaled copy -- `dest (+)= src`, or `dest (+)= src * s` with `s` a
    scalar -- as `(src, s)`, `s` None for a plain copy; else None."""
    target = [list(t) for t in op.target]
    permute = [list(p) for p in op.permute]
    if len(op.ops) == 1 and target == [[0, 1]] and permute == [[0, 1]]:
        return op.ops[0], None
    if (len(op.ops) == 2 and target == [[0, 1], []]
            and permute == [[0, 1], []]
            and len(op.ops[1].bbox.lower()) == 0):
        return op.ops[0], op.ops[1]
    return None


def _product_factor(op) -> Optional[object]:
    """A scaled product's factor -- `dest (+)= s first x second`, yateto's
    alpha as the frontend hands it on: one more operand over no axis, last,
    its target and permutation empty (`frontend.yateto`, `GemmDescr`) -- or
    None."""
    if (len(op.ops) == 3 and len(op.ops[2].bbox.lower()) == 0
            and not list(op.target[2]) and not list(op.permute[2])):
        return op.ops[2]
    return None


def _as_outputs(ops: Sequence) -> Tuple[list, str]:
    """`ops` with every output that an element may leave out written, and
    read, as any other: neither it nor what is computed for it alone under
    the condition that there is a place for it, and in the stead of the
    temporary that the list reads in its place (`generators.
    optional_outputs`).  That there may be none the tensor says (`unread`).

    And why not, where there is a reason: the layout computes an output for
    all elements or none, and one without a place for it may have no pointer
    to what is read for it alone either."""
    if not any(op.guarded() for op in ops):
        return ops, ''
    needed = {id(view.tensor) for op in ops if not op.guarded()
              for view in op.matrix_list()}
    out = []
    held = {}
    for n, op in enumerate(ops):
        condition = op.condition or ()
        if len(condition) != 1 or not isinstance(condition[0], PlaceLiteral):
            out.append(op)
            continue
        output = condition[0].tensor.tensor
        # The copy into the element's memory of what stands for the output.
        if [view.tensor.stands_for for view in op.reads()] == [
                op.writes().tensor]:
            held[id(output)] = op.reads()[0].tensor, output
            continue
        for tensor in (view.tensor for view in op.reads()):
            if (id(tensor) not in needed and not tensor.is_tmp
                    and tensor.addressing.kind.by_pointer()):
                return ops, (f'operation {n} reads {tensor.alias} for '
                             f'{output.alias} alone, and an element that '
                             f'leaves this out need not have the other')
        out.append(op.under(None))
    for standing, output in held.values():
        out = [op.renamed(standing, output) for op in out]
    return out, ''


def _flags(op, written: Set[int]) -> Tuple[Tuple[Flag, ...], str]:
    """The condition `op` runs under, and why the layout does not ask for it,
    where it does not: the lanes know it ahead of the first operation, from a
    number of their element's that none of these (`written`) writes."""
    out = []
    for literal in op.condition or ():
        view = literal.tensor
        if isinstance(literal, PlaceLiteral):
            return (), (f'where the element has a place for '
                        f'{view.tensor.alias}, and other conditions hold')
        if literal.version or id(view.tensor) in written:
            return (), (f'where {view.tensor.alias} says so, which the '
                        f'kernel computes')
        if len(view.bbox.lower()) or view.tensor.is_tmp:
            return (), f'where {view.tensor.alias} says so, no single number'
        out.append(Flag(view, bool(literal.negated), literal.bit))
    return tuple(out), ''


def _held_back(products: Sequence[Product]) -> str:
    """Why the products under conditions do not run where the lanes compute an
    intermediate in the pass that reads it (`Cones`), or '': one computed
    under a condition is read under the same, and what some elements may leave
    out of the outputs is written wherever there is a place for it."""
    for p in products:
        if not p.when:
            continue
        dest = p.dest.tensor
        if not dest.is_tmp and unread(dest):
            return (f'{why_unread(dest)}, and written under a condition '
                    f'besides')
        if dest.is_tmp and any(
                sub.tensor is dest and condition(q.when) != condition(p.when)
                for q in products for sub in q.operands):
            return (f'{dest.alias}, an intermediate, is computed under a '
                    f'condition that what reads it does not have')
    return ''


def classify(descrs: Sequence, rows: bool = False
             ) -> Tuple[Optional[GroupSection], str]:
    """The section of `descrs` as the multi-element layout runs it, or None
    and why not -- every product classified, or none.  `rows`: what the lanes
    may take by rows is no step of it (`rowpart.split_rows`,
    `split_results`)."""
    from tensorforge.plan.descriptions import MultilinearDescr
    ops, why = _as_outputs(_operations(descrs))
    if why:
        return None, why
    ops = by_modes(ops)
    part = tail = None
    if rows and all(isinstance(op, MultilinearDescr) for op in ops):
        part, ops, _ = split_rows(ops)
        tail, ops, _ = split_results(ops)
    if not ops:
        return None, 'the section has no operations'
    dtype = None
    roles: Dict[int, Role] = {}

    def claim(tensor, role):
        known = roles.setdefault(id(tensor), role)
        if known is not role:
            return (f'{tensor.alias} is both {known.value} and '
                    f'{role.value}')
        return None

    products: List[Product] = []
    # Assignments of a window of an element's tensor: a chained section's
    # (SeisSol's derivatives, an order's rows of its buffer) where the rest
    # is what the columns are padded with (`_owes_zeros`), which nothing
    # reads -- and refused in any other.
    windows: List[Tuple[object, str]] = []
    written = {id(view.tensor) for view in (op.writes() for op in ops)
               if view is not None}
    for n, op in enumerate(ops):
        if not isinstance(op, MultilinearDescr):
            return None, (f'operation {n} is a {type(op).__name__}, which '
                          f'the layout does not lower yet')
        when, why = _flags(op, written)
        if why:
            return None, f'operation {n} runs {why}'
        scaled = _scaled(op)
        if scaled is not None:
            first, scalar = scaled
            for sub in (first, op.dest):
                t = sub.tensor
                if len(sub.bbox.lower()) != 2:
                    return None, f'{t.alias} is no matrix'
                if not t.is_tmp and _addressed(t) is not None:
                    return None, (f'operation {n} copies {first.tensor.alias}'
                                  f' into {op.dest.tensor.alias}: a scaled '
                                  f'copy is of an element\'s own matrices '
                                  f'and intermediates')
                if not t.is_dense():
                    return None, f'{t.alias} is stored sparse'
                if getattr(t, 'storage_order', None) is not None:
                    return None, f'{t.alias} is stored in an order of its own'
                if dtype is None:
                    dtype = t.datatype
                elif t.datatype is not dtype:
                    return None, 'the operands are of more than one type'
            first, dest, shift, why = _by_columns(first, op.dest)
            if why:
                return None, why
            if scalar is not None and (
                    scalar.tensor.addressing is not Addressing.SCALAR
                    and not scalar.tensor.has_values()
                    and not (own_number(scalar)
                             and scalar.tensor.datatype is dtype)):
                return None, (f'operation {n} scales by '
                              f'{scalar.tensor.alias}, which is no scalar '
                              f'the kernel is handed or holds')
            rows, cols = _range(first, 0), _range(first, 1)
            dest_rows, dest_cols = _range(dest, 0), _range(dest, 1)
            if cols != dest_cols or not _covers(dest_rows, rows) or (
                    not op.add and rows != dest_rows):
                return None, (f'operation {n} copies a window of '
                              f'{first.tensor.alias} onto another of '
                              f'{op.dest.tensor.alias}')
            # Into an intermediate, a copy is a value the lanes forms compute
            # where it is read (`Cones`), as the nodal branch's corrector
            # forms its jump, `faceTraces - R faceTracesNeighbor`; out of one
            # into an element's tensor it is the end of a sum (`_gathered`),
            # or would be a phase's copy of what no memory holds.
            why = ((not first.tensor.is_tmp
                    and claim(first.tensor, Role.GROUP))
                   or (not op.dest.tensor.is_tmp
                       and claim(op.dest.tensor, Role.GROUP))
                   or (scalar is not None
                       and claim(scalar.tensor, Role.SCALAR)))
            if why:
                return None, why
            if (not op.add and not op.dest.tensor.is_tmp
                    and not _whole(op.dest)):
                windows.append((op.dest, (
                    f'operation {n} assigns a window of '
                    f'{op.dest.tensor.alias}, whose rest it would have to '
                    f'zero')))
            products.append(Product(op, Kind.SCALE, first, scalar, dest,
                                    op.add, when=when, shift=shift))
            continue
        factor = _product_factor(op)
        if len(op.ops) != (2 if factor is None else 3):
            return None, (f'operation {n} is not a product of two matrices '
                          f'(another arity)')
        if ([list(t) for t in op.target][:2] != [[0, -1], [-1, 1]]
                or [list(p) for p in op.permute][:2] != [[0, 1], [0, 1]]):
            return None, (f'operation {n} is not a product of two matrices '
                          f'into a matrix in their order')
        first, second = op.ops[:2]
        if factor is not None:
            # yateto's alpha: a number the description holds, or a scalar
            # the kernel is handed, as a scaled copy's factor is.
            if (factor.tensor.addressing is not Addressing.SCALAR
                    and not factor.tensor.has_values()):
                return None, (f'operation {n} scales its product by '
                              f'{factor.tensor.alias}, which is no scalar '
                              f'the kernel is handed or holds')
            why = claim(factor.tensor, Role.SCALAR)
            if why:
                return None, why
        for sub in (first, second, op.dest):
            t = sub.tensor
            if len(sub.bbox.lower()) != 2:
                return None, f'{t.alias} is no matrix'
            if getattr(t, 'storage_order', None) is not None:
                return None, f'{t.alias} is stored in an order of its own'
            if dtype is None:
                dtype = t.datatype
            elif t.datatype is not dtype:
                return None, 'the operands are of more than one type'
        if dtype not in (Datatype.F32, Datatype.F64):
            return None, f'{dtype} is not a floating type the layout takes'
        a, b = _addressed(first.tensor), _addressed(second.tensor)
        # An operator takes each column of its operand to one of the result.
        columns = a is Role.OPERATOR
        for sub in (first, second, op.dest):
            if (getattr(sub, 'sliced', False)
                    and not (columns and sub is not first)):
                return None, (f'{sub.tensor.alias} is read or written as a '
                              f'slice')
        second, into, shift, why = _by_columns(second, op.dest)
        if why:
            return None, why
        if _range(first, 1) != _range(second, 0):
            return None, f'operation {n} contracts over two extents'
        if (_range(first, 0) != _range(into, 0)
                or _range(second, 1) != _range(into, 1)):
            return None, (f'operation {n} writes another window than its '
                          f'operands span')
        if a is Role.OPERATOR and b is not Role.OPERATOR:
            kind = Kind.OPERATOR
            why = claim(first.tensor, Role.OPERATOR)
            if b is None:
                why = why or claim(second.tensor, Role.GROUP)
        elif a is not Role.OPERATOR and b is None:
            kind = Kind.MIXING
            extents = [hi - lo for lo, hi in (_range(second, 0),
                                              _range(second, 1))]
            if max(extents) > SMALL_EXTENT:
                return None, (f'{second.tensor.alias} is an element\'s own '
                              f'and too large for a small operand')
            why = claim(second.tensor, Role.SMALL)
            if a is None:
                why = why or claim(first.tensor, Role.GROUP)
        else:
            return None, (f'operation {n} multiplies {first.tensor.alias} '
                          f'and {second.tensor.alias}: neither an operator '
                          f'times a group operand nor a group operand times '
                          f'an element\'s small one')
        # Stored sparse, only an element's small operand: its stored cells
        # are read where they are, the rest are zeros (SeisSol's `star`
        # under its GPU memory layout, 24 of 81).  And an operator that
        # carries its numbers, whose nonzeros the lanes forms walk where it
        # stores them -- the nodal branch's reflection of a face's trace,
        # stored by its entries (`lanes_only`: the warp form and the
        # tilings read an operator as a box).  A group operand stored so,
        # or an operator without its numbers, the layout does not read.
        walked = (first if kind is Kind.OPERATOR
                  and first.tensor.has_values() else None)
        for sub in (first, second, op.dest):
            if sub is walked:
                continue
            if (not sub.tensor.is_dense()
                    and not (kind is Kind.MIXING and sub is second)):
                return None, f'{sub.tensor.alias} is stored sparse'
        if why:
            return None, why
        dest = op.dest.tensor
        if _addressed(dest) is Role.OPERATOR:
            return None, f'operation {n} writes the batch\'s {dest.alias}'
        if _addressed(dest) is None:
            why = claim(dest, Role.GROUP)
            if why:
                return None, why
            if not op.add and not _whole(op.dest):
                windows.append((op.dest, (
                    f'operation {n} assigns a window of {dest.alias}, whose '
                    f'rest it would have to zero')))
        products.append(Product(op, kind, first, second, into, op.add,
                                scalar=factor, when=when, shift=shift))

    # Each sum begun by what it starts from, whichever order the list has,
    # and those an intermediate gathers for an element's tensor as products
    # into that tensor; `at`, the operation each product is of.
    number = {id(p.descr): n for n, p in enumerate(products)}
    why = _held_back(products)
    if why:
        return None, why
    products = computed_by_each(products)
    read = _read_later(products)
    if not read:
        return None, 'nothing the section computes leaves the kernel'
    products = begun_by_what_was(ended_in_memory(_unstored_orders(
        formed_in_the_result([products[n] for n in read]))))
    why = _held_back(products)
    if why:
        return None, why
    products, why = _gathered(products, number)
    if why:
        return None, why
    gathered = len(products) < len(read)
    at = [number[id(p.descr)] for p in products]
    # An element's own tensor the section writes and reads: every write
    # ahead of every read, and read only where written -- an output read back
    # whole by a later phase (`GroupSection.phases`), the order before as
    # SeisSol's derivative reads it.  Or every read ahead of every write
    # (`updated`): the element's tensor read as it is stored, then added into
    # -- the nodal branch's fused predictor reads `Q` as the derivative's
    # order 0 and adds the volume's sum of the orders into it last -- or
    # assigned as a whole, as that predictor does where the corrector ahead
    # of it is part of the same section, whose sum with `Q` is the order 0.
    # Its phases read it before the first of them writes it (`_overwritten`),
    # each lane the columns of its own element.
    # What an assignment of a window leaves of a tensor is zero as the list
    # states it, and in a chained section what memory held (`windows`):
    # nothing reads it or adds to it.  Nor to what one leaves of an
    # intermediate, which in shared memory is another group's.
    writes: Dict[int, List[int]] = {}
    spans_of: Dict[int, List[Tuple[Range, Range]]] = {}
    beyond: List[str] = []
    for n, p in enumerate(products):
        t = p.dest.tensor
        if t.is_tmp:
            continue
        spans = spans_of.setdefault(id(t), [])
        if not p.add and spans:
            return None, (f'operation {at[n]} assigns {t.alias}, which one '
                          f'ahead of it wrote')
        if p.add and not spans and t.optional:
            return None, (f'operation {at[n]} adds to what {t.alias} holds, '
                          f'which an element may leave out')
        if (p.add and any(not products[m].add for m in writes.get(id(t), ()))
                and not _within(spans, _written(p))):
            beyond.append(f'operation {at[n]} adds into {t.alias} where the '
                          f'assignment ahead of it writes nothing')
        spans.append(_written(p))
        writes.setdefault(id(t), []).append(n)
    updated = {key for key, ns in writes.items()
               if (all(products[m].add for m in ns)
                   or not products[ns[0]].add
                   and any(id(sub.tensor) == key for q in products[:ns[0]]
                           for sub in q.operands))
               and not any(id(sub.tensor) == key for q in products[ns[0]:]
                           for sub in q.operands)}
    rereads = False
    for n, p in enumerate(products):
        for sub in p.operands:
            t = sub.tensor
            if t.is_tmp or id(t) not in writes:
                continue
            if id(t) in updated:
                # Read before anything adds into it: as stored.
                continue
            if max(writes[id(t)]) > n:
                return None, (f'{t.alias} is written and read in the '
                              f'section, read before its last write')
            if not _within(spans_of[id(t)], _window(sub)):
                return None, (f'operation {at[n]} reads {t.alias} where '
                              f'nothing wrote it')
            rereads = True
    chained = rereads or tail is not None or any(
        p.when or p.shift or p.kind is Kind.SCALE and not p.dest.tensor.is_tmp
        for p in products)
    for dest, why in windows:
        if not chained or _owes_zeros(dest):
            return None, why
    if beyond:
        return None, beyond[0]
    # Intermediates: assigned before anything reads or adds to them, and
    # read only where written.
    assigned: Dict[int, List[Tuple[Range, Range]]] = {}
    for n, p in enumerate(products):
        for sub in p.operands:
            t = sub.tensor
            if not t.is_tmp:
                continue
            spans = assigned.get(id(t))
            if spans is None:
                return None, (f'operation {at[n]} reads {t.alias} before '
                              f'anything writes it')
            if not _within(spans, _window(sub)):
                return None, (f'operation {at[n]} reads {t.alias} where '
                              f'nothing wrote it')
        t = p.dest.tensor
        if t.is_tmp:
            if p.add and id(t) not in assigned:
                return None, (f'operation {at[n]} adds into {t.alias}, '
                              f'which nothing assigned')
            spans = assigned.setdefault(id(t), [])
            if not p.add:
                spans.clear()
            elif not _within(spans, _written(p)):
                return None, (f'operation {at[n]} adds into {t.alias} where '
                              f'the assignment ahead of it writes nothing')
            spans.append(_written(p))
    if updated:
        products = _raised_first(products)
    section = _section(_steps(products), dtype)
    # By the caller's order: in that of the phases a step comes where it runs.
    late = _overwritten(section)
    if late is not None:
        return None, (f'{late.alias} is read as it was by a step that runs '
                      f'behind one that writes it')
    if section.flags:
        section = _section(in_order(section), dtype)
    if gathered:
        section = dataclasses.replace(section, gathered=True)
    if part is not None or tail is not None:
        section = dataclasses.replace(section, rows=part, tail=tail)
    return section, ''


def _gathered(products: Sequence[Product], number: Dict[int, int]
              ) -> Tuple[List[Product], str]:
    """`products` with each sum an intermediate gathers for an element's
    tensor taken as products into that tensor -- `T = A0 X0; T += A1 X1; ...;
    Q += T` as `Q += A0 X0; Q += A1 X1; ...`; and why an intermediate copied
    into an element's tensor is no such sum, or ''.  `number`: that of the
    operation each product is of, by the `id` of its description.

    The nodal branch's corrector hands its four faces over so, to have their
    contributions, which nearly cancel, summed before the cell's much larger
    value takes them: in F32 a wave drifts otherwise, face after face
    rounded to that value.  A step's products are summed before its output
    takes them in every form of the layout -- the slot form's columns start
    from zero, a matrix tiling's D and a warp's outputs are whole when they
    are added, and the lanes form's columns are where the section says so
    (`GroupSection.gathered`) -- so that the sum's products are one step into
    the output, and the intermediate is nothing the section holds.

    Of products alone, all of one kind and one step (`_steps`): the copy
    unscaled and the intermediate's one reader, nothing touching the output
    between the first product and the copy, and every product within the
    window the copy takes; an assigning copy's first product over all of the
    output, which it then assigns."""
    out: List[Tuple[int, Product]] = list(enumerate(products))
    for n, copy in enumerate(products):
        if (copy.kind is not Kind.SCALE or not copy.first.tensor.is_tmp
                or copy.dest.tensor.is_tmp):
            continue
        held, dest = copy.first.tensor, copy.dest.tensor
        refused = (f'operation {number[id(copy.descr)]} copies the '
                   f'intermediate {held.alias} into {dest.alias}: an '
                   f'intermediate is copied into an intermediate alone, but '
                   f'at the end of a sum of products it gathers -- ')
        begins = [m for m in range(n) if products[m].dest.tensor is held
                  and not products[m].add]
        if not begins:
            return [], f'{refused}nothing assigns it before'
        first = begins[-1]
        behind = next((m for m in range(n + 1, len(products))
                       if products[m].dest.tensor is held
                       and not products[m].add), len(products))
        members = [m for m in range(first, n)
                   if products[m].dest.tensor is held]
        window = [_range(copy.first, axis) for axis in (0, 1)]
        why = ''
        if copy.second is not None:
            why = 'the copy is scaled'
        elif copy.shift:
            why = 'the copy moves its columns'
        elif (len({products[m].kind for m in members}) > 1
              or products[first].kind is Kind.SCALE):
            why = 'it is more than products of one kind'
        for m in range(first, behind):
            q = products[m]
            this = f'operation {number[id(q.descr)]}'
            if m != n and any(sub.tensor is held for sub in q.operands):
                why = why or f'{this} reads it too'
            if m > n and q.dest.tensor is held:
                why = why or f'{this} adds into it behind the copy'
            if first <= m < n and (q.dest.tensor is dest or any(
                    sub.tensor is dest for sub in q.operands)):
                why = why or f'{this} touches {dest.alias} before the copy'
        if not why and any(products[m].when for m in members):
            why = 'its products run under a condition'
        if not why and not all(
                _covers(window[axis], _range(products[m].dest, axis))
                for m in members for axis in (0, 1)):
            why = 'the copy leaves cells of it'
        if not why and not copy.add and not all(
                _range(products[first].dest, axis) == window[axis]
                == _range(copy.dest, axis) for axis in (0, 1)):
            why = f'its first product leaves cells of {dest.alias}'
        if why:
            return [], refused + why
        taken = {m: dataclasses.replace(
            products[m], dest=SubTensor(dest, products[m].dest.bbox),
            add=copy.add or m != first, when=copy.when) for m in members}
        out = [(m, taken.get(m, p)) for m, p in out if m != n]
        # What a later product writes over closes the step that reads it
        # (`_steps`), and the forms other than the lanes' add step by step.
        steps = [s for s in _steps([p for _, p in out])
                 if any(p is q for p in s.products for q in taken.values())]
        if len(steps) > 1:
            return [], (f'{refused}its products read an intermediate '
                        f'written anew between them')
    return [p for _, p in out], ''


def _read_later(products: Sequence[Product]) -> List[int]:
    """The places of the `products` a kernel needs: those that write a tensor
    of the element's, and an intermediate that one of them reads further on,
    ahead of its next assignment.  The others are no part of a section: a
    phase of theirs would have no output (`GroupSection.phases`)."""
    needed: Set[int] = set()
    places = []
    for n in reversed(range(len(products))):
        dest = products[n].dest.tensor
        if dest.is_tmp and id(dest) not in needed:
            continue
        places.append(n)
        if not products[n].add:
            needed.discard(id(dest))
        needed.update(id(sub.tensor) for sub in products[n].operands
                      if sub.tensor.is_tmp)
    return places[::-1]


def _unstored_orders(products: Sequence[Product]) -> List[Product]:
    """`products` with each intermediate that is an order of a chain taken as
    a tensor of the element's that nothing stores (`unstored`): what a
    mixing product computes, or what is computed from one -- or from what the
    lanes take by rows (`rowpart`), which mix it there --, and that is read
    for more than one output, an order among them -- the derivatives of the
    nodal branch's fused predictor where no neighbor asks for them,
    `gpu_derivative[1]`, which its next order, `I` and `Q` read.  So the
    section has the phases it has where they are stored
    (`GroupSection.phases`), and its slot form holds from one to the next
    what no memory does (`slot_carry`).

    Not an intermediate that a single output's steps read: they compute it,
    or hold its column to mix it (`Cones`).  A name assigned again is another
    intermediate from there on."""
    assigned: Dict[int, int] = {}

    def value(sub):
        """The intermediate that `sub` is a window of, `(id, value)`: None
        for the element's tensors."""
        if sub is None or not sub.tensor.is_tmp:
            return None
        return id(sub.tensor), assigned.get(id(sub.tensor), 0)

    # The intermediates each product reads and writes, and those computed
    # from one that is mixed.
    named, mixed = [], set()
    for p in products:
        first, second = value(p.first), value(p.second)
        if p.dest.tensor.is_tmp and not p.add:
            key = id(p.dest.tensor)
            assigned[key] = assigned.get(key, 0) + 1
        dest = value(p.dest)
        named.append((first, second, dest))
        if dest is not None and (
                p.kind is Kind.MIXING or first in mixed or second in mixed
                or any(unstored(s.tensor) for s in (p.first, p.second)
                       if s is not None)):
            mixed.add(dest)
    # What each is read for, from the last product back.
    read_for: Dict[tuple, Set[object]] = {}
    orders: Dict[tuple, object] = {}
    for p, (first, second, dest) in zip(reversed(products), reversed(named)):
        into = {id(p.dest.tensor)} if dest is None else read_for.get(dest,
                                                                     set())
        if dest in mixed and len(into) > 1:
            orders.setdefault(dest, _stand_in(p.dest.tensor, dest[1]))
        if dest in orders:
            into = {dest}
        for each in (first, second):
            if each is not None:
                read_for.setdefault(each, set()).update(into)
    if not orders:
        return list(products)

    def taken(sub, key):
        if key not in orders:
            return sub
        return SubTensor(orders[key], sub.bbox, sub.offset, sub.sliced)

    return [dataclasses.replace(p, **{
        name: taken(getattr(p, name), key)
        for name, key in zip(('first', 'second', 'dest'), keys)})
            for p, keys in zip(products, named)]


def _raised_first(products: Sequence[Product]) -> List[Product]:
    """`products` with each copy that assigns an element's tensor and the
    product right after it that adds into it taken the other way round --
    `X = a Y; X += A B` as `X = A B; X += a Y` -- where both write the same
    window and neither reads `X`: the same two terms, the sum in the other
    order.  Asked of a section that reads an element's tensor and then adds
    into it (`classify`'s `updated`): the Bernstein basis' predictor, whose
    `I = power(0) Q; I += elevateDegree x taylorSum_1` otherwise runs the
    copy in a phase of copies ahead of the orders -- `I` written there,
    read back five phases on and written again -- where the product then
    assigns `I` and the copy adds into it in the same column pass, `I` read
    back right after the pass wrote it (`multi_element._scaled`), from the
    cache rather than from memory.  What SeisSol's hornerTaylor writes with the
    two terms swapped (BP1's `sw`, 0.983x and 0.967x of the order as handed
    over at o6 in F32 on GB200, elastic and acoustic, Horizon 140606).  The
    Taylor expansion, of the same pair but nothing read and added into,
    keeps its order, as it was measured."""
    out = list(products)
    for n in range(len(out) - 1):
        copied, raised = out[n], out[n + 1]
        dest = copied.dest.tensor
        if (copied.kind is not Kind.SCALE or copied.add or dest.is_tmp
                or raised.kind is Kind.SCALE or not raised.add
                or raised.dest.tensor is not dest
                or copied.when or raised.when or copied.shift or raised.shift
                or _range(raised.dest, 0) != _range(copied.dest, 0)
                or _range(raised.dest, 1) != _range(copied.dest, 1)
                or any(sub.tensor is dest
                       for sub in copied.operands + raised.operands)):
            continue
        out[n] = dataclasses.replace(raised, add=False)
        out[n + 1] = dataclasses.replace(copied, add=True)
    return out


def _overwritten(section: GroupSection):
    """A tensor of the element's that a step reads as it was ahead of a
    write, though its phase runs behind the write's (`GroupSection.phases`),
    or None.  An intermediate is computed where it is read (`Cones`): of
    `T = A M; A += K B; C = K T` the last phase reads `A`, for `T`, behind
    the add.  And a copy runs in the phase that wrote what it reads or adds
    to, ahead of the others: of `C = K A; A += B` in a phase of its own
    before the product's."""
    place = {id(step): n for n, step in enumerate(section.steps)}
    written: Dict[int, List[int]] = {}
    for phase in section.phases():
        steps = phase.main + phase.scales
        for step in steps:
            for t in step.reads():
                if any(at > place[id(step)] for at in written.get(id(t), ())):
                    return t
        for step in steps:
            if not step.dest.is_tmp:
                written.setdefault(id(step.dest), []).append(place[id(step)])
    return None


#: Each kind's lowering, so far.
LOWERING = {Kind.OPERATOR: 'fma', Kind.MIXING: 'rows', Kind.SCALE: 'scale'}


def _steps(products: Sequence[Product]) -> Tuple[Step, ...]:
    """The products as steps, in the order they run: a product joins the
    open step into its destination where it accumulates, is of the step's
    kind, runs under the same condition, writes the columns it reads as far
    on, and nothing since that step opened read its destination or wrote what
    it reads.  A step runs where it closes."""
    out: List[Step] = []
    open_steps: List[List[Product]] = []

    def close(members):
        open_steps.remove(members)
        out.append(Step(tuple(members), LOWERING[members[0].kind]))

    for p in products:
        reads = {id(sub.tensor) for sub in p.operands}
        dest = id(p.dest.tensor)
        for members in list(open_steps):
            read_by = {id(sub.tensor) for m in members for sub in m.operands}
            if id(members[0].dest.tensor) in reads or dest in read_by:
                close(members)
        into = [m for m in open_steps if id(m[0].dest.tensor) == dest]
        # A scaled copy is a step of its own: a chained section's phases take
        # each where what it copies is whole (`GroupSection.phases`).
        if (into and p.add and p.kind is into[0][0].kind
                and p.kind is not Kind.SCALE
                and condition(p.when) == condition(into[0][0].when)
                and p.shift == into[0][0].shift):
            into[0].append(p)
            continue
        for members in into:
            close(members)
        open_steps.append([p])
    for members in list(open_steps):
        close(members)
    return tuple(out)


def _section(steps: Tuple[Step, ...], dtype) -> GroupSection:
    operators, outputs, scalars = [], [], []
    boxes: Dict[int, Tuple[object, Role, List[Range], List[Range]]] = {}

    def keep(tensor, role, sub):
        entry = boxes.setdefault(id(tensor), (tensor, role, [], []))
        entry[2].append(_range(sub, 0))
        entry[3].append(_range(sub, 1))

    for p in (p for s in steps for p in s.products):
        if p.kind is Kind.SCALE:
            # A copy into an intermediate is no output: a value of the
            # section (`Cones`), as an operator step's intermediate is.
            keep(p.first.tensor, Role.INTERMEDIATE if p.first.tensor.is_tmp
                 else Role.GROUP, p.first)
            if p.second is not None and not any(
                    t is p.second.tensor for t in scalars):
                scalars.append(p.second.tensor)
            if p.dest.tensor.is_tmp:
                keep(p.dest.tensor, Role.INTERMEDIATE, p.dest)
            elif not unstored(p.dest.tensor) and not any(
                    o is p.dest.tensor for o in outputs):
                outputs.append(p.dest.tensor)
            continue
        if p.scalar is not None and not any(
                t is p.scalar.tensor for t in scalars):
            scalars.append(p.scalar.tensor)
        for sub in (p.first, p.second):
            t = sub.tensor
            if t.is_tmp:
                keep(t, Role.INTERMEDIATE, sub)
            elif t.addressing.kind is Addressing.NONE:
                if not any(o is t for o in operators):
                    operators.append(t)
            else:
                small = p.kind is Kind.MIXING and sub is p.second
                keep(t, Role.SMALL if small else Role.GROUP, sub)
        t = p.dest.tensor
        if t.is_tmp:
            keep(t, Role.INTERMEDIATE, p.dest)
        elif not unstored(t) and not any(o is t for o in outputs):
            outputs.append(t)
    inputs, intermediates = [], []
    for tensor, role, rows, cols in boxes.values():
        if unstored(tensor):
            continue
        buffer = Buffer(tensor, role, _union(rows), _union(cols))
        (intermediates if role is Role.INTERMEDIATE else inputs).append(
            buffer)
    section = GroupSection(steps, tuple(operators), tuple(inputs),
                           tuple(intermediates), tuple(outputs), dtype,
                           scalars=tuple(scalars))
    return _staged(section, 0)

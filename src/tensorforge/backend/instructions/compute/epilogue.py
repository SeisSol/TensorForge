# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a multiplication does with its result once it has one.

`C = alpha * (A x B) + C'`.  The contraction accumulates `A x B` over the range
its operands support; this writes the destination from it -- scaled by the
product of the scalar operands, added onto the destination's previous value,
and over the destination's whole box, with the sum's neutral element where the
accumulated range does not reach.  GEMM libraries call it the epilogue.

A contraction whose every operand is a scalar -- a broadcast, `t[i] = s[]` --
has moved all of them here and accumulated nothing.  What it would have
accumulated is the empty product, the product's neutral element, and it is the
same at every point of the box; reading the accumulator instead would read the
sum's neutral element, and every broadcast would come out zero.

An instruction of its own, not the tail of `MultilinearInstruction`: there the
accumulator and the destination would be two views inside one instruction.
Apart, the contraction writes exactly what it accumulates, and this is the one
place the two boxes meet.
"""

from typing import List, Optional

from tensorforge.backend.symbol import (Immediate, LeadIndex, LeadLoop, Loop,
                                        add_offset, write_loops)
from tensorforge.backend.writer import Writer
from tensorforge.common.context import Context

from . import ComputeInstruction


def _emit_binop(writer, ftype, operator, a, b):
    """`operator` as an IR op if it has one, else its format string."""
    name = operator.irop()
    if name is not None:
        return writer.op(name, ftype, a, b, hint='p')
    return writer.rawexpr(operator.format('{0}', '{1}'), a, b,
                          type_=ftype, hint='p', pure=True, movable=True)


def _splat(writer, ftype, v):
    """A scalar broadcast into every component of a lead-width vector.

    The same packing `MultilinearInstruction._splat` does for `B`: the
    generated vector types have no scalar-times-vector.
    """
    if ftype.length is None:
        return v
    if getattr(getattr(v, 'type', None), 'length', None) is not None:
        return v
    return writer.pack(ftype, *([v] * ftype.length), hint='splat')


def _first_row(var) -> int:
    """The first row a lead index's block stands for, in the destination's
    coordinates: its slots (`lead`) and, on a `LeadIndex`, the shift it
    carries (`offset`, in elements).  The explicit vector writes a tail block
    as slot 0 shifted to the tail -- `LeadIndex(0, block=3, offset=32)` for
    rows 32..34 of 35 -- where SPMD writes slot 1 of the 32-lane block; read
    without the shift, the tail looked like rows 0..2, the accumulator of
    `I += dQ(1)` (rows 0..19) seemed to cover it, and order 5's time integral
    took rows 32..34 out of the next column's slots and out of bounds: NaN on
    PVC.  None where the shift is not a number."""
    start = int(var.lead())
    if isinstance(var, LeadIndex):
        shift = var.offset()
        if not isinstance(shift, (int, Immediate)):
            return None
        start += int(shift._value if isinstance(shift, Immediate) else shift)
    return start


class MultilinearEpilogue(ComputeInstruction):
    """`dest = scalars * accumulator (+ prev)` over the destination's box.

    Registers no users of its own: the accumulator shares its user list with
    the destination it was copied from, and a consumer's count of that list
    decides other things (a nontemporal store, for one).
    """

    def __init__(self,
                 context: Context,
                 accumulator,
                 dest,
                 scalars: List,
                 prev,
                 prev_offset: Optional[List],
                 ranges: List,
                 lead_dims: List[int],
                 num_threads: int,
                 lead_width: int,
                 product_operation,
                 sum_operation,
                 empty_product: bool = False,
                 beside=None):
        super().__init__(context)
        self._acc = accumulator
        self._dest = dest
        self._scalars = list(scalars)
        self._prev = prev
        self._prev_offset = prev_offset
        self._ns = list(ranges)
        self._lead_dims = list(lead_dims)
        self._num_threads = num_threads
        self._lead_width = lead_width
        self._productOperation = product_operation
        self._sumOperation = sum_operation
        #: The contraction had no tensor operand, so what it accumulated is
        #: the empty product rather than anything in the accumulator.
        self._empty_product = empty_product
        #: Gives lead dimension -> `(before, past)`: whether the
        #: accumulator's lanes before its range and past it hold what the
        #: contraction's products came to there rather than zeros.  Asked
        #: where this is written, behind the contraction, which knows only
        #: then (`MultilinearInstruction._beside`).
        self._beside = beside
        self._is_ready = True
        self._user_options = context.get_user_options()
        self._gemm_meta_data = None
        self.registers = None

    def defs(self):
        return (self._dest,)

    def get_operands(self):
        out = [self._acc] + [s.symbol for s in self._scalars]
        return out + ([self._prev] if self._prev is not None else [])

    def _factor(self, writer: Writer, view):
        """The number a view over no axis holds: a tensor's without an axis,
        or the entry of a tensor's that the view's offset names."""
        return view.symbol.load(writer, self._context, None,
                                [int(o) for o in view.offset or ()], False)

    def gen_code_inner(self, writer: Writer):
        from tensorforge.backend.pir.core import ScalarType
        ftype = ScalarType(self._acc.get_fptype())
        lanes_beside = self._beside() if self._beside is not None else {}

        if len(self._scalars) > 0:
            scalar_var = self._factor(writer, self._scalars[0])
            assert scalar_var is not None

            for scalar in self._scalars[1:]:
                scalar_add = self._factor(writer, scalar)
                scalar_var = _emit_binop(writer, ftype, self._productOperation, scalar_add, scalar_var)
                assert scalar_var is not None

        loopstack = []
        loopmap = {}

        # TODO: not fully ideal; might need only a copy paritally (i.e. use the original dimmin/dimmax)
        stride = 1
        threads = self._num_threads
        from tensorforge.backend.instructions.memory.store import (
            _split_axes_of)
        split = _split_axes_of(self._acc)
        for i, (dimmin, dimmax) in enumerate(self._ns):
            loopmap[f'n{i}'] = len(loopstack)
            dimmin = self._dest.data_view.get_bbox().lower()[i]
            dimmax = self._dest.data_view.get_bbox().upper()[i]

            dimmini = self._acc.data_view.get_bbox().lower()[i]
            dimmaxi = self._acc.data_view.get_bbox().upper()[i]

            unroll = dimmini != dimmin or dimmaxi != dimmax
            if split is not None and i in split:
                # A two-level lead (`Options.lead_split`): each axis on the
                # lanes the accumulator's image states.
                block, lane_stride = split[i]
                loopstack += [LeadLoop(f'n{i}', dimmin, dimmax, block,
                                       lane_stride, unroll=unroll)]
            elif i not in self._lead_dims or threads == 0:
                loopstack += [Loop(f'n{i}', dimmin, dimmax, 1, unroll=unroll)]
            else:
                # Same width as the contraction's nest.  This one walks the
                # *same* register image -- it is the beta/prologue pass over
                # the destination -- so a cyclic walk here and a blocked one
                # there disagree about which lane owns which element.
                loopstack += [LeadLoop(f'n{i}', dimmin, dimmax, threads, stride,
                                       unroll=unroll, width=self._lead_width)]
                threads //= max(1, -(-(dimmax - dimmin) // self._lead_width))
                stride *= dimmax - dimmin

        def _dim_covered(i, var):
            """Does position `var` of this dim reach into the accumulator?

            Static shortcut first: if the accumulator's bounds for this
            dimension already contain dest's *whole* iteration range, the
            answer is yes no matter where in that range the current lane sits
            --- true statically, no need to inspect `var` at all.

            Otherwise a lead index stands for a block of rows, one a lane,
            from `.lead()` on, and the lanes of the block read one slot of
            the accumulator: where the block overlaps the accumulator's range
            at all.  Its lanes beside the range read what the contraction
            left there -- the zeros the accumulator is declared with, the
            sum's neutral element, or where the contraction computed on them,
            what `held_to_range` puts in their place -- and a block with no
            row in the range has no slot in the accumulator to read.  A range
            that starts inside a block has its first rows in the block
            before: rows `1..19` of a window whose sparsity leaves row 0 out
            are all in the block from 0, which a test of the block's first
            row alone would leave out.
            """
            lo_i = self._acc.data_view.get_bbox().lower()[i]
            hi_i = self._acc.data_view.get_bbox().upper()[i]
            lo_d = self._dest.data_view.get_bbox().lower()[i]
            hi_d = self._dest.data_view.get_bbox().upper()[i]
            if lo_i <= lo_d and hi_i >= hi_d:
                return True
            if not isinstance(var, (Immediate, LeadIndex)):
                return True
            if isinstance(var.nonlead(), (str,)):
                return True
            start = _first_row(var)
            if start is None:
                return True
            if isinstance(var, LeadIndex):
                return start < hi_i and lo_i < start + var._block * var.width
            return lo_i <= start < hi_i

        def held_to_range(valvar, varlist, btype):
            """The accumulator in the lanes of its range, the sum's neutral
            element in those beside it that the contraction computed on.

            Only in a block the range starts or ends inside of, where the
            destination reaches beyond the range on that side, and only where
            the contraction's products came to something there (`_beside`):
            `R = T[0:56] C` over a destination of 64 rows, with `T`'s rows
            56..63 in the lanes past the window, or `A[8:56] B` with `A` read
            whole before the window.

            Where a lane holds a vector of rows, the range may start or end
            inside one: its rows are held to the range one by one then."""
            from tensorforge.backend.pir.core import BOOL
            for i in self._lead_dims:
                before, past = lanes_beside.get(i, (False, False))
                var = varlist[loopmap[f'n{i}']]
                if (not (before or past) or not isinstance(var, LeadIndex)
                        or isinstance(var.nonlead(), (str,))):
                    continue
                acc = self._acc.data_view.get_bbox()
                dest = self._dest.data_view.get_bbox()
                start = _first_row(var)
                if start is None:
                    continue
                width = var.width
                end = start + var._block * width
                bounds = []
                if before and dest.lower()[i] < acc.lower()[i] and (
                        start < acc.lower()[i] < end):
                    bounds.append(('ge', acc.lower()[i] - start))
                if past and dest.upper()[i] > acc.upper()[i] and (
                        start < acc.upper()[i] < end):
                    bounds.append(('lt', acc.upper()[i] - start))
                if not bounds:
                    continue
                lane = writer.lane_index(var._block, var._stride, hint='lead')
                neutral = writer.const(
                    self._sumOperation.neutral(ftype.base), ftype)

                def held(value, type_, first):
                    """`value` where row `first + width * lane` of the block
                    is one of the range's."""
                    for cmp, at in bounds:
                        inside = writer.op(cmp, BOOL, lane,
                                           -((first - at) // width), hint='o')
                        value = writer.op('select', type_, inside, value,
                                          _splat(writer, type_, neutral),
                                          hint='p')
                    return value
                if all(at % width == 0 for _, at in bounds):
                    valvar = held(valvar, btype, 0)
                else:
                    valvar = writer.pack(btype, *(
                        held(writer.extract(valvar, first), ftype, first)
                        for first in range(width)), hint='p')
            return valvar

        def nonlead_writer(varlist):
            from tensorforge.backend.symbol import lead_width_of
            # The body's own width, read off the indices exactly as the
            # contraction's nest reads it.  The loads already take theirs from
            # there and come back wide; typing the arithmetic with the
            # instruction's scalar type instead would make the sum a scalar,
            # and the store would write a vector into one register slot -- on
            # CUDA an error, on HIP the same, since a GNU vector does not
            # narrow either.
            width = lead_width_of(
                [varlist[loopmap[f'n{i}']] for i, _ in enumerate(self._ns)])
            btype = (ftype if width == 1
                     else ScalarType(self._acc.get_fptype(), width))
            needsLoad = all(_dim_covered(i, varlist[loopmap[f'n{i}']]) for i,_ in enumerate(self._ns))
            if self._empty_product:
                valvar = _splat(writer, btype, writer.const(
                    self._productOperation.neutral(ftype.base),
                    ftype))
            elif needsLoad:
                valvar = self._acc.load(writer, self._context, None, [varlist[loopmap[f'n{i}']] for i,_ in enumerate(self._ns)], False)
                valvar = held_to_range(valvar, varlist, btype)
            else:
                valvar = _splat(writer, btype, writer.const(
                    self._sumOperation.neutral(ftype.base),
                    ftype))

            # Where the accumulator has no slot, the scalars scale the sum's
            # neutral element, which they leave as it is: the term is absent.
            # Not multiplied out, since under the explicit vector the product
            # of two scalars has no lanes to be spread over, and a block of
            # the destination stored from it has no type (`EsimdEmitter`).
            if len(self._scalars) > 0 and (needsLoad or self._empty_product):
                valvar = _emit_binop(writer, btype, self._productOperation, valvar,
                                     _splat(writer, btype, scalar_var))
            if self._prev is not None:
                oldvalue = self._prev.load(writer, self._context, None, [add_offset(varlist[loopmap[f'n{i}']], self._prev_offset[i]) if self._prev_offset else varlist[loopmap[f'n{i}']] for i,_ in enumerate(self._ns)], False)
                # Beside the accumulator the sum adds its neutral element:
                # the previous value is the answer, as it stands.
                valvar = (oldvalue if not (needsLoad or self._empty_product)
                          else _emit_binop(writer, btype, self._sumOperation,
                                           oldvalue, valvar))

            self._dest.store(writer, self._context, valvar, [varlist[loopmap[f'n{i}']] for i,_ in enumerate(self._ns)], False)

        write_loops(self._context, writer, loopstack, nonlead_writer)

    def __str__(self):
        parts = [self._acc.name] + [s.symbol.name for s in self._scalars]
        text = f' {self._productOperation} '.join(parts)
        if self._prev is not None:
            text += f' {self._sumOperation} {self._prev.name}'
        return f'{self._dest.name} = {text}'

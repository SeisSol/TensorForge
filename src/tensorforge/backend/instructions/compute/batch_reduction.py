# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""``dest = op(dest, op over the elements and dims of var)``: one result for
all the elements of a launch (`plan.descriptions.BatchReductionDescr`).

Three steps, of which an element runs the first alone:

* in the batch loop a lane folds what it holds of the operand into registers
  of its own (`BatchReductionInstruction`).  They are declared ahead of the
  loop and read behind it, so that a lane ends with its part of every element
  that it took.  Nothing crosses the lanes, and what an element has no part
  in -- its mask, a condition, a lane beyond its rows -- adds nothing;
* behind the loop the lanes of a wave fold what they hold of a cell into one
  number (`BatchReductionMeeting`);
* and one of them takes that to memory by an atomic update, one a wave and
  cell in a launch.

Where the lanes hold the cells of the result between them, an axis of theirs
being one that it keeps, a lane takes its own to memory: the lanes of a wave
that hold the same one are as many as the wave has multiplications.
"""

from typing import List, NamedTuple, Optional, Tuple

from tensorforge.backend import elementmask
from tensorforge.backend.pir.core import (BOOL, INDEX, Effect, ScalarType,
                                          Uniformity)
from tensorforge.backend.symbol import (LeadLoop, Loop, Symbol, SymbolView,
                                        write_loops)
from tensorforge.backend.writer import Writer
from tensorforge.common.context import Context
from tensorforge.common.operation import AddOperator

from . import ComputeInstruction
from .reduction import ReductionInstruction


class Held(NamedTuple):
    """What each lane holds of the result, from ahead of the batch loop to
    behind it: `registers`, one element for each of the cells that it has a
    part in, of which `extents` says how many the result has along its axes
    and `lead` which of these is spread over the `lanes` of a multiplication,
    where one is."""
    registers: Symbol
    extents: Tuple[int, ...]
    lead: Optional[int]
    lanes: int

    @staticmethod
    def slots(extents, lead, lanes) -> List[int]:
        """How many cells along each axis one lane holds."""
        return [(size + lanes - 1) // lanes if axis == lead else size
                for axis, size in enumerate(extents)]

    @property
    def type(self) -> ScalarType:
        return ScalarType(self.registers.obj.datatype)

    def loops(self) -> List:
        """One loop an axis, over the cells that the lane holds."""
        return [LeadLoop(f'k{axis}', 0, size, self.lanes, 1, unroll=False)
                if axis == self.lead else Loop(f'k{axis}', 0, size)
                for axis, size in enumerate(self.extents)]

    def place(self, writer: Writer, context: Context, cell) -> object:
        """Where in the registers `cell` is, a number or a loop's variable an
        axis."""
        at, apart = 0, 1
        for entry, size in zip(cell, self.slots(self.extents, self.lead,
                                                self.lanes)):
            nth = (entry if isinstance(entry, int)
                   else entry.build_nonlead(writer, context))
            if apart > 1:
                nth = writer.op('mul', INDEX, nth, apart)
            at = nth if at == 0 else writer.op('add', INDEX, at, nth)
            apart *= size
        return at

    def load(self, writer: Writer, place):
        return writer.load(self.registers, place, type_=self.type,
                           hint='held')

    def store(self, writer: Writer, value, place) -> None:
        writer.store(self.registers, value, place)


def _converted(writer: Writer, value, datatype):
    """`value` in `datatype`."""
    if value.type.base is datatype:
        return value
    return writer.rawexpr(f'static_cast<{datatype}>({{0}})', value,
                          type_=ScalarType(datatype), hint='as', pure=True,
                          movable=True)


class BatchReductionInstruction(ReductionInstruction):
    """What the lanes hold of one element, into their registers."""

    def __init__(self, context: Context, held: Held, src: SymbolView,
                 dims: List[int], operation, num_threads: int,
                 zeros: bool = False):
        # The registers are no image of a tensor: this instruction and the one
        # behind the loop alone say what lies where in them.
        self._held = held
        super().__init__(context, src, src, dims, operation, False,
                         num_threads, zeros=zeros)
        held.registers.add_user(self)

    def defs(self):
        return (self._held.registers,)

    def partial_defs(self):
        return ()

    def uses(self):
        return (self._op.symbol, self._held.registers)

    @property
    def _dtype(self):
        return self._held.registers.obj.datatype

    def gen_code_inner(self, writer: Writer):
        kept = self._kept()
        alone = not self._op.bbox.rank()
        lead = None if alone else self.lead_dim(self._op)
        if lead is not None and lead not in self._dims:
            self._nonlead_reduction(writer, kept, lead)
            return
        lane = self._lane(writer)

        def cell(varlist):
            if not alone:
                self._take(writer, self._lane_partial(
                    writer, dict(zip(kept, varlist)), lead, lane), varlist)
            elif not isinstance(self._operation, AddOperator):
                self._take(writer, self._load(writer, {}), varlist)
            else:
                # Every lane has the number, and it counts once.
                with writer.if_(writer.op('eq', BOOL, lane, 0, hint='w')):
                    self._take(writer, self._load(writer, {}), varlist)

        write_loops(self._context, writer, self._held.loops(), cell)

    def _body(self, writer: Writer, kept):
        def inner(varlist):
            self._take(writer, self._fold(writer, dict(zip(kept, varlist)), 0),
                       varlist)

        return inner

    def _load(self, writer: Writer, index: dict):
        return _converted(writer, super()._load(writer, index), self._dtype)

    def _counts(self, writer: Writer):
        """Whether the lane computes an element of its own, or None where
        each does.  Of the multiplications that share a wave, one past the end
        of the batch computes another's element along with it, to stay at its
        side, and is to leave no trace of it (`backend.elementmask`)."""
        mask, name = elementmask.active()
        if name is None or mask is not None:
            return mask
        return writer.rawexpr(name, type_=BOOL, hint='own', pure=True,
                              movable=False, uniform=Uniformity.MULT)

    def _take(self, writer: Writer, value, cell) -> None:
        """`value` into what the lane holds of `cell`."""
        counts = self._counts(writer)
        if counts is not None:
            value = writer.op('select', self._held.type, counts, value,
                              writer.const(self._neutral(), self._held.type),
                              hint='own')
        place = self._held.place(writer, self._context, cell)
        self._held.store(writer, self._combine(
            writer, self._held.load(writer, place), value), place)

    def __str__(self):
        return (f'{self._held.registers.name} = {self._operation}'
                f'({self._held.registers.name}, {self._op.symbol.name}, '
                f'dims={self._dims})')


class BatchReductionMeeting(ComputeInstruction):
    """Behind the batch loop: what the lanes hold, into the caller's memory."""

    def __init__(self, context: Context, dest: SymbolView, held: Held,
                 operation):
        super().__init__(context)
        self._dest = dest
        self._held = held
        self._operation = operation
        self._is_ready = True
        self.check_addressable([dest], 'batch reduction')
        for symbol in (dest.symbol, held.registers):
            symbol.add_user(self)

    def defs(self):
        return (self._dest.symbol,)

    def uses(self):
        return (self._held.registers, self._dest.symbol)

    def get_operands(self):
        return [self._held.registers]

    def get_headers(self) -> List[str]:
        return (super().get_headers()
                + self._context.target.lexic.launch_reduction_headers())

    def gen_code_inner(self, writer: Writer):
        lexic = self._context.target.lexic
        operation = self._operation.operation()

        def cell(varlist):
            held = self._held.load(writer, self._held.place(
                writer, self._context, varlist))
            if self._held.lead is not None:
                self._update(writer, held, varlist)
                return
            total = writer.rawexpr(
                lexic.wave_reduction('{0}', operation, held.type.base), held,
                type_=held.type, hint='all', pure=True, movable=False,
                crosslane=True)
            with writer.if_(writer.rawexpr(
                    lexic.wave_leader(), type_=BOOL, hint='first', pure=True,
                    uniform=Uniformity.LANE)):
                self._update(writer, total, varlist)

        write_loops(self._context, writer, self._held.loops(), cell)

    def _update(self, writer: Writer, value, cell) -> None:
        """`value` to the cell in memory, whoever else is at it."""
        symbol, places = self._dest.symbol, []
        datatype = symbol.get_fptype()
        at = list(cell) or [0] * self._dest.bbox.rank()
        access = symbol.access(
            self._context, ReductionInstruction._offset(self._dest, at),
            writer, places)
        writer.access_stmt(
            self._context.target.lexic.atomic_update(
                self._context, access, '{0}', self._operation.operation(),
                datatype),
            symbol, Effect.ATOMIC,
            args=(_converted(writer, value, datatype),
                  *(at for at in places if not isinstance(at, (int, str)))),
            movable=False, fmt=True)

    def __str__(self):
        return (f'{self._dest.symbol.name} = {self._operation}'
                f'({self._dest.symbol.name}, {self._held.registers.name} of '
                f'all lanes)')

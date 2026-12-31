# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A region that each lane runs again until its cells are done."""

import itertools
from typing import List, Tuple

from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.backend.pir.core import (BOOL, INDEX, Access, Effect,
                                          MemSpace, Uniformity)
from tensorforge.backend.symbol import Immediate, LeadIndex, add_offset
from ..abstract_instruction import AbstractInstruction


class RepeatedRegion(AbstractInstruction):
  """``do { body } while (a cell of the lane's is not done and trips are
  left)``.

  A trip more changes nothing of a cell that is done (`generators.repeated`),
  so that when to leave is a question of time alone.  Each lane leaves for
  itself: the wave goes on for those that are left, and hardware keeps what
  the others have.  One that holds several cells goes on for the last of them,
  and one that holds none leaves behind the first trip.
  """

  def __init__(self, context: Context, done, limit, region,
               num_threads: int):
    super().__init__(context)
    #: The view of which cells are done, whose first axis is spread over the
    #: lanes.
    self._done = done
    #: A number, or the symbol of one that the kernel is given.
    self._limit = limit
    self._num_threads = num_threads
    self._region = list(region)
    self._confine_region()
    self._is_ready = True

  def _confine_region(self) -> None:
    for instr in self._region:
      instr.confine(self.uniform_scope())

  # -- structure --------------------------------------------------------- #

  def regions(self) -> Tuple[Tuple[AbstractInstruction, ...], ...]:
    return (tuple(self._region),)

  def replace_region(self, index: int, instrs) -> None:
    assert index == 0, f'RepeatedRegion has one region, not {index + 1}'
    self._region = list(instrs)
    self._confine_region()

  def uniform_scope(self) -> Uniformity:
    """How often it runs is each lane's own."""
    return Uniformity.LANE

  # -- data flow --------------------------------------------------------- #

  def uses(self) -> Tuple:
    """What a trip reads before it writes it: the values of the trip before,
    and of what is ahead of the loop."""
    out = [] if isinstance(self._limit, int) else [self._limit]
    seen, defined = {id(symbol) for symbol in out}, set()
    for instr in self._region:
      for symbol in instr.uses():
        if id(symbol) not in defined and id(symbol) not in seen:
          seen.add(id(symbol))
          out.append(symbol)
      defined.update(id(symbol) for symbol in instr.defs())
    return tuple(out)

  def defs(self) -> Tuple:
    """What the body writes: it runs at least once."""
    out = {id(symbol): symbol for instr in self._region
           for symbol in instr.defs()}
    return tuple(out.values())

  def accesses(self) -> Tuple:
    out = [access for instr in self._region for access in instr.accesses()]
    for symbol in (self._done.symbol, *(
        () if isinstance(self._limit, int) else (self._limit,))):
      space = MemSpace.from_symbol_type(symbol.stype)
      if space is not MemSpace.NONE:
        out.append(Access(Effect.READ, space, symbol))
    return tuple(out)

  def barrier_scope(self):
    inner = [instr.barrier_scope() for instr in self._region]
    return max((s for s in inner if s is not None), default=None)

  # -- emission ---------------------------------------------------------- #

  def _all_done(self, builder):
    """Whether all the cells are done that the lane holds."""
    view, box = self._done, self._done.bbox
    offset = view.offset or [0] * box.rank()
    origin = [int(lo) + int(o) for lo, o in zip(box.lower(), offset)]
    rows = int(box.size(0))
    lane = builder.lane_index(self._num_threads, 1, hint='lead')

    def cell(slot, others):
      index = [LeadIndex(slot, self._num_threads, 1),
               *(Immediate(i, Datatype.I32) for i in others)]
      value = view.symbol.load(
          builder, self._context, None,
          [add_offset(i, o) for i, o in zip(index, origin)], False)
      if value.type != BOOL:
        value = builder.op('ne', BOOL, value, builder.const(0, value.type),
                           hint='done')
      return value

    out = None
    for others in itertools.product(
        *(range(int(box.size(i))) for i in range(1, box.rank()))):
      for slot in range((rows + self._num_threads - 1) // self._num_threads):
        left = rows - slot * self._num_threads
        if left >= self._num_threads:
          value = cell(slot, others)
        else:
          guard = builder.if_else(
              builder.op('lt', BOOL, lane, left, hint='own'), types=(BOOL,))
          with guard.then():
            guard.yield_(cell(slot, others))
          with guard.otherwise():
            guard.yield_(builder.const(1, BOOL))
          value = guard.result
        out = value if out is None else builder.op('and', BOOL, out, value,
                                                   hint='done')
    return out

  def _declare_windows_early(self, builder, instrs, cleared: List) -> None:
    """Declare the shared windows that the body fills ahead of it, where
    what reads them behind it finds them (`VariantLoop`)."""
    for instr in instrs:
      declare = getattr(instr, 'gen_code_declare', None)
      if declare is not None and getattr(instr, '_declare', False):
        declare(builder)
        instr._declare = False
        cleared.append(instr)
      for region in instr.regions():
        self._declare_windows_early(builder, region, cleared)

  def _emit(self, builder) -> None:
    cleared: List = []
    try:
      self._declare_windows_early(builder, self._region, cleared)
      limit = (self._limit if isinstance(self._limit, int) else
               self._limit.load(builder, self._context, None, [], False))
      with builder.while_(0, hint='trip', index_type=INDEX,
                          uniform=Uniformity.LANE) as loop:
        for instr in self._region:
          instr.gen_code(builder)
        trips = builder.op('add', INDEX, loop.induction, 1, hint='trips')
        loop.exit_when(builder.op(
            'or', BOOL, self._all_done(builder),
            builder.op('ge', BOOL, trips, limit, hint='last'),
            hint='leave'))
        loop.yield_(trips)
    finally:
      for instr in cleared:
        instr._declare = True

  def gen_code(self, writer) -> None:
    """As `GuardedRegion.gen_code`: the instructions of the body route
    themselves."""
    if hasattr(writer, 'while_') and hasattr(writer, 'op'):
      self._emit(writer)
      return
    AbstractInstruction.build_shared_body(self._context, writer, self._emit)

  def __str__(self) -> str:
    limit = getattr(self._limit, 'name', self._limit)
    return (f'until {self._done.symbol.name}, at most {limit} times: '
            f'{len(self._region)} instr')

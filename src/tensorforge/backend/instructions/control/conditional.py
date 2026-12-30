# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A region of instructions that runs only where a conjunction holds, and the
numbers it asks for."""

from typing import Dict, List, Optional, Tuple

from tensorforge.common.context import Context
from tensorforge.backend.pir.core import BOOL, Access, Effect, MemSpace
from ..abstract_instruction import AbstractInstruction
from ..ptr_manip import has_place
from tensorforge.backend.pir.core import Uniformity
from tensorforge.backend.pir.engines import FenceKind


def together(builder, terms):
  """What the `terms` of a conjunction come to, as one value; None of none.

  Each is `(value, negated, bit)`: what was read of a number, and what a
  `plan.descriptions.GuardLiteral` asks of it.  The bits asked of one number
  are one comparison, behind the numbers asked as a whole.

  A negated number is spelled as a comparison against zero rather than a
  logical not: the operator table has an infix form for `eq` and none for
  `not`, and a name with no infix form falls through to an unqualified call.
  """
  def meets(so_far, each):
    return each if so_far is None else builder.op('and', BOOL, so_far, each,
                                                  hint='g')

  def says(value, yes, no):
    """That the bits `yes` of a number are set and the bits `no` are not."""
    mask = yes | no
    word = builder.op('bitand', value.type, value, mask, hint='w')
    if mask & (mask - 1) == 0:
      return builder.op('ne' if yes else 'eq', BOOL, word, 0, hint='g')
    return builder.op('eq', BOOL, word, yes, hint='g')

  out, bits = None, {}
  for value, negated, bit in terms:
    if bit is None:
      out = meets(out, builder.op('eq', BOOL, value, 0, hint='g')
                  if negated else value)
    elif bit == 8 * value.type.base.size() - 1:
      # The last bit is the number's sign: no constant of its type masks it.
      out = meets(out, builder.op('ge' if negated else 'lt', BOOL, value, 0,
                                  hint='g'))
    else:
      asked = bits.setdefault(id(value), [value, 0, 0])
      asked[2 if negated else 1] |= 1 << bit
  for value, yes, no in bits.values():
    # One bit asked for both ways holds for no number.
    for each in [(yes, 0), (0, no)] if yes & no else [(yes, no)]:
      out = meets(out, says(value, *each))
  return out


class ReadConditions(AbstractInstruction):
  """The numbers of the element's own that the guards of a trip ask for,
  read together at its head, and a fence behind them.

  A guard that reads its own waits for memory ahead of what it lets run, and
  the next one behind that.  And ptxas moves a read down to what takes it
  first, but not across a fence.
  """

  def __init__(self, context: Context, symbols, num_threads: int):
    super().__init__(context)
    self._symbols = list(symbols)
    self._num_threads = num_threads
    #: What was read, by the tensor's `id`, of the latest build.
    self._values: Dict[int, object] = {}
    self._is_ready = True

  def value(self, symbol):
    """What `symbol` held at the head of the trip; None of one that is not
    read there."""
    return self._values.get(id(symbol.obj))

  def uses(self) -> Tuple:
    return tuple(self._symbols)

  def defs(self) -> Tuple:
    return ()

  def accesses(self) -> Tuple:
    return tuple(Access(Effect.READ,
                        MemSpace.from_symbol_type(symbol.stype), symbol)
                 for symbol in self._symbols)

  def gen_ir(self, builder) -> None:
    self._values = {
        id(symbol.obj): symbol.load(builder, self._context, None, [], False)
        for symbol in self._symbols}
    if self._context.target.backend == 'cuda':
      builder.fence(FenceKind.SCHEDULE, lanes=self._num_threads)

  def __str__(self) -> str:
    return f'read({", ".join(symbol.name for symbol in self._symbols)})'


class GuardedRegion(AbstractInstruction):
  """`if (c0 && !c1 && ...) { ... }` over a stretch of the section.

  A region rather than a flag on each instruction: the operations under one
  guard are built exactly as they are without one, and the guard is the thing
  that contains them. Everything that walks a stream -- the passes, `verify` --
  already recurses through `regions()`, so a body inside one stays visible
  without any of them learning what a guard is.

  The condition is read once for the whole region, not once per operation.
  Two reads of the same tensor may be two different values: yateto states a
  version alongside each literal for exactly that reason, and a region only
  ever holds literals of one version.  What no operation writes was read at
  the head of the trip (`ahead`).
  """

  def __init__(self, context: Context, literals, region,
               ahead: Optional[ReadConditions] = None):
    super().__init__(context)
    self._ahead = ahead
    #: `(symbol, negated, bit)` per literal, in the order yateto stated them.
    #: Of an output that an element may leave out, whether it has a place for
    #: it (`plan.descriptions.PlaceLiteral`): nothing reads such an output.
    self._literals = list(literals)
    self._region = list(region)
    self._confine_region()
    self._is_ready = True

  def _confine_region(self) -> None:
    """Tell the body that each multiplication decides for itself whether to
    enter it (`uniform_scope`), before anything in it is planned: a product
    is then computed by an arrangement that one can run without its
    neighbors in the wave."""
    for instr in self._region:
      instr.confine(self.uniform_scope())

  # -- structure --------------------------------------------------------- #

  def region(self) -> List[AbstractInstruction]:
    return self._region

  def regions(self) -> Tuple[Tuple[AbstractInstruction, ...], ...]:
    return (tuple(self._region),)

  def replace_region(self, index: int, instrs) -> None:
    assert index == 0, f'GuardedRegion has one region, not {index + 1}'
    self._region = list(instrs)
    self._confine_region()

  def uniform_scope(self) -> Uniformity:
    """How far the guard's decision is uniform.

    The condition is a tensor addressed per batch element, so two elements
    may decide differently -- and a block holds several. That makes the
    region `SIMD`-uniform, the same answer `BatchLoop` gives for the same
    reason: a block-wide barrier inside it is reached by some threads and
    not others, which deadlocks rather than computing the wrong thing.

    `verify` tightens its limit through this on the way into the region, so
    a body that needs a wider barrier is reported there rather than here.
    """
    return Uniformity.MULT

  # -- data flow --------------------------------------------------------- #

  def uses(self) -> Tuple:
    out, seen, defined = [], set(), set()
    for symbol, _, _ in self._literals:
      if id(symbol) not in seen:
        seen.add(id(symbol))
        out.append(symbol)
    for instr in self._region:
      for sym in instr.uses():
        if id(sym) not in defined and id(sym) not in seen:
          seen.add(id(sym))
          out.append(sym)
      for sym in instr.defs():
        defined.add(id(sym))
    return tuple(out)

  def defs(self) -> Tuple:
    """What the region writes.

    Reported as definitions even though the guard may skip them. A pass that
    did not see them would move a later read of the destination across this
    region, and the value it then reads is whichever one the guard left --
    the failure that leaves no trace.
    """
    out, seen = [], set()
    for instr in self._region:
      for sym in instr.defs():
        if id(sym) not in seen:
          seen.add(id(sym))
          out.append(sym)
    return tuple(out)

  def accesses(self) -> Tuple:
    out = []
    for symbol, _, _ in self._literals:
      space = MemSpace.from_symbol_type(getattr(symbol, 'stype', None))
      if space is not MemSpace.NONE and not self._asks_for_place(symbol):
        out.append(Access(Effect.READ, space, symbol))
    for instr in self._region:
      out.extend(instr.accesses())
    return tuple(out)

  def barrier_scope(self) -> Uniformity:
    """A region containing a barrier synchronizes, seen from outside."""
    inner = [instr.barrier_scope() for instr in self._region]
    return max((s for s in inner if s is not None), default=None)

  # -- emission ---------------------------------------------------------- #

  @staticmethod
  def _asks_for_place(symbol) -> bool:
    return bool(getattr(symbol.obj, 'optional', False))

  def _condition(self, builder):
    """The conjunction, as one value (`together`)."""
    read = {}

    def number(symbol):
      if id(symbol) not in read:
        value = None if self._ahead is None else self._ahead.value(symbol)
        if value is None:
          value = (has_place(builder, symbol) if self._asks_for_place(symbol)
                   else symbol.load(builder, self._context, None, [], False))
        read[id(symbol)] = value
      return read[id(symbol)]

    return together(builder, ((number(symbol), negated, bit)
                              for symbol, negated, bit in self._literals))

  def _declare_windows_early(self, builder, cleared) -> None:
    """Declare the shared windows this body fills ahead of the guard.

    `s0 = &localShrMem0[64]` is where a transfer writes, and its offset comes
    from the shared-memory layout rather than from the condition -- the window
    is the same whether the guard holds or not. It is declared by whichever
    instruction fills it first, though, so a first writer inside the region
    scopes the name to the region, and every later reader of that window names
    something that was never declared where it stands. Both halves of a
    hoisted `where` write one tensor: the first half declares its home and the
    second refers to it.

    The same hoist `BatchLoop` does out of its flag guard, for the same reason
    and on the same grounds: nothing in the declaration depends on the guard,
    so moving it out cannot observe anything the guarded body would not have.
    """
    for instr in self._region:
      declare = getattr(instr, 'gen_code_declare', None)
      if declare is None or not getattr(instr, '_declare', False):
        continue
      declare(builder)
      instr._declare = False
      cleared.append(instr)

  def _emit(self, builder) -> None:
    # Restored afterwards: clearing the flag is a statement about this build,
    # and a body built twice would otherwise declare nothing at all.
    cleared = []
    try:
      self._declare_windows_early(builder, cleared)
      with builder.if_(self._condition(builder)):
        for instr in self._region:
          instr.gen_code(builder)
    finally:
      for instr in cleared:
        instr._declare = True

  def gen_code(self, writer) -> None:
    """Emit the guard and its body.

    Like `BatchLoop`, this drives child instructions that route themselves,
    so it overrides `gen_code` rather than `gen_ir`. When the caller hands
    over a plain `Writer` -- no body is open yet -- a body is opened here,
    because the condition is a value and only the builder can make one.
    """
    if hasattr(writer, 'if_') and hasattr(writer, 'op'):
      self._emit(writer)
      return
    AbstractInstruction.build_shared_body(self._context, writer, self._emit)

  def __str__(self) -> str:
    terms = ' && '.join(f'{"!" if negated else ""}{symbol.name}'
                        f'{"" if bit is None else f".{bit}"}'
                        for symbol, negated, bit in self._literals)
    return f'if ({terms}) {{ {len(self._region)} instr }}'

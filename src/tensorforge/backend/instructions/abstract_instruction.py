# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.backend.writer import Writer
from tensorforge.common.exceptions import InternalError
import warnings
from contextlib import contextmanager
from functools import partial

from tensorforge.backend import pir
from tensorforge.backend.pir import banks
from tensorforge.backend.pir.transfers import pipelines
from tensorforge.backend.pir.core import (Access, Effect, MemSpace,
                                          Uniformity, walk_stmts)


def body_pressure(context, body, simd: bool,
                  num_threads: Optional[int] = None) -> Tuple[int, List[int]]:
  """The bytes a lane holds live at `body`'s peak, and the same split by
  file: the figure a build records (`_record_pressure`).

  What separates the two files is whether a whole wave agrees on the value,
  and that is a fact about the geometry rather than about the value: a
  multiplication narrower than a wave holds several per wave, so mult-uniform
  is then not wave-uniform.  `Participants.WAVE.arrival` answers exactly that
  question for barriers, and the answer is the same one here.  `num_threads`
  is how many lanes a multiplication is spread over, a wave where not said.

  A finished body is asked for it by everything that goes by its registers
  -- whether to build it again, how to write it, what to record, whether a
  second kernel is worth it -- and counted once (`Context.measured`).
  """
  from tensorforge.backend.pir.core import Participants
  wave = context.target.hw.vec_unit_length
  threads = num_threads or wave
  measured = getattr(context, 'measured', None)
  for known, how, peak, files in measured or ():
    if known is body and how == (simd, threads):
      return peak, list(files)
  split: List[int] = []
  total = pir.pressure(body, in_bytes=True, explicit_simd=simd,
                       by_file=split,
                       wave_uniform=Participants.WAVE.arrival(threads, wave),
                       folded_crosslane=context.target.folds_broadcast())
  if measured is not None:
    measured.append((body, (simd, threads), total, tuple(split)))
  return total, split


def thread_bytes(context, body, lanes: int) -> int:
  """The bytes a thread holds at the peak of `body`, whose multiplications
  span `lanes`.

  Every lane holds its own of what differs from lane to lane, and the thread
  one of what they agree on.  Multiplications narrower than the thread share
  it and agree on nothing."""
  wave = context.target.hw.vec_unit_length
  a_lane, files = body_pressure(context, body, False, lanes)
  if lanes >= wave and len(files) == 2:
    own, shared = files
    return wave * own + shared
  return wave * a_lane


def _record_pressure(metrics, context, body, simd: bool,
                     num_threads: Optional[int] = None) -> None:
  """Measure `body` and add the figure to the build's, split by file
  (`body_pressure`)."""
  total, split = body_pressure(context, body, simd, num_threads)
  metrics.record_pressure(total, *split)


def _explicit_simd(context) -> bool:
  """Whether this kernel is lowered with the lane in the type.

  Asked of the target rather than passed down, for the same reason `emit()`
  asks it: the two lowerings are already distinguished there, and a second
  place to decide it is a second place for the two to disagree.
  """
  try:
    return bool(context.target.explicit_simd)
  except AttributeError:
    return False


def _picks(options, builder, report=None):
  """The pass that writes out the loops whose index picks what a trip does,
  or None where it is not asked for (`Options.write_out_picks`)."""
  return (partial(pir.write_out_picks, scratch=builder.scratch, report=report)
          if options.write_out_picks else None)


def _predicated_values(context) -> bool:
  """Whether a register block an access under a predicate reaches may be
  taken to values (`Options.register_values`), the store a select between
  what it stores and what the block held -- everywhere but SYCL's SPMD
  lowering on Intel, where IGC computes what feeds a sub-group broadcast
  only in the lanes such a select keeps.

  Measured on the Max 1550 (IGC 2.41.5 and 2.40.13; 2.42.6 for some
  kernels): the order-6 dense `derivative` as values wrote rows 32 to 34 of
  dQ(1)'s first column -- the three valid lanes of its last block, kept by
  `lane < 3` -- as the right value less exactly the products whose operand
  is broadcast from lanes 3 to 15, for one of the three directions (to
  1e-13 over 32 elements); with loads put back, dQ(3)'s first column less
  exactly those from lanes 10 to 15 under `lane < 10` (1.5e-8).  The source
  is defined, and right under the CPU emulator with every local poisoned and
  the sanitizers on.  `Options.register_selects` says otherwise: what feeds
  the broadcast is pinned there as well (`_pin_crosslane`), which a select's
  arm needs as much as a branch.
  """
  asked = context.get_user_options().register_selects
  if asked != 'auto':
    return bool(asked)
  return not _intel_spmd(context)


def _intel_spmd(context) -> bool:
  """SYCL's SPMD lowering on an Intel device."""
  target = context.target
  return (getattr(target, 'sycl', False) and not _explicit_simd(context)
          and str(target.hw.vendor).lower() == 'intel')


#: The NEO revisions whose IGC does without the pins, where
#: `Options.crosslane_pins` `auto` leaves them out.  None: without them IGC
#: 2.41.5 (39758) and the 1.0.15468 of the Max 1550's driver compute kernels
#: of SeisSol's wrong, and 2.42.6 (40196), which has those right, smaller ones
#: that sum over a staged operand.
UNPINNED_REVISIONS: Tuple[str, ...] = ()


def _pin_crosslane(context) -> str:
  """Where what comes of a cross-lane read is pinned ahead of a lane guard it
  enters (`pir.values.pin_crosslane_sources`, `Options.crosslane_pins`), or
  '' for nowhere: DPC++'s SPMD lowering on Intel, where IGC computes it in the
  lanes of the guard alone, from registers the other lanes may have
  overwritten -- the guard a select or a branch around a store alike.  With
  `auto` it is `use`, except for an IGC that does without
  (`UNPINNED_REVISIONS`); one that nothing says the version of, as that of a
  JIT build, gets them.  AdaptiveCpp hands IGC the same reads on that device,
  and has no pins: whether its SPIR-V takes the asm has not been tried."""
  if (not _intel_spmd(context)
          or getattr(context.target, 'backend', '') != 'oneapi'):
    return ''
  where = context.get_user_options().crosslane_pins
  if where == 'auto':
    from tensorforge.toolchain import intel_neo_revision
    revision = (intel_neo_revision() or '').split('.')[0]
    where = 'none' if revision in UNPINNED_REVISIONS else 'use'
  return '' if where == 'none' else where


#: The bytes a thread holds, an address of its own for every access among
#: them, past which the lane's part of the addresses goes to the pointers
#: (`_lane_bases_pay`).  With IGC 1.0.15468 the 466 of SeisSol's kernels of
#: orders 3 to 8 that hold more take 0.46 of the time then, in the register
#: file `scratch.register_file` asks for, and 1.09 times as long at worst
#: (SNG2 583728, 583729, 583748 and 583752).
LANE_BASES_FROM = 24 * 1024

#: The same under IGC 2.42.6 or later, and the bytes a thread may hold beside
#: the addresses then: seven eighths of the large register file, so that the
#: addresses are what does not fit, and a little less where the two come past
#: `LANE_BASES_MANY` together.  A kernel that holds more spills with the
#: pointers as well, and that compiler makes one that spills much anew by
#: itself, with every address and load next to its use.  SeisSol's kernels
#: within these bounds, 235 of orders 3 to 8 that differ in their code, take
#: 0.77 of the time with the pointers in the mean and 1.03 at worst.  One that
#: holds 15.9 KiB, the order-6 `projectToDR` in single precision, takes 2.1
#: times as long, one with 16.5 KiB, the order-5 `plConvertToNodal` in double
#: precision, 1.3 times, and one with 13.8 KiB of 60, the order-8 `nodalFlux`
#: in single precision, 1.07 times (SNG2 583725, 583726, 583565 and 583647).
#: Not so of a kernel whose repeated runs are merged: 42 that hold more take
#: 0.85 of the time in the mean with the pointers (SNG2 583615).
#: Of 174 kernels of its nodal formulation, 0.92 in the mean, eight take 1.07
#: to 1.17 times as long, and of 176 of the branch the PVC table was made for,
#: 0.95 in the mean, four take 1.23 to 1.27 times: the order-5
#: `projectNodalToVtkVolume` and the order-8 `addVelocity` in double precision
#: (SNG2 583740 and 583899).  Neither number tells which.  Most of them hold
#: less than 8 KiB beside the addresses, but so do many that gain: a lower
#: bound there would cost more than half of what the pass brings.
LANE_BASES_LATER = 8 * 1024
LANE_BASES_FIT = 14 * 1024
LANE_BASES_MANY = 56 * 1024
LANE_BASES_FIT_MANY = 13 * 1024


def _lane_bases_pay(context, body, lanes: int, takes) -> bool:
  """Whether the accesses of `body` that `takes` says are to be addressed from
  the lanes' own places in memory (`pir.lane_bases`): as `Options.lane_bases`
  says, or with `auto` where the addresses and what a thread holds beside them
  are more than its registers have room for.  Below that no address is worth
  forming twice.  None of a kernel's loops is where one of them has to do
  without (`lane_bases_in_part`)."""
  asked = context.get_user_options().lane_bases
  if asked != 'auto':
    return bool(asked)
  if context.no_lane_bases or context.target.hw.model != 'pvc':
    # The bounds are the Max GPU's, and no other one was timed.
    return False
  from tensorforge.backend.instructions.compute.primitives import intel_spmd
  later = intel_spmd.has_later_igc()
  addresses = context.target.hw.vec_unit_length * 8 * pir.lane_addresses(
      body, takes)
  if addresses > LANE_BASES_FROM and not later:
    return True
  held = thread_bytes(context, body, lanes)
  if not later:
    return held + addresses > LANE_BASES_FROM
  merged = any(s.attr('rolled') for s in walk_stmts(body))
  both = held + addresses
  most = LANE_BASES_FIT if both <= LANE_BASES_MANY else LANE_BASES_FIT_MANY
  return both > LANE_BASES_LATER and (merged or held <= most)


def lane_bases_in_part(context, bodies, lanes: int) -> bool:
  """Whether `Options.lane_bases` `auto` had one of a kernel's loops, whose
  `bodies` these are, addressed from the lanes' own places, and left another
  that holds too much beside its addresses.

  That one needs what IGC 2.42.6 does with a kernel that spills much, which is
  to make it anew with every address next to its use.  It does so by what the
  whole kernel takes of scratch space, and the pointers of the first loop
  bring that down: SeisSol's order-6 `fluxLocalAll` in single precision, with
  the anelastic part in a loop of its own, took 47 kB then and 1.43 times as
  long as without a pointer (SNG2 583725)."""
  options = context.get_user_options()
  if (len(bodies) < 2 or options.lane_bases != 'auto'
      or not _intel_spmd(context)
      or getattr(context.target, 'backend', '') != 'oneapi'):
    return False
  from tensorforge.backend.instructions.compute.primitives import intel_spmd
  if not intel_spmd.has_later_igc():
    return False
  without = [body for body in bodies
             if not any(s.attr('lane_base') for s in walk_stmts(body))]
  if len(without) == len(bodies):
    return False
  runs = pir.spmd_run_lanes(context.target, options, lanes)
  return any(thread_bytes(context, body, lanes)
             + context.target.hw.vec_unit_length * 8 * pir.lane_addresses(
                 body, pir.element_accesses(body, runs)) > LANE_BASES_LATER
             for body in without)


def _check_register_budget(body, simd: bool, context, where: str) -> None:
  """Warn when a body asks for more register file than a thread has.

  Only an explicit vector comes close: under SPMD a value is one register per
  thread and a register-resident tile is split across the threads that hold
  it.  Under an explicit vector the work-item holds the *whole* tile --
  `align(lead, threads) x nonlead` elements -- and 11 of the corpus's 46 ESIMD
  kernels are over the 8 kB a PVC thread gets, the worst by a factor of five.

  A warning and not an error, deliberately.  Spilling to scratch is slow and
  correct, the compiler already does it silently, and refusing to generate
  would take a working kernel away over a budget this generator cannot
  enforce anyway -- `[[intel::grf_size(256)]]` doubles it at the cost of
  halving the threads in flight, which is a decision and not a fallback.  What
  the warning adds is that somebody is told.

  Narrowing the vector barely helps, and it is worth saying why: `lanes *
  slots` is the lead dimension rounded up to a multiple of the thread count,
  so a narrower vector trims the rounding waste (56 rows: 504 elements at 8
  threads against 576 at 16) and leaves `lead x nonlead` alone.  The lever is
  how much of the operator one work-item owns, not how wide its registers are.
  """
  budget = getattr(context.target.hw, 'max_reg_per_thread', None)
  if not simd or budget is None:
    return
  used = pir.pressure(body, in_bytes=True, explicit_simd=simd)
  if used > budget:
    warnings.warn(
        f'{where}: {used} B of register file per work-item against a budget '
        f'of {budget} B -- this body will spill to scratch. The tile is '
        f'align(lead, threads) x nonlead elements, so a narrower vector does '
        f'not shrink it; what changes it is how much of the operator one '
        f'work-item owns.',
        RegisterBudgetWarning, stacklevel=2)


#: How much of `max_reg_per_thread` a body may take and still be expected not
#: to spill.  From sm_120, where every lane geometry of the corpus that spilled
#: more than a few registers came out above it under the slot-level
#: `pir.pressure`, and none that fitted did.
FIT_FRACTION = 0.85


def _deciding_swizzles(context, attempt, lanes: Optional[int] = None):
  """`attempt`, and once more where a staged window of the body it built
  wants a permutation (`Options.swizzle` `decide`).

  The first build permutes no window that has not been decided already
  (`AbstractShrMemWrite._swizzle`), so what `pir.banks.propose` reads are the
  addresses the plain layout gives.  Where it proposes a permutation for a
  window, the decision goes into `Context.swizzle_decisions` and the body is
  built again: the permutation is baked into every index a build emits, so
  the only place to apply it is a build.  Where it proposes none -- every
  window that is read at the same address in every lane, which is most of
  them -- the first build stands, and the decision cost one reading of the
  body.

  `lanes` is how many lanes one multiplication spans, which is what the
  accesses are read over (`banks.propose`); the whole bank width where it is
  not given.
  """
  def run():
    builder, body = attempt()
    options = context.get_user_options()
    if options.swizzle != 'decide':
      return builder, body
    proposals = banks.propose(body, lanes=lanes or banks.LANES,
                              banks=context.target.hw.shmem_banks,
                              tables=context.module_tables)
    decided = context.swizzle_decisions
    fresh = {window: p.swizzle for window, p in proposals.items()
             if p.swizzle is not None and decided.get(window) != p.swizzle}
    if options.ir_debug:
      for window, p in proposals.items():
        name = getattr(window, 'name', window)
        if p.unread:
          print(f'swizzle: {name}: plain, unread: {p.unread}')
        else:
          print(f'swizzle: {name}: {p.swizzle or "plain"} '
                f'(plain {p.plain:g}, permuted {p.permuted:g})')
    if not fresh:
      return builder, body
    decided.update(fresh)
    return attempt()
  return run


def _register_excess(context, body, lanes: Optional[int] = None
                     ) -> Optional[int]:
  """Bytes a lane holds live at `body`'s peak beyond what its registers may
  take (`FIT_FRACTION` of the target's file), 0 where it fits, and None where
  the question has no answer here: no budget stated, or an explicit vector,
  where `pir.pressure` still counts arrays whole.

  One file or two, as the target has them.  A value a whole wave agrees on
  takes a scalar register on AMD (`max_scalar_reg_per_wave`), so the lane-
  varying peak and the uniform one are held to their files apart there.
  Elsewhere it takes a vector register like any other -- NVIDIA's uniform
  datapath carries integers and addresses only -- and the two together are
  held to the one file: the star matrices SeisSol's time derivative held
  through every step were 2 KB of wave-uniform values on sm_90, against 1020 B
  of registers, and the lane-varying peak alone said 139 registers.
  `lanes` is how many lanes a multiplication spans (`body_pressure`).
  """
  hw = context.target.hw
  budget = getattr(hw, 'max_reg_per_thread', None)
  if _explicit_simd(context) or budget is None:
    return None
  total, split = body_pressure(context, body, False, lanes)
  scalar = getattr(hw, 'max_scalar_reg_per_wave', None)
  if scalar is None or len(split) < 2:
    return max(0, total - int(FIT_FRACTION * budget))
  lane, uniform = split[0], split[1]
  return (max(0, lane - int(FIT_FRACTION * budget))
          + max(0, uniform - int(FIT_FRACTION * scalar)))


class _LatestBuild:
  """The latest build of a section's body, as far as it tells what the same
  one would come to with every operation reading its operands itself
  (`_reread_if_over_budget`).

  To the same body under other names, where no operation met what another
  one had loaded (`handed_on`, which `pir.load_cse` fills): keyed to the
  operations, every load finds what it found.  And it would take as many
  numbers for its values as this one did from the last time the body was
  written on: a window whose permutation an earlier writing decided is
  written with it from the start (`_deciding_swizzles`).
  """

  def __init__(self, context, names):
    #: The loads one operation takes over from another.
    self.handed_on: List = []
    self._context = context
    #: What the values are named from (`VarAlloc`); None where every build
    #: numbers its own.
    self._names = names
    self._body = None
    self._decided: dict = {}
    self._since = self._until = None

  def begun(self, attempt):
    """`attempt`, which writes the body a build begins with."""
    def run():
      del self.handed_on[:]
      self._decided = dict(self._context.swizzle_decisions)
      self._since = self._mark()
      return attempt()
    return run

  def ended(self, finish):
    """`finish`, which a build ends with."""
    def run(builder, body):
      self._body = finish(builder, body)
      self._until = self._mark()
      return self._body
    return run

  def _mark(self):
    return None if self._names is None else self._names.mark()

  def repeats(self, body) -> bool:
    """Whether `body`, built again with every operation reading its operands
    itself, would come out as it is."""
    return (body is self._body and not self.handed_on
            and self._decided == self._context.swizzle_decisions)

  def leave_out(self) -> None:
    """The build after this one left out: what follows is named as if it had
    been made."""
    if self._names is not None:
      self._names.skip(self._since, self._until)


def _reread_if_over_budget(context, attempt, finish, builder, body,
                           lanes: Optional[int] = None,
                           latest: Optional[_LatestBuild] = None):
  """`body`, or a build of it whose operations each read their operands
  from memory again, where that one is over its registers by less.

  `pir.load_cse` hands a value loaded once to every later read of the same
  location, across operations as well -- which is free where the registers
  are there, and a spill where they are not.  So the question is asked of the
  finished body: where it does not fit (`_register_excess`), it is built once
  more with the loads of numbers from memory keyed to the operation that wrote
  them (`IRBuilder.begin_operation`), and the build that is over by less is
  kept.  An operation still shares a load within itself; what goes is only
  the hand-over from one operation to the next, where the value lives through
  everything the operations in between hold.

  Where nothing is handed over (`latest`, `_LatestBuild.repeats`), the second
  build is this body under other names, over by as much, and the first is the
  one kept.  It is not made then.  Of SeisSol's elastic kernels at order 3
  with 32 simulations, whose tiles alone are over on gfx906, that is nearly
  every one, and the second builds were half the time of their generation.

  The flag stays set where the second build is kept, so that a build after
  it (`_fused_if_over_budget`'s) is built the same way; the caller clears it.
  """
  if not context.get_user_options().reread_over_budget:
    return builder, body
  excess = _register_excess(context, body, lanes)
  if not excess:
    return builder, body
  if latest is not None and latest.repeats(body):
    latest.leave_out()
    return builder, body
  materialized = getattr(context, 'materialized_broadcast', False)
  context.reread_per_operation = True
  context.materialized_broadcast = False
  again, rebuilt = attempt()
  rebuilt = finish(again, rebuilt)
  if _register_excess(context, rebuilt, lanes) < excess:
    return again, rebuilt
  context.reread_per_operation = False
  context.materialized_broadcast = materialized
  return builder, body


#: How far past the register file the estimate of ptxas's need may go, in
#: registers, before `Options.ell_tables`' `auto` reads a body's held tables
#: where used (`ell_tables_spill`): the estimate's mean error (`PTXAS_NEED`).
#: Within it the estimate does not tell a body ptxas holds from one it
#: spills -- of SeisSol's kernels that hold a table, elastic order 6
#: `localFlux[0]` in double precision and order 7 `derivative` in single
#: both come to 914 B, 4 over the 910 of the file, and ptxas holds the one
#: in 252 registers and spills 56 B of the other (sm_90a) -- and a table read
#: where used that ptxas would have held costs its reads: the neighbor flux
#: not premultiplied at order 8, 891 and 899 B, ran 4.8 and 4.5 % slower so
#: on GH200 (on GB200 7.9 % slower and 9.5 % faster).
ELL_SPILL_MARGIN = 29


def ell_tables_spill(peak: float, capacity: float) -> bool:
  """Whether a body that peaks at `peak` bytes a lane with its gathered
  products' tables held spills by the estimate: past the `capacity` of its
  register budget (`register_budget`) by more than the estimate's error
  (`ELL_SPILL_MARGIN`, through `PTXAS_NEED`'s registers a byte)."""
  return peak > capacity + ELL_SPILL_MARGIN * 4 / PTXAS_NEED[1]


def _ell_tables_if_over_budget(context, attempt, finish, builder, body,
                               lanes: Optional[int] = None):
  """`body`, or a build of it that reads its gathered products' tables where
  each step uses them, where holding them spills.

  A gathered product (`MultilinearInstruction._ell_plan`) holds its table
  entries -- the columns and weights its lanes do not share -- across the
  batch loop, one register each, where `Options.ell_tables` is `auto` and they
  fit the registers a lane has for a table (`_table_registers`).  Whether the
  kernel still fits with them is the finished body's question, not the
  product's: where it spills by the estimate (`ell_tables_spill`), the body
  is built once more with every table read where used
  (`ell_tables_where_used`), and that build is kept where it peaks lower --
  not where the tables are not live at the peak.  The flag stays set where
  the second build is kept, for the builds after it; the caller clears it.

  Measured on GH200 (sm_90a), SeisSol's premultiplied flux at order 8 in
  single precision: `neighboringFlux[0]` holds 160 entries a lane, under the
  189 a table may take, and its body comes to 1262 B: held it spilled 408 B
  and took 9.20 ns an element, read where used it spills none and takes
  5.89.  The derivative held 107 entries beside the 198 read where used
  (1089 B) and spilled 40 B (52.7 ns), all read where used none (48.7).  On
  GB200 (sm_100a) `neighboringFlux[0]` spilled 200 B held, 5.42 ns against
  4.89, and the derivative spilled nothing either way and still took 45.4
  ns against 42.4.
  """
  if not getattr(context, 'held_ell_tables', False):
    return builder, body
  budget = register_budget(context, lanes)
  if budget is None or _explicit_simd(context):
    return builder, body
  peak, _ = body_pressure(context, body, False, lanes)
  if not ell_tables_spill(peak, budget.capacity):
    return builder, body
  context.ell_tables_where_used = True
  context.held_ell_tables = False
  again, rebuilt = attempt()
  rebuilt = finish(again, rebuilt)
  if body_pressure(context, rebuilt, False, lanes)[0] < peak:
    return again, rebuilt
  context.ell_tables_where_used = False
  return builder, body


#: What ptxas needs against what `pir.pressure` counts, in registers: the
#: fewest at which it spills nothing (`.maxnreg` bisected), over 48 of SeisSol's
#: kernels on sm_90 -- elastic and viscoelastic, orders 3 to 6, single and
#: double -- fitted as ``need = a + b * peak / 4``: 66 + 0.83 x, 29 registers
#: off on average and 56 at the most.  The offset is what the count leaves out
#: (addresses, indices, predicates) and the slack ptxas schedules into.
PTXAS_NEED = (66.0, 0.83)

#: Every how many loads `pin_loads='auto'` fences where it fences.  On sm_120,
#: with the body's order pinned so: viscoelastic order 5 single `derivative`
#: (1360 B spilled) -61 %, order 4 double -15 %, while elastic order 6 single,
#: which fits, moves -1 % (`derivative`) and +5 % (`localFluxAll`).  Every 8
#: costs those +11 and +18 %, every load +65 and +120 %.
PIN_EVERY = 32

#: How close to the register file the estimate may come before `'auto'`
#: pins, in registers.  The estimate is 29 registers off on average, and a
#: body it puts just under the file can spill kilobytes: seissol60's time
#: kernels without the derivatives written out estimate at 251 of 255 and
#: spill 7 kB on sm_120 (viscoelastic order 6, single), where the pin makes
#: them 2.4 times faster.  Over 145 kernels and GPUs (A100, GH200, GB200,
#: RTX 5070; SeisSol elastic and viscoelastic, orders 4 to 6, both
#: precisions), as the loss against the faster of pinned and unpinned (mean
#: / worst): pinned past the file 4.0 / 141 %, past the file less this 2.1 /
#: 61 %.  The worst left is viscoelastic order-6 `fluxLocalAll` in double on
#: A100, estimated at 373 and spilling 64 B, which ptxas copes with.
PIN_MARGIN = 10


#: General registers the explicit vector's compiler keeps for itself out of
#: the file a work-item has: the thread's payload, the addresses of its
#: messages, what it schedules into.  Assumed, not measured -- no listing has
#: been read for it -- and what a PVC calibration has to set.
GRF_RESERVE = 16

#: The bytes of register file a lane takes under IGC's SPMD lowering for
#: each byte the model counts.  Of 21 oneapi listings on PVC (elastic orders
#: 6 and 8, viscoelastic 6; as written, blocks as values, values put back),
#: IGC held the order-6 sparse `volume` and `localFluxAll` without a spill
#: at 748 and 640 B as written and at 595 and 593 B as values, and spilled
#: every build of values from 870 B on (the sparse `derivative`, 6.9 kB):
#: a lane's 512 B of the small file over 0.8 is 640 B.
IGC_NEED = 0.8

#: hipcc's registers per four bytes the model counts, in double precision:
#: the most any build took that kept within its file, over 22 builds on
#: gfx942 and gfx1150 (elastic orders 6 and 8, viscoelastic 6; as written,
#: as values, values put back) -- 0.95 for the order-6 sparse `derivative`
#: on gfx1150 (204 VGPRs at 863 B), 0.93 for the dense one on gfx942 (434
#: at 1859 B).  Single precision keeps the tuner's fit
#: (`Preferences.register_fit`, 1.26), which was measured in it and
#: overshoots double by up to 113 registers.
HIPCC_NEED_F64 = 0.95

#: How far over its capacity a body may peak before `register_spill` acts,
#: for what the model does not see of the compiler: ptxas spilled 40 and
#: 164 B for the order-6 dense `derivative` and `volume` with their blocks
#: as values, 14 and 15 % over (1038 and 1045 B against 910); hipcc on
#: gfx1150 nothing for that `volume`, 6 % over (1145 B against 1077).  A
#: fifth, not a seventh, so that neither is decided by a byte.
BUDGET_MARGIN = 0.2

#: Instructions one value the compiler spills costs it, its store and one
#: fill: on ptxas and hipcc an access to local or scratch memory each; on
#: IGC and VC a scratch message each, with the header it is sent with -- an
#: estimate, not a fit.  What a value put back may cost at most
#: (`budget.Budget.spill_price`, `budget.RELOAD_PRICE`): a guarded reload on
#: SASS took four.
SPILL_PRICE = {'nvidia': 2, 'amd': 2, 'intel': 4}


def register_budget(context, lanes: Optional[int] = None):
  """What `Options.register_spill` holds a body to (`budget.Budget`), or
  None where nothing is known: the bytes the register model (`pir.pressure`)
  may count live in a lane -- a work-item under the explicit vector --
  before the target's compiler was measured to spill, `BUDGET_MARGIN` and
  `SPILL_PRICE`.  `Options.register_budget` sets the bytes where given.

  The model counts values and not registers, so the capacity is the file
  read back through what each compiler took for the model's bytes:

  * NVIDIA: ptxas's need, `PTXAS_NEED` (66 + 0.83 a modeled register, sm_90,
    48 SeisSol kernels), at the 255 registers a thread has: 910 B.  Its
    spills follow the same fit past that, within a factor of two: 111 B
    predicted at 1045 B (164 and 44 B on sm_90 and sm_120), 939 at 2042
    (1460, 1516);
  * AMD: hipcc's need, `HIPCC_NEED_F64` in double precision and the tuner's
    fit in single, of the file -- 512 registers from gfx90a on and on
    gfx1250, 256 elsewhere: 2155 B on gfx942, 1077 on gfx1150 in double;
  * Intel under SPMD: a thread holds the sub-group, so a lane has the file
    over the sub-group (`Target.lanes_share_register_file`) -- 128 general
    registers of 64 B unless `sycl_grf` asks for 256 -- through IGC's
    need, `IGC_NEED`: 640 B at 16 lanes;
  * the explicit vector: the work-item is the thread, 256 registers unless
    `sycl_grf` asks for 128 (`SyclLexic._grf_property`), less
    `GRF_RESERVE`; nothing fitted against VC yet.
  """
  from tensorforge.backend.pir.budget import Budget
  options = context.get_user_options()
  target = context.target
  hw = target.hw
  vendor = str(hw.vendor).lower()
  if vendor == 'intel':
    grf = str(options.sycl_grf).strip()
    large = (grf in ('256', 'auto')
             or (grf == 'default' and _explicit_simd(context)))
    registers = 256 if large else 128
    if _explicit_simd(context):
      capacity = (registers - GRF_RESERVE) * 64
    else:
      width = target.sub_group_width(lanes or 0) or hw.vec_unit_length
      capacity = int(registers * 64 / width / IGC_NEED)
  else:
    file = getattr(hw, 'max_reg_per_thread', None)
    if file is None:
      return None
    if vendor == 'nvidia':
      a, b = PTXAS_NEED
    elif context.fp_type == Datatype.F64:
      a, b = 0.0, HIPCC_NEED_F64
    elif target.prefs.register_fit is not None:
      a, b = target.prefs.register_fit
    else:
      a, b = 0.0, 1 / FIT_FRACTION
    capacity = max(0, int((file / 4 - a) / b * 4))
  if options.register_budget:
    capacity = int(options.register_budget)
  shared = 0
  if options.register_spill == 'shared' and not _explicit_simd(context):
    shared = (int(options.register_shared) or shared_spill_bytes(context,
                                                                 lanes))
  # Under SPMD on Intel the stop and the fallback were fitted with the
  # interleave in the default (`budget.VALUES_CLOSED_MIN`); elsewhere they
  # stay as they were fitted before it.
  values = _intel_spmd(context)
  return Budget(capacity, margin=BUDGET_MARGIN,
                spill_price=SPILL_PRICE.get(vendor, SPILL_PRICE['intel']),
                left_over=float(options.register_left_over), shared=shared,
                shared_volatile=bool(options.register_shared_volatile),
                stop='values' if values else 'written',
                fallback='values' if values else 'images')


#: Hardware threads an Intel Xe-core keeps resident: eight an EU on eight
#: EUs with 128 registers a thread, half as many with 256 (`sycl_grf`).
XE_THREADS = {128: 64, 256: 32}

#: Warps an NVIDIA SM keeps resident where every thread takes the 255
#: registers the budget is calibrated at (`PTXAS_NEED`): 65536 / (255 x 32).
NVIDIA_WARPS_AT_255 = 8

#: Whether the target's compiler confirms the reads `Options.wrap_outputs`'
#: `auto` takes ahead, where one is found (`Generator._check_outputs`).
OUTPUT_COMPILE_CHECK = True

#: Bytes of spill stores the build taking the reads ahead may have beyond the
#: build without them, by the compiler's account, for the reads to stay
#: (`Generator._check_outputs`).  From J-wrap16 on GH200 (Vista 1205720, CUDA
#: 13.3): every take that added at most 32 bytes ran faster -- SeisSol's o5
#: F64 `neighboringFlux[8]` and `[12]` 12 -> 44 bytes 0.97 to 0.99, o6 F64
#: `nodalFlux` 0 -> 12 bytes 0.97 -- and every one that added 392 or more ran
#: 1.23x to 1.90x (o5 F64 `neighboringFlux[3]` and `[4]`, o8 F32
#: `nodalFlux`); CUDA 12.4's builds of the same kernels and of the census's
#: add at most 32 bytes, or 420 to 920.  J-wrap16b (Vista 1207080): every
#: take it refused for spill ran 1.61x to 2.34x.
OUTPUT_SPILL_SLACK = 64

#: Whether the build taking the reads ahead has to keep the blocks an SM the
#: build without them has (`Generator._check_outputs`), where it would hold
#: fewer than `OUTPUT_WARPS_FLOOR` warps an SM with them: the static price's
#: own premise -- the read is free only where no block is left to lose --
#: where its estimate put the body at the lowest step and ptxas did not
#: (SeisSol's `dirichletFlux`, estimated at two blocks of 128 threads,
#: compiles to three to five).
OUTPUT_KEEP_BLOCKS = True

#: Warps an SM at which a block the reads ahead cost is no loss any more
#: (`OUTPUT_KEEP_BLOCKS`): 16, four blocks of 128 threads.  J-wrap16b timed
#: every take of SeisSol's CUDA builds the check without a floor refused for a
#: block (Vista 1207080, Horizon 133129): at 4 -> 3 and 3 -> 2 blocks they ran
#: 1.03x to 1.15x on GH200 (17 of 21; 4 as fast) and 1.04x on GB200 where
#: they lost (the rest within the spread); at 5 -> 4 -- `dirichletFlux` at
#: order 8 in F32, 16 warps left -- 0.990x to 0.998x on GH200 and 0.925x to
#: 0.933x on GB200.
OUTPUT_WARPS_FLOOR = 16


def output_price(context, lanes: Optional[int] = None,
                 block_threads: Optional[int] = None):
  """What `Options.wrap_outputs`' `auto` holds the read of an accumulated
  output to, or None where nothing prices it: given a finished body and the
  bytes a lane of the image the wrap took ahead, the reason against it, or
  None (`_paid_outputs`).

  The read goes a trip ahead with its register image, which then lives from
  the tail through the next element's peak to its add: the body's peak plus
  the image, a value the model does not count, since it carries no value
  across the back edge.  The model's registers (`PTXAS_NEED`) are 29 off on
  average, too far to tell on which side of a step a body lands, so the
  read stays ahead only where no step is left to lose: the finished body is
  estimated at the lowest occupancy its blocks of `block_threads` can have
  (as many blocks an SM as at the 255 registers a thread has), and stays
  within the register file with the image.  Judged on the finished body,
  as the figure was fitted, and not on the one the wrap sees: what the
  passes behind it keep in registers raises the peak (SeisSol's order-8
  F32 `neighboringFlux[0]`: 162 registers by the estimate there, 198 as
  emitted).  NVIDIA only: the estimate is ptxas's.  `lanes` is how many
  lanes a multiplication spans, as the body's pressure is counted
  (`body_pressure`).

  SeisSol's elastic kernels, as estimated: `neighboringFlux[0]` at order 8
  in single precision (198 registers, 228 with the image) and at orders 5
  and 6 in double (200, 230) keep it; orders 4 to 7 in single and 4 in
  double are three or four blocks of 128 threads an SM by the estimate, and
  orders 7 and 8 in double past the file with the image (260 -> 305, 320 ->
  380).
  """
  hw = context.target.hw
  if str(hw.vendor).lower() != 'nvidia' or _explicit_simd(context):
    return None
  file = getattr(hw, 'max_reg_per_thread', None)
  per_block = getattr(hw, 'max_reg_per_block', None)
  if not (file and per_block and block_threads):
    return None
  a, b = PTXAS_NEED
  ceiling = file // 4

  def blocks(registers: float) -> int:
    held = min(int(-(-registers // 1)), ceiling)
    # Registers are allocated a thread in eights.
    held = -(-held // 8) * 8
    return per_block // max(1, held * block_threads)

  def price(body, image: int) -> Optional[str]:
    peak, _ = body_pressure(context, body, False, lanes)
    before = a + b * peak / 4
    after = a + b * (peak + image) / 4
    if blocks(before) > blocks(ceiling):
      return (f'estimated at {before:.0f} registers the body keeps '
              f'{blocks(before)} blocks an SM, and {image} B more could '
              f'cost one')
    if after > ceiling:
      return (f'held through the body its {image} B take the estimate to '
              f'{after:.0f} registers, past the {ceiling} a thread has')
    return None
  return price


class _OutputImages:
  """The images of the accumulated outputs' reads the wrap may take ahead
  under `Options.wrap_outputs`' `auto`, in bytes a lane.  The pass asks it
  of every exposed one it could move: probing, the read is held back and
  its image recorded, so that the build is the one without the option; the
  finished body is then priced with the largest, and only where it pays is
  the body built again, taking them (`_paid_outputs`)."""

  #: Why a probed read stays in its element, in the probing build's report.
  PROBED = 'held back while the finished body is priced'

  def __init__(self, take: bool = False):
    self.take = take
    self.images: List[int] = []

  def __call__(self, body, image: int) -> Optional[str]:
    self.images.append(image)
    return None if self.take else self.PROBED


def _paid_outputs(context, attempt, finish, lanes: Optional[int] = None,
                  block_threads: Optional[int] = None, metrics=None):
  """`finish`, the build that probes the accumulated outputs' reads
  `Options.wrap_outputs`' `auto` could take ahead and takes none -- the
  build without the option, byte for byte -- and where its finished body
  pays for the largest of their images (`output_price`), the body built
  once more, taking them: `attempt()` again, finished with the reads
  ahead.  Where it does not pay, the probing build stands, with the reason
  in the wrap's report; in `metrics` a report is the kept build's alone, and
  a body that took its reads is counted (`BuildMetrics.outputs_taken`), for
  the target's compiler to confirm them (`Generator._check_outputs`)."""
  def run(builder, body):
    recorded = getattr(metrics, 'wrap_report', None) if metrics else None
    mark = len(recorded) if recorded is not None else 0
    out = finish(builder, body)
    probed = getattr(context, 'output_images', None)
    context.output_images = None
    if probed is None or not probed.images:
      return out
    price = output_price(context, lanes, block_threads)
    why = (price(out, max(probed.images)) if price is not None
           else 'nothing prices its image here')
    if why is not None:
      if metrics is not None and metrics.wrap_report is not None:
        metrics.wrap_report.append(f'- outputs: {why}')
      return out
    if metrics is not None and metrics.wrap_report is not None:
      del metrics.wrap_report[mark:]
    context.outputs_take = True
    try:
      again, rebuilt = attempt()
      taken = finish(again, rebuilt)
    finally:
      context.outputs_take = False
      context.output_images = None
    if metrics is not None:
      # For the compiler to confirm, where one is found
      # (`Generator._check_outputs`).
      metrics.record_outputs_taken()
    return taken
  return run


def shared_spill_bytes(context, lanes: Optional[int] = None) -> int:
  """Bytes of shared memory a multiplication may spill values to
  (`budget.spill_shared`) without lowering how many the target keeps
  resident: the shared memory one core has over the multiplications that
  share it at the register file the budget assumes.

  * Intel under SPMD: a sub-group is one hardware thread, and an Xe-core
    keeps 64 (128 registers) or 32 (256) of them in its 128 KB
    (`XE_THREADS`): 2 KB a sub-group, 4 KB with 256 -- a multiplication
    its lanes' share of it;
  * NVIDIA: a multiplication's lanes' share of what the warps an SM keeps
    at 255 registers a thread (`NVIDIA_WARPS_AT_255`) have of its shared
    memory;
  * elsewhere nothing yet: AMD's LDS against the accumulation registers is a
    question of its own (`register_shared` sets it).
  """
  target = context.target
  hw = target.hw
  vendor = str(hw.vendor).lower()
  total = getattr(hw, 'local_mem_size_per_sm', 0) or 0
  if vendor == 'intel':
    grf = str(context.get_user_options().sycl_grf).strip()
    registers = 256 if grf in ('256', 'auto') else 128
    width = target.sub_group_width(lanes or 0) or hw.vec_unit_length
    return total // XE_THREADS[registers] * int(lanes or width) // width
  if vendor == 'nvidia':
    warp = hw.vec_unit_length
    return total * int(lanes or warp) // (warp * NVIDIA_WARPS_AT_255)
  return 0


def registers_needed(context, body, num_threads: Optional[int] = None
                     ) -> float:
  """The registers a lane ptxas is expected to need for `body` to spill
  nothing: `PTXAS_NEED` over what the body holds live at its peak, counted in
  its own order (`body_pressure`)."""
  total, _ = body_pressure(context, body, False, num_threads)
  return PTXAS_NEED[0] + PTXAS_NEED[1] * total / 4


def _pin_every(context, body, num_threads, need: Optional[float] = None,
               grouped: bool = False) -> int:
  """Every how many loads the emitter fences the body (`Options.pin_loads`),
  0 for none.  `need`, where given, is the body's `registers_needed`;
  `grouped` says whether the body serves a group of elements
  (`Options.multi_element`).

  Where the target has a fence (`Lexic.pin_fence`): on CUDA `__syncwarp()`,
  and only for multiplications over whole warps -- one narrower shares its
  warp with others whose batch loop can end a trip earlier, and a full-mask
  `__syncwarp` there waits for lanes that never come; on AMD a scheduling
  barrier, which is no rendezvous and goes anywhere.

  `'auto'` fences every `PIN_EVERY` loads where a grouped body, counted in its
  own order, needs by `PTXAS_NEED` more than the register file less
  `PIN_MARGIN` -- where ptxas would spill it.  Its walks read an element's
  operands anew for each step on purpose, which ptxas makes one read of
  without a fence: of 152 kernels of SeisSol's on a GB200, 66 change without
  any and take 1.17 times as long in the geometric mean (`localFluxAll` at
  orders 6 to 8 up to 3.7 times); with one ahead of every such read they take
  as long as with these.  A body for one element is written in its own order
  instead (`_names_values`), and elsewhere the pin is asked for by number.
  """
  # A build written again with a pin of the tuner's (`Generator.emitted_with_pin`).
  forced = getattr(context, 'forced_pin', None)
  pin = (forced if forced is not None
         else getattr(context.get_user_options(), 'pin_loads', 0))
  if not pin:
    return 0
  target = context.target
  fence = target.lexic.pin_fence()
  if fence is None or _explicit_simd(context):
    return 0
  wave = max(1, getattr(target.hw, 'vec_unit_length', 32))
  if fence[1] and (not num_threads or num_threads % wave):
    return 0
  if pin != 'auto':
    return int(pin)
  if str(target.hw.vendor).lower() != 'nvidia':
    # The estimate is calibrated against ptxas (`PTXAS_NEED`); elsewhere the
    # pin is what a build asks for by number.
    return 0
  if not grouped:
    return 0
  budget = getattr(target.hw, 'max_reg_per_thread', None)
  if budget is None:
    return 0
  if need is None:
    need = registers_needed(context, body, num_threads)
  return PIN_EVERY if need > budget / 4 - PIN_MARGIN else 0


#: How close to the register file the estimate may come before
#: `inline_pir_values='auto'` names every value, in registers.
NAMES_MARGIN = 15


def _names_values(context, body, num_threads, need: Optional[float] = None,
                  grouped: bool = False) -> bool:
  """Whether the emitter names every value of `body` where the body produces
  it, under `Options.inline_pir_values='auto'`.  `need`, where given, is the
  body's `registers_needed`; `grouped` as `_pin_every` takes it.

  A value written into its one reader takes the loads it reads along, and a
  chain of sums becomes one expression at its last use, behind all the loads
  of all its products.  nvcc's front end leaves loads and arithmetic in the
  order of the text, and what ptxas then has to hold is every operand of the
  chain at once -- not what `pir.pressure` counts, which is the body in its
  own order.  Named, the text is that order.

  So where the body needs, in its own order, all but `NAMES_MARGIN` registers
  of the file, its values are named; anywhere else the loads up front cost
  nothing but registers nobody wants, and hide their latency.  Of 270 kernels
  of SeisSol's and sam(oa)^2's on a GB200, 88 are written differently for it
  than with a fence every `PIN_EVERY` loads past the file less `PIN_MARGIN`:
  0.95 times as long in the geometric mean, 46 of them faster by more than
  2 % and 10 slower, the worst the viscoelastic order-6 derivative in double
  (1.21 from 8192 elements on, 0.89 below).

  A grouped body keeps those fences, and they its order.
  """
  if grouped or getattr(context.get_user_options(), 'inline_pir_values',
                        True) != 'auto':
    return False
  hw = context.target.hw
  budget = getattr(hw, 'max_reg_per_thread', None)
  if str(hw.vendor).lower() != 'nvidia' or budget is None:
    # The estimate is calibrated against ptxas (`PTXAS_NEED`).
    return False
  if need is None:
    need = registers_needed(context, body, num_threads)
  return need >= budget / 4 - NAMES_MARGIN


def _refused_anyway(context, body, lanes: Optional[int] = None) -> bool:
  """Whether the kernel `body` belongs to is refused for its registers
  (`Context.refused_past`) whatever a build of the body again would save,
  which `Context.cut_short` then says: where its register arrays alone need
  more by the estimate (`PTXAS_NEED`).

  A build again (`_ell_tables_if_over_budget`, `_reread_if_over_budget`)
  reads where they are used the numbers this one holds, and computes what
  this one does, in the same arrays.  Of the bodies of SeisSol's nodal branch
  on sm_100, 50 are built again, on 32 lanes or on eight: none holds less in
  its arrays at their peak than the first build of it, and none needs fewer
  registers in all than those arrays do.  On eight lanes three need more than
  `narrow.NEED` for them, among them elastic order-8 `faceCorrectors` in
  single precision, 477, whose every build takes 10 s."""
  limit = getattr(context, 'refused_past', None)
  if (limit is None or _explicit_simd(context)
      or registers_needed(context, body, lanes) <= limit):
    return False
  held: List[int] = []
  pir.pressure(body, in_bytes=True, explicit_simd=False, arrays=held)
  if PTXAS_NEED[0] + PTXAS_NEED[1] * held[0] / 4 <= limit:
    return False
  context.cut_short = True
  return True


def _fused_if_over_budget(context, attempt, finish,
                          lanes: Optional[int] = None,
                          operations: Optional[_LatestBuild] = None):
  """`attempt()`, finished, and once more with fused broadcasts if the first
  one does not fit.

  A materialized broadcast -- one DPP move whose result several plain FMAs
  read, the arrangement VOPD and packed math want -- keeps every moved value
  in a register of its own until the last product has read it.  Where that
  fits it lets the FMAs pair; where it does not, the compiler spills: local_flux
  at 16 lanes on gfx1150 went to 5.6 KB of scratch and ran 46 times slower,
  and the fused form, one `v_fmac_f32_dpp` per product, ran 8 % *faster* than
  the default.  `select_broadcast_form` cannot see the body it is part of, so
  the question is asked of the body instead: built, measured, and built again
  with the broadcast fused if a materialized one took it over the budget.

  `finish(builder, body)` is what the caller does to a built body before
  emitting it -- the pipeline -- and the measurement is taken of its result:
  that is the body emitted where it fits, so nothing is finished twice.

  Not under an explicit vector, where `pir.pressure` still counts arrays whole
  and so would push every body back; and nothing happens where the target
  states no budget or no broadcast was materialized.

  Where the body is a section's, whose operations join it one by one
  (`operations`, what its latest build says of them), a build that reads
  their operands again comes first (`_reread_if_over_budget`); `lanes` is how
  many lanes a multiplication spans.  Ahead of both, a build that reads the
  gathered products' tables where used, where the body spills with them
  held (`_ell_tables_if_over_budget`).  And none of them where the kernel is
  not taken, whatever they would save (`_refused_anyway`).
  """
  context.materialized_broadcast = False
  reread = getattr(context, 'reread_per_operation', False)
  where_used = getattr(context, 'ell_tables_where_used', False)
  context.held_ell_tables = False
  try:
    builder, body = attempt()
    body = finish(builder, body)
    if _refused_anyway(context, body, lanes):
      return builder, body
    builder, body = _ell_tables_if_over_budget(context, attempt, finish,
                                               builder, body, lanes)
    if operations is not None:
      builder, body = _reread_if_over_budget(context, attempt, finish,
                                             builder, body, lanes,
                                             operations)
    if not getattr(context, 'materialized_broadcast', False):
      return builder, body
    simd = _explicit_simd(context)
    budget = getattr(context.target.hw, 'max_reg_per_thread', None)
    if simd or budget is None:
      return builder, body
    used = pir.pressure(body, in_bytes=True, explicit_simd=simd)
    if used <= FIT_FRACTION * budget:
      return builder, body
    # The moved values are what went over.
    context.force_fused_broadcast = True
    builder, body = attempt()
    return builder, finish(builder, body)
  finally:
    context.force_fused_broadcast = False
    context.materialized_broadcast = False
    context.reread_per_operation = reread
    context.ell_tables_where_used = where_used
    context.held_ell_tables = False


class RegisterBudgetWarning(UserWarning):
  """A body needs more register file per thread than the target provides."""


def _as_tuple(x) -> Tuple:
  if x is None:
    return ()
  if isinstance(x, (list, tuple, set, frozenset)):
    return tuple(v for v in x if v is not None)
  return (x,)


def reached_apart(asked: Optional[Uniformity], region: Uniformity) -> bool:
  """Whether threads that have to execute an instruction in step (`asked`,
  its `convergence_scope`) may reach it apart in a region they enter together
  only as far as `region` (`uniform_scope`).

  One comparison for the two that make it: the plan of a product, which
  leaves out what its region does not allow (`confine`), and `verify`, which
  refuses what still stands there.
  """
  return asked is not None and asked > region


class AbstractInstruction(ABC):
  def __init__(self, context: Context):
    if not isinstance(context, Context):
      raise RuntimeError(f'received wrong type, expected Context, given {type(context)}')

    self._context = context
    self._fp_as_str = context.fp_as_str()
    self._is_ready = False

  # ----------------------------------------------------------------- #
  # Data-flow interface
  #
  # These three methods are the single interface, so that no pass has to
  # discriminate on ``isinstance`` against a concrete class and then reach
  # for whichever of ``get_dest`` / ``get_src`` / ``get_operands`` /
  # ``._dest`` / ``._src`` that class happens to expose.  The defaults
  # below adapt those accessors, so a subclass that has them needs nothing
  # more.
  #
  # Contract: a subclass that cannot describe itself must *not* look
  # pure.  The default ``accesses()`` returns an UNKNOWN-space access in
  # that case, so a pass that reorders on the basis of accesses stays
  # conservative rather than silently gaining permission.
  # ----------------------------------------------------------------- #

  def defs(self) -> Tuple:
    """Symbols written by this instruction."""
    get_dest = getattr(self, 'get_dest', None)
    if callable(get_dest):
      return _as_tuple(get_dest())
    return _as_tuple(getattr(self, '_dest', None))

  def partial_defs(self) -> Tuple:
    """Symbols among `defs()` that this instruction writes only in part.

    A write that covers part of a buffer defines it without ending what was
    there before: the rest still holds what an earlier write put in, and a
    later read may want both.  Liveness is the one analysis that has to tell
    the two apart -- it kills a symbol at its definition, and killing a buffer
    at its second slice makes the first slice dead in between, so the region
    allocator hands that stretch to another buffer.  Everything else keeps
    treating a partial write as a write, which it is.
    """
    return ()

  def uses(self) -> Tuple:
    """Symbols read by this instruction."""
    out = []
    get_operands = getattr(self, 'get_operands', None)
    if callable(get_operands):
      out += list(_as_tuple(get_operands()))
    get_src = getattr(self, 'get_src', None)
    if callable(get_src):
      out += list(_as_tuple(get_src()))
    elif not out:
      out += list(_as_tuple(getattr(self, '_src', None)))
    # de-duplicate, keep order
    seen, uniq = set(), []
    for sym in out:
      if id(sym) not in seen:
        seen.add(id(sym))
        uniq.append(sym)
    return tuple(uniq)

  def describes_dataflow(self) -> bool:
    """Whether ``defs()``/``uses()`` are trustworthy for this instruction."""
    return bool(self.defs() or self.uses())

  def barrier_scope(self) -> Optional[Uniformity]:
    """Who has to arrive here, or `None` where this is not a barrier.

    `None` rather than a rung of its own: the ladder is ordered by "the same
    across more threads", and "not a barrier" is not a point on it.  A rung
    would compare against the others and every comparison would then have to
    exclude it by hand.
    """
    return None

  def convergence_scope(self) -> Optional[Uniformity]:
    """How far threads have to execute this in step, or `None`.

    Not a barrier -- nothing waits here and no memory is ordered -- but the
    same demand on the region: a wave-collective instruction (a matrix
    fragment product) is issued by every lane of the wave together, so where a
    wave holds several multiplications, all of them have to reach it the same
    number of times.  Separate from `barrier_scope` because passes read that
    one as "shared memory is ordered here", which this does not promise.
    """
    return None

  def confine(self, scope: Uniformity) -> None:
    """Told by a region around this instruction, before anything about it is
    planned: only the threads of `scope` enter it together.

    The question `convergence_scope` answers, the other way around.  An
    instruction with more than one way to do its work leaves out those whose
    threads could then reach it apart (`reached_apart`), which `verify` would
    refuse where they stand.  A guard says so of its body
    (`GuardedRegion`): each multiplication decides for itself.  A batch loop
    does not: it runs a wave in step where its body asks for that, and so
    asks its body first.
    """
    for region in self.regions():
      for instr in region:
        instr.confine(scope)

  def regions(self) -> Tuple[Tuple['AbstractInstruction', ...], ...]:
    """Nested instruction streams, e.g. a loop body.

    Empty for everything except control constructs.  Passes and verify walk
    these, so an instruction that carries a region must report it or its body
    becomes invisible.
    """
    return ()

  def replace_region(self, index: int,
                     instrs: List['AbstractInstruction']) -> None:
    """Swap out one region's body.

    Needed by per-region passes: the manager rewrites a body and hands the
    result back.  Anything that reports a region must accept a replacement,
    otherwise a pass can read it but not transform it.
    """
    raise InternalError(
        f'{type(self).__name__} reports a region but cannot replace it')

  def uniform_scope(self) -> Uniformity:
    """The strongest barrier that may legally appear inside this instruction's
    regions.

    ``GRID`` means no restriction.  A loop whose trip count differs between
    blocks returns ``BLOCK``: a grid barrier in its body would deadlock, since
    blocks with fewer iterations exit without arriving.
    """
    return Uniformity.GRID

  def accesses(self) -> Tuple[Access, ...]:
    """Localized memory effects, in ``pir``'s vocabulary."""
    if not self.describes_dataflow():
      # opaque: conflicts with everything
      return (Access(Effect.READ | Effect.WRITE, MemSpace.UNKNOWN, None),)
    out = []
    for sym in self.uses():
      space = MemSpace.from_symbol_type(getattr(sym, 'stype', None))
      if space is not MemSpace.NONE:
        out.append(Access(Effect.READ, space, sym))
    for sym in self.defs():
      space = MemSpace.from_symbol_type(getattr(sym, 'stype', None))
      if space is not MemSpace.NONE:
        out.append(Access(Effect.WRITE, space, sym))
    return tuple(out)

  def effect(self) -> Effect:
    eff = Effect.NONE
    for acc in self.accesses():
      eff |= acc.kind
      if acc.space is MemSpace.UNKNOWN:
        eff |= Effect.UNKNOWN
    if self.barrier_scope() is not None:
      eff |= Effect.BARRIER
    return eff

  def gen_code(self, writer: Writer) -> None:
    """Route this instruction's body through the pseudo-IR.

    Concrete, not abstract: `gen_ir` is the single hook an instruction
    overrides, and routing is the same for all of them.  `BatchLoop` does
    override this, because it drives child instructions that route
    themselves.
    """
    self.through_pir(writer, self.gen_ir)

  # ---- pseudo-IR routing ------------------------------------------------ #
  #
  # An instruction builds its body into an `IRBuilder` instead of writing text
  # straight into the `Writer`.  Because `IRBuilder` is call-compatible with
  # `Writer`, an instruction that writes text into it produces opaque `raw*`
  # nodes and comes out byte-identical to the direct path; one that overrides
  # `gen_ir` and uses the structured constructors gives the passes something
  # to work with.  What they cannot see is countable: the `raw*` nodes.
  #
  # Set False on a subclass to bypass the IR entirely -- useful for bisecting a
  # suspected emitter difference.
  _use_pir: bool = True

  def gen_ir(self, builder) -> None:
    """Build this instruction's body.  Overriding this is the only hook an
    instruction needs; `gen_code` routes it through the IR."""
    inner = getattr(self, 'gen_code_inner', None)
    if inner is not None:
      inner(builder)

  # One shared body may span several instructions.  While such a scope is
  # open, an instruction builds into it instead of opening its own builder,
  # which is what lets CSE see across instruction boundaries and lets a
  # `copy.async` and its `wait` --- issued by two different instructions ---
  # end up in the same body.
  _shared_body: List = []

  @classmethod
  @contextmanager
  def shared_body(cls, context, writer: Writer):
    """Open one PIR body that several instructions build into.

    A body opened here has no arena: shared memory is placed by the section's
    allocator (`pir.allocate`), so a shared buffer is allocated in a section
    body (`optimized_body`) and nowhere else.
    """
    builder = cls._body_builder(context, getattr(writer, 'alloc', None))
    cls._shared_body.append(builder)
    try:
      yield builder
    finally:
      cls._shared_body.pop()
    cls._emit_shared_body(context, writer, cls._optimize_shared_body(
        context, builder, builder.finish()))

  @classmethod
  def build_shared_body(cls, context, writer, fill) -> None:
    """`shared_body` for a caller that states its contents as `fill(builder)`.

    The one thing a `with` block cannot do is run twice, and that is what this
    is for: a body that chose a materialized broadcast and came out over the
    register budget is built again with the broadcast fused into its FMAs
    (`_fused_if_over_budget`).  Everything after the build is the same as for
    the context manager.
    """
    cls._emit_shared_body(context, writer, cls.optimized_body(
        context, getattr(writer, 'alloc', None), fill))

  @classmethod
  def optimized_body(cls, context, names, fill, arena=None, place=None,
                     barriers=None, metrics=None, shards=None, trips=None,
                     carry=None, apart=False, lanes=None, block_threads=None,
                     unsharded: Optional[List] = None):
    """`fill(builder)` as one body, through the pipeline, ready to emit.

    The half of `build_shared_body` that needs no writer: `names` is the
    allocator the values are named from, which has to be the one the body is
    emitted with, since a name is unique per file and not per body.  Built
    ahead of the writer, a body is a fact the generator can decide the launch
    from before anything is written.

    For a body that holds a whole section and so everything its shared
    memory and its barriers depend on: `arena` is the multiplication's arena,
    where a shared buffer that names no other one goes; `place` lays the
    buffers out (`pir.PlaceBuffers`) and `barriers` places the barriers
    (`pir.PlaceBarriers`), both behind everything that moves a statement.
    `metrics` takes what the passes report (`BuildMetrics.record_wrap`), and
    `shards` is what `pir.ShardLoads` takes besides the body, where the
    batch-constant operands are held in shared memory a shard at a time --
    with a `report` list, where it has one, that ends up holding what the
    pass reported for the body returned.  Where none are to be held,
    `unsharded` takes every body the build optimizes as that pass would have
    met it (`pir.KeepUnsharded`).  `trips` is what `trips.trip_shards`
    takes besides the body, where a counted loop's reads are copied into the
    multiplication's shared memory a shard a trip (`Options.trip_shards`).
    `carry` is what `carry.carry_trips` takes besides the body, where what
    the trips of a merged run hand each other through memory is kept in
    registers (`Options.carry_trips`), and what `atomics` takes, where an
    accumulation is added atomically (`Options.atomic_accumulation`), and
    `forward`, where a load reads what its own lane stored from where the
    store took it (`Options.forward_memory`).  `apart` says that the lanes
    of a multiplication never meet (`MultLayout.apart`): what they hand on is
    kept in registers or not at all.  `lanes` is how many lanes one
    multiplication spans, which the permutation of its windows is decided
    over (`_deciding_swizzles`), and `block_threads` how many threads a block
    has, which an accumulated output's read is priced by (`output_price`).
    """
    def attempt():
      builder = cls._body_builder(context, names, arena)
      cls._shared_body.append(builder)
      try:
        fill(builder)
      finally:
        cls._shared_body.pop()
      return builder, builder.finish()
    latest = _LatestBuild(context, names)
    _, body = _fused_if_over_budget(
        context, _deciding_swizzles(context, latest.begun(attempt), lanes),
        latest.ended(_paid_outputs(
            context, _deciding_swizzles(context, attempt, lanes),
            lambda builder, body: cls._optimize_shared_body(
                context, builder, body, place, barriers, metrics, shards,
                trips, carry, apart, lanes=lanes, block_threads=block_threads,
                handed_on=latest.handed_on, unsharded=unsharded),
            lanes, block_threads, metrics)),
        lanes=lanes, operations=latest)
    return body

  @staticmethod
  def _body_builder(context, names, arena=None):
    return pir.IRBuilder(fptype=context.fp_type, context=context,
                         alloc=names, arena=arena)

  @staticmethod
  def _optimize_shared_body(context, builder, body, place=None, barriers=None,
                            metrics=None, shards=None, trips=None, carry=None,
                            apart=False, lanes=None, block_threads=None,
                            handed_on: Optional[List] = None,
                            unsharded: Optional[List] = None):
    """A shared body through the pipeline, with the transfers issued ahead
    where that is asked for: within their statement list, and across the
    batch loop's back edge.

    Both go behind the cleanup and ahead of the allocator
    (`pir.standard_pipeline`), and the statements the second adds are built
    by a builder numbering its values from the one that built this body.
    `handed_on` takes the loads one operation of the body takes over from
    another (`pir.load_cse`), `unsharded` the body ahead of its shards.
    """
    options = context.get_user_options()
    move = wrap = prefetch = held = rows = None
    from tensorforge.common.options import carry_mode
    entry_carry = carry_mode(options.carry_element_index)
    from tensorforge.common.options import wrap_outputs_mode
    # An accumulated output's read under `auto`: probed -- held back where
    # exposed, its image recorded -- and taken in the build again where the
    # finished body pays for it (`_paid_outputs`).
    outputs = wrap_outputs_mode(options.wrap_outputs)
    price = None
    if (outputs == 'auto'
        and output_price(context, lanes, block_threads) is not None):
      price = _OutputImages(take=getattr(context, 'outputs_take', False))
    context.output_images = price
    report: list = []
    hints: list = []
    kept: list = []
    pipeline = pipelines(options.transfer_pipelines)
    if getattr(options, 'enable_move_loads', False):
      move = pir.MoveLoads(distance=options.move_distance, pipeline=pipeline,
                           cover=options.issue_cover)
    if getattr(options, 'enable_wrap_loads', False):
      wrap = pir.WrapLoads(builder.scratch, distance=options.move_distance,
                           stages=2 if options.enable_multibuffer else 1,
                           report=report, pipeline=pipeline,
                           early=options.wrap_early,
                           cover=options.issue_cover,
                           pointer_stage=options.pointer_stage,
                           trip_reads=options.trip_reads,
                           trip_shards=trips, carry=entry_carry,
                           outputs=outputs, price=price)
    if options.enable_prefetch or options.prefetch_data:
      from .memory import element_blocks
      # The next element's operands by 2D block prefetches where the element
      # blocks are on: through IGC's prefetch forms, refused, naming the
      # reason, where the ocloc on PATH does not resolve them.
      surfaces = bool(getattr(options, 'sycl_element_prefetch', False)
                      and options.prefetch_data
                      and element_blocks.asked(context)
                      and element_blocks.target_refusal(context) is None)
      if surfaces:
        element_blocks.cacheopts_refusal(context, 'sycl_element_prefetch')
      prefetch = pir.Prefetch(builder.scratch,
                              pointers=options.enable_prefetch,
                              data=options.prefetch_data,
                              level=options.prefetch_level,
                              line_bytes=context.target.prefetch_line_bytes(),
                              report=hints,
                              # The lanes of a multiplication take turns
                              # at the data hints (`prefetch.prefetch_hints`).
                              spread=int(lanes or 1),
                              # The next element's surfaces by 2D block
                              # prefetches (`Options.sycl_element_prefetch`).
                              surfaces=surfaces)
    if shards is not None:
      spec = dict(shards)
      kept = spec.pop('report', kept)
      # A body built again reports afresh.
      del kept[:]
      held = pir.ShardLoads(builder.scratch, spec, report=kept)
    elif unsharded is not None:
      held = pir.KeepUnsharded(unsharded)
    carried = None
    carries: list = []
    if carry is not None and options.carry_trips:
      carried = pir.CarryTrips(builder.scratch, report=carries, **carry)
    added = None
    if carry is not None and options.atomic_accumulation:
      target = context.target

      def supported(value) -> bool:
        t = value.type
        return target.native_atomic(None, t.base, getattr(t, 'length', None) or 1)
      added = pir.Atomics(supported, report=carries, **carry)
    forwarded = early = None
    if carry is not None and options.forward_memory:
      exchange = (context.target.exchange_reach(carry['threads'])
                  if options.forward_across else None)
      # The sub-group a SYCL kernel states, which `group_broadcast` reads a
      # lane of: knowing which, a load whose value only such reads take is
      # taken where the lanes they read agree (`demand.Demand`).
      stated = context.target
      sub_group = (stated.sub_group_width(carry['threads'])
                   if stated.pinned_sub_groups and not stated.explicit_simd
                   else None)
      forwarded = pir.Forward(builder.scratch, report=carries,
                              exchange=exchange, sub_group=sub_group,
                              unguard=options.register_unguard, **carry)
      # What the lanes store and load back -- a result handed to the
      # accumulation behind it, or to the next operation -- is read from its
      # registers before the carry asks what the trips hand each other, the
      # atomics what a store adds onto, and before the cover of a transfer
      # is counted (`pir.standard_pipeline`).  So is what they load again:
      # an operand every operation loads anew is the same location only
      # until the wrap makes the first load the next element's -- SeisSol's
      # `volume` at order 6 on MI300A loaded the element's numbers once a
      # product, 9 % slower in single precision.
      early = pir.Forward(builder.scratch, report=carries,
                          registers=False, fetches=True,
                          sub_group=sub_group, **carry)
    own = None
    # In a loop that each lane leaves for itself no barrier can stand: what
    # its trips hand on is kept whatever the option says.
    leaving = any(s.each_lane() for s in walk_stmts(body))
    if carry is not None and (options.keep_own or leaving):
      own = pir.KeepOwn(builder.scratch, report=carries,
                        leaving=not options.keep_own, apart=apart, **carry)
    if (options.wave_uniform_group_rows
        and context.target.reads_first_lane()):
      # A no-op on a body whose batch loop reads no group's rows so
      # (`BatchLoop._gen_grouped_ir`).
      rows = pir.GroupRows(builder.scratch, context.target.lexic.pick)
    arms = None
    if options.branch_arms and not _explicit_simd(context):
      # A thread of an explicit vector holds all the lanes: their conditions
      # are a mask, and no branch asks one.
      arms = pir.BranchArms(report=carries)
    numbers = None
    if options.short_literals:
      numbers = pir.ScaleSums(builder.scratch, context.target.holds_number,
                              report=carries)
    body = pir.optimize(body, explicit_simd=_explicit_simd(context),
                        convert_guards=options.convert_lane_guards,
                        register_blocks=options.register_blocks,
                        register_values=options.register_values,
                        register_spill=options.register_spill,
                        register_budget=(register_budget(context, lanes)
                                         if options.register_spill != 'off'
                                         else None),
                        folded_crosslane=context.target.folds_broadcast(),
                        predicated_values=_predicated_values(context),
                        pin_crosslane=_pin_crosslane(context),
                        scratch=builder.scratch,
                        unroll_fence=options.esimd_unroll_fence,
                        debug=options.ir_debug, move=move, wrap=wrap,
                        place=place, barriers=barriers, prefetch=prefetch,
                        shards=held, rows=rows, carry=carried,
                        atomics=added, forward=forwarded,
                        early_forward=early, own=own, arms=arms,
                        numbers=numbers, handed_on=handed_on,
                        picks=_picks(options, builder, carries),
                        where='shared body', lanes=lanes,
                        check=options.ir_verify)
    setprio = getattr(options, 'amd_setprio', '') or ''
    if setprio and context.target.backend == 'hip':
      # Behind every pass that moves a statement (`pir.priority`).
      body = pir.set_priority(body, setprio)
    if options.buffer_transfers and context.target.buffer_resources():
      # Behind every pass that moves, clones or redirects an access: the
      # resource an access names is then its base's (`pir.buffers`).
      buffered: list = []
      body = pir.buffer_transfers(body, builder.scratch, threads=lanes,
                                  wave=context.target.hw.vec_unit_length,
                                  report=buffered)
      if options.ir_debug:
        for line in buffered:
          print(line)
    if (getattr(options, 'amd_tensor_copies', False)
        and context.target.tensor_copies()):
      # Behind every pass that moves, clones or redirects a copy: the
      # descriptor a tensor copy names is made over what it names by then
      # (`pir.tensors`).
      described: list = []
      body = pir.tensor_descriptors(body, builder.scratch, report=described)
      if options.ir_debug:
        for line in described:
          print(line)
    if (_intel_spmd(context)
        and getattr(context.target, 'backend', '') == 'oneapi'):
      # Behind every pass that asks what the lane does to an index: its part
      # goes to the pointer (`pir.lane_bases`).
      placed: list = []
      takes = pir.element_accesses(body, pir.spmd_run_lanes(
          context.target, options, lanes))
      if _lane_bases_pay(context, body, lanes, takes):
        body = pir.lane_bases(body, builder.scratch, takes, placed)
      if options.ir_debug:
        for line in placed:
          print(line)
    if wrap is not None:
      if metrics is not None:
        metrics.record_wrap(report)
      if options.ir_debug:
        for line in report:
          print(f'wrap: {line}')
    if prefetch is not None and options.ir_debug:
      for line in hints:
        print(f'prefetch: {line}')
    if held is not None and options.ir_debug:
      for line in kept:
        print(f'shards: {line}')
    if options.ir_debug:
      for line in carries:
        print(line)
    return body

  @staticmethod
  def _emit_shared_body(context, writer, body, metrics=None,
                        num_threads=None, need=None, grouped=False,
                        whole=False):
    """Write `body`, counting into `metrics` (`common.metrics.BuildMetrics`)
    where it is given: what the emitter lays down, and the body's register
    footprint where the build asked for it.  `num_threads` is how many lanes
    a multiplication is spread over, `need` the body's `registers_needed`
    where the caller asked already, `grouped` whether the body serves a group
    of elements (`Options.multi_element`), `whole` whether it is a scope of
    its own in the text, whose names from around it are the answer
    (`pir.emit`)."""
    if context.get_user_options().ir_verify != 'off':
      # Behind the passes, and behind what follows them: the resources, the
      # descriptors, the bases of the lanes.
      pir.insist(body, 'shared body as emitted', num_threads)
    _check_register_budget(body, _explicit_simd(context), context,
                           'shared body')
    if metrics is not None and metrics.pressure:
      _record_pressure(metrics, context, body, _explicit_simd(context),
                       num_threads)
    context.pin_loads = _pin_every(context, body, num_threads, need, grouped)
    context.names_values = _names_values(context, body, num_threads, need,
                                         grouped)
    # The lanes of the multiplication, for what the emitter decides by them
    # (`Emitter._spmd_run_lanes`).
    context.mult_lanes = num_threads
    try:
      return pir.emit(body, writer, context, metrics, whole)
    finally:
      context.pin_loads = 0
      context.names_values = False
      context.mult_lanes = None

  def through_pir(self, writer: Writer, build) -> None:
    """Route ``build(sink)`` through the pseudo-IR into ``writer``.

    ``build`` takes the emission sink so that the same closure serves both
    paths; nothing about it knows which one it got.
    """
    if not self._use_pir:
      build(writer)
      return

    if self._shared_body:
      # Join the enclosing body.  Where this instruction defines a buffer
      # whole, it says so ahead of its first write (`_kills`): the buffer
      # holds nothing anybody wants up to there.  A window this instruction
      # declares itself has no value yet, and its `alloc` says the same.
      builder = self._shared_body[-1]
      for sym in getattr(self, '_kills', ()):
        buf = sym.pir_buffer(builder)
        if buf is not None:
          builder.mark('defines', buf)
      # Where the body is built again for its registers, what this
      # instruction loads is its own (`_reread_if_over_budget`).
      builder.begin_operation()
      build(builder)
      return

    simd = _explicit_simd(self._context)
    options = self._context.get_user_options()
    debug = options.ir_debug
    convert = options.convert_lane_guards
    def attempt():
      builder = pir.IRBuilder(fptype=self._context.fp_type,
                              context=self._context,
                              alloc=getattr(writer, 'alloc', None))
      build(builder)
      return builder, builder.finish()
    _, body = _fused_if_over_budget(
        self._context, _deciding_swizzles(self._context, attempt),
        lambda builder, body: pir.optimize(
            body, explicit_simd=simd, convert_guards=convert,
            register_blocks=options.register_blocks,
            register_values=options.register_values,
            register_spill=options.register_spill,
            register_budget=(register_budget(self._context)
                             if options.register_spill != 'off' else None),
            folded_crosslane=self._context.target.folds_broadcast(),
            predicated_values=_predicated_values(self._context),
            pin_crosslane=_pin_crosslane(self._context),
            scratch=builder.scratch,
            unroll_fence=options.esimd_unroll_fence, debug=debug,
            picks=_picks(options, builder),
            where=type(self).__name__, check=options.ir_verify))

    if options.ir_verify != 'off':
      pir.insist(body, f'{type(self).__name__} as emitted')
    self._check_register_budget(body, simd)
    if self._context.get_user_options().ir_stats:
      print(f'{type(self).__name__}: {sum(1 for _ in pir.walk(body))} nodes, '
            f'register pressure {pir.pressure(body)} values, '
            f'{pir.pressure(body, in_bytes=True, explicit_simd=simd)} B '
            f'({"per work-item" if simd else "per lane"})')
    pir.emit(body, writer, self._context)

  def _check_register_budget(self, body, simd: bool) -> None:
    """See the module-level `_check_register_budget`."""
    _check_register_budget(body, simd, self._context, type(self).__name__)

  def get_headers(self) -> List[str]:
    """The headers that the text needs beside the target's own: what is under
    a guard or in a loop may be what needs one."""
    return [header for region in self.regions() for instr in region
            for header in instr.get_headers()]

  def is_ready(self) -> bool:
    return self._is_ready

  @abstractmethod
  def __str__(self) -> str:
    pass

  def set_threadconfig_pre(self, num_threads, mults):
    pass

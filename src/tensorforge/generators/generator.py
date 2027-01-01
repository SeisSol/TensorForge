# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union, Type
import copy
import dataclasses
import functools
import gc
import hashlib
import re
from tensorforge.analysis import rotation
from tensorforge.plan.descriptions import (
    BatchReductionDescr, CallPart, ElementwiseDescr, MultilinearDescr, OneCall,
    OperationDescription, ReductionDescr, RegionDescription, RepeatDescr,
    called_once)
from tensorforge.backend.symbol import SymbolView
from tensorforge.generators.rolling import ForDescr, roll
from tensorforge.common.context import Context
from tensorforge.common.metrics import BuildMetrics
from tensorforge.common.matrix.keys import STORAGE_FIELDS
from tensorforge.common.matrix.packing import (FIT_LEVELS, fit_kinds,
                                               pack as pack_operand)
from tensorforge.common.basic_types import (Addressing, DataFlowDirection,
                                            Datatype, FlagMode,
                                            GeneralLexicon, Residence)
from tensorforge.common.helper import (get_extra_offset_name, get_slot_name,
                                       get_stride_name)
from tensorforge.generators.kernel_params import KernelParam
from tensorforge.backend.data_types import ShrMemObject
from tensorforge.backend import pir
from tensorforge.backend.opt.inspect import format_diagnostics, verify
from tensorforge.backend.scopes import Scopes
from tensorforge.backend.section_plan import SectionPlan
from tensorforge.generators import lanes as lane_config
from tensorforge.generators import tuning
from tensorforge.generators.lanes import LaneConfig
from tensorforge.generators.legalize import legalize
from tensorforge.generators import ceiling
from tensorforge.plan import element_group, stacking
from tensorforge.plan.tables import COPY_ALIGN, module_table_name
from tensorforge.generators import narrow
from tensorforge.generators import pvc_table
from tensorforge.generators import scratch
from tensorforge.backend.temporaries import Temporaries
from tensorforge.backend.symbol import DataView, Symbol, SymbolType, passed_by_value
from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction, lane_bases_in_part)
from tensorforge.backend.instructions.builders.loader_builder import GlobalLoaderBuilder
from tensorforge.backend.instructions.builders.multilinear_builder import MultilinearBuilder
from tensorforge.backend.instructions.builders.pointwise_builders import (
    BatchReductionBuilder, CallBuilder, ElementwiseBuilder, ReductionBuilder,
    ScalarBuilder, ZeroBuilder, zeros_over)
from tensorforge.backend.instructions.builders.ptr_manip_builder import GetElementPtrBuilder
from tensorforge.backend.instructions.builders.allocator_builder import ShrMemAllocBuilder
from tensorforge.backend.instructions.control.conditional import (
    GuardedRegion, ReadConditions)
from tensorforge.backend.instructions.control.repeat import RepeatedRegion
from tensorforge.backend.instructions.sync_block import SyncThreads, SyncBlock, SyncGrid
from tensorforge.backend.instructions.batch_loop import BatchLoop, LoopMode, Trip
from tensorforge.backend.writer import Block, VarAlloc, Writer
from tensorforge.common.exceptions import GenerationError, InternalError
from contextlib import contextmanager

#: The kernel-side names for a multiplication that spans waves
#: (`Generator._lane_mapping`).  Declared inside each section's scope, so they
#: may repeat between sections; bound as the lexic's spelling of the lane and
#: the multiplication, so that everything which asks for either -- addressing,
#: guards, barriers, the batch traversal -- reads the derived value.
UNIT_NAME = 'tfUnit'
MULT_NAME = 'tfMult'
LANE_NAME = 'tfLane'
from tensorforge.common.target import EXPERIMENTAL_BACKENDS, sm_of
from tensorforge.common.threads import MultLayout, mults_per_group
from tensorforge.generators.identity import registry
from tensorforge.generators.launch import (LaunchConfig, SectionLaunch,
                                           launch_info_initializer,
                                           launch_types)
from tensorforge.generators.tails import closing

from tensorforge.version import get_version

class LanesMeet(GenerationError):
  """Lanes that were to hand each other nothing (`lanes.a_lane_a_point`)
  would have to wait for each other."""


class AbstractThreadBlockPolicy:
  def __init__(self, context: Context, global_mem: int, mem_per_mult: int, num_threads: int):
    self._context: Context = context
    self._mem_per_mult: int = mem_per_mult
    self._global_mem: int = global_mem
    self._num_threads: int = num_threads
    #: Whether the section this sizes a block for contains a barrier at all.
    self._has_barrier: bool = False
    #: The multiplications a block barrier has to meet, where the section
    #: states it rather than the lane layout implying it (`stage_members`).
    self._barrier_group = None
    #: Whether the block holds a copy of operator data its multiplications
    #: share, whatever `global_mem` says (`set_stages`).
    self._stages: bool = False
    #: Whether the lanes of a multiplication never meet, wherever the waves
    #: end (`set_apart`).
    self._apart: bool = False

    hw = self._context.target.hw
    self._max_blocks = hw.max_block_per_sm
    self._max_allowed_mem = hw.max_local_mem_size_per_block
    self._max_threads = hw.max_threads_per_block

  def get_num_mults_per_block(self):
    pass

  def _barrier_cap(self):
    """How many multiplications a block may hold and still separate them.

    The cap is about a barrier, so it is asked only of a section that has one
    -- `set_has_barrier`.  A section whose multiplications never rendezvous is
    packed by memory and threads alone, which is most of the register-resident
    paths.

    Where there is a barrier, the block is sized so that the strongest barrier
    the target can spell is exactly the set that has to meet.  A target with a
    sub-block rendezvous can separate one multiplication from the next, as
    many of them as it has rendezvous for (`Target.separable_mults`); without
    one, the smallest separable set is the group of multiplications that fills
    a whole number of waves, and the block is sized to hold one of those.

    `None` is no cap, which is different from a cap of one.
    """
    if not self._has_barrier or self._apart:
      return None
    if self._barrier_group:
      return self._barrier_group
    target = self._context.target
    wave = target.hw.vec_unit_length
    if self._num_threads == wave:
      return None
    if target.sync_mult(self._num_threads):
      return target.separable_mults(self._num_threads)
    return mults_per_group(self._num_threads, wave)

  def set_has_barrier(self, has_barrier: bool) -> None:
    self._has_barrier = bool(has_barrier)

  def set_barrier_group(self, group) -> None:
    self._barrier_group = group

  def set_apart(self) -> None:
    """Size the block for multiplications whose lanes never meet
    (`lanes.a_lane_a_point`): what counts is how full its waves are."""
    self._apart = True

  def _filling(self) -> int:
    """The multiplications of a block that leave no more than one lane in 32
    of its waves without a thread: the most of `lane_config.APART_WAVES`
    waves where such blocks are small (`lane_config.in_small_blocks`), the
    fewest of two waves at least elsewhere.  Where there are none, those that
    leave the fewest.  For a small batch the launcher takes less of a block
    (`Generator._block_at_launch`)."""
    target = self._context.target
    wave = target.hw.vec_unit_length
    small = lane_config.in_small_blocks(target)
    threads = (min(self._max_threads, lane_config.APART_WAVES * wave)
               if small else self._max_threads)

    def idle(mults):
      taken = mults * self._num_threads
      return 1 - taken / (-(-taken // wave) * wave)
    blocks = range(1, max(1, threads // self._num_threads) + 1)
    full = [mults for mults in blocks
            if mults * self._num_threads >= 2 * wave
            and idle(mults) <= 1 / 32]
    if not full:
      return min(blocks, key=idle)
    return full[-1 if small else 0]

  def set_stages(self) -> None:
    """Size the block as one that holds a copy of operator data, before
    the copy is part of `global_mem`: the block the shards of a section are
    budgeted for (`Generator._shard_budget`)."""
    self._stages = True


def _explicit_simd_lowering(context) -> bool:
  """Whether this context lowers to an explicit vector."""
  return context.target.explicit_simd


#: What a build decides about how an operand is stored, and what the host
#: reads to lay it out: the order and its siblings on `Tensor`.  The builds of
#: one list share its tensors, so a build taken over states them again
#: (`Generator._restore_storage`).
_STORAGE_FIELDS = STORAGE_FIELDS


def _store_as(stored: Dict[int, tuple]) -> None:
  """Put each tensor's `_STORAGE_FIELDS` back as `stored` holds them
  (`Generator._stored_operands`, `Generator._operand_storage`)."""
  for tensor, state in stored.values():
    # Cleared first, as `_offer_packing` replaces one: the order's setter
    # checks it against the box.
    tensor.storage_order = None
    tensor.packing = None
    for field, value in zip(_STORAGE_FIELDS, state):
      setattr(tensor, field, value)


def _stored_apart(read: tuple, stored: tuple) -> List[str]:
  """The `_STORAGE_FIELDS` in which a buffer stored as `stored` differs from
  the one a text goes by that reads it as `read`.

  The order a packing or an interleave comes with is the buffer's alone
  where it is read through a merged run's stand-in: the body addresses the
  packing, and the stand-in is offered no order beside it
  (`MultilinearInstruction._offer_packing`, `_offer_simt_order`)."""
  state = dict(zip(_STORAGE_FIELDS, read))
  addressed = (state['packing'] is not None
               or state['simt_interleave'] is not None)
  return [field for field, value in zip(_STORAGE_FIELDS, stored)
          if state[field] != value
          and not (field == 'storage_order' and state[field] is None
                   and addressed)]


#: How many more objects a build makes than it frees before Python's collector
#: of reference cycles runs (`_collecting_rarely`).  Few enough that what the
#: passes leave behind in cycles stays below half a gigabyte, and more than
#: all but the largest SeisSol kernels leave in a whole build.
COLLECT_AFTER = 5_000_000


@contextmanager
def _collecting_rarely():
  """Python's collector of reference cycles started after `COLLECT_AFTER`
  objects while a kernel is built, and as it was found behind it, however the
  build ends.

  By default it runs after every 700 objects made and not freed again, 2000
  from Python 3.13 on.  A body is hundreds of thousands of statements, values
  and tuples of them, nearly all alive until a pass hands on the next one, so
  it would run tens of thousands of times for one kernel and find them alive
  each time: 40 % of the time SeisSol's kernels over 32 simulations take.

  Rarely and not never, because there are cycles, and they hold much: a
  nested function that calls itself is one, and a pass that has such a one
  leaves the whole body it closed over to the collector.  Without any, the
  largest of those kernels goes from 290 MB to 810 MB, and to 590 MB so.

  The setting is the process's.  A build inside a build finds it made and
  leaves it, and so is one the caller made that is as rare or turns the
  collector off."""
  after, *older = gc.get_threshold()
  if not 0 < after < COLLECT_AFTER:
    # Zero is off.
    yield
    return
  gc.set_threshold(COLLECT_AFTER, *older)
  try:
    yield
  finally:
    gc.set_threshold(after, *older)


def _outputs_never(context: Context) -> Context:
  """`context` with `Options.wrap_outputs` at `never` and everything else as
  it was asked: the twin `Generator._check_outputs` compiles beside the
  build that took the reads ahead -- what `tuning.Candidate.context` makes
  of a candidate's options."""
  from tensorforge.common.context import Options
  hw = context.target.hw
  asked = dict(context.get_asked_options().asked())
  asked['wrap_outputs'] = 'never'
  return Context(arch=hw.model, backend=context.target.backend,
                 fp_type=context.fp_type, options=Options(**asked))


#: What the per-element kernel `Options.form_dispatch` builds beside a
#: multi-element form is built with on top of the caller's options: per
#: element, reading the operators from tables of its own in the order it
#: chooses (`Generator._settle_own_operands`).
ELEMENT_OPTIONS = {'multi_element': 'off'}

#: And where it can have no table of one of them (`_tabled`): every operand
#: stored as the form stores it.  The host fills one buffer per operand, in
#: the order the kernel offers it (`layout_offerings`); the slot form takes
#: the operators' nonzeros as literals and offers none, where the per-element
#: kernel would pack them (`pack_operands`) or interleave them
#: (`prepare_operands`).
ELEMENT_STORED = {**ELEMENT_OPTIONS, 'pack_operands': 'off',
                  'prepare_operands': False}


def _tabled(tensor) -> bool:
  """Whether a kernel that owns its operators can read `tensor`, a batch
  constant, from a table of the generated file: its numbers are known, and
  no variant table picks it (`Generator._settle_own_operands`)."""
  return tensor.has_values() and not getattr(tensor, 'is_variant', False)


def _with_options(context: Context, **options) -> Context:
  """`context` with `options` on top of what was asked: what a kernel the
  launcher picks beside the caller's is built with."""
  from tensorforge.common.context import Options
  hw = context.target.hw
  asked = dict(context.get_asked_options().asked())
  asked.update(options)
  return Context(arch=hw.model, backend=context.target.backend,
                 fp_type=context.fp_type, options=Options(**asked))


#: The two builds `Generator._check_outputs` has compiled, as the tuner's
#: compiled score keys a build (`tuning.CompiledScore.resources`).
_OUTPUTS_TAKEN = tuning.Candidate(options=(('wrap_outputs', 'auto'),))
_OUTPUTS_HELD = tuning.Candidate(options=(('wrap_outputs', 'never'),))

#: Work-items a block holds under the explicit-vector lowering when it
#: preloads operators into shared memory.  Measured, not a hardware
#: constant: see `RegmaxBlockPolicy.get_num_mults_per_block`.
_ESIMD_WORK_ITEMS = 32


class RegmaxBlockPolicy(AbstractThreadBlockPolicy):
  def __init__(self, context, global_mem, mem_size_per_mult, num_threads,
               lead_width=1):
    super().__init__(context, global_mem, mem_size_per_mult, num_threads)
    #: Width times blocking: how many lead-dimension elements one lane
    #: covers, where an unvectorized lane covers one.  `num_threads * this` is
    #: the lane count the operators started with, which is what
    #: `mults_per_block` has to be sized from.  Sized from the *reduced*
    #: count, the thread bound on the mults would double, and where it binds
    #: so would the shared memory per block, halving the occupancy and
    #: spending the whole win on memory.  Holding the mults instead makes the
    #: block smaller: shared memory per block unchanged, blocks per SM
    #: unchanged or better, and the same work in flight with fewer
    #: instructions issued to do it -- where the target prefers the smaller
    #: block (`Preferences.widening_keeps_mults`).
    self._lane_factor = (max(1, lead_width)
                         if context.target.prefs.widening_keeps_mults else 1)

  def get_num_mults_per_block(self):
    # As many threads as the target prefers in a block that stages nothing
    # (`Preferences.unstaged_block_threads`: 128 on NVIDIA, one warp per
    # scheduler, and 256 elsewhere).
    #
    # Not where the block preloads operators into shared memory
    # (`global_mem`), or holds shards of them (`set_stages`): its
    # multiplications share that one copy, and a smaller block doubles the
    # copies and halves the blocks that fit.  A multiplication wider than the
    # preferred block takes the 256-thread bound.
    lanes = self._num_threads * self._lane_factor
    threads = (self._context.target.prefs.unstaged_block_threads
               if self._global_mem == 0 and not self._stages
               else self._context.get_user_options().staged_block_threads)
    max_thread_mults = threads // lanes or 256 // lanes
    if self._apart:
      max_thread_mults = self._filling()
    # Under the explicit-vector lowering one work-item *is* a thread and
    # holds the whole vector, so `threads // lanes` counts lanes where it
    # means work-items and caps the block at eight multiplications.  That
    # matters only because the preloaded operators are one copy the block's
    # multiplications share (see the paragraph above): eight amortise it
    # badly, and the measurement is steep.  pvc, `elastic-linearck` order 6,
    # seven kernels, against the SPMD default -- 8: 0.73x, 16: 1.04x,
    # 32: 1.22x, 64: 1.22x, so 32 and saturated by 64.  With a narrower
    # vector as well (`lanes_per_mult=16`, which the tuner may pick) the two
    # compound: 32 lanes at 32 mults is 1.07x, 16 lanes at 16 is 1.04x, and
    # 16 at 32 is 1.22x.
    #
    # Only where the block preloads, and that is not a caution but the
    # measurement: with no shared copy the same three block sizes are
    # 0.36x, 0.36x and 0.38x -- more work-items each staging their own copy
    # buy nothing.
    if self._global_mem and self._context.target.explicit_simd:
      max_thread_mults = max(max_thread_mults, _ESIMD_WORK_ITEMS)
    if self._mem_per_mult == 0:
      # Nothing per multiplication, but the block's own buffers still have to
      # fit: a merged run's staged members (`stage_members`) are the block's
      # alone -- at order 8 in double precision two of `localFluxAll`'s face
      # operators take 73 kB a trip, and the launch would ask gfx942 for more
      # than its 64 kB.
      fits = (self._global_mem * self._context.fp_type.size()
              <= self._max_allowed_mem)
      mults = max_thread_mults if fits else 0
    else:
      max_mem_mults = (self._max_allowed_mem - self._global_mem * self._context.fp_type.size()) // (self._mem_per_mult * self._context.fp_type.size())
      mults = min(max_mem_mults, max_thread_mults)
    cap = self._barrier_cap()
    return mults if cap is None else min(mults, cap)

#: The code a piece of a cut kernel may take, as a share of the instruction
#: cache, by part, then by vendor (`Options.fission='auto'`); a part not here
#: is not cut.  Measured with SeisSol's kernels cut into two to four pieces:
#: on MI210 (32 KB) the elastic order-6 derivative in double, 66 kB, ran
#: 246 ns whole, 138 in two pieces, 68 in three and 89 in four, and the
#: kernels at 31 to 38 kB ran 12 to 155 % slower cut; on GH200 (128 KB) the
#: order-8 derivative in double, 463 kB, 192 ns whole and 141 in three
#: pieces, the order-8 volume, 273 kB, 41 whole and 40 in two (fenced on
#: global loads both).  A share of three quarters on MI210 and five quarters
#: on NVIDIA picks the fastest of those in each, and leaves every kernel
#: under one and a half caches whole (`FISSION_PAST`).
FISSION_PIECE = {'gfx90a': 0.75, 'nvidia': 1.25}

#: How many instruction caches a kernel's code has to pass before
#: `fission='auto'` cuts it at all.
FISSION_PAST = 1.5

#: Where a vendor's parts state no instruction cache to weigh a cut by, the
#: code past which `fission='auto'` cuts a kernel in two -- bytes of the
#: emitter's estimate (`icache.code_bytes`), by vendor.  Measured on a Max
#: 1550 stack (IGC 2.41.5, 262144 elements, sng2 560632 and 560633), the
#: cut in two against the whole kernel: the seventeen SeisSol kernels at
#: 357960 bytes and more -- elastic orders 7 and 8, viscoelastic order 7,
#: and order 8 in single -- 14 % faster in the geometric mean, order 8 in
#: double `derivative` -35 %, `volume` -25 %, `localFluxAll` -15 %, in single
#: `derivative` -23 %, order 7 in single `derivative` -38 %, viscoelastic
#: order 7 in double `fluxLocalAll` -26 %, order 8 in single `volumeExt`
#: -39 %; the worst order-7 double `derivative`, +7 %.  Below, between
#: 231636 and 266844 bytes, the cut was as often slower as faster:
#: viscoelastic `volumeExt` +12 %, order-6 `derivative` in single +2 % and in
#: double -31 %.
FISSION_CODE = {'intel': 340_000}

#: Flops below which a list is not built whole to decide `fission='auto'`
#: by `FISSION_CODE` but built at once: no kernel that crossed the threshold
#: had fewer than 389088 (whose code was 357960 bytes); the densest code per
#: flop, the order-4 `derivative`, would need 117000 to reach it.  Above, a
#: kernel that is cut is built behind its probe, one left whole is the
#: probe's.
FISSION_PROBE_FLOPS = 100_000


def fission_pieces(code: Optional[int], hw) -> int:
  """Into how many pieces `fission='auto'` cuts a kernel of `code` bytes
  on `hw`: 1 where it stays whole."""
  capacity = getattr(hw, 'icache_size', None)
  share = FISSION_PIECE.get(str(hw.model),
                            FISSION_PIECE.get(str(hw.vendor).lower()))
  if not capacity or share is None:
    limit = FISSION_CODE.get(str(hw.vendor).lower())
    return 2 if limit is not None and code and code >= limit else 1
  if not code:
    return 1
  if code <= FISSION_PAST * capacity:
    return 1
  return max(2, -(-int(code) // int(share * capacity)))


#: On NVIDIA `fission='auto'` weighs what a cut saves in instruction fetch
#: against what it adds (`plan_fission`).  A batch loop runs its body once an
#: element, and a body past the instruction cache fetches what does not fit
#: again on every trip; the part's penalty for that (`icache_miss_factor`,
#: written-out FFMA chains at two warps a scheduler) is charged at this share,
#: since a kernel's other waits hide some of the fetch.  What a piece of a cut
#: kernel runs is its own loop, so a cut pays where it brings pieces under the
#: cache.  Fitted on GH200 (Vista 1157459, 262144 elements, SeisSol's three
#: launches each at the former `fission='auto'`): the order-8 time derivative
#: cut in three ran 20 % faster in double and 35 % in single, the order-8
#: volume in double cut in two 22 % -- the model with this share says 21, 38
#: and 25 % from the code the pieces hold (the SASS a converged warp runs,
#: sm_90: whole 349, 419 and 188 kB; pieces 76 | 113 | 217, 119 | 94 | 202
#: and 131 | 71 kB).  On GB200 the same cuts ran 16, 13 and 7 % faster
#: (Horizon 100929), where the model says 19, 36 and 20 %.
FISSION_FETCH_SHARE = 0.75

#: The code a cut adds per piece past the first, as a share of the kernel's,
#: by the bytes of its numbers: what crosses the cut read again, addresses
#: set up again, values a piece loads that the whole kernel kept -- beyond the
#: frame of a section's loop, which `plan_fission` counts itself.  SeisSol's
#: order-6 and order-8 kernels cut into two to four pieces grew their machine
#: code 6 to 8 % a piece in double and 0 to 3 % in single (sm_90, sm_100).
FISSION_CUT_OVERHEAD = {8: 0.06, 4: 0.015}

#: The least share of the modeled cost a cut has to save to be taken.
FISSION_MIN_GAIN = 0.05

#: The share of the instruction cache a piece of a cut kernel is cut to fit
#: (`plan_fission`).  Between 128 and 144 kB of written-out FFMA chains the
#: time per instruction triples on GH200 at two warps a scheduler -- a cliff
#: rather than a slope -- so a piece a few kB past the cache may pay all of
#: the fetch; the margin is for the estimate's error per piece, which can be
#: larger (`plan_fission`).
FISSION_FIT = 0.95

#: The most segments the build that measures where a kernel's code lies is
#: cut into (`Generator._decide_by_fetch`); past it, the legal cuts nearest to
#: equal shares of the arithmetic.
FISSION_SEGMENTS = 32

#: The most pieces `plan_fission` cuts a kernel into.
FISSION_MAX_PIECES = 8


def fetch_cost(code: float, hw) -> float:
  """What a loop body of `code` bytes costs a trip in the model
  `plan_fission` decides by: its code, and the share of it past the
  instruction cache once more for every unit of the part's fetch penalty
  (`icache_miss_factor` less one, at `FISSION_FETCH_SHARE`).  The code
  alone where the part states neither cache nor penalty."""
  capacity = getattr(hw, 'icache_size', None)
  factor = getattr(hw, 'icache_miss_factor', None)
  if not capacity or not factor or code <= capacity:
    return float(code)
  alpha = FISSION_FETCH_SHARE * max(float(factor) - 1.0, 0.0)
  return code * (1.0 + alpha * (1.0 - capacity / code))


def _partitions(count: int, pieces: int, cost, combine):
  """The cheapest way to cut `count` segments into `pieces` runs of
  neighbors, by `cost(a, b)` of the run of segments `a` to `b` and `combine`
  of two costs (a sum, or a maximum): `(cost, starts of the runs past the
  first)`, or None where there are fewer segments than pieces."""
  best = {(0, 0): (0.0, 0)}
  for k in range(1, pieces + 1):
    for j in range(k, count - (pieces - k) + 1):
      options = [(combine(best[(k - 1, i)][0], cost(i, j)), i)
                 for i in range(k - 1, j) if (k - 1, i) in best]
      if options:
        best[(k, j)] = min(options)
  if (pieces, count) not in best:
    return None
  bounds, j = [], count
  for k in range(pieces, 0, -1):
    j = best[(k, j)][1]
    bounds.append(j)
  return best[(pieces, count)][0], sorted(b for b in bounds if b)


def plan_fission(whole: Optional[int], segments: Sequence[int], hw,
                 overhead: float = FISSION_CUT_OVERHEAD[8]
                 ) -> Optional[List[int]]:
  """Where `fission='auto'` cuts a kernel on NVIDIA, or None where it stays
  whole.

  `whole` is the code of the kernel built whole, in bytes; `segments` the
  code of each run between two neighboring legal cuts (`fission_cuts`), as a
  build cut at every one of them lays them down.  Each of those carries the
  frame of a section's loop, and a small run more of it than a large one, so
  the segments say where the code lies rather than how much there is: the
  frame -- the smallest segment, or what the cut build holds past the whole
  kernel a section, whichever is less -- comes off every segment, the whole
  kernel's code less one frame is shared out by what is left, and a piece
  holds its share and a frame; every piece past the first adds `overhead` of
  the kernel's code (`FISSION_CUT_OVERHEAD`).

  How many pieces: the fewest whose largest -- the runs shared out so that
  the largest is as small as it can be -- fits `FISSION_FIT` of the cache;
  where no count up to `FISSION_MAX_PIECES` makes them fit, the cut
  `fetch_cost` says is cheapest.  Whether to cut: where the pieces cost
  `FISSION_MIN_GAIN` less than the whole kernel by `fetch_cost`.  The
  answer is the segment boundaries (1 to `len(segments) - 1`) ahead of which
  the pieces start.

  SeisSol's order-8 time derivative, whose later derivatives are narrow and
  hold more code per flop than the first, is cut by its code rather than its
  arithmetic: the flop-balanced thirds left its last piece past the cache
  (217 of 406 kB in double on sm_90), and a cut by the smooth cost alone two
  of three pieces a few kB past it (141 and 145 kB).  The emitter's units
  of a run follow its machine code only to 0.9-1.9 times -- the wide
  products of the third direction are counted high, the narrow last
  derivatives low -- so a piece can come out a few kB past the cache all
  the same (the last of the derivative's on sm_90, 145 kB in double)."""
  count = len(segments)
  total = float(sum(segments))
  capacity = getattr(hw, 'icache_size', None)
  if count < 2 or total <= 0 or not whole or not capacity:
    return None
  frame = max(0.0, min(min(segments), (total - whole) / (count - 1)))
  body = [max(float(code) - frame, 0.0) for code in segments]
  spread = sum(body) or 1.0
  prefix = [0.0]
  for code in body:
    prefix.append(prefix[-1] + code / spread)
  base = fetch_cost(whole, hw)
  chosen = None
  cheapest = None
  for pieces in range(2, min(count, FISSION_MAX_PIECES) + 1):
    grown = 1.0 + overhead * (pieces - 1)

    def size(a: int, b: int) -> float:
      return grown * ((whole - frame) * (prefix[b] - prefix[a]) + frame)

    balanced = _partitions(count, pieces, size, max)
    if balanced is None:
      break
    largest, bounds = balanced
    if largest <= FISSION_FIT * capacity:
      cost = sum(fetch_cost(size(a, b), hw) for a, b in
                 zip([0] + bounds, bounds + [count]))
      chosen = (cost, bounds)
      break
    found = _partitions(count, pieces, lambda a, b: fetch_cost(size(a, b), hw),
                        lambda x, y: x + y)
    if found is not None and (cheapest is None or found[0] < cheapest[0]):
      cheapest = found
  if chosen is None:
    chosen = cheapest
  if chosen is None or chosen[0] > (1.0 - FISSION_MIN_GAIN) * base:
    return None
  return chosen[1]


def sections_reading(sections) -> Dict[int, tuple]:
  """Per operand, by id: the operand and the indices of the sections whose
  operations read it -- the members of a merged run's stand-in where the
  stand-in is read, since those are the buffers the host stores."""
  out: Dict[int, tuple] = {}
  for n, section in enumerate(sections):
    for descr in section:
      for op in descr.operations():
        for view in list(op.reads()) + list(op.side_reads()):
          tensor = getattr(view, 'tensor', view)
          for t in (tensor,) + tuple(getattr(tensor, 'variant_members', ())):
            out.setdefault(id(t), (t, set()))[1].add(n)
  return out


def sections_writing(sections) -> Dict[int, tuple]:
  """Per tensor, by id: the tensor and the indices of the sections whose
  operations write it."""
  out: Dict[int, tuple] = {}
  for n, section in enumerate(sections):
    for descr in section:
      for op in descr.operations():
        dest = getattr(op, 'dest', None)
        if dest is not None:
          tensor = getattr(dest, 'tensor', dest)
          out.setdefault(id(tensor), (tensor, set()))[1].add(n)
  return out


def read_by_names(descrs) -> Dict[int, set]:
  """Per operand, by id, what a kernel that emits the merged runs of `descrs`
  as loops reads it under, by id too: the operand itself where an operation
  names it, and the stand-in of every run it is a member of."""
  out: Dict[int, set] = {}
  for descr in descrs:
    # A run's one body, over its stand-ins: `operations` states every
    # iteration, over the members.
    operations = (descr.decompose()[0] if isinstance(descr, ForDescr)
                  else descr.operations())
    for op in operations:
      for view in list(op.reads()) + list(op.side_reads()):
        name = getattr(view, 'tensor', view)
        for tensor in getattr(name, 'variant_members', ()) or (name,):
          out.setdefault(id(tensor), set()).add(id(name))
  return out


def fission_cuts(descrs) -> List[int]:
  """The indices `i` of `descrs` before which a list may be cut into two
  runs of the batch without a buffer of its own: no temporary (`is_tmp`)
  written by an operation ahead of `i` is read by one from `i` on -- as an
  operand or for the condition it runs under -- or written by one.  What
  crosses such a cut is the kernel's operands alone, which the run before
  stores and the run after reads (`Options.fission`)."""
  def tensors(descr):
    out = []
    for op in descr.operations():
      if op.writes() is not None:
        out.append((op.writes(), True))
      out.extend((view, False)
                 for view in (*op.reads(), *op.side_reads()))
    return out

  written = {}
  touched = []
  for i, descr in enumerate(descrs):
    seen = []
    for sub, is_dest in tensors(descr):
      tensor = getattr(sub, 'tensor', sub)
      if getattr(tensor, 'is_tmp', False):
        seen.append(id(tensor))
        if is_dest:
          written.setdefault(id(tensor), i)
    touched.append(seen)
  cuts = []
  for i in range(1, len(descrs)):
    if all(written.get(t, len(descrs)) >= i
           for later in touched[i:] for t in later):
      cuts.append(i)
  return cuts


#: The `Options.fission_cut` values that cut between two readers of one
#: batch-constant operator (`reread_cuts`): over the same window, or at all.
REREAD_CUTS = ('window_rereads', 'operator_rereads')


def reread_keys(descr, window: bool) -> set:
  """What `descr` reads of the batch-constant operands: the operator's name
  (an operator copy's alias is `<operator>@<n>`, so every copy counts as the
  operator it copies), and with `window` the box it reads of it as well -- a
  member read through its stand-in by the name alone, the stand-in's window
  being no member's own."""
  keys = set()
  for op in descr.operations():
    for view in list(op.reads()) + list(op.side_reads()):
      tensor = getattr(view, 'tensor', view)
      for t in (tensor,) + tuple(getattr(tensor, 'variant_members', ())):
        if (getattr(t, 'addressing', None) != Addressing.NONE
                or getattr(t, 'is_variant', False)):
          continue
        name = str(getattr(t, 'alias', None)
                   or getattr(t, 'name', id(t))).split('@')[0]
        if not window:
          keys.add(name)
          continue
        box = (view.storage_box() if hasattr(view, 'storage_box')
               else getattr(view, 'bbox', None))
        if box is None or t is not tensor:
          keys.add((name, None))
        else:
          keys.add((name, tuple(int(x) for x in box.lower()),
                    tuple(int(x) for x in box.upper())))
  return keys


def reread_cuts(descrs, cuts, window: bool) -> List[int]:
  """`Options.fission_cut` `window_rereads` and `operator_rereads`: of the
  legal points `cuts` (`fission_cuts`), one between every two consecutive
  operations that read the same batch-constant operator (`reread_keys`) --
  over the same window, or at all -- the latest legal point before the
  second, a point already chosen serving every pair it separates.

  The viscoelastic derivative reads the same `kDivMT` windows in every step:
  with `window`, a cut before every step's first product.  The elastic one
  reads windows that shrink step by step: no cut with `window`, and without
  it a cut before every step as well.  Measured on the Max 1550 as the cut
  derivative of the PVC table's fission column (`generators.pvc_table`;
  SNG2 569248 and 569362, under the experiment switches `cutwin` and `cutop`
  this ports).  Empty where no operator is read twice across a legal point:
  the count's own cuts stand then (`Options.fission`)."""
  last, pairs = {}, []
  for i, descr in enumerate(descrs):
    for key in reread_keys(descr, window):
      if key in last:
        pairs.append((last[key], i))
      last[key] = i
  chosen = []
  for a, b in sorted(pairs, key=lambda ab: (ab[1], ab[0])):
    if any(a < c <= b for c in chosen):
      continue
    points = [c for c in cuts if a < c <= b]
    if points:
      chosen.append(max(points))
  return sorted(set(chosen))


#: The most cut sets `cuts_by_operators` weighs one against another; past it
#: the flop-balanced choice stands.
OPERATOR_CUT_SETS = 200_000


def operators_read(descr) -> Dict[int, int]:
  """The batch-constant operands `descr` reads (`Addressing.NONE`), a merged
  run's members through its stand-in, by id: the elements each is stored
  over."""
  out: Dict[int, int] = {}
  for op in descr.operations():
    for view in list(op.reads()) + list(op.side_reads()):
      tensor = getattr(view, 'tensor', view)
      for t in (tensor,) + tuple(getattr(tensor, 'variant_members', ())):
        if (getattr(t, 'addressing', None) == Addressing.NONE
            and not getattr(t, 'is_variant', False)):
          out[id(t)] = int(t.storage_volume())
  return out


def cuts_by_operators(descrs, cuts, pieces: int,
                      before: Dict[int, float]) -> Optional[List[int]]:
  """`Options.fission_cut='operators'`: the `pieces - 1` of `cuts` at which
  the largest set of batch-constant operands one piece reads, by the
  elements they are stored over (`operators_read`), is smallest; among
  those, the ones whose pieces read the fewest operands in all -- an operand
  read by two pieces counts twice, so the pieces read sets of their own
  where they can -- then the ones across which the least of the element's
  own data passes (`crossing`: what a piece writes and a later one reads
  back), and then the shares of the arithmetic nearest to equal (`before`,
  the share ahead of each cut).  None where there are too many sets to
  weigh."""
  from itertools import combinations
  from math import comb
  if comb(len(cuts), pieces - 1) > OPERATOR_CUT_SETS:
    return None
  reads = [operators_read(d) for d in descrs]
  bounds = sorted({0, len(descrs), *cuts})
  # The footprint of every run between two points, grown one entry at a time.
  footprint: Dict[Tuple[int, int], int] = {}
  for a, start in enumerate(bounds):
    seen: Dict[int, int] = {}
    at = start
    for end in bounds[a + 1:]:
      for d in reads[at:end]:
        seen.update(d)
      at = end
      footprint[(start, end)] = sum(seen.values())
  crossing = {c: crossing_elements(descrs, c) for c in cuts}
  best, key = None, None
  for chosen in combinations(cuts, pieces - 1):
    edges = (0, *chosen, len(descrs))
    sizes = [footprint[(a, b)] for a, b in zip(edges, edges[1:])]
    spread = sum(abs(before[c] - (k + 1) / pieces)
                 for k, c in enumerate(chosen))
    passed = sum(crossing[c] for c in chosen)
    if key is None or (max(sizes), sum(sizes), passed, spread) < key:
      best, key = list(chosen), (max(sizes), sum(sizes), passed, spread)
  return best


def crossing_elements(descrs, cut: int) -> int:
  """The elements of the element's own operands (not `Addressing.NONE`,
  not temporaries) that an operation ahead of `cut` writes and one from
  `cut` on reads: what the piece before stores for the piece after to read
  back."""
  def views(descr, written):
    for op in descr.operations():
      if written:
        dest = getattr(op, 'dest', None)
        if dest is not None:
          yield getattr(dest, 'tensor', dest)
      else:
        for view in list(op.reads()) + list(op.side_reads()):
          yield getattr(view, 'tensor', view)

  def own(t):
    return (getattr(t, 'addressing', None) not in (Addressing.NONE,
                                                   Addressing.SCALAR)
            and not getattr(t, 'is_tmp', False))
  written = {id(t): t for d in descrs[:cut] for t in views(d, True) if own(t)}
  read = {id(t) for d in descrs[cut:] for t in views(d, False) if own(t)}
  return sum(int(t.storage_volume()) for i, t in written.items() if i in read)


@dataclasses.dataclass
class _Unsharded:
  """A build of a section's body without shards, as far as it tells what the
  same one with shards comes to (`Generator._holds_no_shard`)."""

  #: The bodies it optimized, each as it stood where the shards are taken
  #: (`pir.KeepUnsharded`).
  bodies: List[tuple]
  #: How many multiplications share the block it was made for.
  mults: Optional[int]
  #: The windows' permutations decided ahead of it
  #: (`Context.swizzle_decisions`): a body is written once more for each it
  #: decided itself, which the build behind it is not.
  decided: dict
  #: From where to where its values were numbered (`VarAlloc.mark`); the
  #: second is None until it is made.
  since: tuple
  until: Optional[tuple] = None


class Section:
  def __init__(self):
    # `global_ir` and `ir` are what the builders author: the section prologue
    # and the per-element body.  `stream` is the optimized result -- prologue
    # followed by one BatchLoop carrying the body as its region -- and is what
    # gets emitted.
    self.ir: List[AbstractInstruction] = []
    self.global_ir: List[AbstractInstruction] = []
    #: What the builders author behind the batch loop: the multi-element
    #: layout's release of what its prologue allocated for the block
    #: (`MultiElementRelease`).  Empty everywhere else.
    self.post_ir: List[AbstractInstruction] = []
    self.stream: List[AbstractInstruction] = []
    self.shr_mem_obj: Union[ShrMemObject, None] = None
    self.scopes: Scopes = Scopes()
    self.barrier = False
    #: Whether a block barrier follows (`BlockBarrierDescr`): the next
    #: section takes the same elements per block, unrotated, and shares this
    #: one's element count.
    self.block_barrier = False
    #: The section whose element count and flags this one runs over.
    self.count_index = 0
    #: Whether a launch boundary follows (`GridBarrierDescr` without
    #: `Options.cooperative_grid`): the next section is the first of the next
    #: launch, the kernel's next `__global__` function, issued after this one
    #: on the stream (`Generator._launch_groups`).
    self.launch_cut = False
    #: The operators preloaded into shared memory, with their waits and the
    #: barrier after them: a run of `global_ir` that is emitted as one body.
    self.preload: List[AbstractInstruction] = []
    #: Whether the members of the section's merged runs are copied into
    #: shared memory a trip at a time (`stage_members`, `pir.shards`): the
    #: block is then one group, every multiplication on the same trips.
    self.streams = False
    #: The section as one PIR body, built and optimized, and not yet written:
    #: what the launch is decided from and the kernel emitted from.
    self.body = None
    #: The registers the body is estimated to need
    #: (`abstract_instruction.registers_needed`), where the kernel was asked
    #: for a second function (`Generator._settle_ceiling`); None elsewhere.
    self.need: Optional[float] = None
    #: The elements the shards of the batch-constant operands may take in
    #: the placement being built, where it holds them
    #: (`Generator._place_section`), and what of them its body holds.
    self.shards: Optional[int] = None
    self.shard_report: List[str] = []
    #: The latest build of its body, while it is placed.
    self.unsharded: Optional[_Unsharded] = None
    #: How many elements past the end of its block's shared memory the body
    #: reads (`Generator._overrun`): what the launch asks for on top.
    self.overrun = 0
    #: How many elements stay free ahead of the block's first buffer, for
    #: what the body reads there (`Generator._settle`).
    self.front = 0
    #: Each operand the section's operations name, by id, with its
    #: `_STORAGE_FIELDS` as the body was built from them: what the addresses
    #: in it are right for (`Generator._check_storage`).
    self.stored: Dict[int, tuple] = {}

class _Unsettled(Exception):
  """A section whose body read a launch its own layout did not lead to,
  three builds in a row (`Generator._settle`)."""

class _GuardGrouping:
  """Collects the instructions of neighboring operations under one guard.

  An operation's guard is a conjunction of literals, and two operations that
  state the same conjunction run under the same condition -- so their
  instructions go into one region and the condition is evaluated once. The
  run ends where the conjunction changes, which keeps the emitted order the
  order the descriptor list states.  What an operation computes is stored
  behind it by its own build, and so under its guard.

  So is what an operation stages.  A copy in shared memory stands for its
  tensor from there on (`MultilinearBuilder._make_loader_and_symbol`), and
  one made under a guard exists only in the elements that took it.  Within
  the run that is every element there is; behind it the copy is forgotten,
  and what reads the tensor next stages it again.  Under a guard that implies
  this one the copy would still serve, which the literals alone rarely say: a
  condition computed under another implies it without naming it.
  """

  def __init__(self, context, scopes, out, ahead=None):
    self._context = context
    self._scopes = scopes
    self._out = out
    #: The conditions that the trip has read at its head (`ReadConditions`).
    self._ahead = ahead
    self._key = None
    self._literals = []
    self._pending = []
    #: What the scope bound where a guarded run began.
    self._before = None

  @staticmethod
  def _key_of(descr):
    """What makes two guards the same one.

    `None` for an operation that always runs, so an unguarded stretch never
    joins a guarded one. The literals are sorted: a conjunction is a set, and
    two operations may state the same one in different orders.
    """
    condition = getattr(descr, 'condition', None)
    if not condition:
      return None
    return tuple(sorted(literal.key() for literal in condition))

  def _resolve(self, descr):
    return [(self._scopes.get_symbol(literal.tensor.tensor), literal.negated,
             literal.bit) for literal in descr.condition]

  def begin(self, descr) -> None:
    """Open the region `descr` belongs to, before `descr` is built."""
    key = self._key_of(descr)
    if key != self._key:
      self.flush()
      self._key = key
      if key is not None:
        self._literals = self._resolve(descr)
        self._before = self._scopes.bound()

  def add(self, descr, instrs) -> None:
    assert self._key == self._key_of(descr), \
        'the run this operation belongs to was not opened for it'
    self._pending.extend(instrs)

  def ahead(self, instrs) -> None:
    """Put `instrs`, which every element runs, ahead of the open run.

    They define what the run is about to write for the first time
    (`SectionPlan.zero_ahead`), so nothing in it so far has touched that.
    Behind what the run holds already they would end it, and the operations
    under one condition would stand in two regions: a buffer that a lane
    fills in the first and reads in the second is none that a lane keeps for
    itself (`pir.carry.keep_own`)."""
    assert self._key is not None, \
        'what every element runs clears the buffer it writes itself'
    self._out.extend(instrs)

  def flush(self) -> None:
    if self._pending:
      if self._key is None:
        self._out.extend(self._pending)
      else:
        self._out.append(GuardedRegion(self._context, self._literals,
                                       self._pending, self._ahead))
    if self._key is not None:
      self._scopes.forget_copies(self._before)
    self._key = None
    self._literals = []
    self._pending = []
    self._before = None


class ExperimentalBackendWarning(UserWarning):
  """A kernel for a backend that is not developed any further
  (`target.EXPERIMENTAL_BACKENDS`)."""


class MergeFallbackWarning(UserWarning):
  """`merge_variants=auto` would have merged, and the merged build failed;
  the kernel was built written out."""


def _one_lane_stores(stream) -> tuple:
  """The buffers a computation of `stream` stores from one lane.

  A destination without axes has no lane axis to spread over: every lane
  holds the value and the owner alone writes it to memory, from where every
  lane reads it back.  In a register there is no store at all.
  """
  from tensorforge.backend.instructions.compute import ComputeInstruction
  out, seen = [], set()

  def walk(instrs):
    for instr in instrs:
      if isinstance(instr, ComputeInstruction):
        for sym in instr.defs():
          obj = getattr(sym, 'obj', None)
          rank = len(getattr(obj, 'shape', ()) or ())
          if (rank == 0 and id(sym) not in seen
                  and sym.stype in (SymbolType.Global, SymbolType.Batch,
                                    SymbolType.SharedMem)):
            seen.add(id(sym))
            out.append(sym)
      for region in instr.regions():
        walk(region)
  walk(stream)
  return tuple(out)


def _wait_for_transfers(instrs) -> list:
  """`instrs` with a wait behind every transfer into shared memory that has
  none, in every region.

  Behind it and not at its consumer, which is where a builder writes a
  transfer anyway: right in front of the statement that first reads it.  The
  transfer moves up from there, if anything moves it (`pir.move`), and the
  wait stays -- written at the consumer, it would stand between the two.  A
  transfer that put nothing in flight waits for nothing (`LoadWait`).
  """
  from tensorforge.backend.instructions.memory.load import (GlbToShrLoader,
                                                            LoadWait)
  out = []
  waited = {id(i._instr) for i in instrs if isinstance(i, LoadWait)}
  for instr in instrs:
    for index, region in enumerate(instr.regions()):
      instr.replace_region(index, _wait_for_transfers(list(region)))
    out.append(instr)
    if isinstance(instr, GlbToShrLoader) and id(instr) not in waited:
      out.append(LoadWait(instr))
  return out


def _of_the_build(method):
  """`method`, answered by the generator that built the kernel
  (`Generator.built`)."""
  @functools.wraps(method)
  def answer(self, *args, **kwargs):
    return method(self.built, *args, **kwargs)
  return answer


def _copies_apply(context) -> bool:
  """Whether operator copies can pay here (`Options.mma_operator_copies`):
  the matrix path on, on NVIDIA, or the SPMD lowering's DPAS on Intel
  (`Options.sycl_dpas`), which reads an operator in tiles split into its
  TF32 halves only where it is one reader's, and otherwise splits every
  tile it reads in every element."""
  vendor = str(getattr(context.target.hw, 'vendor', '')).lower()
  if vendor == 'intel':
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    return intel_spmd.usable(context)
  if vendor != 'nvidia':
    return False
  from tensorforge.backend.instructions.compute.primitives import nvidia
  return nvidia.enabled(context)


def _copies_depth(context) -> int:
  """The shortest contraction the target's matrix path takes, and so the
  shortest a reader is copied for (`operator_copies`)."""
  if str(getattr(context.target.hw, 'vendor', '')).lower() == 'intel':
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    return intel_spmd.min_depth(context)
  from tensorforge.backend.instructions.compute.primitives import nvidia
  return nvidia.min_depth(context)


class Generator:
  #: Hex characters of the digest that end up in the symbol.  Sixty-four bits
  #: rather than forty: the digest is the whole of the name's discriminating
  #: power, and a corpus of 10^5 kernels has a percent-level chance of a
  #: birthday collision at forty.  A collision is caught (`identity.registry`)
  #: rather than silent, but being caught means a build that stops.
  NAME_ENCODING_LENGTH = 16

  #: What stands in for the kernel name while the source that determines it is
  #: being written.  A C++ identifier, so that the intermediate text is still
  #: the text it will be -- the substitution has to leave everything except
  #: this token where it was.
  NAME_PLACEHOLDER = 'TENSORFORGE_UNNAMED_KERNEL'
  #: What an operator copy is called until its numbers name it
  #: (`_name_module_operands`), followed by its number in the kernel.
  COPY_PLACEHOLDER = 'TENSORFORGE_OPERATOR_COPY_'
  #: Zeros behind a copy no order was laid over (`_settle_module_operands`):
  #: the rows a matrix tile reads past the box, at the widest lane span.
  COPY_TAIL = 128
  #: Zeros ahead of a table whose operand a lane may read ahead of
  #: (`operator_copies.read_ahead`): the rows of the widest lane span.
  COPY_HEAD = 128
  #: Runs of rows a column of a kernel's operators is stored in, in the mean,
  #: from which on dense copies of them are worth it where a run is read
  #: without a branch (`Options.dense_copies`).
  COPY_RUNS = 1.5
  #: From how many on they are made there unasked, and which part of the
  #: kernel's operations the products that read them have to be: below, some
  #: kernels take longer with copies, others under each IGC that was timed.
  COPY_UNASKED = (3, 0.5)

  #: `merge_within` for a build that merges every run it can: what
  #: `_auto_merge` probes with.
  EVERY_RUN = ()

  #: What a list written out takes at least of the code that its build with
  #: every run merged would with each trip of its loops written out
  #: (`BuildMetrics.written_code_units`).  Of SeisSol's kernels, elastic and
  #: viscoelastic at orders 3 to 8 on sm_90 and sm_100, whose merged build
  #: does not say what becomes of them, .76 to .98.  Only how much is built
  #: goes by it (`_merge_by_written_out`).
  WRITTEN_OUT_LEAST = 0.75

  def __init__(self,
               gemm_list: List[OperationDescription],
               context: Context,
               thread_block_policy_type: Type[AbstractThreadBlockPolicy] = RegmaxBlockPolicy,
               lanes: Optional[LaneConfig] = None,
               attrs: Optional[dict] = None,
               merge_within: Optional[tuple] = None,
               measure_pressure: bool = False):
    # In the form the builders take: what a frontend states beyond it -- an
    # operand on other axes, an accumulation, a factor -- is rewritten here,
    # whichever frontend stated it.
    gemm_list = legalize(gemm_list)
    # The PVC table (`Options.pvc_table`): where a row speaks for this kernel,
    # it is built with the caller's options and the row's, and its comment
    # says so (`pvc_table.apply`).  Ahead of everything that reads the
    # context; a generator built with the derived context asks again and
    # finds the row's options asked, so it takes no row a second time.
    context, self._pvc_note = pvc_table.apply(gemm_list, context)
    #: The list before the stack rewrites it: what `Options.autotune` builds
    #: its candidates from, since the stack is one of the knobs it turns.
    self._unstacked: List[OperationDescription] = gemm_list
    #: How many consecutive elements one multiplication computes
    #: (`Options.stack_elements`).  The list is rewritten for it here, ahead
    #: of everything that reads it, so the builders see the wider operands
    #: and nothing else; the traversal and the addressing take the stack
    #: from this.
    self._stack: int = int(context.get_user_options().stack_elements)
    stacked = stacking.stack(gemm_list, self._stack)
    if stacked is not gemm_list:
      # An operand the batch shares, read by a pointwise operation over a
      # stack, is read on fewer axes than the destination has -- a form
      # `legalize` takes apart.
      gemm_list = legalize(stacked)
    #: The list this generator builds (`descr_list`).
    self._descr_list: List[OperationDescription] = gemm_list
    #: The list as the caller handed it, before merging rewrites it -- what
    #: `Options.autotune` builds its candidates from and rebuilds the pick on.
    self._given: List[OperationDescription] = gemm_list
    #: The configuration `Options.autotune` chose (`tuned`).
    self._tuned = None
    #: The configuration the tuner chose for small batches, its context and
    #: a holder for its build (`Options.batch_dispatch`), and the build this
    #: kernel launches there (`_attach_small`); None where there is none.
    self._small_pick = None
    self._small: Optional['Generator'] = None
    #: This launcher's parameters in the order the small kernel's launcher
    #: takes them (`_attach_small`).
    self._small_args: List[str] = []
    #: Why the small batches' kernel the tuner chose was not taken, for the
    #: record (`kernel_info`) -- or the per-element kernel of
    #: `Options.form_dispatch`, where `_dispatch_row` is set.
    self._small_refused: Optional[str] = None
    #: The per-element kernel `Options.form_dispatch` may build beside this
    #: one: copies of the caller's descriptors made before any build, and its
    #: build once made (`_hold_element_twin`, `_attach_element`) -- shared
    #: with the siblings; None where no row of a table may name the kernel
    #: (`element_group.dispatch_choice`).
    self._element_twin: Optional[dict] = None
    #: The row of a table (`element_group.dispatch_choice`) this kernel's
    #: launcher dispatches by, or would where `_small_refused` says why not;
    #: None where no row names it.
    self._dispatch_row = None
    #: The kernel on fewer lanes `Options.lanes_dispatch` may build beside
    #: this one: copies of the caller's descriptors made before any build,
    #: and its build once made (`_hold_narrow_twin`, `_attach_narrow`) --
    #: shared with the siblings; None where there can be none.
    self._narrow_twin: Optional[dict] = None
    #: That kernel, where the launcher hands it the large batches; this
    #: launcher's parameters in the order its launcher takes them; and why
    #: there is none, where one was considered.
    self._narrow: Optional['Generator'] = None
    self._narrow_args: List[str] = []
    self._narrow_least: int = 0
    self._narrow_refused: Optional[str] = None
    #: Whether this kernel reads the operators from tables the generated file
    #: defines, whichever way the host stores them, and those it does: each
    #: tensor's identity to the address of its first number there
    #: (`_settle_own_operands`).
    self._owns_operators: bool = False
    self._own_tables: Dict[int, str] = {}
    #: Those of the file's tables that hold nothing else, by operand, and
    #: the ones no function has read by that operand's name yet
    #: (`_own_bindings`).
    self._own_names: Dict[int, str] = {}
    self._own_unread: Set[str] = set()
    #: What the launch bounds of the kernel's second function ask for, which
    #: large batches run (`Options.ceiling_dispatch`, `_settle_ceiling`), or
    #: None where the kernel is one function; and why it is.
    self._ceiling: Optional[ceiling.Ceiling] = None
    self._ceiling_refused: Optional[str] = None
    #: Whether this build may write that second function.  False on a build
    #: that is asked about rather than emitted (`trial`) and on one small
    #: batches run (`_attach_small`, `_attach_element`).
    self._may_ceiling: bool = True
    #: The generator this one handed its build to (`built`), or None where
    #: it builds its own kernel.
    self._built: Optional['Generator'] = None
    #: The pieces `fission='auto'` decided (`_decide_fission`); None until
    #: it has.
    self._fission_pieces: Optional[int] = None
    #: Where `fission='auto'` cuts, where it chose the points itself rather
    #: than leave them to `_cut_for_fission`'s balance: indices into the list
    #: built, ahead of which a piece starts (`_decide_by_fetch`); None
    #: otherwise.
    self._fission_at: Optional[List[int]] = None
    #: How this build left its operands stored (`_stored_operands`), once it
    #: is built.
    self._storage: Dict[int, tuple] = {}
    self._context: Context = context
    #: Switches the frontend's caller set on this kernel, or None from a
    #: frontend that has no attribute channel.  Only the flag mask reads
    #: these; the distinction between None and {} is what gives a frontend
    #: without one a mask it may leave out (`FlagMode.OPTIONAL`).
    self._attrs: Optional[dict] = attrs
    self._flags: FlagMode = FlagMode.from_attrs(attrs)
    self._thread_block_policy_type: Type[AbstractThreadBlockPolicy] = thread_block_policy_type
    self._base_kernel_name: Union[str, None] = None
    #: Whether a completed generation announces its name to the process-wide
    #: registry.  Off for the generators that only exist to be asked a
    #: question -- their bodies are built under settings nothing will emit, so
    #: recording them fills the registry with kernels that reach no file.
    self._announce_identity: bool = True

    self._kernel = None
    self._launcher = None
    self._header = None

    self._matrix_list = None
    self._tmp_list = None
    self._scopes: Scopes = Scopes()
    self._is_registerd: bool = False
    #: Tables substituted into the kernel's signature in place of their
    #: members.  Empty unless something registers one, so a generator that
    #: never sees a repeated run keeps every member in its signature.
    self._param_tables = []
    self._table_member = {}
    #: Whether a `ForDescr` becomes a loop or is expanded into its iterations.
    #:
    #: Off, because the loop does not verify yet: a body built once reads its
    #: accumulator at the top of the first iteration, and the definition that
    #: reaches it is the one the *previous* iteration made -- which is not a
    #: definition the verifier can see, since nothing carries a value across
    #: the back edge.  Expansion is meanwhile exact, so leaving it on would
    #: trade working code for a diagnostic.
    self._emit_loops = False

    self._num_threads: int = 0
    self._num_active_threads: int = 0
    self._lead_width: int = 1
    #: Whether no lane reads what another one computes (`LaneConfig.apart`).
    self._lanes_apart: bool = False
    #: The hardware's spelling of the row, while `_lane_mapping` binds the
    #: lexic's to the multiplication read as the wave's.
    self._row_source: Optional[str] = None
    #: An explicit lane geometry, or None to take the one the descriptors ask
    #: for.  Overriding it is how a caller says "build this with 64 lanes
    #: instead" -- the thing a search over configurations needs and a constant
    #: cannot offer.
    self._lanes: Optional[LaneConfig] = lanes
    #: The kernel's multi-element plan (`element_group.plan`), decided with
    #: the lane geometry; None where it keeps one element a multiplication.
    self._element_group: Optional[element_group.ElementGroup] = None
    #: Why there is no plan where the options ask for one, for the kernel's
    #: comment -- '' elsewhere, None before it is asked (`_ask_refusal`).
    self._group_refusal: Optional[str] = None
    #: Whether it took the caller's list, asked there too (`_ask_refusal`).
    self._grouped: bool = False
    #: Whether this build measures each body's peak register footprint
    #: (`BuildMetrics.pressure`): a liveness walk per body, which only a
    #: caller searching over configurations reads.
    self._measure_pressure: bool = measure_pressure
    #: What this build measures of what it lays down (`metrics`).
    self._metrics: BuildMetrics = BuildMetrics(measure_pressure)
    #: Whether `Options.autotune` applies to this generator.  False on the
    #: ones built here to ask a question -- the probes of the merge decision
    #: -- and on the configuration the tuner picked, because their
    #: configuration was settled before they were built: tuning them again
    #: would open a walk inside every probe, and a probe inside every build
    #: of every walk.
    self._may_tune: bool = True
    #: Whether the target's compiler is asked to confirm the reads
    #: `Options.wrap_outputs`' `auto` took ahead in the kernel this generator
    #: settles on (`_check_outputs`).  False on the ones built here to ask a
    #: question -- the probes and twins (`_sibling`), the tuner's trials --
    #: whose builds are not the kernel: the generator that keeps one asks.
    self._checks_outputs: bool = True
    #: While `generate` has yet to settle which build is the kernel, its name
    #: is announced once, at the end (`_announce`, `_resolve_identity`).
    self._defer_announce: bool = False
    #: Whether the caller gave the kernel its name (`set_kernel_name`), as the
    #: build found it (`_generate_bound`): a twin built after the name was
    #: resolved keeps a given one and resolves its own otherwise.
    self._name_pinned: bool = False
    #: The operands stored as the caller handed them to `generate`, where
    #: the compiler may be asked to confirm reads ahead: the twin
    #: `_check_outputs` builds starts from there, as the build it stands
    #: beside did (`_decide_by_fetch`).  None elsewhere.
    self._storage_asked: Optional[Dict[int, tuple]] = None
    #: The geometry this build settled on (`lanes`).
    self._lane_config: Optional[LaneConfig] = None
    #: Whether this generator may merge the repeated runs of its kernel for
    #: what a thread holds of it (`_merge_to_hold_less`).  False on the ones
    #: built here to ask a question, and on the configuration the tuner
    #: picked.
    self._may_hold_less: bool = True
    #: What came of that, for the kernel's comment.
    self._form_note: Optional[str] = None

    self._section: Section = Section()
    self._sections: List[Section] = []

    #: Whether `merge_variants='auto'` is settled for this list -- by
    #: `_auto_merge`, or because this generator is one of its probes or the
    #: rebuild it asked for -- so that neither probes in turn.
    self._merge_decided: bool = merge_within is not None
    #: Why `merge_variants='auto'` kept the runs written out without a probe,
    #: where merging would cost the multi-element plan its form
    #: (`element_group.merge_refusal`), for the kernel's comment; None
    #: elsewhere.
    self._merge_note: Optional[str] = None
    #: The runs this generator was asked to merge (`merge_within`), so that a
    #: probe of `fission='auto'` builds the list it builds (`_decide_by_fetch`).
    self._merge_within: Optional[tuple] = merge_within

    options = context.get_user_options()
    if options.reassociate_products and not self._lanes_take(context):
      # Ahead of the merge, which groups the products into runs: the
      # rewritten pairs are what it should group (`reassociate`).
      from .reassociate import reassociate
      self._descr_list = reassociate(self._descr_list)
    else:
      # The slot form's shuffles are what it pays for: a product that mixes
      # an element's columns runs where its operand has the fewest rows --
      # a flux's on the face, behind the operator that takes the element
      # there or ahead of the one that lifts it.
      from .reassociate import fewest
      self._descr_list = fewest(
          self._descr_list,
          lambda descrs: self._slot_shuffles(descrs, context))
    #: Copies of batch-constant operators for the readers on the matrix path
    #: (`operator_copies`): tensors the generated file defines
    #: (`Residence.MODULE`), named after their numbers once the build has
    #: ordered them (`_settle_module_operands`).  Ahead of the merge: a run
    #: over copies reads them through a table the kernel builds from their
    #: bindings (`TableForm`), and its members take the order its one body
    #: is offered, as members always do.
    self._module_operands: List = []
    self._module_tables: Dict[str, tuple] = {}
    self._module_names: Dict[str, str] = {}
    copies = options.mma_operator_copies
    if copies is None:
      # Unset: where the SPMD lowering's DPAS reads operators, and nowhere
      # else (`Options.mma_operator_copies`).
      from tensorforge.backend.instructions.compute.primitives import intel_spmd
      copies = intel_spmd.usable(context)
    if copies and _copies_apply(context):
      from .operator_copies import copy_operators
      self._descr_list, self._module_operands = copy_operators(
          self._descr_list, _copies_depth(context),
          prepared=bool(options.prepare_operands))
    #: Whether operators stored sparse are read from dense copies
    #: (`Options.dense_copies`).  Not where the multi-element layout takes the
    #: list with its operators as they are stored.
    self._spread: bool = False
    unasked = (options.dense_copies == 'auto'
               and context.target.backend in ('cuda', 'oneapi'))
    if (options.dense_copies == 'on' and not context.target.explicit_simd
        or unasked):
      from .operator_copies import dense_copies
      # Where no lane reads a register of another's, a product gathers from
      # memory alone (`MultilinearInstruction._ell_source`), and most hold
      # their second operand in registers: every operator has its copy then,
      # one that is not read where the product gathers all the same.
      gathers = context.target.lexic.gather('', '', 32) is not None
      # Without a branch a run of rows is two comparisons and a load, and
      # operators of one run a column are read as fast as they are stored.
      runs = part = 0
      if options.split_predicated_load:
        runs, part = (Generator.COPY_UNASKED if unasked
                      else (Generator.COPY_RUNS, 0))
      descrs, dense = dense_copies(self._descr_list,
                                   len(self._module_operands),
                                   (options.ell_gather or 0) if gathers else 0,
                                   runs, part)
      if dense and self._group_plan(self._descr_list, context)[0] is None:
        self._descr_list, self._spread = descrs, True
        self._module_operands += dense
    from .operator_copies import read_ahead
    #: The operands a lane may read ahead of the first number of
    #: (`_table_head`).
    self._read_ahead: List = read_ahead(self._descr_list)
    for tensor in self._module_operands:
      tensor.table_head = self._table_head(tensor)
    if options.merge_variants is True or merge_within is not None:
      # Before the operands are named, which is the first thing that reads the
      # list -- a stand-in arriving after it has no name and then no symbol,
      # and the failure is a table built from `None` several phases later.
      #
      # `merge_within` is `(budget, size)` from `_auto_merge`: as many runs as
      # it takes to fit, rather than every one -- or `EVERY_RUN`, its probe.
      budget = ({} if not merge_within
                else dict(fit_within=merge_within[0], size=merge_within[1]))
      self._descr_list = roll(self._descr_list,
                              min_count=options.merge_min_count,
                              max_arity=options.merge_max_arity, **budget)
      self._emit_loops = True

    self._name_operands(self._descr_list)
    from tensorforge.backend.instructions.memory import element_blocks
    if element_blocks.auto(context):
      # `sycl_element_blocks=auto`: the derivative's chain asked of the
      # kernel's operations, which a section's transfers do not show once
      # fission has cut the kernel (`element_blocks.chain_refusal`).
      context.element_chain = element_blocks.chain_refusal(self._descr_list)

    # Asked for and unavailable is an error, not a fallback.  A caller who
    # switched the traversal and silently got the other one would attribute
    # the grid-stride loop's numbers to the queue.
    if (context.get_user_options().launch_control
        and not context.target.launch_control()):
      hw = context.target.hw
      raise GenerationError(
          f'launch_control needs `clusterlaunchcontrol`, which is sm_100 and '
          f'above; this target is {hw.vendor} {hw.model}')
    prefer_launchcontrol = context.get_user_options().launch_control
    prefer_persistent = not prefer_launchcontrol
    # The vendor rule is the default and not the decision; it is carried by the
    # option's declaration, and a caller asking either way overrides it there,
    # so that a sweep can price both.
    # Under the explicit vector a preload and `prepare_operands` are two
    # answers to the same question -- how a batch-constant operator reaches
    # the instruction that reads it -- and the preload wins, leaving the
    # preparation inert.  That would be tolerable if preparing were free, but
    # it is opt-in and its cost is the caller's: a host that packs an operator
    # the kernel never reads has paid for nothing.  So there an asked-for
    # preparation beats a *default* preload, and only an asked-for preload
    # beats it back.
    #
    # Only there.  On AMD the two compose rather than compete -- a prepared
    # operator is read out of shared memory four steps at a time
    # (`tests/amd/test_amd_quads`) -- so the same subtraction would take away a
    # preload that is doing its job, and on a target where nobody has measured
    # the alternative.
    asked = context.get_asked_options().asked()
    prefer_preload = (context.get_user_options().preload_globals
                      and not prefer_launchcontrol
                      and not (_explicit_simd_lowering(context)
                               and context.get_user_options().prepare_operands
                               and 'preload_globals' not in asked))

    self._persistent_threading = prefer_persistent
    self._preload_globals = prefer_preload
    #: What a section starts from under `preload_by_section`: a section that
    #: gave its staging up does not give it up for the next one, which
    #: stages operands of its own.
    self._preload_wanted = prefer_preload
    # `preload_partial`: the operands that fit rather than all or none.  How
    # many of those taken a retry has dropped again, which were staged, and
    # which were candidates and are read from global memory.
    self._preload_partial = (prefer_preload
                             and context.get_user_options().preload_partial)
    self._preload_drop = 0
    #: How far `pack_operands='fit'` has had to tighten
    #: (`matrix.packing.fit_kinds`).  Raised a step per attempt whose images
    #: did not fit (`_tighten_packing`), and reset with the rest of the
    #: section's state when the next one starts.  Zero already offers `runs`
    #: before `rows`; what a level buys on top is the bitset, which is the
    #: one form that costs something.
    self._pack_level = 0
    #: The loosest level the section's next attempt may choose
    #: (`_choose_pack_level`): where the last one stopped once it did not fit.
    self._pack_floor = 0
    #: Whether a block may copy operator data a trip or a use at a time
    #: (`Section.streams`); reset per section in `generate`.
    self._streams_ok = True
    #: Whether the attempt's block failed for the group of `stage_group`
    #: multiplications alone (`_mults_for`).
    self._group_unfit = False
    self._preloaded = set()
    self._preload_left = set()
    #: The operands the section being built reads, by id, where
    #: `preload_by_section` limits its staging to them; None otherwise.
    self._section_reads: Optional[set] = None
    #: The most multiplications a block may hold, where the sections of a
    #: kernel staging what each reads planned different counts and are built
    #: again (`_generate_bound`); None otherwise.
    self._mults_cap: Optional[int] = None
    #: The launch every section runs under, once the sections are built.
    self._launch = None

    self._clusterlaunchcontrol = prefer_launchcontrol
    self._launch_control_depth = context.get_user_options().launch_control_depth

    if prefer_launchcontrol:
      # The queue answers with a CTA id nothing can predict, so the element a
      # transfer is moved ahead for is the one the queue answers next, read
      # off it at the top of the iteration (`BatchLoop._queried_loop`).  At
      # depth one that answer is asked for at the bottom of the iteration
      # before, and reading it at the top would wait for it with no body in
      # between.
      if (context.get_user_options().enable_wrap_loads
          and self._launch_control_depth < 2):
        raise GenerationError(
            'enable_wrap_loads under launch_control moves a transfer ahead for '
            'the element the queue hands out next, which at '
            'launch_control_depth 1 is asked for at the bottom of the '
            'iteration before and known only there; it needs '
            'launch_control_depth >= 2, or enable_wrap_loads=False')

  @property
  def built(self) -> 'Generator':
    """The generator whose build is this one's kernel: this one, unless it
    handed the build to another -- the configuration `Options.autotune`
    picked (`_autotune`), or a build the merge decision took over
    (`_take_over`).

    What a build lays down is that generator's.  This one answers for the
    kernel's surfaces and figures (`get_kernel`, `launch_config`,
    `metrics`, ...) from it, and anything else of the build -- its
    sections, its scopes -- is read off it (`_hand_over`).
    """
    built = self
    while built._built is not None:
      built = built._built
    return built

  @property
  def descr_list(self) -> List[OperationDescription]:
    """The operations the kernel was built from, a merged run as its
    loop."""
    return self.built._descr_list

  @property
  def tuned(self):
    """The configuration `Options.autotune` chose (`tuning.Candidate`), or
    None where it did not run."""
    return self.built._tuned

  @property
  def metrics(self) -> BuildMetrics:
    """What the build measured of what it laid down."""
    return self.built._metrics

  @property
  def resident_blocks(self) -> Optional[int]:
    """Blocks resident per SM under the resources that are known exactly --
    shared memory and threads -- or None before `generate`.  Not the
    register limit; see `_resident_blocks`."""
    return self.built._resident_blocks()

  @property
  def stack(self) -> int:
    """How many elements of the batch one multiplication of the build
    computes (`Options.stack_elements`): what a figure per multiplication is
    divided by to be one per element."""
    return self.built._stack

  @property
  def lanes(self) -> Optional[LaneConfig]:
    """The geometry the build settled on, or None before `generate`: with
    none asked for, what the deduction or the tuner arrived at.  Beside the
    other figures a caller reads back, because a harness that reports the
    geometry it passed in reports the question and not the answer."""
    return self.built._lane_config

  def set_kernel_name(self, name):
    self._base_kernel_name = name

  def flag_mode(self) -> FlagMode:
    """Whether this kernel takes a per-element flag mask, and how.

    The launcher signature follows from it, so a caller that emits the call
    site (a test driver, a frontend) has to be able to ask.
    """
    return self._flags

  def register(self):
    self._collect_tmp_matrices()
    self._populate_global_scope()
    self._embed_constants()

  def _set_threadconfig(self):
    # Into the regions as well: the default is a no-op, and only a blockwide
    # GlbToShrLoader overrides it -- the prologue's.
    mults = self._section.shr_mem_obj.get_mults_per_block()

    def walk(instrs):
      for instr in instrs:
        instr.set_threadconfig_pre(self._num_threads, mults)
        for region in instr.regions():
          walk(region)
    walk(self._section.stream)

  def _sibling(self, descrs=None,
               merge_within: Optional[tuple] = None,
               emit_loops: Optional[bool] = None,
               context: Optional[Context] = None) -> 'Generator':
    """A generator for this kernel, built to answer a question or to be taken
    over (`_take_over`).

    Same context, policy, lanes and attributes, and what was settled after
    construction -- a pinned name, the configuration the tuner picked -- so
    that it builds what this generator would.  It settles nothing again: it
    does not tune or merge, asks no compiler (`_check_outputs`), and
    announces no name.  `context`, where given, in place of this one's: the
    twin `_check_outputs` builds without the reads ahead.
    """
    other = Generator(self._given if descrs is None else descrs,
                      self._context if context is None else context,
                      self._thread_block_policy_type,
                      lanes=self._lanes, attrs=self._attrs,
                      merge_within=merge_within,
                      measure_pressure=self._measure_pressure)
    other._may_tune = False
    other._merge_decided = True
    other._checks_outputs = False
    other._announce_identity = False
    other._base_kernel_name = self._base_kernel_name
    # Built with the options of the PVC table's row, it finds them asked for
    # and takes no row itself, nor what the row says (`pvc_table.apply`).
    other._pvc_note = self._pvc_note
    other._tuned = self._tuned
    other._small_pick = self._small_pick
    other._element_twin = self._element_twin
    other._narrow_twin = self._narrow_twin
    other._owns_operators = self._owns_operators
    other._group_refusal = self._group_refusal
    other._may_ceiling = self._may_ceiling
    other._may_hold_less = False
    other._form_note = self._form_note
    if emit_loops is not None:
      other._emit_loops = emit_loops
    return other

  def _build_beside(self, other: 'Generator') -> None:
    """Build `other`, a sibling (`_sibling`), and leave the operands stored
    as they were.

    The builds of one list share the caller's tensors, and each states its
    storage on them: orders, packings, and through a merged run's stand-in
    its members'.  Found there, a storage is the caller's to a build, which
    goes by it -- but not through a stand-in, which says what its members
    said when it was made (`rolling._stand_in`): its body read the members
    plain that the build before had packed, and wrong.  So did SeisSol's
    `localFluxAll` with its face variants merged (the lanes rule's pick on
    PVC at orders 6 to 8), NaN behind the probe of `fission='auto'`, and so
    would a list some of whose runs are merged, behind the one written out
    (`_merge_by_written_out`).  The build that turns out to be the kernel
    states its storage again (`_take_over`).
    """
    before = self._operand_storage(self._given, self._descr_list)
    try:
      other.generate()
    finally:
      _store_as(before)

  @_collecting_rarely()
  def generate(self):
    self._warn_experimental()
    from tensorforge.toolchain import warn_of_igc
    warn_of_igc(self._context.target)
    self._check_addressing()
    self._check_destinations()
    # `row_packing` where no matrix module could take it (`rowpack.check`).
    from tensorforge.backend.instructions.compute import rowpack
    rowpack.check(self._context)
    tuned = self._autotune()
    if tuned is not None:
      # built, by the configuration the tuner picked -- which checks its own
      # reads ahead and announces its own name
      self._hand_over(tuned)
      return tuned.generate()
    # Copies for the per-element kernel `Options.form_dispatch` may build
    # beside this one, before any build stores its order on the tensors.
    self._hold_element_twin()
    self._ask_refusal()
    # And for the one on fewer lanes, where this one runs per element.
    self._hold_narrow_twin()
    # The name is announced once, for the build that is the kernel: after
    # the compiler confirmed or refused the reads ahead (`_check_outputs`).
    deferred, self._defer_announce = self._defer_announce, self._checks_outputs
    # Where the twin `_check_outputs` may build starts from.
    if ((self._checks_outputs and self._may_check_outputs())
        or self._may_merge_to_hold_less()):
      self._storage_asked = self._operand_storage(self._given, self._descr_list)
    try:
      if self._auto_merge():
        # built, by the generator this one has taken over
        built = None
      elif self._decide_fission():
        # built whole, by the probe `fission='auto'` decided by
        built = None
      else:
        self.register()

        self._deduce_num_threads()

        built = self._generate_on_lanes()
      if self._merge_to_hold_less():
        # built, with its repeated runs merged
        built = None
      if self._check_outputs():
        # built, by the twin without the reads ahead
        built = None
      self._check_storage()
    finally:
      self._defer_announce = deferred
    if self._checks_outputs:
      self._announce()
    return built

  def _generate_on_lanes(self):
    """Build the kernel on the lanes it is to have.  Where these were to hand
    each other nothing and one would wait for another all the same, a sibling
    on lanes that can is the kernel."""
    try:
      with self._lane_mapping():
        built = self._generate_bound()
    except LanesMeet:
      other = self._sibling(context=_with_options(self._context,
                                                  lane_a_point=False))
      other.generate()
      self._take_over(other)
      return None
    self._storage = self._stored_operands()
    return built

  def _may_merge_to_hold_less(self) -> bool:
    """Whether what a thread holds of this kernel may have its repeated runs
    merged (`_merge_to_hold_less`): on the target `scratch` counts it for, and
    not where the caller says how they are built or the kernel was timed as a
    row of the PVC table has it."""
    return (self._may_hold_less and self._pvc_note is None
            and scratch.serves(self._context.target)
            and self._context.get_user_options().merge_variants == 'auto')

  def _merge_to_hold_less(self) -> bool:
    """Merge the repeated runs of a kernel a thread holds much of, where it
    holds much less then (`scratch.merging_pays`).  True where this generator
    was taken over by that build."""
    if not self._may_merge_to_hold_less():
      return False
    final = self.built
    first = scratch.held(final)
    if first <= scratch.LEAST or final._element_group is not None:
      return False
    # The builds share the caller's tensors, and each names and stores them
    # its way.  The merged one starts from the operands as they were before
    # this build (`_merged`): the copies this one brings along, too, which
    # `_restore_storage` leaves as they are.
    stored = self._operand_storage(self._given, final._descr_list)
    merged = self._merged()
    if merged is not None and scratch.merging_pays(first,
                                                   scratch.held(merged)):
      return self._take_over(merged)
    final._name_operands(final._descr_list)
    _store_as(stored)
    return False

  def _merged(self) -> Optional['Generator']:
    """This kernel with every repeated run merged, from the operands as the
    caller stored them, or None where none repeats or it cannot be built."""
    # A run is found by how its operands are stored, too, and the kernel's own
    # build stored them its way.
    _store_as(self._storage_asked)
    opts = self._context.get_user_options()
    if not any(isinstance(d, ForDescr)
               for d in roll(list(self._given), min_count=opts.merge_min_count,
                             max_arity=opts.merge_max_arity)):
      return None
    other = self._sibling(merge_within=Generator.EVERY_RUN)
    other._form_note = 'its repeated runs merged'
    try:
      other.generate()
    except Exception:                         # noqa: BLE001
      return None
    return other.built

  def _check_outputs(self) -> bool:
    """`Options.wrap_outputs`' `auto` confirmed by the target's compiler.
    True where the kernel became the build without the reads ahead.

    The static price (`abstract_instruction.output_price`) estimates the
    finished body's registers, and the estimate does not see what tells a
    read ptxas holds from one it spills: SeisSol's order-5 F64 neighbor
    fluxes all estimate alike (200 -> 230 registers with the image), and two
    of the sixteen store 548 and 392 bytes of spill with the read ahead and
    run 1.23x to 1.31x on GH200 where the others run 0.82x to 0.99x
    (J-wrap16, Vista 1205720).  So where the kernel this generator settled on took a read
    (`BuildMetrics.outputs_taken`) and a compiler for the target is found,
    its twin without the option is built -- this kernel with
    `wrap_outputs='never'`, built as the merge and fission probes are
    (`_sibling`), with this build's runs and cuts and from the operands as
    the caller stored them -- both are compiled as the tuner compiles its
    candidates (`tuning.CompiledScore`), each read by its kernel's own entry
    functions in ptxas's report and not by a kernel the file holds besides
    (`toolchain.ptxas_entries`), and the reads stay where the build
    taking them stores at most `OUTPUT_SPILL_SLACK` bytes more spill than
    the twin (`Resources.spill_stores`) and keeps its blocks an SM where it
    would hold fewer than `OUTPUT_WARPS_FLOOR` warps an SM with them
    (`OUTPUT_KEEP_BLOCKS`); otherwise the twin is the kernel (`_take_over`).
    The verdict and the compiler's figures go into the wrap's report.

    The compiler is the one `toolchain.Nvcc.find` names -- `TF_NVCC`, else
    `NVCC`, else `nvcc` on `PATH` -- and has to be the one the kernel will be
    compiled with: ptxas versions part at the edge (SeisSol's order-8 F32
    `nodalFlux` under the device layout rule: 250 registers and no spill
    under CUDA 12.4, 255 and 728 bytes under 13.3).  Where none is found,
    the static price decides as before, the report as before too; where a
    build of the twin or a compilation fails, or anything here does, the
    static price's build stands, the reason in the wrap's report -- nothing
    is raised.
    """
    from tensorforge.backend.instructions import abstract_instruction as ai
    final = self.built
    if (not self._checks_outputs or not ai.OUTPUT_COMPILE_CHECK
            or not final._metrics.outputs_taken):
      return False

    def note(gen, said):
      gen._metrics.record_wrap([f'- outputs: compiler check: {said}'])

    if final._param_tables:
      # Tables registered by the caller name symbols of this build's own,
      # which a twin would not have.
      note(final, 'not asked, the build reads operand tables; the static '
                  'price stands')
      return False
    score = tuning.CompiledScore()
    try:
      found = score.available(final._context)
    except Exception:                         # noqa: BLE001
      found = False
    if not found:
      # As before the check, the report too.
      return False

    try:
      if self._storage_asked is not None:
        # Not as the build beside it stored them: from where it started, and
        # so before a merged run's stand-ins are made, which take over what
        # their members say (`rolling._stand_in`).
        _store_as(self._storage_asked)
      twin = final._sibling(merge_within=final._merge_within,
                            emit_loops=final._emit_loops,
                            context=_outputs_never(final._context))
      twin._base_kernel_name = (final._base_kernel_name
                                if final._name_pinned else None)
      twin._fission_pieces = final._fission_pieces
      twin._fission_at = final._fission_at
      twin.generate()
      taken = score.resources(
          tuning.Build(_OUTPUTS_TAKEN, final, final._context),
          entries=final.entry_functions())
      held = score.resources(
          tuning.Build(_OUTPUTS_HELD, twin.built, twin.built._context),
          entries=twin.built.entry_functions())
      # Warps a block of the kernel holds (`OUTPUT_WARPS_FLOOR`).
      block_warps = (final.lanes.num_threads
                     * final.launch_config().mults_per_block
                     // final._context.target.hw.vec_unit_length)
      why = (None if taken is not None and held is not None
             else 'the compiler failed on a build')
    except Exception as error:                # noqa: BLE001
      why = f'failed ({type(error).__name__}: {str(error)[:160]})'
    if why is not None:
      # The twin shares the caller's tensors and stored its own build on
      # them; this build's goes back (`_keep_written_out`, `_take_over`).
      final._name_operands(final._descr_list)
      final._restore_storage()
      note(final, f'{why}; the static price stands')
      return False

    def stored(said):
      # The spill stores, as the slack was measured, where the compiler
      # tells them from the loads; all it spilled otherwise.
      return (said.spill_stores if said.spill_stores is not None
              else said.spill_bytes or 0)

    spill = stored(taken) - stored(held)
    # A block the reads cost, where the build taking them is left with too
    # few warps an SM to cover what it waits on.
    warps = (None if taken.register_blocks is None
             else taken.register_blocks * block_warps)
    lost = (ai.OUTPUT_KEEP_BLOCKS and taken.register_blocks is not None
            and held.register_blocks is not None
            and taken.register_blocks < held.register_blocks
            and warps < ai.OUTPUT_WARPS_FLOOR)
    figures = (f'registers {held.registers} -> {taken.registers}, spill '
               f'stores {stored(held)} -> {stored(taken)} B, blocks an SM '
               f'{held.register_blocks} -> {taken.register_blocks} ({warps} '
               f'warps), without the reads and with them')
    if spill > ai.OUTPUT_SPILL_SLACK or lost:
      note(twin.built, f'refused, {figures}')
      self._take_over(twin)
      return True
    final._name_operands(final._descr_list)
    final._restore_storage()
    note(final, f'kept, {figures}')
    return False

  def _may_check_outputs(self) -> bool:
    """Whether this generator's build may take reads ahead the compiler is
    then asked about (`_check_outputs`): `Options.wrap_outputs` at `auto`,
    and the check on (`OUTPUT_COMPILE_CHECK`)."""
    from tensorforge.backend.instructions import abstract_instruction as ai
    from tensorforge.common.options import wrap_outputs_mode
    return bool(ai.OUTPUT_COMPILE_CHECK and wrap_outputs_mode(
        self._context.get_user_options().wrap_outputs) == 'auto')

  def _check_addressing(self) -> None:
    """Refuse, by name, an addressing the target's lowering cannot build.

    The index list (`Addressing.INDEXED`, `INDEXED_POINTER`) and the address
    parameters of an `ElementAddressing` are spelled for the kernels CUDA,
    HIP and SYCL take -- the SPMD lowering and the explicitly vectorized one
    alike.  The OpenMP and OpenCL lexics declare their operands from lists of
    their own (`TargetLexic.kernel_definition`), which know neither, and a
    kernel built for them anyway would read element `n` where the caller
    meant its entry of the list.
    """
    from tensorforge.common.vm.lexic import CudaLexic, HipLexic, SyclLexic
    lexic = self._context.target.lexic
    if isinstance(lexic, (CudaLexic, HipLexic, SyclLexic)):
      return
    for descr in self._descr_list:
      views = list(getattr(descr, 'matrix_list', lambda: [])())
      views += list(getattr(descr, 'side_reads', lambda: [])())
      for view in views:
        tensor = getattr(view, 'tensor', view)
        addressing = getattr(tensor, 'addressing', None)
        if addressing is None:
          continue
        if (addressing.kind.indexed()
            or addressing.kind is Addressing.SELECTED
            or not isinstance(addressing, Addressing)):
          raise GenerationError(
              f'{tensor.alias or tensor.name}: {addressing} addressing on '
              f'{self._context.target.backend}, whose lowering has no index '
              f'list and no address parameters; CUDA, HIP and SYCL have them')

  def _warn_experimental(self) -> None:
    """Say it where the kernel is for a backend that is not developed any
    further.  Python shows it once for every place that asks, however many
    kernels come from there."""
    backend = self._context.target.backend
    why = EXPERIMENTAL_BACKENDS.get(backend)
    if why is not None:
      import warnings
      warnings.warn(f'{backend}: {why}', ExperimentalBackendWarning,
                    stacklevel=3)

  def _check_destinations(self) -> None:
    """Refuse, by name, a result for a tensor that is stored otherwise than
    as the cells of its box (`Tensor.stored_otherwise`).

    A store goes to the place its element has in the box, whatever else the
    tensor says of itself.  Built, `Y = A X` with a `Y` stored by its
    non-zeros wrote the whole box over them: numbers in the places of
    others, and the last ones behind the end of the batch's element.  So did
    a temporary with a pattern, which is read by it.  Nothing states such a
    result so far, and an order is offered to operands alone
    (`MultilinearInstruction`).
    """
    for descr in self._descr_list:
      for operation in descr.operations():
        tensor = getattr(operation.writes(), 'tensor', None)
        how = None if tensor is None else tensor.stored_otherwise()
        if how is not None:
          raise GenerationError(
              f'{tensor.alias or tensor.name}: a result cannot go into a '
              f'tensor that is stored {how}; the kernel writes the cells of '
              f'its box {tensor.get_bbox()}, one number each, one after '
              f'another')

  def _check_index_list(self) -> None:
    """One index list per launch, and so one element count: refuse a kernel
    whose sections run over counts of their own (`count_heads`) and read the
    list, which would have to be as long as two of them at once."""
    heads = self.count_heads()
    symbols = list(self._scopes.get_global_scope().values())
    if len(heads) > 1 and self._reads_index_list(symbols):
      names = sorted(str(symbol.obj.alias or symbol.name) for symbol in symbols
                     if getattr(symbol.obj, 'addressing', None) is not None
                     and symbol.obj.addressing.indexed())
      raise GenerationError(
          f'{", ".join(names)}: addressed through the launch\'s index list, '
          f'in a kernel whose {len(heads)} sections run over element counts '
          f'of their own; the list is one per launch, as long as one count')

  @staticmethod
  def trial(descrs, context: Context,
            lanes: Optional[LaneConfig] = None) -> 'Generator':
    """`descrs` built at `lanes` to be asked about rather than emitted: with
    the register footprint of every body measured, and without announcing
    its name, since nothing it builds reaches a file -- nor asking the
    compiler about its reads ahead (`_check_outputs`), which the build the
    search settles on does; and as one function, whose registers and spills
    the compiler is asked for (`Options.ceiling_dispatch`).  What a search
    over configurations builds a candidate with (`tuning.build`,
    `lanes.search`)."""
    gen = Generator(descrs, context, lanes=lanes, measure_pressure=True)
    gen._announce_identity = False
    gen._checks_outputs = False
    gen._may_ceiling = False
    gen._may_hold_less = False
    gen.generate()
    return gen

  def _autotune(self) -> Optional['Generator']:
    """The generator for the configuration `Options.autotune` picks, to
    build this one's kernel; None where tuning does not apply or picks
    nothing.

    What the caller fixed stays fixed and the rest is still tuned: an explicit
    `lanes`, or `Options.lanes_per_mult`, pins that knob and leaves the others
    in the space.  Standing aside instead would turn tuning off for every
    caller that states one, and `tools/bench/build.py` states one for every
    build, so nothing measured through it would be tuned.

    The candidates are built from deep copies, because preparing and rolling
    leave their marks on the tensors; the pick is then built on the caller's
    own, which is where the host reads the storage from.  It settles nothing
    again -- its configuration is the pick -- and announces its name where
    this generator would have.
    """
    opts = self._context.get_user_options()
    if opts.autotune in ('', 'off') or not self._may_tune:
      return None
    # Unstacked: a candidate states its own stack, and a list stacked for
    # this generator's would be stacked whatever the candidate says.
    given = self._unstacked
    fixed = {}
    if self._lanes is not None:
      fixed['lanes'] = self._lanes
    elif opts.lanes_per_mult and 'lanes_per_mult' in opts.delta():
      # A count the target's default gives (`Preferences.lanes_per_mult`) is
      # a starting point, and the search stays free to leave it.
      asked = lane_config.requested(given, self._context)
      if asked is not None:
        fixed['lanes'] = asked
    # A stack or a matrix width the caller asked for is a decision as an
    # explicit geometry is, and pinned the same way.
    for name in ('stack_elements', 'matrix_columns'):
      if name in self._context.get_asked_options().asked():
        fixed[name] = getattr(opts, name)
    # A second kernel for small batches is the lanes rule's to pick, from
    # the candidates it builds anyway (`tuning.small_variant`).
    dispatch = ({} if opts.batch_dispatch > 0 and opts.autotune == 'lanes'
                else None)
    asked = {} if dispatch is None else {'dispatch': dispatch}
    pick = tuning.autotune(lambda: copy.deepcopy(given), self._context,
                           mode=opts.autotune, budget=opts.autotune_budget,
                           cache=opts.autotune_cache or None,
                           fixed=fixed or None, generate=Generator.trial,
                           **asked)
    if pick is None:
      return None
    tuned = Generator(given, pick.context(self._context),
                      self._thread_block_policy_type, lanes=pick.lanes,
                      attrs=self._attrs,
                      measure_pressure=self._measure_pressure)
    tuned._may_tune = False
    tuned._may_hold_less = False
    tuned._announce_identity = self._announce_identity
    tuned._base_kernel_name = self._base_kernel_name
    tuned._tuned = pick
    small = (dispatch or {}).get('small')
    # Its context is the caller's with its own options on top, as the pick's
    # is; its descriptors are copied now, while the caller's tensors are as
    # the caller left them -- the pick's build stores its own order on them,
    # and a build from copies made after it would inherit that.  The holder
    # goes to every sibling the merge decision builds of the pick, so that
    # the small kernel is built once (`_attach_small`).
    if small is not None:
      memo = {}
      holder = {'descrs': copy.deepcopy(given, memo), 'memo': memo}
      # With what a launch of one wave's chain wants on top, where the caller
      # did not ask otherwise (`tuning.SMALL_BATCH_OPTIONS`).
      asked = dict(self._context.get_asked_options().asked())
      extra = {name: value for name, value in tuning.SMALL_BATCH_OPTIONS.items()
               if name not in asked and name not in dict(small.options)}
      tuned._small_pick = (small, small.context(self._context, **extra),
                           holder)
    return tuned

  def _auto_merge(self) -> bool:
    """Merge repeated runs where the kernel written out crowds the
    instruction cache (`merge_variants='auto'`, the default).  True where
    this generator was built here -- it then holds the merged kernel, or the
    written-out one a probe built.

    The size that matters is the one the emitter lays down (`code_units`),
    and that is known only once it has.  Past `merge_icache_fraction` of the
    target's instruction cache, runs are merged as many as it takes to fit,
    largest saving first (`rolling.roll`, `fit_within`), a run's share of the
    size taken to be its share of the arithmetic -- a split of a measured
    size, not a model of one such as a line count fitted to one SeisSol
    corpus.

    The list written out is the most expensive build of it, and the one the
    decision exists to avoid, so the first probe merges every run it can,
    which is the cheapest build, and the written-out size is bounded from it.
    From below by what it laid down (`code_units`): merging only shrinks the
    code.  From above by what it would have laid down with every run written
    out (`written_code_units`): a merged run's loop counted once per trip and
    without a counter, where the runs written out share what their copies
    compute in common.  On SeisSol at orders 4 and 6 in single precision for
    gfx942 and sm_86, the 656 kernels with a repeated run hold both bounds,
    the upper one up to 85 % above the size written out.

    Where the upper bound fits, nothing is merged and this generator builds
    the list as given.  Where even the lower bound takes every run, every run
    is merged, since the runs it takes only grow with the size, and the probe
    is the build.  So it is where the arithmetic each trip has to have of its
    own takes every run (`_least_written_out`), the other bound from below:
    a run's loop is a small part of what a probe of a few long runs lays
    down.  Between the two sides only the written-out size says, and the
    list is built written out to find it (`_merge_by_written_out`) -- 24 % of
    those kernels by the first two bounds, against every one of them
    otherwise.

    Written out, the list starts from what the probe stored.  An order is
    offered for the one operation that reads a constant
    (`MultilinearInstruction._offer_order`), and there that is a run's body.
    It holds for every trip of the run, which are the products that read the
    constant in the list written out, and all of them: what is read under
    another name as well the probe stores nothing for (`read_by_names`).  On
    its own the list would leave a constant plain that several of its
    products read, as SeisSol's order-4 `projectToDR` in single precision
    does on gfx942, with four columns of it in one load by the probe's order.

    Nothing to decide where nothing repeats or where the target states no
    instruction cache.  And nothing merged where merging fails: a default is
    not entitled to break a kernel that builds without it.  Where the probe
    fails, the decision is made from the list written out; where the runs it
    takes fail, the kernel is built written out, with a warning -- SeisSol's
    `gpu_derivative`, whose merged chain carries each derivative into the
    next, needs it.  Asked for with `merge_variants=1`, a failure is a
    failure.
    """
    opts = self._context.get_user_options()
    if opts.merge_variants != 'auto' or self._merge_decided:
      return False
    self._merge_decided = True
    hw = self._context.target.hw
    capacity = getattr(hw, 'icache_size', None)
    if not capacity:
      return False
    from tensorforge.analysis.cost import list_flops
    from tensorforge.analysis.icache import code_bytes
    everything = roll(list(self._given), min_count=opts.merge_min_count,
                      max_arity=opts.merge_max_arity)
    if not any(isinstance(d, ForDescr) for d in everything):
      return False
    # Deferred to the multi-element plan, as `_decide_fission` is, where
    # merging would cost it its form: the list built written out, no probe.
    refused = element_group.merge_refusal(
        [op for d in self._given for op in d.operations()],
        [op for d in everything for op in d.operations()], self._context)
    if refused is not None:
      self._merge_note = refused
      return False

    context = self._context
    given = self._operand_storage(self._given, self._descr_list)
    decided = dict(context.swizzle_decisions)
    probe = self._sibling(merge_within=Generator.EVERY_RUN)
    try:
      probe.generate()
    except Exception:
      return self._merge_by_written_out(given)
    budget = opts.merge_icache_fraction * capacity
    above = code_bytes(probe.metrics.written_code_units, hw)
    below = code_bytes(probe.metrics.code_units, hw)
    fits = (above is None or below is None or above <= budget
            or not list_flops(list(self._given)))

    def takes_every_run(size) -> bool:
      return (size > budget
              and len(self._runs_to_merge(budget, size)) == len(everything))

    every_run = not fits and (
        takes_every_run(below) or takes_every_run(
            code_bytes(self._least_written_out(probe), hw)))
    if context.cut_short and not every_run:
      # The kernel need not be this probe, and the size of a body left as it
      # was first built does not say which one it is.  From the start, in
      # full.
      self._build_in_full()
      context.swizzle_decisions = decided
      _store_as(given)
      self._merge_decided = False
      return self._auto_merge()
    if fits:
      return self._keep_written_out()
    if every_run:
      return self._take_over(probe)
    return self._merge_by_written_out(given, merged=probe)

  def _least_written_out(self, merged: 'Generator') -> float:
    """The code units of the arithmetic this list lays down at least written
    out, by `merged`, its build with every run merged; 0 where that build
    does not say.

    A merged run lays its products and sums down once for all of its trips
    (`BuildMetrics.written_work` counts them once a trip), and written out
    each trip has its own, the numbers it multiplies being no other trip's.
    What the list written out may leave out against that is an operation two
    trips have in common, the products with a zero of its own operator that a
    trip shares with one whose operator holds a number there, and products by
    equal numbers, which its code can spell out trip by trip.  So the count
    is taken for the share of its flops the list cannot do without
    (`cost.least_flops`), and nothing but arithmetic is counted: of SeisSol's
    kernels with a repeated run, at orders 3 to 8 on sm_100, that is a fifth
    to a quarter of the list written out in the median and less than half of
    it at most.  It decides the order-8 `projectTracesToDR`, whose code
    written out is six times what takes every run and takes 27 s to build, by
    a merged build of 3 s.

    Not where one statement may be several products -- a matrix instruction's
    tile, or AMD's packed pair --, which the merged build need not take where
    the list written out does; and not for a build of several elements a
    multiplication, whose statements hold as many elements as its form
    chose."""
    from tensorforge.analysis.cost import least_flops
    from tensorforge.analysis.pipeline import executed_flops
    from tensorforge.backend.instructions.compute.primitives import nvidia
    if (str(self._context.target.hw.vendor).lower() != 'nvidia'
        or nvidia.enabled(self._context)
        or merged.built._element_group is not None):
      return 0
    performed = executed_flops(merged)
    if not performed:
      return 0
    share = min(1, least_flops(self._descr_list) / performed)
    return share * (merged.metrics.written_work or 0)

  def _keep_written_out(self) -> bool:
    """Leave this generator to build the list as given, after a probe.

    The probes share the caller's tensors, and naming the operands is the
    one thing a build does to them that depends on the list built: a merged
    list holds fewer temporaries, so the one a probe named `t2` is `t8`
    written out.  They are named again, for the list this generator builds.
    """
    self._name_operands(self._descr_list)
    return False

  def _take_over(self, other: 'Generator') -> bool:
    """Hand the build to `other`, built, with the operands named and stored
    as the build named and stored them (`_keep_written_out`,
    `_restore_storage`), and register its name.

    As the generator did that built it, which need not be `other`: a probe
    of the merge decision may have handed its own build on, to the kernel
    `fission='auto'` built whole (`_take_over_whole`), and then holds no
    storage to state.  SeisSol's order-6 `fluxLocalAll` of the
    viscoacoustic anelastic system on sm_90 came out wrong in every value
    that way, its operators stored as the list written out had left them."""
    self._hand_over(other)
    other = self.built
    other._name_operands(other._descr_list)
    other._restore_storage()
    self._announce()
    return True

  def _table_head(self, tensor) -> int:
    """How many zeros the table of the operand `tensor` begins with."""
    return (Generator.COPY_HEAD
            if any(other is tensor for other in self._read_ahead) else 0)

  def _settle_module_operands(self) -> None:
    """Name each operator copy after the numbers its table holds, in the
    order the build laid it out (`Tensor.storage_values`), and keep the table
    for the file (`module_table_definitions`).

    After the build, because the order is the reader's and is decided while
    it is built (`_offer_order`).  After the numbers, because a file holds
    every kernel of a yateto module: two kernels with the same copy define
    it once, and two with different ones never share a name.  The bodies
    spell the placeholder they were built with; the text takes the name
    (`_name_module_operands`)."""
    self._module_tables = {}
    self._module_names = {}
    for tensor in self._module_operands:
      if self._scopes.get_symbol(tensor) is None:
        continue
      values = tensor.storage_values()
      if values is None:
        raise InternalError(
            f'{tensor.alias}: a copy the file defines has no numbers to '
            f'define it with')
      if tensor.storage_order is None:
        # A copy no order was laid over is read as the operator is, and the
        # matrix path reads whole tiles of rows: past the box's last column
        # by up to a tile's rows -- in the caller's buffer a harmless read of
        # rows nobody stores, past the end of a table an index out of range.
        values = tuple(values) + (0.0,) * Generator.COPY_TAIL
      # The kernel takes the address of the first number behind the zeros
      # (`Tensor.get_offset_to_first_element`).
      values = (0.0,) * tensor.table_head + tuple(values)
      datatype = tensor.datatype or self._context.fp_type
      name = module_table_name('op', datatype, values)
      # The tensor keeps the placeholder: a build again names its symbols
      # after it, and the text is what takes the name.
      self._module_names[self._scopes.get_symbol(tensor).name] = name
      self._module_tables[name] = (datatype, tuple(values))

  def _settle_own_operands(self) -> None:
    """Where the kernel owns its operators (`_owns_operators`), a table of the
    generated file for each batch-constant operand it only reads and has the
    numbers of, in the order the build laid it out (`Tensor.storage_values`).
    And in every kernel, one for a family whose numbers are in the code
    (`Residence.CODE`): which member an element reads it says by a number of
    its own, so that the member has an address (`Tensor.selection`), and
    nobody passes the family's.

    The build is the one an operand in memory gets, to the letter: the kernel
    binds the operand's name to the table where it otherwise takes the
    parameter of that name (`_own_bindings`), and its launcher ignores the
    pointer the caller passes.  Behind each table as many zeros as behind an
    operator copy no order was laid over (`_settle_module_operands`): a lane
    past the operand's last row may read there, which in the caller's buffer
    is a harmless read.  Ahead of it the zeros for a lane ahead of the first
    row (`_table_head`)."""
    self._own_tables, self._own_names = {}, {}
    self._own_unread = set()
    copies = frozenset(self._module_tables)
    from tensorforge.common.basic_types import DataFlowDirection
    families = {id(tensor.selection.family) for tensor in self._matrix_list
                if getattr(tensor, 'selection', None) is not None}

    def owned(symbol) -> bool:
      tensor = symbol.obj
      if getattr(tensor, 'residence', None) is Residence.CODE:
        return id(tensor) in families
      return (self._owns_operators and symbol.stype == SymbolType.Batch
              and not passed_by_value(symbol) and _tabled(tensor)
              and getattr(tensor, 'residence', None) is Residence.MEMORY
              and tensor.addressing == Addressing.NONE
              and tensor.direction == DataFlowDirection.SOURCE)

    for symbol in filter(owned, self._scopes.get_global_scope().values()):
      tensor = symbol.obj
      values = tensor.storage_values()
      if values is None:
        continue
      head = self._table_head(tensor)
      values = ((0.0,) * head + tuple(values)
                + (0.0,) * Generator.COPY_TAIL)
      datatype = tensor.datatype or self._context.fp_type
      name = module_table_name('op', datatype, values)
      self._module_tables[name] = (datatype, values)
      self._own_tables[id(tensor)] = f'&{name}[{head}]' if head else name
      if name not in copies:
        self._own_names[id(tensor)] = name
        self._own_unread.add(name)

  def _own_bindings(self, read: Optional[set]) -> List[str]:
    """The operands of the kernel's own tables (`_settle_own_operands`) under
    the names their parameters would have, for the head of a function's
    body: a declaration for each name in `read`, those the bodies take from
    around them, or for every one where they do not say (None).  An operator
    the bodies read in another form -- its nonzeros' tables, or literals in
    the text -- leaves its name unread, and a table that no function reads by
    any name is left out of the file."""
    lexic = self._context.target.lexic
    lines = []
    for symbol in self._scopes.get_global_scope().values():
      table = self._own_tables.get(id(symbol.obj))
      if table is None:
        continue
      if read is not None and symbol.name not in read:
        continue
      self._own_unread.discard(self._own_names.get(id(symbol.obj)))
      datatype = symbol.obj.datatype or self._context.fp_type
      pointer = lexic.pointer_type(f'{datatype}', pir.MemSpace.CONSTANT,
                                   readonly=True, const=True)
      lines.append(f'{pointer} {symbol.name} = {table};')
    return lines

  def _name_module_operands(self, text: str) -> str:
    """`text` with each copy's placeholder spelled as its name
    (`_settle_module_operands`) where it names the table.  Not in a
    binding's name (`glb_...`): two copies with the same numbers are one
    table, and their bindings two declarations, which have to differ."""
    names = self._module_names
    if not names:
      return text
    return re.sub(rf'(?<!\w){Generator.COPY_PLACEHOLDER}\d+\b',
                  lambda m: names.get(m.group(0), m.group(0)), text)

  def _stored_operands(self) -> Dict[int, tuple]:
    """Each operand of this build with its `_STORAGE_FIELDS` as the build
    left them -- for a merged run's stand-in, its members too, which are the
    tensors the host lays out."""
    stored = {}
    for matrix in self._matrix_list or ():
      for tensor in (matrix,) + tuple(getattr(matrix, 'variant_members', ())):
        if getattr(tensor, 'residence', None) is Residence.MODULE:
          continue
        stored[id(tensor)] = (tensor, tuple(getattr(tensor, field)
                                            for field in _STORAGE_FIELDS))
    return stored

  def _restore_storage(self) -> None:
    """Store the operands again as this build stored them.

    The builds of one list share the caller's tensors, and what the host
    lays out is what they say in the end: not this build's storage once
    another was built, or the caller's was put back (`_build_beside`).  The
    list written out, say, packs each member of a run by its own numbers
    where the merged build packed them alike (`pack_union`): a merged kernel
    taken over after it read every member through one packing where the host
    laid each out by another.  SeisSol's order-6 `localFluxAll` on gfx942 at
    32 lanes, without matrix cores, came out wrong in every value that way --
    face operators of 196 and 616 slots read as 812.
    """
    _store_as(self._storage)

  def _operand_storage(self, *lists) -> Dict[int, tuple]:
    """Every operand the description `lists` read or write -- and the members
    of a merged run's stand-in -- with its `_STORAGE_FIELDS` as they stand
    now, for `_store_as` to put back."""
    stored = {}
    for descrs in lists:
      for descr in descrs or ():
        views = list(descr.matrix_list()) + list(descr.side_reads())
        for view in views:
          matrix = getattr(view, 'tensor', view)
          for tensor in ((matrix,)
                         + tuple(getattr(matrix, 'variant_members', ()))):
            stored[id(tensor)] = (tensor, tuple(
                getattr(tensor, field) for field in _STORAGE_FIELDS))
    return stored

  def _reads_stand_ins(self) -> bool:
    """Whether this build's text reads the members of a merged run through
    the run's stand-ins: where a run is emitted as a loop, and not expanded
    into its iterations (`_emit_ir`, `_emit_element_group`)."""
    return self._emit_loops and self._element_group is None

  def _check_storage(self) -> None:
    """Refuse a kernel whose text reads an operand otherwise than the host is
    told to store it.

    Neither shows it.  A body spells the addresses an operand's
    `_STORAGE_FIELDS` give it while it is built, and the host fills the
    buffer by what the tensor says once the kernel is there
    (`Tensor.storage_map`, the frontend's `layout_offerings`).  In between,
    every build of the list states a storage of its own on the same tensors
    (`_build_beside`), the kernel may be another generator's (`_take_over`),
    and a merged run's body goes by a stand-in, a tensor apart from the
    members the host stores (`MultilinearInstruction._offer_packing`).

    So each section keeps what its body was built by (`Section.stored`), and
    that is held against the tensors here, a stand-in's and the box it is
    addressed over against its members': whatever was built, taken over or
    put back on the way.  The kernel small batches run goes by copies of the
    operands: its own generator holds it to those, and `_adoption` those to
    the operands.
    """
    built = self.built
    through = built._reads_stand_ins()
    for index, section in enumerate(built._sections):
      for tensor, read in section.stored.values():
        members = getattr(tensor, 'variant_members', ())
        if members and not through:
          continue
        for buffer in members or (tensor,):
          apart = _stored_apart(read, tuple(getattr(buffer, field)
                                            for field in _STORAGE_FIELDS))
          if buffer.get_bbox() != tensor.get_bbox():
            apart.append('bbox')
          if apart:
            raise InternalError(
                f'section {index} reads {buffer.alias or buffer.name}'
                f'{" as a member of a merged run" if members else ""} stored '
                f'otherwise than the host is told to store it '
                f'({", ".join(apart)})')

  def _hand_over(self, other: 'Generator') -> None:
    """Make `other` the generator that builds this one's kernel (`built`).

    What this one set up for a build of its own goes with it: its sections
    and scopes, read off it, would be an empty build taken for the kernel's.
    """
    self._built = other
    self._sections = self._section = self._scopes = None

  def _runs_to_merge(self, budget, size) -> list:
    """The list with as many runs merged as a written-out `size` takes to fit
    `budget`, a run's share of it its share of the arithmetic.  A run merged
    is a strictly shorter list, so two answers of one length are the same
    runs."""
    from tensorforge.analysis.cost import list_flops
    opts = self._context.get_user_options()
    whole = list_flops(list(self._given))

    def share(descrs):
      return size * list_flops(list(descrs)) / whole

    return roll(list(self._given), min_count=opts.merge_min_count,
                max_arity=opts.merge_max_arity, fit_within=budget, size=share)

  def _build_in_full(self) -> None:
    """From here on a body is built to its end, whether or not it needs more
    registers than a kernel may to be taken (`Context.refused_past`)."""
    self._context.refused_past, self._context.cut_short = None, False

  def _written_out(self, size_alone: bool = False
                   ) -> Tuple['Generator', Optional[float]]:
    """The list written out, built beside this generator, and how long its
    code is, in bytes.

    With `size_alone`, where nothing but that is asked of it, a body over its
    registers is not built again: it would read more and be no shorter
    (`_reread_if_over_budget`).  `Context.left_over` says whether one was."""
    from tensorforge.analysis.icache import code_bytes
    context = self._context
    context.size_alone, context.left_over = size_alone, False
    probe = self._sibling()
    try:
      self._build_beside(probe)
    finally:
      context.size_alone = False
    return probe, code_bytes(probe.metrics.code_units, context.target.hw)

  def _merge_by_written_out(self, given: Dict[int, tuple],
                            merged: Optional['Generator'] = None) -> bool:
    """The merge decision from the list written out.

    The written-out build is the kernel where it fits: this generator takes
    it over rather than building the same list again -- unless the build
    would differ from it: where it was told to emit loops, or was handed
    operand tables (`register_param_table`), which name symbols of its own.
    Past the budget, the runs it takes are built; `merged`, a build of every
    run, is taken over where that is what they are.

    Each starts from what the probe stored (`_auto_merge`).  `given` is how
    the operands were stored ahead of it (`_operand_storage`): where the list
    starts again that does not build on that.
    """
    from tensorforge.analysis.cost import list_flops
    from tensorforge.analysis.icache import code_bytes
    opts = self._context.get_user_options()
    hw = self._context.target.hw
    # The size asked for is that of a build in full.
    self._build_in_full()
    budget = opts.merge_icache_fraction * hw.icache_size
    whole = list_flops(list(self._given))

    def takes_every_run(size) -> bool:
      if size is None or size <= budget or not whole:
        return False
      everything = roll(list(self._given), min_count=opts.merge_min_count,
                        max_arity=opts.merge_max_arity)
      return len(self._runs_to_merge(budget, size)) == len(everything)

    # Nothing but its size where that is likely to have every run merged:
    # elsewhere the list may be the kernel, and is built once.
    likely = merged is not None and takes_every_run(
        Generator.WRITTEN_OUT_LEAST
        * code_bytes(merged.metrics.written_code_units, hw))
    try:
      probe, size = self._written_out(size_alone=likely)
      if self._context.left_over and not takes_every_run(size):
        probe, size = self._written_out()
    except Exception:
      _store_as(given)
      return self._keep_written_out()
    if size is None or size <= budget or not whole:
      if self._emit_loops != probe._emit_loops or self._param_tables:
        return self._keep_written_out()
      return self._take_over(probe)
    if merged is not None and takes_every_run(size):
      return self._take_over(merged)

    def share(descrs):
      return size * list_flops(list(descrs)) / whole

    # Built as a sibling first, so that a failure leaves this generator as it
    # was; taken over whole where it succeeds, rather than built again.
    rebuilt = self._sibling(merge_within=(budget, share))
    try:
      self._build_beside(rebuilt)
    except Exception as error:
      import warnings
      warnings.warn(
          f'merging the repeated runs failed ({type(error).__name__}: '
          f'{str(error)[:200]}); built written out instead',
          MergeFallbackWarning, stacklevel=4)
      return self._keep_written_out()
    return self._take_over(rebuilt)

  def _announce(self) -> None:
    """Register the name of a build taken over from a sibling, which did
    not announce it -- once `generate` has settled which build is the
    kernel (`_defer_announce`)."""
    if self._announce_identity and not self._defer_announce:
      registry().register(self.get_base_name(), self.unnamed_source(),
                          self.descr_list)

  def _generate_bound(self):
    # One allocator for every value name the kernel's bodies hand out, made
    # before the first body is built: the names are unique per file, and the
    # bodies are built section by section well before the writer exists.
    self._names = VarAlloc()
    descrlist = []
    currlist = []
    barrier = []
    blocks = []
    for descr in self._cut_for_fission(self._descr_list):
      block = bool(getattr(descr, 'blockBarrier', lambda: False)())
      if descr.barrier():
        # avoid empty sections
        if len(currlist) > 0:
          descrlist += [currlist]
          barrier += [descr.trueBarrier()]
          blocks += [block]
        elif len(barrier) > 0:
          barrier[-1] = barrier[-1] or descr.trueBarrier()
          # The same elements on either side only where every barrier
          # between says so: a fence would rotate the next section.
          blocks[-1] = blocks[-1] and block
        currlist = []
      else:
        currlist += [descr]
    if len(currlist) > 0:
      descrlist += [currlist]
      barrier += [False]
      blocks += [False]

    # How an operand is stored is one decision for the kernel -- the host
    # lays it out once -- and a section is built before the next one
    # exists, so what one offers an operand cannot ask the readers of the
    # others (`MultilinearInstruction._offer_order`).  Each is told which of
    # its operands another section reads (`Tensor.read_elsewhere`), and
    # which of them a section built before it read already, as they were
    # stored then (`Tensor.read_before`).
    reading = sections_reading(descrlist)
    writing = sections_writing(descrlist)
    # Nor can an offer ask the readers an operand has under another name: it
    # looks at those of its own symbol, and a merged run reads its members
    # through a stand-in's.  Two runs over the same operators, or a run and a
    # product that stands alone, would each store them for itself, the one
    # asked last over the others.  So what is read under two names counts as
    # read elsewhere, before and behind, and stays as the caller stored it.
    names = (read_by_names(self._descr_list) if self._reads_stand_ins()
             else {})
    shared = {key for key, under in names.items() if len(under) > 1}
    by_section = (len(descrlist) > 1 and
                  self._context.get_user_options().preload_by_section)
    # The operands' storage before any section stores them, for a build
    # again under a cap on the multiplications a block holds, or without the
    # pointers that some of the loops got.
    stored = (self._operand_storage(self._given, self._descr_list)
              if by_section and self._mults_cap is None
              or len(descrlist) > 1 and scratch.serves(self._context.target)
              else None)
    for position, (codesection, lastbarrier, lastblock) in enumerate(
        zip(descrlist, barrier, blocks)):
      for tensor, where in reading.values():
        tensor.read_elsewhere = (bool(where - {position})
                                 or id(tensor) in shared)
        tensor.read_before = (any(w < position for w in where)
                              or id(tensor) in shared)
      # And which of them a section built before it wrote: what an
      # accumulation reads from one is the kernel's own, not an output the
      # caller hands in (`MultilinearBuilder._output_ahead`).
      for tensor, where in writing.values():
        tensor.written_before = any(w < position for w in where)
      # What the section stages and streams of the batch-constant operands,
      # under `preload_by_section`: what it reads (`_reads_here`).
      self._section_reads = ({id(tensor) for tensor, where in reading.values()
                              if position in where} if by_section else None)
      if by_section:
        self._preload_globals = self._preload_wanted
      self._preload_drop = 0
      self._pack_level = 0
      self._pack_floor = 0
      # Whether the block may copy operator data in a trip or a use at a
      # time (`Section.streams`), which takes one group of `stage_group`
      # multiplications a block: not once that group has failed to fit.
      self._streams_ok = True
      # Two attempts, with the operators preloaded and without -- or, under
      # `pack_operands='fit'`, one more per tighter packing, and under
      # `preload_partial` one more per operator dropped.  Each failed attempt
      # tightens the packing, drops an operator or gives up preloading, each
      # only ever in one direction, and an attempt without preloading ends the
      # loop, so it ends.
      while True:
        scopecnt = self._scopes.get_num_scopes()
        self._scopes.add_scope()
        self._section = Section()
        self._group_unfit = False

        self._emit_global_ir()
        self._emit_ir(codesection)
        self._section.ir = _wait_for_transfers(self._section.ir)
        if self._context.get_user_options().mma_d_layout:
          # The products that add into one output, summed in the matrix
          # instruction's layout from the first to the last (`dchain`).
          from tensorforge.backend.instructions.compute import dchain
          self._section.ir = dchain.link(self._context, self._section.ir)

        options = self._context.get_user_options()
        if (options.stream_shards and options.preload_shards
            and self._streams_ok and self._operators_past_block()):
          # What of the operators does not fit is copied in for every element
          # by the whole block (`Options.stream_shards`), which then takes
          # the elements as one group, as for the members a trip copies in.
          self._section.streams = True
        index = len(self._sections)
        start, stride = self._section_traversal(index)
        group = self._group_size(index, start)
        if index and self._sections[-1].block_barrier:
          self._section.count_index = self._sections[-1].count_index
        else:
          self._section.count_index = index
        loop = BatchLoop(context=self._context,
                         section_index=index,
                         mode=self._batch_loop_mode(),
                         start=start,
                         stride=stride,
                         region=self._section.ir,
                         flags=self._flags,
                         queue_depth=self._launch_control_depth,
                         group_size=group,
                         # The element group is the block, whatever a warp
                         # of it is of a wave.
                         narrow_group=self._element_group is None
                         and self._num_threads
                         < self._context.target.hw.vec_unit_length,
                         stack=self._stack,
                         wave_rows=self._group_wave_rows(group),
                         count_index=self._section.count_index,
                         trip=(Trip.ELEMENT if self._element_group is None
                               else Trip.LANE_GROUP
                               if self._element_group.lanes
                               else Trip.ELEMENT_GROUP),
                         producer_rows=(0 if self._element_group is None
                                        else self._element_group.producers),
                         element_rows=(None if self._element_group is None
                                       or self._element_group.lanes
                                       else self._element_group.rows),
                         schedule=self._tile_schedule(),
                         lane_map=self._lane_map())

        self._section.stream = (list(self._section.global_ir) + [loop]
                                + list(self._section.post_ir))

        # Final sync for persistent threads: it guards the next iteration's
        # writes against the previous iteration's reads, which the barrier
        # placement (`pir.barriers`) would otherwise meet at the head of the
        # body -- here it is one barrier per element whatever the body does.
        #
        # `LAUNCHCTRL` is excluded, and not because it needs the separation less.
        # It gets it from the hand-off, which carries a block barrier outside the
        # size guard between one element's body and the next.  Appending a second
        # one puts it *inside* that guard, where the rows of a block decide the
        # predicate differently and a barrier is reached by some of them only.
        if self._persistent_threading and not self._lanes_apart:
          loop.append(SyncThreads(self._context, self._num_threads))

        self._declare_buffers(self._section)
        settled = self._settle_storage()
        if self._place_section(index) and settled:
          break
        if self._section.streams and self._streams_ok and self._group_unfit:
          # The group the copies of a trip or a use need (`_mults_for`) holds
          # more than the block's shared memory: the section is built again
          # with nothing copied so -- what does not fit for the whole loop
          # read from global memory, as without `stream_shards`.  At order 8
          # in single precision on gfx1150 SeisSol's derivative took 23 kB a
          # multiplication, and the group of eight 187 kB of 64.
          self._streams_ok = False
          while scopecnt < self._scopes.get_num_scopes():
            self._scopes.remove_scope()
          continue
        if not self._section.preload:
          self._refuse_unplaced()
        # The preloaded operators left no room for one multiplication: the
        # check that admitted them compares against the block's limit before
        # anything per multiplication is known.  So the section is built again
        # without them, which is what the check would have decided had it
        # known -- and the operators are read from global memory, as they are
        # wherever they do not fit.
        while scopecnt < self._scopes.get_num_scopes():
          self._scopes.remove_scope()
        if self._tighten_packing():
          # A smaller operator before a dropped one: `pack_operands='fit'`
          # asks for the loosest form that still fits, so the answer to
          # "they do not fit" is the next form down -- and only once there
          # is none left does an operator have to go.
          pass
        elif self._preload_partial and len(self._preloaded) > 1:
          # One operator fewer rather than none.
          self._preload_drop += 1
        else:
          self._preload_globals = False

      if lastbarrier:
        if self._launch_cuts():
          self._section.launch_cut = True
        else:
          self._section.barrier = True
      if lastblock and not lastbarrier:
        self._section.block_barrier = True

      while scopecnt < self._scopes.get_num_scopes():
        self._scopes.remove_scope()
      self._section.stored = self._operand_storage(codesection)
      self._sections += [self._section]

    if by_section and self._mults_cap is None:
      # One launch serves every section, and they have to agree on how many
      # multiplications a block holds (`_make_launch_config`).  Staging what
      # each reads, they plan by shared memory of their own, and may not: all
      # of them are built again under the fewest any of them planned, from
      # the operands' storage as it was before the first build.
      mults = {s.shr_mem_obj.get_mults_per_block() for s in self._sections}
      if len(mults) > 1:
        self._mults_cap = min(mults)
        self._sections = []
        _store_as(stored)
        return self._generate_bound()

    if lane_bases_in_part(self._context, [s.body for s in self._sections],
                          self._num_threads):
      # Every loop is addressed from the lanes' own places, or none is.
      self._sections = []
      self._preload_globals = self._preload_wanted
      _store_as(stored)
      self._context.no_lane_bases = True
      try:
        return self._generate_bound()
      finally:
        self._context.no_lane_bases = False

    # Write the source before naming it: the name is the digest of what comes
    # out, so it cannot be known until it has.  Everything the three emitters
    # would spell as the name spells the placeholder instead, and
    # `_resolve_identity` puts the real one in afterwards.
    pinned = self._base_kernel_name is not None
    self._name_pinned = pinned
    if not pinned:
      self._base_kernel_name = Generator.NAME_PLACEHOLDER

    self._check_index_list()
    self._settle_module_operands()
    self._settle_own_operands()
    self._launch = self._make_launch_config()
    self._attach_small()
    self._settle_ceiling()
    self._place_grid_wait()
    self._generate_kernel()
    if self._attach_narrow():
      self._write_again()
    self._append_kernels_beside()
    self._generate_launcher()
    self._generate_header()

    self._resolve_identity(pinned)

  def _programmatic(self) -> bool:
    """Whether the kernel is launched as the programmatic dependent of the
    work ahead of it on the stream (`Options.programmatic_launch`): asked for,
    on CUDA, sm_90 and newer, and not launched cooperatively -- a grid barrier
    keeps the cooperative launch."""
    if not getattr(self._context.get_user_options(), 'programmatic_launch',
                   False):
      return False
    target = self._context.target
    if (target.backend != 'cuda'
        or getattr(target.hw, 'vendor', None) != 'nvidia'):
      return False
    if sm_of(self._context) < 90:
      return False
    return not self._launch.cooperative

  def _launch_cuts(self) -> bool:
    """Whether a grid barrier (`GridBarrierDescr`) cuts the kernel into
    launches: unless the caller asks for the cooperative launch
    (`Options.cooperative_grid`), on CUDA and HIP, whose launches on one
    stream run in its order.  Elsewhere the barrier stays one of the grid --
    which SYCL has none of (`Target.grid_barrier`)."""
    if getattr(self._context.get_user_options(), 'cooperative_grid', False):
      return False
    return self._context.target.backend in ('cuda', 'hip')

  def _launch_groups(self) -> List[List[int]]:
    """The sections of each launch, in order: one launch, all of them, but
    where a launch boundary cuts the kernel (`Section.launch_cut`)."""
    groups: List[List[int]] = [[]]
    for i, section in enumerate(self._sections):
      groups[-1].append(i)
      if section.launch_cut and i + 1 < len(self._sections):
        groups.append([])
    return groups

  def _place_grid_wait(self) -> None:
    """Under a programmatic launch (`_programmatic`): the wait for the grid
    launched ahead, in each launch's first section whose body touches
    anything an earlier kernel may write, ahead of the statement that does
    (`pir.griddep`).  Behind every pass, and the sections of a launch run one
    after the other, so one wait covers the launch.  What another launch of
    the kernel writes is not free in any of them: the launch before may have
    written it, and the launch after, in the run before this one."""
    if not self._programmatic():
      return
    from tensorforge.backend.pir import griddep
    writes = griddep.written(section.body for section in self._sections)
    for group in self._launch_groups():
      for i in group:
        section = self._sections[i]
        body, placed = griddep.place_wait(section.body, writes)
        if placed:
          section.body = body
          break

  def _verify_section(self, stream, index: int) -> None:
    """Structural check over one section, immediately before emitting it.

    One call over one stream: the per-element loop is a ``BatchLoop``
    instruction, so ``verify`` recurses into its region and derives the legal
    barrier scope from ``uniform_scope`` rather than the caller passing a flag.
    """
    # `check_ready` needs the thread-block policy, which has run by now.
    diags = verify(stream,
                   predefined=list(self._scopes.get_global_scope().values()),
                   grid_barrier=self._context.target.grid_barrier(),
                   check_ready=True)
    errors = [d for d in diags if d.severity == 'error']
    if errors:
      raise GenerationError(
          f'section {index} cannot be emitted:\n{format_diagnostics(errors)}')

  def _count_index(self, index: int) -> int:
    """The section whose element count section `index` runs over."""
    if index < len(self._sections):
      return self._sections[index].count_index
    return getattr(self._section, 'count_index', index)

  def _decide_fission(self) -> bool:
    """`fission='auto'`: the pieces this kernel is cut into
    (`fission_pieces`), from the code a build of it whole lays down -- a
    sibling's, taken over where the kernel stays whole, so that it is built
    once then.  Nothing to decide on a part `FISSION_PIECE` does not name,
    or where a list cannot be cut at all.  On NVIDIA by the fetch it saves
    (`_decide_by_fetch`).

    True where this generator took the probe's build over -- the kernel
    whole, built once -- and False where it builds its own."""
    if self._fission_pieces is not None:
      return False
    self._fission_pieces = 0
    opts = self._context.get_user_options()
    hw = self._context.target.hw
    if getattr(opts, 'fission', 0) != 'auto':
      return False
    if (opts.multi_element in ('force', 'auto')
        or element_group.tile_asked(self._context) == 'high'):
      # The multi-element layout plans the kernel's one section whole
      # (`element_group.plan`), and a piece would be a section of its own --
      # the high-order tile's, asked for, under `off` too.
      if self._group_plan(self._descr_list, self._context)[0] is not None:
        return False
    if str(hw.vendor).lower() == 'nvidia':
      return self._decide_by_fetch(hw)
    if fission_pieces(1 << 40, hw) <= 1 or not fission_cuts(self._given):
      return False
    if (not getattr(hw, 'icache_size', None)
        and str(hw.vendor).lower() in FISSION_CODE):
      from tensorforge.analysis.cost import list_flops
      if list_flops(self._given) < FISSION_PROBE_FLOPS:
        return False
    from tensorforge.analysis.icache import code_bytes
    probe = self._sibling(merge_within=self._merge_within)
    probe._fission_pieces = 0
    try:
      self._build_beside(probe)
    except Exception:                         # noqa: BLE001
      return False
    self._fission_pieces = fission_pieces(
        code_bytes(probe.metrics.code_units, hw), hw)
    if self._fission_pieces <= 1:
      return self._take_over_whole(probe)
    # The probe named the shared operands for the list it built; this
    # generator builds its own (`_keep_written_out`).
    self._name_operands(self._descr_list)
    return False

  def _decide_by_fetch(self, hw) -> bool:
    """`fission='auto'` on NVIDIA: cut where the pieces' loops fetch so much
    less code past the instruction cache than the whole kernel's that it
    pays for what the cut adds (`plan_fission`).

    The kernel is built whole first -- a sibling, taken over where it stays
    whole, so that a kernel that is not cut is built once.  Where its code
    is past the cache, a second sibling cut at every legal point
    (`fission_cuts`; at most `FISSION_SEGMENTS` runs) says where the code
    lies, and the plan picks how many pieces and where.  A cut that leaves
    a piece with next to none of the arithmetic is not a candidate: it
    moves no code out of the loop that holds the rest.  A part that states
    no fetch penalty (`icache_miss_factor`) is not cut.

    Why the code and not the arithmetic: what a piece's loop fetches on
    every trip is its own code, and a cut kernel's pieces hold about the
    code of the whole between them -- SeisSol's order-8 time derivative ran
    26801 machine instructions an element whole on sm_90 and 26704 cut in
    three, yet 20 to 35 % faster on GH200, where two of the three pieces
    fit the cache.  True where the whole build was taken over."""
    import warnings
    from tensorforge.analysis.cost import list_flops
    from tensorforge.analysis.icache import ICacheBudgetWarning, code_bytes
    capacity = getattr(hw, 'icache_size', None)
    if not capacity or not getattr(hw, 'icache_miss_factor', None):
      return False
    descrs = list(self._descr_list)
    if any(d.barrier() for d in descrs):
      # Cut where the caller cut it (`_cut_for_fission` adds nothing then).
      return False
    cuts = fission_cuts(descrs)
    work = [list_flops(list(d.operations()) if isinstance(d, ForDescr)
                       else [d]) for d in descrs]
    total = sum(work)
    if not cuts or total < FISSION_PROBE_FLOPS:
      # Too little arithmetic to come near the cache: SeisSol's densest
      # code is about a byte a flop (the order-4 derivative, 39 kB).
      return False
    share = {i: sum(work[:i]) / total for i in cuts}
    cuts = [i for i in cuts if 0.02 < share[i] < 0.98]
    if not cuts:
      return False
    # By the code of builds in full, and a cut one may need fewer registers.
    self._build_in_full()
    probe = self._sibling(merge_within=self._merge_within)
    probe._fission_pieces = 0
    try:
      # The probes' sizes are this decision's to weigh; the kernel built
      # says its own (`_warn_icache`, `_take_over_whole`).
      with warnings.catch_warnings():
        warnings.simplefilter('ignore', ICacheBudgetWarning)
        self._build_beside(probe)
    except Exception:                         # noqa: BLE001
      return False
    whole = code_bytes(probe.metrics.code_units, hw)
    if not whole or whole <= capacity:
      return self._take_over_whole(probe)
    if len(cuts) >= FISSION_SEGMENTS:
      # The legal cuts nearest to equal shares of the arithmetic.
      kept = []
      for k in range(1, FISSION_SEGMENTS):
        free = [i for i in cuts if not kept or i > kept[-1]]
        if free:
          kept.append(min(free,
                          key=lambda i: abs(share[i] - k / FISSION_SEGMENTS)))
      cuts = sorted(set(kept))
    segments = self._sibling(merge_within=self._merge_within)
    segments._fission_pieces = len(cuts) + 1
    segments._fission_at = list(cuts)
    try:
      with warnings.catch_warnings():
        warnings.simplefilter('ignore', ICacheBudgetWarning)
        self._build_beside(segments)
      units = segments.metrics.section_code_units or []
    except Exception:                         # noqa: BLE001
      units = []
    if len(units) != len(cuts) + 1:
      return self._take_over_whole(probe)
    plan = plan_fission(
        whole, [code_bytes(u, hw) for u in units], hw,
        FISSION_CUT_OVERHEAD.get(self._context.fp_type.size(),
                                 FISSION_CUT_OVERHEAD[8]))
    if plan is None:
      return self._take_over_whole(probe)
    self._fission_at = [cuts[b - 1] for b in plan]
    self._fission_pieces = len(self._fission_at) + 1
    if self._fission_at == list(cuts):
      # Cut at every point the measuring build was: that build is the
      # kernel (SeisSol's order-8 volume in double, in three).
      return self._take_over_whole(segments)
    # The probes named the shared operands for the lists they built; this
    # generator builds its own (`_keep_written_out`).
    self._name_operands(self._descr_list)
    return False

  def _take_over_whole(self, probe: 'Generator') -> bool:
    """The kernel as `probe` built it (`_decide_fission`,
    `_decide_by_fetch`) -- whole, or cut where it was the build that measured
    the runs and the plan cuts at all of them -- rather than built again;
    unless this generator's build would differ from it, as `_auto_merge`
    takes its probes over: where it was told to emit loops, or was handed
    operand tables, which name symbols of its own."""
    if (self._emit_loops != probe._emit_loops or self._param_tables
            or len(probe._descr_list) != len(self._descr_list)):
      self._name_operands(self._descr_list)
      return False
    self._take_over(probe)
    # What the probe left unsaid while it was one (`_decide_by_fetch`).
    probe._warn_icache()
    return True

  def count_heads(self) -> List[int]:
    """The sections whose element count (and flags) is a parameter: every
    section but one that follows a block barrier, which runs over its
    predecessor's (`BlockBarrierDescr`).  What a caller passes one count for."""
    return [i for i, section in enumerate(self._sections)
            if getattr(section, 'count_index', i) == i]

  def _cut_for_fission(self, descrs):
    """`descrs` with the block barriers `Options.fission` asks for: the list
    cut into that many runs of the batch, at points where nothing but the
    kernel's operands is live across the cut -- no temporary written before
    one is read or written after it -- and as near to equal shares of the
    arithmetic as those points allow.  The list as it is where no option, a
    barrier of its own or too few such points."""
    asked = getattr(self._context.get_user_options(), 'fission', 0) or 0
    pieces = (self._fission_pieces if asked == 'auto' else int(asked))
    descrs = list(descrs)
    if not pieces or pieces <= 1 or any(d.barrier() for d in descrs):
      return descrs
    if self._element_group is not None:
      # The multi-element layout's section is the kernel's whole list, which
      # its plan was made for.
      return descrs
    from tensorforge.analysis.cost import list_flops
    from tensorforge.plan.descriptions import BlockBarrierDescr
    cuts = fission_cuts(descrs)
    if len(cuts) < pieces - 1:
      return descrs
    flops = [list_flops([d]) for d in descrs]
    total = sum(flops) or 1
    before = {i: sum(flops[:i]) / total for i in cuts}
    chosen = None
    if (asked == 'auto' and self._fission_at is not None
            and len(self._fission_at) == pieces - 1
            and all(i in cuts for i in self._fission_at)):
      # Where `fission='auto'` chose the points itself (`_decide_by_fetch`).
      chosen = sorted(self._fission_at)
    elif self._context.get_user_options().fission_cut in REREAD_CUTS:
      # Every point the reread criterion asks for, whatever the count; where
      # it asks for none, the count's flop-balanced cuts below.
      chosen = reread_cuts(
          descrs, cuts,
          window=self._context.get_user_options().fission_cut
          == 'window_rereads') or None
    elif self._context.get_user_options().fission_cut == 'operators':
      # The arithmetic of a merged run is its iterations' (`list_flops` has
      # no model of the loop itself and counts it as nothing).
      work = [list_flops(list(d.operations()) if isinstance(d, ForDescr)
                         else [d]) for d in descrs]
      whole = sum(work) or 1
      chosen = cuts_by_operators(
          descrs, cuts, pieces, {i: sum(work[:i]) / whole for i in cuts})
    if chosen is None:
      chosen = []
      for piece in range(1, pieces):
        want = piece / pieces
        free = [i for i in cuts if i not in chosen
                and (not chosen or i > chosen[-1])]
        if not free:
          break
        chosen.append(min(free, key=lambda i: abs(before[i] - want)))
    out = []
    for i, d in enumerate(descrs):
      if i in chosen:
        out.append(BlockBarrierDescr())
      out.append(d)
    return out

  def _section_traversal(self, index: int):
    """``(start, stride)`` for one section's element traversal.

    Sections after a barrier restart at the block id; sections that follow
    without one are offset by the preceding element counts so that consecutive
    sections do not all hammer the same elements.  Not one whose body needs
    the multiplications of a wave in step (`_wave_in_step`): a rotated start
    is no group's (`_group_size`), and such a body cannot do without the
    group.  The offset spreads the load; nothing is right only because of it.
    """
    lexic = self._context.target.lexic
    offset = self._rotation(index)
    stride = f'({lexic.grid_dim_x} * {lexic.block_dim_y})'
    if self._element_group is not None and (self._element_group.lanes
                                            or self._element_group.producers):
      # The lanes form's group is on the lanes, and a block takes one a trip
      # (`Trip.LANE_GROUP`); a block with a producer's rows takes its group's
      # elements and no more (`BatchLoop.producer_rows`).
      stride = f'({lexic.grid_dim_x} * {self._element_group.elements})'
    if not offset:
      start = self._get_2d_block_id()
    else:
      start = f'({self._get_2d_block_id()} + {" + ".join(offset)}) % {stride}'
    return start, stride

  def _rotation(self, index: int) -> List[str]:
    """The element counts section `index` starts rotated by
    (`_section_traversal`): those of the sections ahead of it back to the
    last barrier, none where a body needs its wave in step."""
    if self._wave_in_step():
      return []
    offset = []
    idx = index - 1
    for ssection in reversed(self._sections[:index]):
      if ssection.barrier or ssection.block_barrier or ssection.launch_cut:
        break
      offset += [f'{GeneralLexicon.NUM_ELEMENTS}{idx}']
      idx -= 1
    return offset

  def _one_round(self, cooperative: bool) -> bool:
    """Whether the grid-stride launch covers the batch in one round -- every
    row one trip -- rather than looping over what the device holds: where
    the caller asked for it (`one_round_grid`) or the target runs a looping
    block slowly (`Target.bounds_grid`), nobody asked for a resident grid
    (`resident_grid`) and no section waits on the whole grid, which has to
    be resident."""
    options = self._context.get_user_options()
    if options.one_round_grid is True and options.resident_grid > 0:
      raise GenerationError(
          f'one_round_grid sizes the grid to the batch and resident_grid='
          f'{options.resident_grid} to the device; ask for one of them')
    core = self._core_threads(cooperative)
    return not (cooperative or options.resident_grid > 0 or core > 0
                or (self._context.target.bounds_grid()
                    and not self._grid_one_round()))

  def _grid_one_round(self) -> bool:
    """Whether the grid is asked to cover the batch in one round
    (`one_round_grid`): as asked, and under `auto` where the kernel takes
    the slot form (`element_group.slot_one_round`) or gives each point a lane
    (`lane_config.in_small_blocks`), and the Xe-cores do not size the grid
    (`sycl_core_threads`)."""
    options = self._context.get_user_options()
    asked = options.one_round_grid
    if asked == 'auto':
      # Not where the grid is sized by the Xe-cores (`sycl_core_threads`),
      # whose work-groups loop over their share of the batch.
      if int(options.sycl_core_threads) > 0:
        return False
      return (element_group.slot_one_round(self._element_group,
                                           self._context)
              or self._lanes_apart
              and lane_config.in_small_blocks(self._context.target))
    return bool(asked)

  def _core_threads(self, cooperative: bool) -> int:
    """`Options.sycl_core_threads`, the hardware threads an Xe-core the
    grid is sized for, or 0 -- refused where it cannot be: with another
    sizing asked for, for a grid that has to be resident, or anywhere but
    DPC++ on Intel."""
    options = self._context.get_user_options()
    core = int(options.sycl_core_threads)
    if core == 0:
      return 0
    target = self._context.target
    if core < 0:
      raise GenerationError(f'sycl_core_threads={core}: a count of '
                            f'threads, or 0 for the default grid')
    # Asked for, not `auto`: that one yields to the Xe-cores' grid
    # (`_grid_one_round`).
    if options.one_round_grid is True or options.resident_grid > 0:
      raise GenerationError(
          f'sycl_core_threads={core} sizes the grid by the Xe-cores, '
          f'one_round_grid and resident_grid size it otherwise; ask for one')
    if (target.backend not in ('oneapi', 'esimd')
        or str(getattr(target.hw, 'vendor', '')).lower() != 'intel'):
      raise GenerationError(
          f'sycl_core_threads sizes a DPC++ grid on Intel (oneapi, esimd), '
          f'not {target.backend} on {target.hw.vendor}')
    if cooperative:
      raise GenerationError(
          f'sycl_core_threads={core}: a grid barrier needs the grid '
          f'resident at once, which a count of threads does not promise')
    return core

  def _batch_parts(self, index: int, loop) -> int:
    """How many contiguous parts section `index`'s traversal cuts the batch
    into (`batch_parts`): what the option asks for where `loop` is the grid
    stride of `_section_traversal`, unrotated, with every row its own
    traversal -- 1 otherwise, the stride over the whole batch.  1 as well
    for a grid that covers the batch in one round (`_one_round`), where
    every row makes one trip whatever the parts.

    Not under a rotated start, whose modulo spreads sections over the grid's
    stride and would have to spread them over a part's instead; not for a
    loop over groups of rows, whose traversal (`BatchLoop._gen_grouped`)
    spells its own index."""
    parts = self._context.get_user_options().batch_parts
    if parts < 0:
      raise GenerationError(f'batch_parts={parts}: a count of parts, or 0 '
                            f'for one per work-group')
    if (parts == 1 or not self._persistent_threading or loop is None
        or loop._group_size > 1 or self._rotation(index)
        or self._one_round(any(s.barrier for s in self._sections))):
      return 1
    return parts

  def _parted_traversal(self, body, count, parts: int):
    """`(start, stride, end)` of a grid-stride traversal over `parts`
    contiguous parts of the batch (`batch_parts`), as values: the first
    `groups / parts` work-groups stride over the first part, the next as many
    over the second, the last part's take the rest of the grid; 0 parts, one
    per work-group.  A part is a whole number of rounds of the rows of a
    work-group, so every row starts on its own element and a part ends where
    the next one starts -- or at the end of the batch.

    Fewer work-groups than parts -- a batch smaller than one round -- stride
    over the batch as one part, and every row runs once."""
    from tensorforge.backend.pir.core import BOOL, SIZE, Uniformity
    lexic = self._context.target.lexic
    groups = body.extern_value(lexic.grid_dim_x, SIZE,
                               uniform=Uniformity.GRID, hint='groups')
    rows = body.extern_value(lexic.block_dim_y, SIZE,
                             uniform=Uniformity.GRID, hint='rows')
    block = body.extern_value(lexic.block_idx_x, SIZE,
                              uniform=Uniformity.BLOCK, hint='block')
    row = body.extern_value(lexic.thread_idx_y, SIZE,
                            uniform=Uniformity.MULT, hint='row')
    if parts == 0:
      cut, part = groups, block
    else:
      enough = body.op('ge', BOOL, groups, parts, hint='partsFit')
      cut = body.op('select', SIZE, enough, parts, 1, hint='parts')
      per = body.op('div', SIZE, groups, cut, hint='partGroups')
      last = body.op('sub', SIZE, cut, 1, hint='lastPart')
      part = body.op('min', SIZE, body.op('div', SIZE, block, per), last,
                     hint='part')
      first = body.op('mul', SIZE, part, per, hint='partFirst')
      rest = body.op('sub', SIZE, groups, first, hint='partRest')
      final = body.op('eq', BOOL, part, last, hint='finalPart')
      share = body.op('select', SIZE, final, rest, per, hint='partShare')
      local = body.op('sub', SIZE, block, first, hint='partBlock')
    span = body.op('mul', SIZE, rows, cut, hint='partSpan')
    rounds = body.op('div', SIZE,
                     body.op('sub', SIZE, body.op('add', SIZE, count, span),
                             1),
                     span, hint='partRounds')
    size = body.op('mul', SIZE, rounds, rows, hint='partSize')
    lo = body.op('mul', SIZE, part, size, hint='partStart')
    name = f'{GeneralLexicon.BATCH_ID_NAME}_start'
    if parts == 0:
      start = body.op('add', SIZE, lo, row, hint=name)
    else:
      start = body.op('add', SIZE, body.op('add', SIZE, lo, row),
                      body.op('mul', SIZE, rows, local), hint=name)
    stride = (rows if parts == 0
              else body.op('mul', SIZE, rows, share, hint='partStride'))
    end = body.op('min', SIZE, count, body.op('add', SIZE, lo, size),
                  hint='partEnd')
    return start, stride, end

  def _group_size(self, index: int, start: str) -> int:
    """How many rows this section's traversal drives together.

    `1` where the multiplication divides the wave evenly -- each one is then
    its own group and the traversal stays per row, unless the wave is asked
    to take its trips as one (`wave_group_traversal`) -- and `1` for a
    rotated start, which is the restriction worth stating.  A rotated start is taken
    modulo the stride, and the modulo does not distribute over the lane offset:
    the leader's rotated start plus a lane is not the row's own rotated start
    once the wrap falls between them, so rows would collide on one element and
    miss another.  Lifting it needs the rotation to move whole groups, which is
    a change to what the offset means rather than to how it is spelled.
    """
    wave = self._context.target.hw.vec_unit_length
    if self._element_group is not None:
      # The block is the element group: its warps take the group's elements
      # together, and its barriers stage them (`MultiElementSection`).
      if start != self._get_2d_block_id():
        raise InternalError('a multi-element section traversed from a '
                            'rotated start: its group is no whole block')
      return self._element_group.elements
    if self._section.streams:
      # A member a trip copied in is shared by every multiplication of the
      # block and fenced by block barriers (`pir.shards`), so the block is one
      # group on the same trips.
      if start != self._get_2d_block_id():
        return 1
      return self._stage_group()
    if self._lanes_apart:
      return 1
    split = self._mult_layout()
    if not (split.contiguous or split.whole_waves):
      # The lanes of one multiplication sit in several waves, so its barrier
      # reaches the whole group (`Lexic.sync_mult`) and every multiplication in
      # the group has to take the same trips through the loop.
      if start != self._get_2d_block_id():
        return 1
      return mults_per_group(self._num_threads, wave)
    asked = self._context.get_user_options().wave_group_traversal
    if self._wave_in_step() or (self._num_threads < wave and asked):
      # The multiplications of one wave, driven together, because something
      # in the body is issued by the whole wave at once -- or because every
      # rendezvous and every exchange is: SPMD SYCL has no barrier for part
      # of a sub-group, and its broadcasts are sub-group collectives -- or
      # because the caller asked for it.  A rotated start has the same
      # trouble as below.  A body that needs the group is given none
      # (`_section_traversal`); where only the caller asked, the traversal
      # stays per row.
      if start != self._get_2d_block_id():
        return 1
      return wave // self._num_threads
    if self._num_threads <= wave:
      return 1
    if start != self._get_2d_block_id():
      return 1
    return mults_per_group(self._num_threads, wave)

  def _group_wave_rows(self, group: int) -> int:
    """The lanes over which each multiplication's row of a group is read as
    the wave's (`wave_uniform_group_rows`): the wave, where its
    multiplications take their trips as one group -- `group` of them, which
    fill it -- and the target can say the first lane.

    0 elsewhere: for a group of one, and for a group wider than the wave
    (`stage_members`, the multiplications that straddle waves).  A stack of
    elements a trip, whose masks are no row's, is the loop's to leave out
    (`BatchLoop._gen_grouped_ir`).
    """
    target = self._context.target
    if not (self._context.get_user_options().wave_uniform_group_rows
            and target.reads_first_lane()):
      return 0
    wave = target.hw.vec_unit_length
    if group < 2 or group * self._num_threads != wave:
      return 0
    return wave

  def _wave_in_step(self) -> bool:
    """Whether the multiplications of a wave have to take the same trips
    through this section's loop: something in the body is issued by the
    whole wave at once (`_needs_wave_group`), or a rendezvous of one
    multiplication reaches its neighbors (`_mult_met_alone`)."""
    wave = self._context.target.hw.vec_unit_length
    return self._num_threads < wave and (self._needs_wave_group()
                                         or not self._mult_met_alone())

  def _mult_met_alone(self) -> bool:
    """Whether one multiplication narrower than the wave can be synchronized
    without its neighbors in the wave (`Target.sync_mult`).

    Where it cannot, its barriers reach the group, and a group whose rows run
    the body different numbers of times never arrives at them.
    """
    target = self._context.target
    return target.sync_mult(self._num_threads)

  def _needs_wave_group(self) -> bool:
    """Whether the section holds an instruction the whole wave issues together.

    A matrix fragment product is one (`convergence_scope`).  Where a
    multiplication is narrower than the wave, its neighbors in the wave have
    to take the same trips through the batch loop, so the loop is driven a
    wave of rows at a time.
    """
    def walk(instrs):
      return any(instr.convergence_scope() is not None
                 or any(walk(region) for region in instr.regions())
                 for instr in instrs)
    return walk(self._section.stream or self._section.ir)

  def _settle_storage(self) -> bool:
    """Settle how every operand is stored, and whether the block's copies of
    them still fit.

    An operand's storage order is offered where the matrix path is emitted,
    and the section prologue's copies of it were sized when they were built,
    before any body existed.  An order with padding slots -- a fragment image
    is tiled, 3584 slots for a 56x56 -- then outgrows its copy.  So the orders
    are settled here, on the final stream, and the copies sized again; where
    they go is the allocator's to decide, once the body exists.

    Whether the images still fit the block, against the same limit the
    prologue checked them against when they were smaller.
    """
    room = self._param_room()

    def walk(instrs):
      for instr in instrs:
        if hasattr(instr, 'settle_storage'):
          instr.settle_storage(self._pack_level, room)
        for region in instr.regions():
          walk(region)
    walk(self._section.stream)
    images = [instr for instr in self._section.preload
              if getattr(instr, '_verbatim', False)]
    for loader in images:
      loader._get_bounding_box_dense()
    # What the block's arena comes to: its buffers back to back, which is how
    # the allocator lays them out (`pir.allocate`).  Known before the body is,
    # and the launch is guessed from it.
    obj = self._section.shr_mem_obj
    end = 0
    for loader in images:
      align = max(self._shared_align(), loader._place_align or 1)
      end = -(-end // align) * align + loader.compute_shared_mem_size()
    obj.set_global_size(end)
    if not images:
      return True
    cap = self._context.target.hw.max_local_mem_size_per_block
    return end * self._context.fp_type.size() < cap

  def _declare_buffers(self, section) -> None:
    """Who declares each shared buffer's window, and where each one's value
    starts.

    The first user of a buffer declares its window, every later one writes
    through it.  An instruction that defines a buffer whole says so in front
    of its first write (`AbstractInstruction._kills`, `mark defines`): the
    buffer holds nothing anybody wants up to there, which is what the
    allocator needs to give the stretch before it to another buffer
    (`pir.allocate`).  A slice written after an earlier write of the same
    buffer in the same block defines nothing of the kind -- the rest of the
    buffer is still wanted -- and neither does one a block around it already
    wrote, nor one that reads the buffer itself: an accumulation reads what
    it adds onto, after the place its mark would stand.
    """
    from tensorforge.backend.instructions.memory import AbstractShrMemWrite
    from tensorforge.backend.instructions.memory.load import LoadWait

    def tracked(sym) -> bool:
      return (getattr(sym, 'stype', None) is SymbolType.SharedMem
              and not isinstance(getattr(sym, 'obj', None), ShrMemObject)
              # A merged run's rotated stand-in is a pointer into whichever
              # slot its table selects, and the slots are tracked already.
              and not getattr(sym, 'borrowed', False))

    def block_wide(sym) -> bool:
      first = sym.get_first_user()
      return bool(getattr(first, '_global_offset', False))

    declared = set()

    def windows(instrs):
      for instr in instrs:
        for sym in tuple(instr.defs()) + tuple(instr.uses()):
          # A write through a rotated stand-in declares nothing -- the slot
          # its table selects was declared where the slot was -- but it is
          # as ready to emit as any other, and saying so is this pass's job
          # for every shared write there is.
          if getattr(sym, 'borrowed', False):
            for user in sym.get_user_list():
              if isinstance(user, AbstractShrMemWrite):
                user.set_window(False, False)
            continue
          if not tracked(sym) or id(sym) in declared or block_wide(sym):
            continue
          declared.add(id(sym))
          users = sym.get_user_list()
          users[0].set_window(True, False)
          for user in users[1:]:
            if isinstance(user, AbstractShrMemWrite):
              user.set_window(False, False)
        for region in instr.regions():
          windows(region)

    def repeats(instr) -> bool:
      """Whether this instruction's regions run more than once.

      The same question `pir.allocate` asks of a block it cannot read the
      head of, and for the same reason: what a body carries around its
      back edge is live where a single pass through it looks dead.
      """
      from tensorforge.backend.instructions.batch_loop import BatchLoop
      from tensorforge.backend.instructions.ptr_manip import VariantLoop
      return isinstance(instr, (BatchLoop, VariantLoop, RepeatedRegion))

    def carried_in(instr) -> set:
      """Buffers this repeating body reads before it writes them.

      A write that covers a buffer whole normally ends what was there --
      nothing before it is wanted.  Inside a loop that is true of one pass
      and false of the loop: a merged run's rotation writes the slot the
      *next* pass reads, and killing it at the write makes the stretch
      from there to the read look free, which the allocator then hands to
      another buffer (`pir.allocate`).  SeisSol's anelastic chain shared a
      rotation slot with a staged operand that way, and the kernel
      computed with the operand's bytes.

      Read *before* written, which is the question the loop instructions
      already answer for their own operands (`VariantLoop.uses`), and not
      read anywhere: a staged operand is copied in at the head of the body
      and read below it, so a body that carries nothing would carry all of
      them -- and the staged window would stop reusing the one the product
      read the pass before, which is the reuse its barrier is there for.
      """
      return {id(sym) for sym in instr.uses() if tracked(sym)}

    def lifetimes(instrs, written=frozenset(), carried=frozenset()):
      seen = set(written)
      for instr in instrs:
        if instr.regions():
          entering = frozenset(seen)
          inner = (carried | carried_in(instr)
                   if repeats(instr) else carried)
          for region in instr.regions():
            lifetimes(region, entering, inner)
          seen.update(id(d) for d in instr.defs())
          continue
        kills = []
        partial = {id(d) for d in instr.partial_defs()}
        read = {id(u) for u in instr.uses()}
        for sym in instr.defs():
          if not tracked(sym) or block_wide(sym):
            continue
          if (not isinstance(instr, LoadWait)
                  and id(sym) not in carried
                  and id(sym) not in read
                  and not (id(sym) in partial and id(sym) in seen)):
            kills.append(sym)
          seen.add(id(sym))
        instr._kills = tuple(kills)

    windows(section.stream)
    lifetimes(section.stream)

  @staticmethod
  def _set_mult_stride(section) -> None:
    """Tell every instruction how much shared memory one multiplication owns,
    as far as it is known for the build about to start.

    A matrix path whose warp holds several multiplications reads its
    neighbors' tiles at that distance (`nvidia._warp_group`), and says it
    did (`_launch_read`).
    """
    obj = section.shr_mem_obj
    if obj is None or obj.get_size_per_mult() is None:
      return
    stride = obj.get_size_per_mult()

    def walk(instrs):
      for instr in instrs:
        if hasattr(instr, 'set_mult_stride'):
          instr.set_mult_stride(stride)
        for region in instr.regions():
          walk(region)
    walk(section.stream)

  @staticmethod
  def _asked_mult_stride(section) -> bool:
    def walk(instrs):
      for instr in instrs:
        asked = getattr(instr, 'asked_mult_stride', None)
        if asked is not None and asked():
          return True
        if any(walk(region) for region in instr.regions()):
          return True
      return False
    return walk(section.stream)

  def _tile_schedule(self) -> Optional[str]:
    """How the high-order tile's blocks take their tiles
    (`element_group.TileRows.schedule`), or None where the section takes no
    tile."""
    group = self._element_group
    tile = None if group is None else group.section.tile
    return None if tile is None else tile.schedule

  def _batch_loop_mode(self) -> LoopMode:
    if self._persistent_threading:
      return LoopMode.PERSISTENT
    if self._clusterlaunchcontrol:
      return LoopMode.LAUNCHCTRL
    return LoopMode.SINGLE

  def _declare_wave_row(self, writer) -> None:
    """Emit the multiplication `_lane_mapping` binds the row to where it reads
    it as the wave's (`_wave_uniform_row`).

    Ahead of the arena (`_with_arena`), which is the first thing to address
    by it: a multiplication's window starts at the row times its share.
    """
    lexic = self._context.target.lexic
    layout = self._mult_layout()
    if not self._wave_uniform_row(layout):
      return
    row = lexic.first_lane(self._row_source, self._num_threads, 'unsigned')
    # A name the lexic now spells, read by text everywhere in the section;
    # it touches no memory the body models.
    writer(f'const unsigned {MULT_NAME} = {row};', accesses=())

  def _declare_lane_mapping(self, writer) -> None:
    """Emit the three values `_lane_mapping` binds the spellings to.

    Inside the section's scope, so the names may repeat from section to
    section; what must not repeat is the arithmetic, which is the layout's
    (`MultLayout`).
    """
    lexic = self._context.target.lexic
    layout = self._mult_layout()
    if layout.contiguous or layout.whole_waves:
      return
    tid_x = getattr(lexic, 'raw_thread_idx_x', lexic.thread_idx_x)
    tid_y = getattr(lexic, 'raw_thread_idx_y', lexic.thread_idx_y)
    upg, mpg, unit = layout.units_per_group, layout.mults_per_group, layout.unit
    group = f'({UNIT_NAME} / {upg})' if upg > 1 else '0'
    within = f'({UNIT_NAME} % {upg})' if upg > 1 else UNIT_NAME
    lines = (f'const auto {UNIT_NAME} = {tid_y};',
             f'const auto {MULT_NAME} = {group} * {mpg} + {within} % {mpg};'
             if mpg > 1 else f'const auto {MULT_NAME} = {group};',
             f'const auto {LANE_NAME} = {within} / {mpg} * {unit} + {tid_x};')
    # Declarations of names the lexic now spells, read by text everywhere in
    # the section; they touch no memory the body models.
    for line in lines:
      if hasattr(writer, 'decl_expr'):
        writer(line, accesses=())
      else:
        writer(line)

  def _place_section(self, index: int) -> bool:
    """Build section `index` as one body, lay its shared memory out, and size
    the block from that; whether a multiplication fits.

    The body comes before the block, because what a multiplication needs of
    shared memory is decided in it: a buffer's lifetime is the order its
    accesses end up in, and a pass may still move them.  But a body may read
    the launch (`_launch_read`), so it is built for a guess first: the block
    as wide as the threads and the block's own buffers let it be, which is
    what it is wherever the multiplications' memory does not bind.  Where the
    launch its layout leads to is not the one it read, it is built again for
    that one.  Nothing a body reads of the launch decides how large its
    buffers are, so the second build lays out as the first did.

    The shards of the batch-constant operands, where `Options.preload_shards`
    asks for them, are given what the section placed without them leaves its
    block (`_shard_budget`), and the section is placed again with them.  That
    budget is settled before the second placement and nothing in it changes
    it, so the launch it leads to settles as the first did.  Where it does
    not after all, or holds no shard, the placement without them stands; where
    the first one tells that it would not (`_holds_no_shard`), none is made.
    """
    obj = self._section.shr_mem_obj
    self._section.front = 0
    obj.set_size_per_mult(self._size_per_mult(0))
    if not self._deduce_mults_per_block():
      return False
    try:
      placed = self._settle(index, None)
    except _Unsettled:
      raise InternalError(
          f'section {index}: the body read a launch its own layout does not '
          f'lead to, three builds in a row') from None
    if placed is None:
      return False
    budget = self._shard_budget(placed[0])
    if budget and not self._holds_no_shard(budget):
      try:
        held = self._settle(index, budget)
      except _Unsettled:
        held = None
      if held is not None and any(line.startswith('+ ') for line
                                  in self._section.shard_report):
        placed = held
      else:
        self._restore(placed[1])
    self._section.unsharded = None
    body, _ = placed
    self._check_layout(body, index)
    self._check_barriers(body, index)
    body = self._stopped_at_end(self._single_mult_barriers(body))
    self._section.overrun = self._overrun(body)
    self._section.body = self._with_arena(self._section, body)
    return True

  def _settle(self, index: int, shards: Optional[int]):
    """Section `index` built, laid out and its block sized until the launch
    the body read is the one its layout leads to: the body and its layout,
    or None where a multiplication does not fit.  `shards` is the elements
    the shards of its batch-constant operands may take, where it holds them.
    Where the lanes read ahead of the block's first buffer (`_reach`), the
    next build leaves as much room there.  Raises `_Unsettled` after three
    builds that do not settle."""
    obj = self._section.shr_mem_obj
    self._section.shards = shards
    for _ in range(3):
      self._set_threadconfig()
      body, layout = self._build_section(index, self._section)
      read = self._launch_read(self._section)
      obj.set_global_size(layout.block)
      obj.set_size_per_mult(self._size_per_mult(layout.per_mult))
      if not self._deduce_mults_per_block():
        return None
      ahead = self._reach(body).ahead
      self._section.front += ahead
      if not ahead and self._launch_read(self._section) == read:
        return body, layout
    raise _Unsettled()

  def _restore(self, layout) -> None:
    """The block sized again from `layout`, the layout of the section placed
    without shards, and the placement's state as that placement left it."""
    obj = self._section.shr_mem_obj
    self._section.shards = None
    obj.set_global_size(layout.block)
    obj.set_size_per_mult(self._size_per_mult(layout.per_mult))
    self._deduce_mults_per_block()
    self._set_threadconfig()

  def _holds_no_shard(self, budget: int) -> bool:
    """Whether the section, built once more with `budget` elements for the
    shards of its batch-constant operands, would hold none: it would come out
    as it is, under other names, and be thrown away for the placement without
    (`_place_section`).

    Up to where the shards are taken the two builds are one, and behind it as
    well where nothing is held: so the bodies the last build optimized are
    asked, as they stood there (`_Unsharded`).  Not told where that build was
    made for another block than its layout led to and an output's read is
    priced by the block (`abstract_instruction.output_price`) -- whatever
    else a body reads of it, `_settle` has asked --, or where it decided a
    window's permutation, with which the next one starts.

    What is named behind the build left out is named as if it had been made
    (`VarAlloc.skip`)."""
    from tensorforge.backend.instructions.abstract_instruction import (
        output_price)
    section, built = self._section, self._section.unsharded
    if (built is None or not built.bodies
        or built.decided != self._context.swizzle_decisions):
      return False
    mults = section.shr_mem_obj.get_mults_per_block()
    if (built.mults != mults
        and output_price(self._context, self._num_threads,
                         self._num_threads * (mults or 1)) is not None):
      return False
    section.shards = budget
    spec = self._shard_spec(section)
    section.shards = None
    said: List[str] = []
    for body in built.bodies:
      # The report is the last body's (`AbstractInstruction.optimized_body`).
      del section.shard_report[:]
      if pir.holds_shards(body, **spec):
        return False
      said += section.shard_report
    if self._context.get_user_options().ir_debug:
      for line in said:
        print(f'shards: {line}')
    self._names.skip(built.since, built.until)
    return True

  def _asks_for_shards(self) -> bool:
    """Whether the section may hold shards of its batch-constant operands:
    where the option asks for them, or its merged runs copy their members in
    a trip at a time -- and not under the explicit vector (`_shard_budget`)."""
    return bool((self._context.get_user_options().preload_shards
                 or self._section.streams)
                and not _explicit_simd_lowering(self._context))

  def _shard_budget(self, body) -> int:
    """The shared memory, in elements, the shards of the section's
    batch-constant operands may take; 0 where it holds none.

    The section is placed, as `body`: its block's arena and a
    multiplication's are what they take without shards.  A block holding them
    is sized as one that holds a copy of operator data (`set_stages`), and it
    may take as much more as keeps as many of those blocks resident per SM as
    fit without -- by shared memory and threads, the two known exactly, and
    by registers where the fewest the compiler could allocate for `body`
    leave fewer still (`_register_blocks_at_most`).  At order 8 in double
    precision a gfx942 SIMD holds one wave of SeisSol's `volume`, and the
    whole 64 kB a block can take costs it nothing; held to what eight blocks
    would leave each, the shards got 8 kB.  `Options.preload_shard_budget`
    puts its bytes in place of all that, up to what the block can take at
    all.

    Not under the explicit vector, where a multiplication is one work-item
    and its lanes are no thread's: an index there is not a function of the
    thread's indices.  Nor where a multiplication is neither a run of lanes
    inside one wave nor whole waves, whose lane is derived rather than the
    thread's (`_lane_mapping`).
    """
    options = self._context.get_user_options()
    if not self._asks_for_shards():
      return 0
    hw = self._context.target.hw
    layout = self._mult_layout()
    if not (layout.contiguous or layout.whole_waves):
      return 0
    obj = self._section.shr_mem_obj
    block, per_mult = obj.get_global_size(), obj.get_size_per_mult()
    mults, fits = self._mults_for(block, per_mult, stages=True)
    if not fits:
      return 0
    size = self._context.fp_type.size()
    align = self._shared_align()
    start = -(-block // align) * align
    # What the lanes read past the last buffer the launch asks for on top.
    taken = (start + per_mult * mults + self._overrun(body)) * size
    cap = hw.max_local_mem_size_per_block
    if options.preload_shard_budget:
      allowed = min(options.preload_shard_budget, cap - taken)
    elif self._section.streams:
      # A merged run's members a trip at a time take what the block has left:
      # every multiplication would read them from global memory on every trip
      # otherwise, and that costs more than the blocks the room would keep.
      # On the MI300A `localFluxAll` at order 8 in double precision ran 52.5 ns
      # an element so, and 58.5 under the budget that keeps them; the copy of
      # whole members that came before took the block too.
      allowed = cap - taken
    else:
      limits = [hw.max_block_per_sm,
                hw.max_threads_per_sm // (self._num_threads * mults)]
      if taken:
        limits.append(hw.local_mem_size_per_sm // taken)
      registers = self._register_blocks_at_most(body, mults)
      if registers is not None:
        limits.append(registers)
      allowed = (min(cap, hw.local_mem_size_per_sm // max(1, min(limits)))
                 - taken)
    return max(0, allowed // size - (start - block))

  def _register_blocks_at_most(self, body, mults: int) -> Optional[int]:
    """The most blocks of `mults` multiplications a CU's register file could
    hold of `body`: at the fewest registers its compiler has allocated for
    the bytes `body` keeps live (`Preferences.register_floor`).  None where
    the target states no floor."""
    from tensorforge.backend.instructions.abstract_instruction import (
        body_pressure)
    from tensorforge.generators.tuning import register_blocks
    prefs = self._context.target.prefs
    if prefs.register_floor is None or not prefs.rank_by_register_waves:
      return None
    peak, _ = body_pressure(self._context, body,
                            _explicit_simd_lowering(self._context),
                            self._num_threads)
    if not peak:
      return None
    return register_blocks(self._context, prefs.register_floor * peak / 4,
                           self._num_threads * mults)

  @staticmethod
  def _check_layout(body, index: int) -> None:
    """Refuse a layout that has a buffer read after another one wrote over
    its bytes (`pir.layout_check`): the allocator's claim, checked against
    the accesses alone."""
    from tensorforge.backend.pir.layout_check import check_layout
    violations, _ = check_layout(body)
    if violations:
      raise InternalError(
          f'section {index}: the shared-memory layout overlaps buffers that '
          f'are occupied together:\n'
          + '\n'.join(f'  {v}' for v in violations[:8]))

  def _overrun(self, body) -> int:
    """How many elements past the end of its block's shared memory `body`
    reads (`pir.reach`): the lanes past the last row of an operand read on
    behind it and drop what they find, and behind the block's last buffer
    that is another block's memory, or none."""
    return self._reach(body).elements

  def _reach(self, body):
    """What `body` reads outside its block's shared memory, for the block as
    it is sized (`pir.reach.Overrun`)."""
    from tensorforge.backend.pir.reach import overrun
    obj = self._section.shr_mem_obj
    return overrun(
        body,
        {GeneralLexicon.TOTAL_SHR_MEM: (0, 0),
         obj.name: (obj.get_global_size(), obj.get_size_per_mult())},
        obj.get_total_size(),
        {'x': self._num_threads, 'y': obj.get_mults_per_block()},
        self._context.fp_type.size(), self._context.module_tables,
        simd=_explicit_simd_lowering(self._context))

  def _stopped_at_end(self, body):
    """`body` with the lanes past the rows of a batch-constant operand stopped
    where they would read global memory behind it (`pir.reach.stop_at_end`).

    Of the finished body, which says what of the operand the block's shared
    memory holds: where the columns that fit are the first ones, the lanes
    read the last one from the caller's memory, and behind an operand without
    row padding there is nothing of it left to read."""
    if _explicit_simd_lowering(self._context):
      return body
    from tensorforge.backend.pir.reach import stop_at_end
    return stop_at_end(
        body, self._operand_extents(),
        {'x': self._num_threads,
         'y': self._section.shr_mem_obj.get_mults_per_block()},
        lambda: pir.IRBuilder(fptype=self._context.fp_type,
                              context=self._context, alloc=self._names),
        self._context.module_tables)

  def _check_barriers(self, body, index: int) -> None:
    """Refuse a block of more multiplications than the target meets apart,
    where the body holds a barrier of one multiplication
    (`pir.check_barrier_budget`): the block the launch will have against the
    barriers that ended up in the body, rather than the prediction it was
    sized from."""
    found = pir.check_barrier_budget(
        body, self._section.shr_mem_obj.get_mults_per_block(),
        self._context.target.separable_mults(self._num_threads))
    if found:
      raise GenerationError(f'section {index} cannot be emitted: '
                            + '; '.join(found))

  def _mult_object_init(self, objects: int):
    """The setup of the objects a multiplication of this kernel meets on, one
    a multiplication of `objects` (`engines.sync_init`), where the target
    sets them up ahead -- or None where it needs none, which every target
    but gfx12.5 answers (`Lexic.named_barrier_prologue`)."""
    from tensorforge.backend.pir import engines
    from tensorforge.backend.pir.core import Participants
    target = self._context.target
    obj = engines.sync_object(Participants.MULT, target.hw.vec_unit_length,
                              self._num_threads)
    init = engines.sync_init(obj, objects=objects)
    return init if engines.lower(init, target).lines else None

  def _single_mult_barriers(self, body):
    """`body` with its barriers of one multiplication met at the block's
    barrier, where the block holds that one multiplication and the target
    meets one only on an object set up ahead (`_mult_object_init`).

    The block barrier then meets exactly the same waves -- the spelling every
    AMD target had for them before gfx12.5 -- and asks for no prologue and no
    object out of the WGP's pool.  Legal for the same reason it was then: at
    one multiplication a block the traversal and its guards are alike for the
    whole block (`BatchLoop.uniform_scope`).
    """
    target = self._context.target
    if (self._section.shr_mem_obj.get_mults_per_block() != 1
            or self._mult_object_init(1) is None):
      return body
    from tensorforge.backend.pir import engines
    from tensorforge.backend.pir.build import barrier_stmt
    from tensorforge.backend.pir.core import Op, Participants
    wave = target.hw.vec_unit_length

    def spell(stmts):
      out, changed = [], False
      for s in stmts:
        obj = engines.object_of(s) if s.op == Op.BARRIER else None
        if obj is not None and obj.participants == Participants.MULT:
          s = barrier_stmt(Participants.BLOCK, wave)
          changed = True
        elif s.regions:
          regions = tuple(dataclasses.replace(r, body=spell(r.body))
                          for r in s.regions)
          if any(a.body is not b.body for a, b in zip(regions, s.regions)):
            s = dataclasses.replace(s, regions=regions)
            changed = True
        out.append(s)
      return tuple(out) if changed else stmts
    return spell(body)

  def _barrier_prologue(self, sections=None) -> Tuple['pir.Stmt', ...]:
    """What the kernel opens with where a barrier of one multiplication
    needs its object set up ahead of its first use, as a body of its own:
    on gfx12.5, the setup of the barrier objects, one a multiplication of
    the block, their counts and every wave's membership (`_mult_object_init`).

    Asked of the finished bodies, as `_check_barriers` asks them, and not
    of the prediction the block was sized from: the objects come out of a
    pool of 64 a WGP, so a kernel whose multiplications never meet apart
    asks the dispatch for none.  And ahead of every section, since the
    prologue holds the block's own barrier: there every wave of the block
    arrives, before the first guard of the first traversal.
    """
    target = self._context.target
    if (self._num_threads <= target.hw.vec_unit_length
            or not target.sync_mult(self._num_threads)):
      return ()
    from tensorforge.backend.pir import engines
    if not any(obj.per_mult for section in (self._sections if sections is None
                                            else sections)
               for obj in engines.objects(section.body)):
      return ()
    init = self._mult_object_init(self._launch.mults_per_block)
    return () if init is None else (init,)

  def _launch_read(self, section) -> tuple:
    """What the body built for `section` read of the launch, as far as the
    answer would change it: how many multiplications share the block, where
    a block-wide copy divides its elements among them, the traversal is
    driven a group of rows at a time, or the threads of the block copy in the
    shards of the batch-constant operands (`_shard_spec`); how uniform
    each traversal is, which decides where a barrier may sit; and the
    distance between the multiplications' arenas, where a matrix path
    addresses its neighbors' tiles (`set_mult_stride`)."""
    obj = section.shr_mem_obj
    loops = []

    def walk(instrs):
      for instr in instrs:
        if isinstance(instr, BatchLoop):
          loops.append(instr)
        for region in instr.regions():
          walk(region)
    walk(section.stream)
    return (obj.get_mults_per_block()
            if (self._depends_on_mults(section)
                or section.shards) else None,
            tuple(loop.uniform_scope() for loop in loops),
            obj.get_size_per_mult() if self._asked_mult_stride(section)
            else None)

  def _shared_align(self) -> int:
    """What every shared buffer starts on, in elements
    (`pir.allocate.SHARED_ALIGN_BYTES`)."""
    from tensorforge.backend.pir.allocate import SHARED_ALIGN_BYTES
    return max(1, SHARED_ALIGN_BYTES // self._context.fp_type.size())

  def _size_per_mult(self, end: int) -> int:
    """What one multiplication's arena takes, for buffers that end at `end`:
    padded by the threads' share of a bank row, so that the multiplications of
    a block start on different banks, and aligned.

    And staggered where a read of the body spans the arenas of several
    multiplications at once (`neighbor_arenas`): their copies then start
    `row / group` elements of a bank row apart, `row` the elements a row of
    banks holds.  The threads' share above is a whole row in double precision
    at sixteen lanes -- 16 doubles are the 32 banks -- so the four copies a
    wave of the stacked scheme reads (`MatmulOperands.B_shard`) sat on the
    same banks, a 4-way conflict on MI300A; a quarter row apart, a fragment's
    sixteen lanes, four copies by four columns of an odd leading dimension,
    land on sixteen distinct pairs of banks."""
    alignment = self._shared_align()
    banks = self._context.target.hw.shmem_banks
    overhead = (self._num_threads % banks) // alignment * alignment
    size = -(-(end + overhead) // alignment) * alignment
    group = self._neighbor_arenas()
    row = banks * 4 // max(1, self._context.fp_type.size())
    if group > 1 and row % group == 0 and (row // group) % alignment == 0:
      size += (row // group - size) % row
    return size

  def _neighbor_arenas(self) -> int:
    """The most multiplications' arenas one read of the section's body spans
    (`MultilinearInstruction.neighbor_arenas`), 0 where none does."""
    section = getattr(self, '_section', None)
    if section is None or getattr(section, 'stream', None) is None:
      return 0
    out = 0

    def walk(instrs):
      nonlocal out
      for instr in instrs:
        ask = getattr(instr, 'neighbor_arenas', None)
        if ask is not None:
          out = max(out, ask())
        for region in instr.regions():
          walk(region)
    walk(section.stream)
    return out

  @staticmethod
  def _depends_on_mults(section) -> bool:
    """Whether the body read how many multiplications share the block: a
    block-wide copy divides its elements among them, and a group of rows
    is the block where the traversal is driven a group at a time."""
    def walk(instrs):
      for instr in instrs:
        if getattr(instr, '_blockwide', False):
          return True
        if isinstance(instr, BatchLoop) and instr._group_size > 1:
          return True
        if any(walk(region) for region in instr.regions()):
          return True
      return False
    return walk(section.stream)

  def _refuse_unplaced(self) -> None:
    """With nothing preloaded left to drop, a block that holds no
    multiplication is not a smaller launch but no launch: block height 0 and a
    shared window never declared.  SeisSol's damage step at order 6 in double
    precision would go that far, in silence."""
    obj = self._section.shr_mem_obj
    per_mult = obj.get_size_per_mult() or 0
    size = self._context.fp_type.size()
    cap = self._context.target.hw.max_local_mem_size_per_block
    # Which of the two bounds bit, because they ask for different answers:
    # shared memory for a narrower multiplication or fewer preloaded
    # operators, the thread count for a narrower one only.  `RegmaxBlockPolicy`
    # caps a block at 128 threads on NVIDIA and 256 elsewhere, so a
    # multiplication 512 lanes wide gets no block, and one message for both
    # would refuse it as though its 11 KB of shared memory were the problem.
    asked = per_mult * size + obj.get_global_size() * size
    index = len(self._sections)
    group = (1 if self._element_group is not None else
             self._group_size(index, self._section_traversal(index)[0]))
    threads = self._context.target.hw.max_threads_per_block
    if group > 1 and asked <= cap and self._num_threads <= threads:
      # One would fit, and a block takes the group whole (`_mults_for`).
      wave = self._context.target.hw.vec_unit_length
      alone = -(-self._num_threads // wave) * wave
      raise GenerationError(
          f'the {group} multiplications of a group, {self._num_threads} '
          f'threads each, need {asked + (group - 1) * per_mult * size} B of '
          f'shared memory together, and a block on this device has {cap} B '
          f'and {threads} threads; TF_LANES={alone} spreads one over whole '
          f'waves, which it shares with no other')
    if asked <= cap:
      raise GenerationError(
          f'one multiplication is {self._num_threads} threads wide and no '
          f'block holds one: the block is capped below that, while its '
          f'{asked} B of shared memory would fit the {cap} B a block has')
    raise GenerationError(
        f'one multiplication needs {per_mult * size} B of shared memory '
        f'({per_mult} elements, plus {obj.get_global_size() * size} B for '
        f'the whole block), and a block on this device has {cap} B')

  def _build_section(self, index: int, section):
    """Section `index` as one optimized body, checked first, and the layout
    its shared memory got.

    Everything the check depends on is in place by now -- who declares each
    window, the block the body is built for -- and testing one instruction
    at a time and aborting at the first unprepared one would hide every other
    problem behind it.
    """
    from tensorforge.backend.pir import allocate
    self._set_mult_stride(section)
    self._verify_section(section.stream, index)
    obj = section.shr_mem_obj
    place = pir.PlaceBuffers(
        arenas={obj.name: allocate.MULT,
                GeneralLexicon.TOTAL_SHR_MEM: allocate.BLOCK},
        align=self._shared_align(), block_align=self._shared_align(),
        unit=self._context.fp_type.size(),
        share_block=self._share_block_buffers(), front=section.front)
    unfenced: List[str] = []
    built = section.unsharded = None
    if not section.shards and self._asks_for_shards():
      built = section.unsharded = _Unsharded(
          [], obj.get_mults_per_block(),
          dict(self._context.swizzle_decisions), self._names.mark())
    body = AbstractInstruction.optimized_body(
        self._context, self._names,
        lambda body: self._emit_section(body, index, section),
        arena=obj.name, place=place,
        barriers=self._barriers(section, unfenced),
        metrics=self._metrics, shards=self._shard_spec(section),
        trips=self._trip_spec(), carry=self._carry_spec(section),
        apart=self._lanes_apart, lanes=self._num_threads,
        block_threads=self._num_threads * (obj.get_mults_per_block() or 1),
        unsharded=None if built is None else built.bodies)
    if built is not None:
      built.until = self._names.mark()
    if unfenced:
      # Shared accesses the threads of a multiplication meet at, in a region
      # no barrier may enter: emitted anyway, the kernel races.  A
      # multiplication over two 32-wide sub-groups on PVC did, its stagings
      # read before the other sub-group wrote them (SeisSol order 5 F64).
      raise (LanesMeet if self._lanes_apart else GenerationError)(
          f'section {index} cannot be emitted: ' + '; '.join(unfenced))
    if self._lanes_apart and any(
        s.attr('crosslane') for s in pir.core.walk_stmts(body)):
      raise LanesMeet(f'section {index}: a lane reads what another one holds')
    return body, place.layout

  def _trip_spec(self) -> Optional[dict]:
    """What `trips.trip_shards` takes besides the body, where
    `Options.trip_shards` asks for it: the lanes a multiplication spans,
    which copy a trip's shard between them -- where the target has the
    asynchronous copy, and the lane is `threadIdx.x`: the lanes of one
    multiplication a run of them, which a layout that interleaves the
    multiplications of a group does not give."""
    if not self._context.get_user_options().trip_shards:
      return None
    target = self._context.target
    if not (target.async_staging(self._context.get_user_options(),
                                 self._num_threads,
                                 self._context.fp_type.size())
            and target.async_copy_path()):
      return None
    if self._context.fp_type.size() not in target.copy_async_sizes():
      return None
    split = self._mult_layout()
    if not (split.contiguous or split.whole_waves):
      return None
    return dict(threads=self._num_threads)

  def _carry_spec(self, section) -> Optional[dict]:
    """What `pir.CarryTrips` takes besides the body: the lanes a
    multiplication spans, which `threadIdx.x` counts -- where the lanes of
    one multiplication are a run of them, which a layout that interleaves
    the multiplications of a group does not give, and every lane would not
    be asked about -- and the multiplication's own arena, which no lane of
    another multiplication reaches."""
    split = self._mult_layout()
    if not (split.contiguous or split.whole_waves):
      return None
    return dict(threads=self._num_threads, arena=section.shr_mem_obj.name)

  def _shard_spec(self, section) -> Optional[dict]:
    """What `pir.ShardLoads` takes besides the body, where the placement
    gives `section` shards (`_place_section`): their budget, and the block
    whose threads copy them in."""
    if not section.shards:
      return None
    return dict(arena=GeneralLexicon.TOTAL_SHR_MEM,
                align=self._shared_align(), budget=section.shards,
                mults=section.shr_mem_obj.get_mults_per_block(),
                threads=self._num_threads, fptype=self._context.fp_type,
                static=self._context.get_user_options().preload_shards,
                stream=section.streams,
                # Only where the block is one group (`Section.streams`), whose
                # loop the room's block barriers can stand in.
                stream_rest=(self._context.get_user_options().stream_shards
                             if section.streams else 0.0),
                split=self._context.get_user_options().split_member_copies,
                lead=self._context.get_user_options().split_member_lead,
                aligns=self._proven_alignments(),
                extents=self._operand_extents(),
                report=section.shard_report)

  def _operators_past_block(self) -> bool:
    """Whether the batch-constant operands take more than a block's shared
    memory, stored (`_operand_extents`) -- or than the shards may take, where
    `preload_shard_budget` says: where they do not, everything of them a
    block holds fits for the whole batch loop, and a room for the rest
    (`Options.stream_shards`) would hold nothing -- but cost the block its
    size, one group of `stage_group` multiplications.  Under
    `preload_by_section`, the operands the section reads."""
    total = (sum(self._operand_extents(here=True).values())
             * self._context.fp_type.size())
    cap = self._context.target.hw.max_local_mem_size_per_block
    budget = self._context.get_user_options().preload_shard_budget
    if budget:
      cap = min(cap, budget)
    return total > cap

  def _reads_here(self, symbol) -> bool:
    """Whether the section being built reads `symbol`'s operand, a merged
    run's member through its stand-in included -- always, where nothing
    limits a section to what it reads (`preload_by_section`)."""
    return self._section_reads is None or id(symbol.obj) in self._section_reads

  def _operand_extents(self, here: bool = False) -> dict:
    """How many elements each batch-constant operand is stored over, by the
    name of its binding (`Tensor.storage_volume`): an order a multiplication
    chose for it reaches past its box, and the binding was typed from the
    box before that.  With `here`, the operands the section reads
    (`_reads_here`)."""
    out = {}
    for symbol in self._scopes.get_global_scope().values():
      obj = symbol.obj
      if (getattr(obj, 'addressing', None) == Addressing.NONE
          and symbol.stype != SymbolType.Data
          and (not here or self._reads_here(symbol))):
        out[f'{GeneralLexicon.GLOBAL_MEM_PREFIX}{symbol.name}'] = int(
            obj.storage_volume())
    return out

  def _proven_alignments(self) -> dict:
    """What the frontend proves of the batch-constant operands' bases, in
    bytes, by the name of their binding (`Symbol.linear_align_bytes`): how
    wide the shards may copy them."""
    out = {}
    for symbol in self._scopes.get_global_scope().values():
      obj = symbol.obj
      if (getattr(obj, 'addressing', None) == Addressing.NONE
          and symbol.stype != SymbolType.Data):
        out[f'{GeneralLexicon.GLOBAL_MEM_PREFIX}{symbol.name}'] = (
            symbol.linear_align_bytes())
    return out

  def _with_arena(self, section, body):
    """`body` behind the declarations of the arena it addresses, which are
    the one thing in it that depends on the launch: the block's arena is as
    large as the block, and a multiplication's starts where the
    multiplications before it end.  Ahead of them, the row they are addressed
    by, where it is read as the wave's (`_declare_wave_row`)."""
    from tensorforge.backend.instructions.allocate import ShrMemAlloc
    builder = pir.IRBuilder(fptype=self._context.fp_type,
                            context=self._context, alloc=self._names)
    self._declare_wave_row(builder)
    for instr in section.stream:
      if isinstance(instr, ShrMemAlloc):
        instr.gen_ir(builder)
    return tuple(builder.finish()) + tuple(body)

  def _share_block_buffers(self) -> bool:
    """Whether the block's shared buffers may share bytes by occupancy, as
    the multiplication's do (`Options.share_block_buffers`,
    `pir.allocate`): only where the barriers are placed behind the
    allocator (`enable_sync_block_opt`), which fences a write over the bytes
    another buffer was read from.  Without that pass the builders' barriers
    stand where they put them, and they know buffers, not bytes."""
    options = self._context.get_user_options()
    return bool(options.share_block_buffers
                and options.enable_sync_block_opt)

  def _barriers(self, section, report=None) -> 'pir.PlaceBarriers':
    """Where the multiplication's threads meet in `section` (`pir.barriers`).

    The section is one body, so the pass sees every access a barrier has to
    order and the order they ended up in.  What it needs from here is what a
    body does not say: which arena is the multiplication's and which the
    block's, which barrier a multiplication has (`SyncThreads.participants`),
    and over how many threads an element's own data is spread.
    """
    from tensorforge.backend.pir import barriers
    from tensorforge.backend.pir.build import barrier_stmt
    from tensorforge.backend.pir.core import Participants
    if not self._context.get_user_options().enable_sync_block_opt:
      # The builders placed their barriers themselves, where they stand.
      return None
    obj = section.shr_mem_obj
    arena = pir.Arena({
        obj.name: (barriers.MULT, 0),
        GeneralLexicon.TOTAL_SHR_MEM: (barriers.BLOCK, 0)})
    sync = SyncThreads(self._context, self._num_threads)
    who = sync.participants()
    wave = self._context.target.hw.vec_unit_length
    # One thread at every cell of an element's data: a work-item that holds
    # the lanes as one vector.  The multi-element layout hands its elements'
    # data to other threads by a table of pointers, in shared memory and
    # under barriers of its own (`compute.multi_element`), and what it reads
    # of global memory it has not written there.
    alone = (self._context.target.explicit_simd
             or self._element_group is not None)

    def make(block):
      if block:
        return barrier_stmt(Participants.BLOCK, wave)
      if self._lanes_apart:
        raise LanesMeet('a barrier of lanes that lie in several waves')
      return barrier_stmt(who, wave, self._num_threads)

    return pir.PlaceBarriers(arena, make, sync.barrier_scope(),
                             lanes=1 if alone else self._num_threads,
                             report=report)

  def _emit_section(self, body, index: int, section) -> None:
    """One section, as one body: the arena and its windows, the operators
    preloaded into it, and the traversal of the elements.

    One body because they share what a pass would want to see across them --
    a window bound in the prologue is the same buffer the loop reads, a
    pointer computed once is the same pointer -- and because a transfer, the
    pointer it reads and the wait that retires it have to be values of one
    body to be a structured `copy.async`.

    The traversal's indices are values of it too (`_traversal_indices`), and
    published the way a loop publishes its own (`BatchLoop.batch_indices`):
    what is emitted ahead of the loop and names an element -- a peeled
    transfer -- takes it as an operand.  Inside the loop, the loop's own
    bindings answer instead.
    """
    from tensorforge.backend.instructions.allocate import ShrMemAlloc
    self._declare_lane_mapping(body)
    loop = next((i for i in section.stream if isinstance(i, BatchLoop)), None)
    with BatchLoop.batch_indices(body) as bound:
      bound.update(self._traversal_indices(body, index, loop))
      for instruction in section.stream:
        # Declared once the launch is decided (`_with_arena`).
        if not isinstance(instruction, ShrMemAlloc):
          instruction.gen_code(body)

  def _traversal_indices(self, body, index: int, loop=None) -> dict:
    """Where this thread's traversal of section `index` starts, and the first
    two elements it visits.

    `batchId_start` is the launch geometry's answer (`_section_traversal`) and
    is not bounded by the element count: the rows whose start is past the end
    are the common case at the end of a batch.  `batchId1` is it clamped to
    element 0, so that a transfer issued ahead of the loop reads an element
    that exists; `batchId2` is the one after, clamped the way the loop clamps
    its lookahead.

    Values named by their hints only.  Nothing in the default configuration
    reads any of them, and `dce` takes them away there.
    """
    from tensorforge.backend.pir.core import BOOL, SIZE, Uniformity
    name = GeneralLexicon.BATCH_ID_NAME
    start_text, stride = self._section_traversal(index)
    # In stacks where the multiplication computes several elements at once:
    # the traversal's index is a stack's, and one past the last stack is
    # past the batch (`stacking.count`).
    count = body.extern_value(
        stacking.count(self._count_index(index), self._stack), SIZE,
        uniform=Uniformity.GRID)
    out = {}
    parts = self._batch_parts(index, loop)
    if parts == 1:
      # The launch geometry's spelling, bound where it is read and declared
      # nowhere.  `threadIdx.y` is in it: every thread of one multiplication
      # starts at the same element, and the multiplications of a block do
      # not, where it holds more than one (`BatchLoop.index_uniformity`).
      start = body.extern_value(start_text, SIZE,
                                uniform=(Uniformity.MULT if loop is None
                                         else loop.index_uniformity()),
                                hint=f'{name}_start')
      end = count
    else:
      # The loop reads its stride and its end off these as well
      # (`BatchLoop._gen_code_inner`): a part ends ahead of the batch.
      start, stride, end = self._parted_traversal(body, count, parts)
      out = {f'{name}_stride': stride, f'{name}_end': end}
    inside = body.op('lt', BOOL, start, end, hint='startInBatch')
    first = body.op('select', SIZE, inside, start, 0, hint=f'{name}1')
    ahead = body.op('add', SIZE, first, stride, hint='firstAhead')
    inside = body.op('lt', BOOL, ahead, end, hint='firstAheadInBatch')
    second = body.op('select', SIZE, inside, ahead, first, hint=f'{name}2')
    out.update({f'{name}_start': start, f'{name}1': first,
                f'{name}2': second})
    return out

  def _mult_layout(self) -> MultLayout:
    """Where the lanes of a multiplication sit in the block's waves."""
    return MultLayout(self._num_threads,
                      self._context.target.hw.vec_unit_length,
                      self._lanes_apart)

  def _wave_uniform_row(self, layout: MultLayout) -> bool:
    """Whether this build reads the row of the block as the wave's
    (`wave_uniform_rows`).

    Where every multiplication is a whole number of waves, each wave holds
    one row, and the target can say so (`Target.reads_first_lane`).  Where
    several share a wave the row differs between them, and only their group
    is alike across it.  Not in the multi-element layout's lanes form,
    whose lanes are each an element of their own: the row is the wave's,
    but the pointers it binds are a lane's (`Trip.LANE_GROUP`).
    """
    if self._element_group is not None and self._element_group.lanes:
      return False
    return (layout.whole_waves
            and self._context.target.reads_first_lane()
            and self._context.get_user_options().wave_uniform_rows)

  @contextmanager
  def _lane_mapping(self):
    """Bind the lane and multiplication spellings for the whole build.

    Where a multiplication is a run of lanes inside one wave, `threadIdx.x`
    *is* the lane and `threadIdx.y` the multiplication, and this binds nothing
    -- except where it is a whole number of waves: the multiplication is then
    `threadIdx.y` read once as the wave's (`_wave_uniform_row`), and every
    reader takes that.

    Where it is not -- 48 lanes over a 32-wide wave -- the two cannot both be
    an axis of the launch geometry.  Laying the multiplication along `x` would
    put 32 of its lanes in one wave and 16 in the next, so the three waves of
    a group would hold three different shapes (32-0, 16-16, 0-32) and the body
    would have to branch on which one it is in.  So the launch is in units of
    `gcd` lanes instead (`MultLayout`), dealt out to the multiplications of a
    group in turn, and the lane and the multiplication are *derived* from the
    unit: every wave then holds the same shape.

    Named rather than substituted at each use: the two indices are read by the
    addressing, the guards, the barriers and the batch loop, and every one of
    them asks the lexic for the spelling.  Rebinding the spelling for the
    length of the section reaches all of them at once, and `block_dim_y` goes
    with them -- the batch stride is multiplications per block, which is then
    not the `y` extent.
    """
    lexic = self._context.target.lexic
    layout = self._mult_layout()
    # The hardware spellings, kept aside for the few places that mean the
    # thread and not the lane: a block-wide loader numbering its threads
    # (`AbstractShrMemLoader._linear_idx`) asks for a unique index over the
    # block, which the derived lane is not.
    lexic.raw_thread_idx_x = getattr(lexic, 'thread_idx_x', None)
    lexic.raw_thread_idx_y = getattr(lexic, 'thread_idx_y', None)
    # Not every lexic spells a block extent along `x`: SYCL names the axes
    # differently, and the mapping below is not reached on those targets.
    lexic.raw_block_dim_x = getattr(lexic, 'block_dim_x', None)
    if layout.contiguous or layout.whole_waves:
        # A run of lanes inside one wave, or a whole number of waves: either
        # way every wave holds one shape already, and `threadIdx.x` is the
        # lane.
        if not self._wave_uniform_row(layout):
            yield layout
            return
        # A whole number of waves: `threadIdx.y` is the same on every lane of
        # one, and read once as the wave's it is the same to the compiler.
        # Every reader asks the lexic, the block-wide loader numbering its
        # threads too -- the value is the hardware's, held once.  The lanes go
        # with the binding, for the element pointers (`GetElementPtr`).
        saved = (lexic.thread_idx_y, lexic.raw_thread_idx_y)
        self._row_source = lexic.thread_idx_y
        lexic.thread_idx_y = lexic.raw_thread_idx_y = MULT_NAME
        lexic.wave_row_lanes = self._num_threads
        try:
            yield layout
        finally:
            lexic.thread_idx_y, lexic.raw_thread_idx_y = saved
            lexic.wave_row_lanes = None
        return
    saved = (lexic.thread_idx_x, lexic.thread_idx_y, lexic.block_dim_y)
    lexic.thread_idx_x, lexic.thread_idx_y = LANE_NAME, MULT_NAME
    # Multiplications per block, which is what the batch traversal steps by.
    # As an expression over the `y` extent rather than the number itself:
    # `mults_per_block` is decided from the body's layout, after the loop that
    # reads this was built, and a name declared in the kernel would not reach
    # the launcher.
    lexic.block_dim_y = (f'({lexic.block_dim_y} / {layout.units_per_mult})'
                         if layout.units_per_mult > 1 else lexic.block_dim_y)
    try:
        yield layout
    finally:
        lexic.thread_idx_x, lexic.thread_idx_y, lexic.block_dim_y = saved

  def _generate_kernel(self):

    # Where the writing starts naming, for a writing again
    # (`emitted_with_pin`).
    self._names_before_kernel = self._names.counter
    writer = Writer()
    # The allocator the bodies were named from, so that what is written is
    # what was built.
    writer.alloc = self._names
    top = writer.mark()
    # One `__global__` function a launch: all the sections, or each run of
    # them between two launch boundaries (`_launch_groups`), the first under
    # the kernel's name and the next ones under it with `_launch<k>`.
    groups = self._launch_groups()
    for launch, group in enumerate(groups):
      if launch:
        writer.new_line()
      with self._generate_kernel_proto(writer, launch=launch):
        # Integer constants carry the suffixes of `base.h`, which live in
        # `tensorforge::literals` rather than in the global namespace.
        writer('using namespace tensorforge::literals;')
        if launch == 0:
          self._write_kernel_meta_data(writer)
        else:
          writer(f'// launch {launch} of {len(groups)}, after a grid barrier: '
                 f'section{"s" if len(group) > 1 else ""} '
                 f'{", ".join(map(str, group))} of the kernel above')
          writer.new_line()
        mark = writer.mark()
        sections = [self._sections[i] for i in group]
        prologue = self._barrier_prologue(sections)
        if prologue:
          pir.emit(prologue, writer, self._context)

        # Every body of the kernel, for what a body's emitter asks of the
        # kernel as a whole: whether it issues a matrix instruction anywhere,
        # which a fused DPP block on CDNA waits behind itself for
        # (`amd.dpp_block`) -- the compiler may bring an MFMA of one section
        # behind a block of another.
        self._context.kernel_bodies = tuple(s.body for s in sections)
        # What the bodies read from around them; None where one does not say.
        read = set()
        try:
          for section in sections:
            # What each section lays down, for `fission='auto'`
            # (`BuildMetrics.section_code_units`).
            before = self._metrics.code_units or 0
            with writer.AnonymousScope():
              outside = AbstractInstruction._emit_shared_body(
                  self._context, writer, section.body, self._metrics,
                  self._num_threads, section.need,
                  self._element_group is not None, whole=True)
            read = None if None in (read, outside) else read | outside
            self._metrics.record_section_code(
                (self._metrics.code_units or 0) - before)
        finally:
          self._context.kernel_bodies = None
        writer.insert(mark, self._own_bindings(read))
        body = writer.since(mark)
    if self._ceiling is not None:
      # One launch, so what was written last is the kernel's body.
      self._write_large_function(writer, body)
    # Ahead of the signature that names them, and ahead of the launcher that
    # builds one: both sit in this translation unit, and the kernel comes
    # first in it.  Written last, when the functions have said which of the
    # tables they read (`_own_bindings`).
    for name in self._own_unread:
      self._module_tables.pop(name, None)
    definitions = self._definitions()
    if definitions:
      writer.insert(top, definitions + [''])

    self._kernel = self._name_module_operands(writer.get_src())
    self._warn_icache()
    self._lane_config = LaneConfig(self._num_threads,
                                   self._num_active_threads, self._lead_width,
                                   self._lanes_apart)

  def _write_again(self) -> None:
    """The kernel written a second time, after what its first writing decided
    (`_attach_narrow`) and its comment says: the same bodies under the same
    names, and what they counted stands."""
    import warnings
    counted, self._metrics = self._metrics, BuildMetrics(
        self._measure_pressure)
    self._names.counter = self._names_before_kernel
    try:
      with warnings.catch_warnings():
        # Said once, of the first writing.
        warnings.simplefilter('ignore')
        self._generate_kernel()
    finally:
      self._metrics = counted

  @_of_the_build
  def emitted_with_pin(self, pin: int, shared: Optional[bool] = None):
    """`(kernel, metrics)`: the kernel this build writes, written again with
    its loads fenced every `pin` (`Options.pin_loads`) -- counting the loads
    from shared memory or not where `shared` says (`Options.pin_shared`;
    None keeps the build's) -- and what that writing counted
    (`common.metrics.BuildMetrics`).

    The fence is the emitter's alone (`abstract_instruction._pin_every`):
    every body is the same pinned or not, so a tuner asking what the pinned
    build costs needs the writing, not another build -- which is most of a
    build (`tuning.lanes_rule`).  Named from where the first writing started,
    so that the body written is the one a build with that pin writes; the
    options line and the kernel's name stay this build's.  The build is left
    as it was."""
    import warnings
    saved = (self._kernel, self._metrics, self._names.counter,
             self._lane_config)
    self._metrics = BuildMetrics(self._measure_pressure)
    self._names.counter = self._names_before_kernel
    self._context.forced_pin = pin
    self._context.forced_pin_shared = shared
    try:
      with warnings.catch_warnings():
        # Said once, of the build itself.
        warnings.simplefilter('ignore')
        self._generate_kernel()
      return self._kernel, self._metrics
    finally:
      self._context.forced_pin = None
      self._context.forced_pin_shared = None
      (self._kernel, self._metrics, self._names.counter,
       self._lane_config) = saved

  def _warn_icache(self) -> None:
    """Say so when the kernel's code is larger than the instruction cache.

    A warning, like the register budget's: a kernel that does not fit still
    runs, and slower -- the batch loop keeps its body resident only if the
    cache holds it, and otherwise fetches the difference again on every
    iteration.  The tuning scorer is what acts on it (`tuning.static_score`).
    A kernel cut into pieces (`Options.fission`) runs one piece's loop at a
    time, so its largest piece is what has to fit.
    """
    import warnings
    from tensorforge.analysis.icache import (ICacheBudgetWarning, code_bytes,
                                             icache_excess)
    hw = self._context.target.hw
    pieces = self._metrics.section_code_units or []
    units = max(pieces) if len(pieces) > 1 else self._metrics.code_units
    excess = icache_excess(units, hw)
    if excess:
      warnings.warn(
          f'{self._base_kernel_name}: about '
          f'{code_bytes(units, hw)} '
          f'B of code against an instruction cache of {hw.icache_size} B on '
          f'{hw.model}; the batch loop fetches the difference again on every '
          f'iteration.  Rolling a reduction (`k_roll`, `k_unroll_max`), '
          f'merging repeated operations, or fewer lanes with more elements '
          f'each makes the body smaller.',
          ICacheBudgetWarning, stacklevel=2)

  def _resident_blocks(self) -> Optional[int]:
    """How many of these blocks fit on one SM, counting what is known exactly.

    Shared memory per block and threads per block are not estimates: the first
    is what the allocator laid out and the second is the launch geometry, and
    both budgets are in the hardware description.  So this half of occupancy
    can be computed rather than modeled -- unlike the register half, where
    the figure is bytes of live values and the hardware counts registers after
    allocation, a mapping that spreads over a factor of seventy across the
    corpus.

    Which makes the two worth keeping apart rather than adding up.  A caller
    comparing configurations can let this decide where it speaks and fall back
    on the model where it does not, instead of folding a fact and a guess into
    one number that is neither.

    The register limit is *not* applied here even though `max_reg_per_block`
    exists: applying it would need the register count, which is the thing that
    is not known.
    """
    if self._launch is None:
      return None
    hw = self._context.target.hw
    per_block = self._launch.shared_bytes
    threads = self._num_threads * self._launch.mults_per_block
    limits = [hw.max_block_per_sm]
    if per_block:
      limits.append(hw.local_mem_size_per_sm // per_block)
    if threads:
      limits.append(hw.max_threads_per_sm // threads)
    return max(0, min(limits))

  def _make_launch_config(self) -> LaunchConfig:
    """The launch every section runs under (`generators.launch`).

    One launch serves all sections, so they have to agree on how many
    multiplications a block holds: a section planned for fewer would find
    per-multiplication windows and groups it never laid out.  None of the
    corpus's multi-section kernels disagree, and one that does is an error:
    taking one section's figure for the launcher and another's for the launch
    bounds would make it a wrong launch instead.  The shared memory is the
    largest any section needs.

    What a section needs is its buffers and what its lanes read past the end
    of them (`_overrun`) -- as far as a block may have that much: where the
    buffers alone come up to `max_local_mem_size_per_block`, such a read
    stays outside.
    """
    limit = (self._context.target.hw.max_local_mem_size_per_block
             // self._context.fp_type.size())

    def shared_elements(section):
      buffers = section.shr_mem_obj.get_total_size()
      return max(buffers, min(buffers + section.overrun, limit))
    sections = tuple(
        SectionLaunch(section.shr_mem_obj.get_mults_per_block(),
                      shared_elements(section), bool(section.barrier))
        for section in self._sections)
    mults = {s.mults_per_block for s in sections}
    if len(mults) != 1:
      raise InternalError(
          f'the sections of one kernel planned {sorted(mults)} '
          f'multiplications per block, and one launch serves them all')
    mults_per_block = mults.pop()
    shared = max(s.shared_elements for s in sections)
    layout = self._mult_layout()
    plain = layout.contiguous or layout.whole_waves
    block_x = self._num_threads if plain else layout.unit
    block_y = (mults_per_block if plain
               else mults_per_block * layout.units_per_mult)
    if self._context.target.explicit_simd:
      # One work-item per multiplication: the lanes are the vector, and the
      # block counts multiplications (`EsimdLexic`).
      block_x, block_y = 1, mults_per_block
    return LaunchConfig(
        threads_per_mult=self._num_threads,
        active_threads=self._num_active_threads,
        lead_width=self._lead_width,
        mults_per_block=mults_per_block,
        block=(block_x, block_y, 1),
        shared_elements=shared,
        shared_bytes=shared * self._context.fp_type.size(),
        cooperative=any(s.barrier for s in sections),
        # A grid asked to cover the batch (`one_round_grid`) holds a block
        # an element group, the loop's one trip each.
        persistent=bool(self._persistent_threading) and not (
            self._grid_one_round()
            and self._context.get_user_options().resident_grid <= 0
            and not any(s.barrier for s in sections)),
        sections=sections)

  #: What the name of the kernel small batches run carries on top of this
  #: one's (`Options.batch_dispatch`).
  SMALL_SUFFIX = '_small'

  def _attach_small(self) -> None:
    """Build the kernel small batches run (`Options.batch_dispatch`), where
    the tuner chose one and this launcher can hand them to it.

    From copies of the caller's descriptors made before any build
    (`_autotune`), as the tuner's candidates are: a build leaves its storage
    on the tensors.  Kept only where it stores every operand as this build
    does -- the host lays them out once, for both -- asks for no argument
    this launcher is not given, each of the same type, and defines no table
    under a name this build defines otherwise.  Its launcher is called with
    this one's arguments, matched by the tensor they pass rather than by
    position or name: a build that copies an operator (`operator_copies`)
    names and orders the rest differently.  On CUDA and HIP, whose runtimes
    say what this kernel holds resident (`_generate_dispatch`), and over one
    batch count.  Why not, where not, goes on record (`_small_refused`,
    `kernel_info`).  Without a tuner's pick, the per-element kernel of
    `Options.form_dispatch` (`_attach_element`).
    """
    if self._small_pick is None:
      self._attach_element()
      return
    pick, context, holder = self._small_pick
    if (self._context.target.backend not in ('cuda', 'hip')
        or self._context.target.lexic.multiprocessor_count('n') is None):
      self._small_refused = 'backend'
      return
    if len(self.count_heads()) != 1:
      self._small_refused = 'counts'
      return
    if 'built' not in holder:
      # Once for every sibling of the merge decision: what it builds does not
      # depend on theirs.
      holder['built'] = None
      small = Generator(holder['descrs'], context,
                        self._thread_block_policy_type,
                        lanes=pick.lanes, attrs=self._attrs,
                        measure_pressure=self._measure_pressure)
      small._may_tune = False
      small._may_ceiling = False
      small._announce_identity = False
      small._base_kernel_name = (self._base_kernel_name
                                 + Generator.SMALL_SUFFIX)
      import warnings
      try:
        small.generate()
        holder['built'] = small.built
      except Exception as exc:                 # noqa: BLE001
        warnings.warn(f'batch_dispatch: the small-batch build '
                      f'({pick.label()}) failed, one kernel instead: {exc}')
    small, memo = holder['built'], holder['memo']
    if small is None:
      self._small_refused = 'build'
      return
    why, args = self._adoption(small, memo)
    if why is not None:
      self._small_refused = why
      return
    self._small, self._small_args = small, args

  def _adoption(self, small: 'Generator',
                memo: dict) -> Tuple[Optional[str], Optional[List[str]]]:
    """Whether this launcher can hand batches to `small`, built from copies
    of the caller's descriptors (`memo`, the caller's tensors to theirs):
    `(None, its arguments)` where it stores every operand as this build
    does -- the host lays them out once, for both -- or reads it from a table
    of its own (`_settle_own_operands`), asks for no argument this launcher
    is not given, each of the same type, and defines no table under a name
    this build defines otherwise; else `(why not, None)`."""
    for tensor, state in self._stored_operands().values():
      twin = memo.get(id(tensor))
      if twin is None:
        # A merged run's stand-in and a temporary the build made are its own
        # and have no copy; the stand-in's members, which the host lays out,
        # do.  Anything else without one is a tensor the comparison cannot
        # see.
        if (getattr(tensor, 'variant_members', ())
            or getattr(tensor, 'is_tmp', False)):
          continue
        return f'storage of {tensor.alias}: no copy', None
      if id(twin) in small._own_tables:
        # Read from a table of its own, whatever the host stores.
        continue
      if tuple(getattr(twin, field) for field in _STORAGE_FIELDS) != state:
        return f'storage of {tensor.alias}', None
    args = self._arguments_for(small, memo)
    if args is None:
      return 'arguments', None
    mine = {t.struct_name(): t.struct_definition() for t in self._param_tables}
    if any(mine.get(t.struct_name(), t.struct_definition())
           != t.struct_definition() for t in small._param_tables):
      return 'tables', None
    return None, args

  #: What the name of the per-element kernel `Options.form_dispatch` builds
  #: beside a multi-element form carries on top of the form's.
  ELEMENT_SUFFIX = '_element'

  def _hold_element_twin(self) -> None:
    """Copies of the caller's descriptors for the per-element kernel
    `Options.form_dispatch` may build beside this one (`_attach_element`),
    made before any build stores its order on the tensors, as `_autotune`
    copies them for the small batches' kernel -- only where a row of a table
    may name the kernel (`element_group.dispatch_choice`): `auto`'s
    multi-element layout asked for, the tuner not (`Options.batch_dispatch`
    is its own), the target and the element type of a row, and the list's
    section of a row's kind, whatever form the build then takes.  Not on a
    generator built to answer a question (`_may_tune`): a sibling takes the
    holder of the one it stands beside (`_sibling`), so that the
    per-element kernel is built once."""
    opts = self._context.get_user_options()
    if (self._element_twin is not None or not self._may_tune
        or self._small_pick is not None or opts.form_dispatch != 'auto'
        or opts.multi_element != 'auto'
        or opts.autotune not in ('', 'off')
        or not element_group.dispatch_rows(self._context)):
      return
    flat = [op for descr in self._given for op in descr.operations()]
    section, _ = element_group.classify(flat)
    if (section is None
        or element_group.dispatch_choice(section, self._context) is None):
      return
    memo = {}
    self._element_twin = {'descrs': copy.deepcopy(self._unstacked, memo),
                          'memo': memo}

  @staticmethod
  def _launch_refusal(gen: 'Generator') -> Optional[str]:
    """Why the launcher of `Options.form_dispatch` and of
    `Options.lanes_dispatch` does not branch around `gen`'s launch: one
    launch over one count, not cooperative -- a launch boundary, a second
    count or a grid barrier, none of which the measured kernels have, would
    each want the branch of its own."""
    if len(gen.count_heads()) != 1:
      return 'counts'
    if len(gen._launch_groups()) != 1:
      return 'launches'
    if gen._launch.cooperative:
      return 'cooperative'
    return None

  def _attach_element(self) -> None:
    """The per-element kernel the launcher runs up to the rounds of it a row of
    a table names (`Options.form_dispatch`, `element_group.dispatch_choice`),
    where this build takes the row's form (`element_group.plan_form`) and it
    names its section -- the copies held (`_hold_element_twin`) built once
    with `ELEMENT_OPTIONS` on the caller's options, under this kernel's name
    and `ELEMENT_SUFFIX`, announced by neither.  It reads the operators from
    tables of its own, as the kernel on fewer lanes does; where it can have
    none of one of them (`_tabled`), it stores every operand as this kernel
    (`ELEMENT_STORED`).  Kept where it is per element, both kernels are one
    launch (`_launch_refusal`), and this launcher can hand it its batches
    (`_adoption`: the operands stored alike or in tables, the arguments, the
    tables); why not, where a row names the section but not, goes on record
    (`_small_refused`, `kernel_info`)."""
    holder, group = self._element_twin, self._element_group
    if holder is None or group is None:
      return
    row = element_group.dispatch_choice(group.section, self._context,
                                        element_group.plan_form(group))
    if row is None:
      return
    self._dispatch_row = row
    why = Generator._launch_refusal(self)
    if why is not None:
      self._small_refused = why
      return
    if 'built' not in holder:
      # Once for every sibling: what it builds does not depend on theirs.
      holder['built'] = None
      holder['owns'] = all(
          _tabled(t) for t in tuning._tensors(holder['descrs'])
          if t.addressing == Addressing.NONE and not t.is_tmp)
      twin = Generator(holder['descrs'],
                       _with_options(self._context, **(
                           ELEMENT_OPTIONS if holder['owns']
                           else ELEMENT_STORED)),
                       self._thread_block_policy_type, lanes=self._lanes,
                       attrs=self._attrs,
                       measure_pressure=self._measure_pressure)
      twin._owns_operators = holder['owns']
      twin._may_tune = False
      twin._may_ceiling = False
      twin._announce_identity = False
      twin._base_kernel_name = (self._base_kernel_name
                                + Generator.ELEMENT_SUFFIX)
      import warnings
      try:
        twin.generate()
        holder['built'] = twin.built
      except Exception as exc:                 # noqa: BLE001
        holder['failed'] = f'{type(exc).__name__}: {str(exc)[:160]}'
        warnings.warn(f'form_dispatch: the per-element build failed, the '
                      f'{element_group.FORM_WORDS[row.form]} alone: {exc}')
    twin, memo = holder['built'], holder['memo']
    if twin is None:
      self._small_refused = (f'the per-element build failed '
                             f'({holder["failed"]})')
      return
    if twin._element_group is not None:
      self._small_refused = 'the per-element build took a multi-element form'
      return
    why = Generator._launch_refusal(twin)
    if why is None and twin._one_round(twin._launch.cooperative):
      # Its grid is the batch's and says nothing of what the device holds,
      # which the row's rounds are of.
      why = 'grid'
    if why is not None:
      self._small_refused = f'the per-element kernel\'s {why}'
      return
    why, args = self._adoption(twin, memo)
    if why is not None:
      self._small_refused = why
      return
    self._small, self._small_args = twin, args

  #: What the name of the kernel on fewer lanes carries on top of this one's
  #: (`Options.lanes_dispatch`).
  NARROW_SUFFIX = '_narrow'

  def _hold_narrow_twin(self) -> None:
    """Copies of the caller's descriptors for the kernel on fewer lanes
    `Options.lanes_dispatch` may build beside this one (`_attach_narrow`),
    made before any build stores its order on the tensors -- only where the
    rule has rates for the target (`narrow.rates`), the kernel runs per
    element, and its lanes are the generator's to pick: none given or asked
    for, and an element a multiplication.  Not on a generator built to answer
    a question (`trial`), for some batches alone or as the tuner's pick
    (`_may_tune`): a sibling takes the holder of the one it stands beside
    (`_sibling`)."""
    context, opts = self._context, self._context.get_user_options()
    if (self._narrow_twin is not None or not self._may_tune
        or not self._may_ceiling or self._small_pick is not None
        or opts.lanes_dispatch != 'auto' or self._grouped
        or self._stack > 1 or self._lanes is not None
        or 'lanes_per_mult' in context.get_asked_options().asked()
        or context.target.backend != 'cuda'
        or narrow.rates(context) is None):
      return
    memo = {}
    self._narrow_twin = {'descrs': copy.deepcopy(self._unstacked, memo),
                         'memo': memo}

  def _attach_narrow(self) -> bool:
    """The kernel on fewer lanes the launcher runs past the first round of
    this one (`Options.lanes_dispatch`, `generators.narrow`), and whether
    there is one.

    Once this kernel is written, which is what counts its instructions: where
    those bind it (`narrow.no_use`), the copies held (`_hold_narrow_twin`)
    are built on `narrow.LANES` lanes, once for every sibling, under this
    kernel's name and `NARROW_SUFFIX`, reading the operators from tables of
    its own.  Kept where the rule takes it (`narrow.refusal`), both kernels
    are one launch over a grid of the device's (`_launch_refusal`), and this
    launcher can hand it its batches (`_adoption`); why not is on record
    (`_narrow_refused`).

    One of the two has a second function for large batches
    (`Options.ceiling_dispatch`), the narrow one where it gains there
    (`narrow.second`): this one's is then not written.  Elsewhere this one's
    runs the batches short of the narrow kernel's (`narrow.least`), and all of
    them where the compiler spilled for that one (`_generate_past`).  None
    beside a kernel with a lane a point, which holds little a lane as it is
    and leaves none idle (`lanes.a_lane_a_point`)."""
    holder = self._narrow_twin
    if holder is None or self._lanes_apart:
      return False
    twin, why = self._narrow_build(holder)
    if why is None:
      why, args = self._adoption(twin, holder['memo'])
    self._narrow_refused = why
    if why is not None:
      return False
    self._narrow, self._narrow_args = twin, args
    self._narrow_least = narrow.least(twin, narrow.cost(self))
    if narrow.second(self._context):
      self._ceiling = None
      self._ceiling_refused = 'large batches run on fewer lanes'
    return True

  def _narrow_build(self, holder: dict
                    ) -> Tuple[Optional['Generator'], Optional[str]]:
    """The build on fewer lanes from what `_hold_narrow_twin` held, or why it
    is none of this kernel's (`_attach_narrow`)."""
    why = ('a multi-element form' if self._element_group is not None
           else 'lanes' if self._num_threads <= narrow.LANES
           else Generator._launch_refusal(self))
    if why is None and (
        not self._launch.persistent
        or self._context.get_user_options().resident_grid > 0):
      # Its grid is not the device's, which the rounds are counted in.
      why = 'grid'
    if why is not None:
      return None, why
    wide = narrow.cost(self)
    if wide is None:
      return None, 'the instructions were not counted'
    why = narrow.no_use(self, wide)
    if why is not None:
      return None, why
    if 'built' not in holder:
      holder['built'] = None
      twin = Generator(holder['descrs'],
                       _with_options(self._context, multi_element='off',
                                     lanes_per_mult=narrow.LANES),
                       self._thread_block_policy_type, attrs=self._attrs,
                       measure_pressure=self._measure_pressure)
      twin._may_tune = False
      twin._announce_identity = False
      twin._owns_operators = True
      twin._may_ceiling = narrow.second(self._context)
      twin._base_kernel_name = (self._base_kernel_name
                                + Generator.NARROW_SUFFIX)
      # Past these registers it is refused whatever it costs.
      twin._context.refused_past = narrow.NEED
      import warnings
      try:
        twin.generate()
        holder['built'] = twin.built
      except Exception as exc:                 # noqa: BLE001
        warnings.warn(f'lanes_dispatch: the build on {narrow.LANES} lanes '
                      f'failed, one kernel instead: {exc}')
    twin = holder['built']
    if twin is None:
      return None, 'the build failed'
    why = Generator._launch_refusal(twin) or narrow.refusal(twin, wide)
    return twin, (None if why is None else f'the narrow kernel: {why}')

  #: What the name of the function large batches run carries on top of the
  #: kernel's (`Options.ceiling_dispatch`).
  LARGE_SUFFIX = '_large'

  def _settle_ceiling(self) -> None:
    """Whether the kernel gets a second function for large batches, and what
    its launch bounds ask for (`Options.ceiling_dispatch`,
    `generators.ceiling`)."""
    asked = self._context.get_user_options().ceiling_dispatch
    if asked == 'off' or not self._may_ceiling:
      return
    why = self._ceiling_refusal()
    if why is None:
      from tensorforge.backend.instructions.abstract_instruction import (
          registers_needed)
      for section in self._sections:
        section.need = registers_needed(self._context, section.body,
                                        self._num_threads)
      hw = self._context.target.hw
      threads = self._num_threads * self._launch.mults_per_block
      rule = {}
      if self._element_group is not None:
        rule = ceiling.slot_rule(
            hw, threads, self._context.fp_type,
            bool(self._element_group.lanes.phases),
            [section.body for section in self._sections])
      if asked != 'auto':
        rule['blocks'] = asked
      self._ceiling = ceiling.choose(
          hw, threads, max(section.need for section in self._sections),
          held=self._resident_blocks(), **rule)
      if self._ceiling is None:
        why = 'no ceiling for what the body needs and the blocks an SM takes'
    self._ceiling_refused = why

  def _ceiling_refusal(self) -> Optional[str]:
    """Why the kernel stays one function under `Options.ceiling_dispatch`:
    what the rule was not measured for, or could not be handed a batch."""
    options, target = self._context.get_user_options(), self._context.target
    if target.backend != 'cuda' or target.hw.vendor != 'nvidia':
      return 'backend'
    if (options.ceiling_dispatch == 'auto'
        and not str(target.hw.model).startswith(ceiling.ARCHS)):
      return f'not measured to gain on {target.hw.model}'
    if self._least_blocks() != 1:
      return f'min_blocks_per_sm={self._least_blocks()}'
    slots = self._element_group is not None
    if slots and element_group.plan_form(self._element_group) != 'slots':
      return 'a multi-element form'
    # The slot form's own kernel of small batches is the per-element one
    # (`_attach_element`), which the launcher asks about first.
    if self._tuned is not None or (self._small is not None and not slots):
      return 'the tuner picked its kernels'
    why = Generator._launch_refusal(self)
    if why is not None:
      return why
    if not slots and (not self._launch.persistent or options.resident_grid > 0
                      or self._one_round(self._launch.cooperative)):
      # Its grid is not the device's, which the rounds are counted in.
      return 'grid'
    if any(ceiling.rolled(section.body) for section in self._sections):
      return 'a loop inside of the element\'s body'
    return None

  def _fewer_rounds(self, count: str) -> str:
    """The launcher's test for the batches the second function runs
    (`_generate_fewer_rounds`)."""
    return f'fewer_rounds_{self._base_kernel_name}({count})'

  def _generate_rooms(self, writer, lexic, kernel_name, shmemsize) -> str:
    """Statements that ask the runtime how many multiprocessors the device
    has (`smCount`) and how many blocks of the kernel's first and of its
    second function one holds at once (`held`, `heldLarge`).  Returned: the
    condition the second is worth a launch under at all -- an SM holds more
    of its blocks, and the compiler did not spill more for it than it may
    (`ceiling.Ceiling.spill`)."""
    x, y, z = self._launch.block
    writer(f'{lexic.kernel_range_object("block", f"{x}, {y}, {z}")};')
    writer(lexic.multiprocessor_count('smCount'))
    writer(lexic.function_room('held', 'local', kernel_name, 'block',
                               shmemsize))
    writer(lexic.function_room('heldLarge', 'localLarge',
                               kernel_name + Generator.LARGE_SUFFIX,
                               'block', shmemsize))
    return (f'heldLarge > held && localLarge <= local + '
            f'{self._ceiling.spill}')

  def _generate_fewer_rounds(self, writer, lexic, kernel_name,
                             shmemsize) -> None:
    """Whether the launcher takes the second function for a batch
    (`Options.ceiling_dispatch`): where the device, which holds more of its
    blocks at once, needs fewer rounds of them for it (`generators.ceiling`)
    -- and never where it gains nothing, which the runtime says at the first
    launch (`_generate_rooms`).  A round is what the device holds of a
    function at once, in elements."""
    elements = (self._launch.mults_per_block * max(1, self._stack)
                if self._element_group is None
                else self._element_group.elements)
    with writer.Block(f'static bool {self._fewer_rounds("std::size_t count")}'):
      writer('struct Round { std::size_t first, second; };')
      with Block(writer, 'static const Round round = []', '();'):
        gains = self._generate_rooms(writer, lexic, kernel_name, shmemsize)
        # One element where an SM holds no block, which the launch reports.
        writer(f'const std::size_t first = std::max<std::size_t>(1, '
               f'static_cast<std::size_t>({elements}) * smCount * held);')
        with writer.If(gains):
          writer(f'return Round{{first, static_cast<std::size_t>({elements})'
                 f' * smCount * heldLarge}};')
        writer('return Round{first, first};')
      writer('return (count + round.second - 1) / round.second '
             '< (count + round.first - 1) / round.first;')

  def _write_large_function(self, writer, body: str) -> None:
    """The kernel's second function: the first one's body, under launch
    bounds that leave a thread fewer registers."""
    writer.new_line()
    with self._generate_kernel_proto(writer, large=True):
      writer('using namespace tensorforge::literals;')
      writer(f'// the body of the kernel above, in at most '
             f'{self._ceiling.registers} registers a thread, for large '
             f'batches')
      writer.new_line()
      writer.raw(body)

  def _host_params(self) -> List[tuple]:
    """The launcher's parameters as `(name, tensor, role, type)`: the
    tensor it passes, or None for a count, a flag mask, a table of numbers,
    the index list and the stream; which of the tensor's parameters it is --
    the empty string for the tensor itself, else the suffix of its offset,
    its stride or its slot; and its declaration without the name."""
    lexic = self._context.target.lexic
    symbols = list(self._scopes.get_global_scope().values())
    tensors = {symbol.name: symbol.obj for symbol in symbols}
    params = self._base_params(symbols)
    params.append(KernelParam.opaque('void*', GeneralLexicon.STREAM_PTR_STR))
    suffixes = (GeneralLexicon.EXTRA_OFFSET, GeneralLexicon.STRIDE,
                GeneralLexicon.SLOT)
    out = []
    for param in params:
      declared = param.declaration(lexic, host=True)
      if declared is None:
        continue
      offset = next((suffix for suffix in suffixes
                     if param.name.endswith(suffix)
                     and param.name[:-len(suffix)] in tensors), '')
      base = param.name[:-len(offset)] if offset else param.name
      kind = (declared[:-len(param.name)].strip()
              if declared.endswith(param.name) else declared)
      out.append((param.name, tensors.get(base), offset, kind))
    return out

  def _arguments_for(self, small: 'Generator', memo: dict
                     ) -> Optional[List[str]]:
    """This launcher's parameters in the order `small`'s launcher takes
    them, or None where it asks for one this launcher does not have, or has
    with another type.  `small` was built from copies (`memo`, the caller's
    tensors to theirs): a tensor parameter is matched by the tensor it is a
    copy of, anything else by name."""
    mine = self._host_params()
    by_tensor = {(id(tensor), offset): (name, kind)
                 for name, tensor, offset, kind in mine if tensor is not None}
    by_name = {name: kind for name, tensor, _, kind in mine if tensor is None}
    original = {id(twin): key for key, twin in memo.items()}
    args = []
    for name, tensor, offset, kind in small._host_params():
      if tensor is None:
        if by_name.get(name) != kind:
          return None
        args.append(name)
        continue
      hit = by_tensor.get((original.get(id(tensor)), offset))
      if hit is None or hit[1] != kind:
        return None
      args.append(hit[0])
    return args

  def _definitions(self) -> List[str]:
    """What `_generate_kernel` writes ahead of the kernel."""
    return (self.param_table_types() + self.packing_table_definitions()
            + self.module_table_definitions())

  def _beside(self) -> List['Generator']:
    """The kernels the launcher hands some batches to instead of this one:
    the small batches' (`_attach_small`) and the one on fewer lanes
    (`_attach_narrow`)."""
    return [kernel for kernel in (self._small, self._narrow)
            if kernel is not None]

  def _append_kernels_beside(self) -> None:
    """The other kernels of the launcher after this one, without the
    definitions this one's text holds already: the module tables are guarded,
    the packing tables and the structs are not."""
    mine = set(self._definitions())
    for kernel in self._beside():
      text = kernel._kernel
      for definition in kernel._definitions():
        if definition in mine:
          text = text.replace(f'{definition}\n', '', 1)
        mine.add(definition)
      self._kernel = f'{self._kernel}\n{text}'

  def _dispatch_below(self) -> str:
    return f'dispatch_below_{self._base_kernel_name}()'

  def _dispatch_test(self, counts: List[str]) -> str:
    """The launcher's test for the batches it hands to the small kernel: the
    count below what the device holds of it, asked at the first launch
    (`_generate_dispatch`)."""
    return f'{counts[0]} < {self._dispatch_below()}'

  def _generate_dispatch(self, writer, lexic) -> None:
    """The small batches' entry points, declared, and the count below which
    the launcher takes them (`Options.batch_dispatch`): that many times the
    elements the small kernel holds at `tuning.dispatch_overlap` waves a
    SIMD -- the multiprocessors, as the runtime says at the first launch,
    times the waves a multiprocessor needs for one a SIMD
    (`pipeline.latency_waves`), times the overlap, times the elements a wave
    of the small kernel computes.  Past it the small kernel's waves take
    turns, and the throughput pick's longer chain is the shorter launch.
    The per-element kernel of `Options.form_dispatch` takes the rounds its row
    names: as many times the elements of the blocks the device holds of it at
    once, which are the grid it launches for a batch past any device's."""
    from tensorforge.analysis import pipeline
    small = self._small
    launch = small._launch
    writer(f'{small._launch_config_proto(with_defaults=False)};')
    writer(f'{small._generate_launcher_proto(with_defaults=False)};')
    if self._dispatch_row is not None:
      elements = (self._dispatch_row.rounds * launch.mults_per_block
                  * max(1, small._stack))
      with writer.Block(f'static std::size_t {self._dispatch_below()}'):
        writer('static std::size_t below = 0;')
        with writer.If('below == 0'):
          writer(f'const std::size_t held = launch_config_'
                 f'{small._base_kernel_name}(static_cast<std::size_t>(1) '
                 f'<< 40, nullptr).grid[0];')
          writer(f'below = {elements} * held + 1;')
        writer('return below;')
      return
    hw = self._context.target.hw
    waves = -(-launch.threads_per_block // max(1, hw.vec_unit_length))
    per_wave = launch.mults_per_block * max(1, small._stack) / max(1, waves)
    per_sm = (float(self._context.get_user_options().batch_dispatch)
              * (pipeline.latency_waves(hw) or 4.0)
              * tuning.dispatch_overlap(hw) * per_wave)
    with writer.Block(f'static std::size_t {self._dispatch_below()}'):
      writer('static std::size_t below = 0;')
      with writer.If('below == 0'):
        writer(lexic.multiprocessor_count('smCount'))
        writer(f'below = static_cast<std::size_t>({per_sm!r} * smCount);')
      writer('return below;')

  def _past_test(self, counts: List[str]) -> str:
    """The launcher's test for the batches it hands to the kernel on fewer
    lanes (`_generate_past`)."""
    return f'{counts[0]} > dispatch_past_{self._base_kernel_name}()'

  def _generate_past(self, writer, lexic, kernel_name, shmemsize) -> None:
    """The entry points of the kernel on fewer lanes, declared, and the count
    past which the launcher takes it (`Options.lanes_dispatch`): the elements
    of `narrow.ROUNDS` rounds of this kernel, as many blocks of it as the
    runtime says at the first launch that the device holds at once, and at
    least those the narrow one asks for (`narrow.least`) -- or no count at
    all, where the compiler spilled more for the narrow one than it may
    (`narrow.SPILL`)."""
    kernel = self._narrow
    writer(f'{kernel._launch_config_proto(with_defaults=False)};')
    writer(f'{kernel._generate_launcher_proto(with_defaults=False)};')
    elements = narrow.ROUNDS * self._launch.mults_per_block
    x, y, z = self._launch.block
    with writer.Block(f'static std::size_t '
                      f'dispatch_past_{self._base_kernel_name}()'):
      writer('static std::size_t past = 0;')
      with writer.If('past == 0'):
        writer(f'{lexic.kernel_range_object("block", f"{x}, {y}, {z}")};')
        writer(lexic.multiprocessor_count('smCount'))
        writer(lexic.function_room('held', 'local', kernel_name, 'block',
                                   shmemsize))
        writer(lexic.local_memory('localNarrow',
                                  f'kernel_{kernel._base_kernel_name}'))
        # One element where an SM holds no block, which the launch reports.
        writer(f'past = std::max<std::size_t>({max(1, self._narrow_least)}, '
               f'static_cast<std::size_t>({elements}) * smCount * held);')
        with writer.If(f'localNarrow > local + {narrow.SPILL}'):
          writer('past = ~static_cast<std::size_t>(0);')
      writer('return past;')

  @_of_the_build
  def launch_config(self) -> LaunchConfig:
    """The launch this kernel runs under; `None` before `generate`."""
    return self._launch

  def _launch_config_proto(self, with_defaults=True, launch: int = 0,
                           large: bool = False):
    """`launch_config_<kernel>(numElements..., streamPtr)`, the function that
    decides the launch at run time -- declared in the header, defined next to
    the launcher, which calls it.  A launch after a launch boundary has one
    of its own beside it, `launch_config_<kernel>_launch<k>`, which only the
    launcher calls (`_launch_groups`); so has the function large batches
    run (`large`), which the kernel's own asks."""
    params = [KernelParam.size(f'{GeneralLexicon.NUM_ELEMENTS}{i}')
              for i in self.count_heads()]
    params.append(KernelParam.opaque(
        'void*', GeneralLexicon.STREAM_PTR_STR,
        ' = nullptr' if with_defaults else ''))
    str_params = ', '.join(self._declare(params, with_defaults=with_defaults,
                                         host=True))
    return (f'tensorforge::LaunchConfig '
            f'launch_config_{self._base_kernel_name}'
            f'{Generator.LARGE_SUFFIX if large else ""}'
            f'{self._launch_suffix(launch)}({str_params})')

  def _block_at_launch(self) -> bool:
    """Whether the launcher decides how many multiplications a block takes, up
    to the planned ones, by the size of the batch (`tensorforge::blockMults`):
    those of a lane a point (`lanes.a_lane_a_point`), which never meet, on a
    target whose runtime says how many processors the device has.

    On an RTX A5000 the slip rate of a fault at order 6, with 33 lanes for
    each of sixteen faces in a block, took .17 of the time for 64 faces and
    .31 for 256 in double precision, .84 in single, and from 1,024 on what it
    took.  The other kernels' blocks have a wave for each of an SM's
    schedulers, and smaller ones took .99 to 1.03 of their time (Vista
    1270699)."""
    return (self._lanes_apart and self._launch.mults_per_block > 1
            and self._context.target.lexic.multiprocessor_count('n')
            is not None
            and all(self._launch_read(section)[0] is None
                    for section in self._sections))

  def _generate_launch_config(self, writer, lexic, kernel_name, shmemsize,
                              launch_index: int = 0, large: bool = False):
    """The body of `launch_config_<kernel>`: the block and the shared memory
    as generated, the grid as the device and the element count allow -- the
    count of the launch's own sections, for a launch after a launch boundary
    (`_launch_groups`), and what the device holds of the function large
    batches run for theirs (`large`)."""
    launch = self._launch
    mults_per_block = launch.mults_per_block
    if self._element_group is not None and (self._element_group.lanes
                                            or self._element_group.producers):
      # The lanes form's block takes a group of elements a trip on its lanes,
      # however many warps share it (`Trip.LANE_GROUP`); a block with a
      # producer's rows its group's elements, the producer's taking none.
      mults_per_block = self._element_group.elements
    coop = launch.cooperative
    block_x, block_y, block_z = launch.block
    # What a multiplication takes on is a stack of elements
    # (`Options.stack_elements`), so the grid is sized by the stacks: by the
    # most that a section of the launch runs over.
    heads = dict.fromkeys(self._sections[i].count_index
                          for i in self._launch_groups()[launch_index])
    each = [stacking.count(head, self._stack) for head in heads]
    if self._stack > 1:
      each = [f'static_cast<size_t>{count}' for count in each]
    stacks = functools.reduce('std::max({}, {})'.format, each)
    # The blocks they fill, and no launch has more: a block past them finds
    # no element and has to be started all the same.  On an RTX 3080 the
    # fluxes over the neighbors' faces of 1024 cells took twice the time with
    # four blocks for every one that had work.
    blocks = (stacks if mults_per_block == 1 else
              f'({stacks} + {mults_per_block} - 1) / {mults_per_block}')
    with writer.Block(('static ' if large else '')
                      + self._launch_config_proto(with_defaults=False,
                                                  launch=launch_index,
                                                  large=large)):
      counts = [f'{GeneralLexicon.NUM_ELEMENTS}{i}'
                for i in self.count_heads()]
      given = ', '.join(counts + [GeneralLexicon.STREAM_PTR_STR])
      if self._small is not None:
        with writer.If(self._dispatch_test(counts)):
          writer(f'return launch_config_{self._small._base_kernel_name}'
                 f'({given});')
      if self._narrow is not None:
        with writer.If(self._past_test(counts)):
          writer(f'return launch_config_{self._narrow._base_kernel_name}'
                 f'({given});')
      if self._ceiling is not None and not large:
        with writer.If(self._fewer_rounds(counts[0])):
          writer(f'return launch_config_{self._base_kernel_name}'
                 f'{Generator.LARGE_SUFFIX}({given});')
      for i in self.count_heads():
        writer(f'(void){GeneralLexicon.NUM_ELEMENTS}{i};')
      writer(f'(void){GeneralLexicon.STREAM_PTR_STR};')
      writer(f'{lexic.kernel_range_object("block", f"{block_x}, {block_y}, {block_z}")};')
      if self._clusterlaunchcontrol:
        # Stated, not checked.  The queue is the one traversal with a ceiling
        # of its own: the grid is sized by the batch rather than by occupancy,
        # `gridDim.x` stops at 2^31-1, and `query_cancel_get_first_ctaid_x`
        # answers in 32 bits.  So the batch cannot exceed that many blocks --
        # here, {ceiling} elements.
        #
        # No runtime guard, because the bound is not reachable: at this
        # kernel's footprint the device would need more memory than exists to
        # hold that batch, and a branch on every launch is not free when the
        # caller dispatches thousands of them per step.  The grid-stride loop
        # has no such ceiling; `batchId0` is 64-bit there and the grid is
        # occupancy-sized.
        writer(f'// launch_control: at most {2**31 - 1} blocks, i.e. '
               f'{(2**31 - 1) * mults_per_block} elements')
      if not self._persistent_threading:
        if coop:
          # Both remaining traversals launch one block per element rather than
          # one per worker, which is what a grid barrier cannot have: a
          # cooperative launch requires every block of the grid to be resident
          # at once, and this grid is sized by the batch.
          #
          # Under `launch_control` it is not a sizing question but a
          # structural one.  The queue *works* by the launcher never starting
          # most of the grid -- a resident block cancels the CTAs it then
          # processes itself -- so the blocks a grid barrier would wait for
          # are precisely the ones that will not exist.  Nor do the surviving
          # blocks agree on a count: each runs until its own cancel request
          # comes back empty.
          how = ('launch_control cancels most of the grid before it is '
                 'launched, so the blocks a grid barrier waits for never '
                 'run' if self._clusterlaunchcontrol else
                 'one block per element does not fit on the device at once')
          raise GenerationError(
              f'this kernel has a grid-wide barrier, which needs a '
              f'cooperative launch over resident workers; {how}. Use the '
              f'grid-stride traversal for a section that synchronizes '
              f'across the grid.')
        num_blocks = blocks
      else:
        # Bounded by what the device holds, or covering the batch in one round
        # where the target runs a looping block slowly (`Target.bounds_grid`)
        # and the caller did not ask for a resident grid (`resident_grid`).
        # A cooperative launch is bounded either way.
        resident = self._context.get_user_options().resident_grid
        bounded = not self._one_round(coop)
        core = self._core_threads(coop)
        if core > 0:
          # Sized by the Xe-cores (`Options.sycl_core_threads`): a hardware
          # thread is a sub-group under SPMD and a work-item under the
          # explicit vector.  The batch's parts as the option asks; no
          # traversal's items come in dependent blocks yet (`coreGrid`).
          items = block_x * block_y * block_z
          sub = lexic.sub_group_size(self._num_threads)
          per_group = max(1, items // sub) if sub else items
          parts = max(1, int(self._context.get_user_options().batch_parts))
          writer(lexic.core_launch_size(core, per_group, mults_per_block,
                                        parts=parts, block=1))
        elif bounded or self._block_at_launch():
          writer(f'{lexic.get_launch_size(kernel_name, "block", shmemsize, resident=coop)}')
        if coop:
          num_blocks = 'gridsize'
        elif core > 0:
          num_blocks = f'std::min(gridsize, {blocks})'
        elif resident > 0:
          held = (f'std::max<std::size_t>(1, static_cast<std::size_t>('
                  f'{float(resident)!r} * gridsize))')
          num_blocks = f'std::min<std::size_t>({held}, {blocks})'
        elif self._block_at_launch():
          with Block(writer, 'static const std::size_t processors = []',
                     '();'):
            writer(lexic.multiprocessor_count('smCount'))
            writer('return static_cast<std::size_t>(smCount);')
          writer(f'const std::size_t mults = tensorforge::blockMults('
                 f'{stacks}, {mults_per_block}, processors, gridsize);')
          num_blocks = f'({stacks} + mults - 1) / mults'
          if bounded:
            num_blocks = f'std::min(gridsize, {num_blocks})'
          block_y = 'mults'
        elif bounded:
          num_blocks = f'std::min(gridsize, {blocks})'
        else:
          num_blocks = blocks
        if self._tile_schedule() in ('clc', 'auto') and not coop:
          # The high-order tile's tiles by claims (`batch_loop.TileSchedule`):
          # a block a tile, which the kernel's claims then cancel; under
          # `auto` from two waves of the device on, the static grid below,
          # which the kernel then traverses a grid apart.
          group = self._element_group.elements
          tiles = f'(({stacks} + {group - 1}) / {group})'
          num_blocks = tiles
          if self._tile_schedule() == 'auto' and bounded:
            num_blocks = (f'({tiles} >= 2 * gridsize ? {tiles} : '
                          f'std::min(gridsize, {tiles}))')
      writer('tensorforge::LaunchConfig config{};')
      writer(f'config.grid[0] = {num_blocks};')
      writer('config.grid[1] = 1;')
      writer('config.grid[2] = 1;')
      writer(f'config.block[0] = {block_x};')
      writer(f'config.block[1] = {block_y};')
      writer(f'config.block[2] = {block_z};')
      writer(f'config.sharedMemBytes = {shmemsize};')
      writer(f'config.cooperative = {"true" if coop else "false"};')
      writer('return config;')

  def _generate_launcher(self):
    """`launch_config_<kernel>`, then the launcher, which launches what it
    decides -- so the launch host code can ask about and the launch that
    happens are one computation (`generators.launch`)."""
    writer = Writer()
    lexic = self._context.target.lexic
    kernel_name = f'kernel_{self._base_kernel_name}'
    shmemsize = (f'{self._launch.shared_elements} * '
                 f'sizeof({self._context.fp_as_str()})')
    coop = self._launch.cooperative
    # Guarded, and here as well as in the header: a translation unit holding
    # the launcher need not include the header.
    writer(launch_types())
    if self._small is not None:
      self._generate_dispatch(writer, lexic)
    if self._narrow is not None:
      self._generate_past(writer, lexic, kernel_name, shmemsize)
    large_name = kernel_name + Generator.LARGE_SUFFIX
    if self._ceiling is not None:
      self._generate_fewer_rounds(writer, lexic, kernel_name, shmemsize)
      self._generate_launch_config(writer, lexic, large_name, shmemsize,
                                   large=True)
    groups = self._launch_groups()
    self._generate_launch_config(writer, lexic, kernel_name, shmemsize)
    for launch in range(1, len(groups)):
      self._generate_launch_config(
          writer, lexic, kernel_name + self._launch_suffix(launch), shmemsize,
          launch_index=launch)
    with writer.Block(self._generate_launcher_proto(with_defaults=False)):
      counts = [f'{GeneralLexicon.NUM_ELEMENTS}{i}'
                for i in self.count_heads()]
      if self._small is not None:
        with writer.If(self._dispatch_test(counts)):
          writer(f'launcher_{self._small._base_kernel_name}'
                 f'({", ".join(self._small_args)});')
          writer('return;')
      if self._narrow is not None:
        with writer.If(self._past_test(counts)):
          writer(f'launcher_{self._narrow._base_kernel_name}'
                 f'({", ".join(self._narrow_args)});')
          writer('return;')
      writer(f'const tensorforge::LaunchConfig config = '
             f'launch_config_{self._base_kernel_name}'
             f'({", ".join(counts + [GeneralLexicon.STREAM_PTR_STR])});')
      writer(f'{lexic.kernel_range_object("block", "config.block[0], config.block[1], config.block[2]")};')
      writer(f'{lexic.kernel_range_object("grid", "config.grid[0], config.grid[1], config.grid[2]")};')

      if self._ceiling is None:
        writer(lexic.set_shmem_size(kernel_name, 'config.sharedMemBytes'))

      lexic.get_stream_via_pointer(writer, 'stream', GeneralLexicon.STREAM_PTR_STR)

      for table in self._param_tables:
        writer(table.argument())

      args = self._generate_kernel_base_args(writer)
      args = ', '.join(args)

      def call(name, grid, block, shmem):
        if self._programmatic():
          return lexic.get_programmatic_launch_code(
              func_name=name, grid=grid, block=block, stream='stream',
              func_params=args, shmem=shmem)
        return lexic.get_launch_code(func_name=name, grid=grid, block=block,
                                     stream='stream', func_params=args,
                                     shmem=shmem, coop=coop)

      if self._ceiling is not None:
        with writer.If(self._fewer_rounds(counts[0])):
          writer(lexic.set_shmem_size(large_name, 'config.sharedMemBytes'))
          writer(f'{call(large_name, "grid", "block", "config.sharedMemBytes")};')
          writer('CHECK_ERR;')
          writer('return;')
        writer(lexic.set_shmem_size(kernel_name, 'config.sharedMemBytes'))
      writer(f'{call(kernel_name, "grid", "block", "config.sharedMemBytes")};')
      writer('CHECK_ERR;')
      # The launches after a launch boundary, in order on the same stream,
      # each with the grid its own element count asks for and the same
      # arguments: the end of one orders its writes before the next reads.
      # A scope each: what sets a kernel's shared memory keeps a static flag
      # of its own name.
      for launch in range(1, len(groups)):
        suffix = self._launch_suffix(launch)
        config = f'config{launch}'
        with writer.AnonymousScope():
          writer(f'const tensorforge::LaunchConfig {config} = '
                 f'launch_config_{self._base_kernel_name}{suffix}'
                 f'({", ".join(counts + [GeneralLexicon.STREAM_PTR_STR])});')
          writer(f'{lexic.kernel_range_object(f"block{launch}", f"{config}.block[0], {config}.block[1], {config}.block[2]")};')
          writer(f'{lexic.kernel_range_object(f"grid{launch}", f"{config}.grid[0], {config}.grid[1], {config}.grid[2]")};')
          writer(lexic.set_shmem_size(kernel_name + suffix,
                                      f'{config}.sharedMemBytes'))
          writer(f'{call(kernel_name + suffix, f"grid{launch}", f"block{launch}", f"{config}.sharedMemBytes")};')
          writer('CHECK_ERR;')
    self._launcher = writer.get_src()
    for kernel in self._beside():
      # After this one's: tests and `kernel_eval.launch_geometry` read the
      # first `block (`.
      self._launcher = f'{self._launcher}\n{kernel._launcher}'

  def _generate_header(self):
    """The launcher's prototype, and what host code may ask about the launch
    without calling it: `launch_info_<kernel>` for what generation fixed, and
    `launch_config_<kernel>` for the grid as well (`generators.launch`)."""
    self._header = (
        f'{launch_types()}'
        f'inline constexpr tensorforge::LaunchInfo '
        f'launch_info_{self._base_kernel_name} = '
        f'{launch_info_initializer(self._launch)};\n'
        f'{self._launch_config_proto(with_defaults=True)};\n'
        f'{self._generate_launcher_proto(with_defaults=True)};\n')

  def _group_plan(self, descrs, context):
    """The multi-element layout's plan of the operations of `descrs`, or None
    and why there is none (`element_group.planned`), told whether the launch
    takes a mask of its elements that its caller has to give."""
    if any(isinstance(descr, RepeatDescr) for descr in descrs):
      return None, 'a loop that each cell leaves for itself'
    if any(isinstance(descr, BatchReductionDescr) for descr in descrs):
      return None, 'a result that all the elements have a part in'
    if any(isinstance(op, CallPart) for descr in descrs
           for op in descr.operations()):
      return None, 'a function of C++ that is called for every cell'
    return element_group.planned(
        [op for descr in descrs for op in descr.operations()], context,
        masked=self._flags is FlagMode.REQUIRED)

  def _ask_refusal(self) -> None:
    """Why the multi-element layout declines the caller's list, for the
    kernel's comment: asked before any build stores its order on the tensors
    -- a per-element probe packs its operands, and the plan of the build
    behind it would name that.  Not again where a build beside this one
    asked (`_sibling`)."""
    if self._group_refusal is None:
      plan, self._group_refusal = self._group_plan(self._given,
                                                   self._context)
      self._grouped = plan is not None

  def _slot_shuffles(self, descrs, context) -> Optional[int]:
    """How many shuffles the slot form makes for `descrs`, or None where the
    kernel is not of that form, or a chained section's
    (`element_group.slot_shuffles`)."""
    group, _ = self._group_plan(descrs, context)
    if (group is None or group.lanes is None or group.lanes.mapping is None
        or group.section.chained):
      return None
    return element_group.slot_shuffles(group.section, group.lanes)

  def _lanes_take(self, context) -> bool:
    """Whether the multi-element layout takes the description as yateto
    writes it (`element_group.plan`): then it is not reassociated
    (`Options.reassociate_products`).  The rewrite puts the operator product
    first and mixes its intermediate after it, which a lane would hold
    whole -- the order the lanes form refuses, and AMD's default.  Under
    `force` where the lanes form or its slot form is asked for and takes
    it; under `auto` and where the high-order tile is asked for, every plan
    -- the tile's too, which folds the mixing into its operator step."""
    options = context.get_user_options()
    if options.multi_element == 'force':
      if element_group.fma_form(context) not in ('lanes', 'slots'):
        return False
    elif (options.multi_element != 'auto'
          and element_group.tile_asked(context) != 'high'):
      return False
    group, _ = self._group_plan(self._descr_list, context)
    if group is None:
      return False
    return group.lanes is not None or options.multi_element != 'force'

  def _lane_map(self):
    """The batch loop's lanes of an element where the multi-element
    layout's slot form puts several on one (`element_group.SlotMapping`):
    `(elements a warp, lanes an element)`, else None."""
    group = self._element_group
    if group is None or group.lanes is None or group.lanes.mapping is None:
      return None
    mapping = group.lanes.mapping
    return mapping.elements, mapping.lanes

  def _deduce_num_threads(self):
    """Adopt the section's lane geometry: the caller's, or the deduced one --
    or a warp a multiplication where the kernel takes the multi-element
    layout (`element_group`), each warp one element of its block's group."""
    # Over the expansion: lane geometry follows from the operations, and a
    # descriptor that stands for several is not one of them.
    flat = [op for descr in self._descr_list for op in descr.operations()]
    # Not of a list read from dense copies (`Options.dense_copies`): the layout
    # declined it as it was given, and would compute with every zero of a copy.
    self._element_group, why = ((None, None) if self._spread
                                else self._group_plan(self._descr_list,
                                                      self._context))
    self._group_refusal = self._group_refusal or why
    if self._element_group is not None:
      warp = self._element_group.threads
      self._num_threads = self._num_active_threads = warp
      self._lead_width = 1
      self._lanes_apart = False
      # The layout stages its operators itself, in the form its steps read
      # them (`MultiElementOperators`), or reads them where they are stored
      # -- the lanes form -- and a copy into shared memory ahead of that
      # (`preload_globals`, AMD's default) would be one more of them, or
      # one nothing reads.
      self._preload_globals = False
      return
    config = (self._lanes or self._point_lanes()
              or lane_config.requested(flat, self._context)
              or lane_config.deduce(flat, self._context))
    self._num_threads = config.num_threads
    self._num_active_threads = config.num_active_threads
    self._lead_width = config.lead_width
    self._lanes_apart = config.apart

  def _point_lanes(self) -> Optional[LaneConfig]:
    """A lane for every row, where that is how the kernel runs
    (`lanes.a_lane_a_point`): nobody asked for a count of lanes."""
    if ('lanes_per_mult' in self._context.get_asked_options().asked()
        or self._stack > 1):
      return None
    return lane_config.a_lane_a_point(self._descr_list, self._context)

  def _preload_admits(self, symbol) -> bool:
    """Whether `preload_globals` may stage this batch-constant operand."""
    if passed_by_value(symbol):
      return False
    if symbol.obj.direction is not DataFlowDirection.SOURCE:
      # A result of the whole launch (`BatchReductionDescr`), which no
      # element reads.
      return False
    if getattr(symbol.obj, 'residence', None) is Residence.MODULE:
      # An operator copy (`operator_copies`) is read by one product, a
      # fragment sixteen bytes a lane at a time, which the caches serve; staged
      # it takes shared memory for every reader window.  SeisSol's order-8
      # derivative in single precision has 266 kB of them: staged, the block
      # held one multiplication at 225 kB and ran 5.4 times as long on GH200
      # (507 against 94 ns an element); at order 6 in double, 33 against 29.
      return False
    if id(symbol.obj) in self._chosen_from(alone=True):
      # A family that elements choose an operand out of, or the number they do
      # it by: no product reads it, only the operand's address is computed
      # from it, and that names the parameter.
      return False
    roles = self._context.get_user_options().preload_roles
    if roles == 'all':
      return True
    if roles == 'broadcast':
      return id(symbol.obj) in self._broadcast_operands()
    if roles == 'lead':
      return id(symbol.obj) not in self._broadcast_operands()
    raise GenerationError(
        f"preload_roles is 'all', 'broadcast' or 'lead'; given {roles!r}")

  def _broadcast_operands(self):
    """The operands no operation reads along the destination's lead index.

    `B` in `C[m,n] += A[m,k] B[k,n]`: every lane of a multiplication reads the
    same element of it at the same time, so to each product it is a scalar,
    and staged it is one broadcast read from shared memory per element.  An
    operand that carries the lead anywhere is read per lane -- and that is the
    kind whose staging takes the block's shared memory and with it occupancy
    (the damage kernel's three 14 kB `kDivM`, +23 % on sm_120).  Pointwise and
    reduced operands are read at the destination's positions, so they count
    as carrying it.  `id`s of the tensors, as the preload bookkeeping keeps.
    """
    lead, seen = set(), set()
    for op in (o for d in self._descr_list for o in d.operations()):
      if hasattr(op, 'ops') and hasattr(op, 'target'):
        for sub, target in zip(op.ops, op.target or ()):
          tensor = getattr(sub, 'tensor', sub)
          seen.add(id(tensor))
          if 0 in (target or ()):
            lead.add(id(tensor))
        continue
      for sub in list(getattr(op, 'srcs', ())) + [getattr(op, 'var', None)]:
        tensor = getattr(sub, 'tensor', None)
        if tensor is None:
          continue
        seen.add(id(tensor))
        if len(getattr(tensor, 'shape', ())) > 0:
          lead.add(id(tensor))
    return seen - lead

  def _chosen_from(self, alone: bool = False):
    """What an operand's address is computed from where each element chooses
    it (`Tensor.selection`): the families, and the numbers that choose.  With
    `alone`, those that no operation reads besides.  `id`s of the tensors."""
    beside, read = set(), set()
    for op in (o for d in self._descr_list for o in d.operations()):
      for view in op.matrix_list():
        tensor = getattr(view, 'tensor', view)
        read.add(id(tensor))
        selection = getattr(tensor, 'selection', None)
        if selection is not None:
          beside |= {id(each.tensor) for each in selection.reads()}
    return beside - read if alone else beside

  @staticmethod
  def _numbers_view(tensor) -> DataView:
    """The view a `Data` symbol is made with: its tensor's whole shape, from
    zero, as a binding gives it (`GetElementPtrBuilder.build`).

    Its numbers are in the code, so nothing stages it or points to it, and a
    section that stages its batch-constant operands (`preload_globals`, every
    AMD target's default) binds only those it leaves in memory
    (`_emit_global_ir`): an instruction then reads the symbol where it
    stands.  A read at fixed entries asks it for nothing; a read at a lane's
    row (`Symbol._encode_lead_values`), or at an index a loop computes, takes
    the rows from its view -- which a binding alone gave it, so the build
    stopped there: SeisSol's nodal DR kernels on every AMD target wherever
    their operands fit the block (`nodalFlux` reads `faultFluxStructure`
    along the lanes, the face corrector and the derivative theirs), and an
    identity's reduction over a constant `inline_constants` took as literals.
    Binding the symbol there as well would read the same numbers under the
    binding's name, and rename the operand in the comments of every kernel
    that builds there today.
    """
    return DataView(shape=tensor.shape, permute=None)

  def _embed_constants(self):
    """Which batch-constant operands the kernel takes with the numbers the
    description carries, and how.

    Broadcast operands with numbers, only read, stored as they are (not
    prepared), and not the members of a merged run -- a table holds addresses.
    As literals (`inline_constants`) where every reduction reading them
    unrolls whole and they have at most that many non-zero entries: a `Data`
    symbol, as if the description had said `code`.  Otherwise by value
    (`argument_constants`), first fit in declaration order under
    `max_argument_size`, less an allowance for the kernel's other parameters.
    The rest stay in memory, as they were.  Either way the launcher keeps the
    pointer the caller passes, and does not read it.

    Decided once, before any instruction asks: the binding's spelling, the
    arrangement a product takes and the parameter list all read it.  On the
    symbol rather than the tensor, which another kernel may share and decide
    otherwise for.
    """
    from tensorforge.common.basic_types import DataFlowDirection
    scope = list(self._scopes.get_global_scope().values())
    for symbol in scope:
      symbol.embedded = None
      # Undone whole, not only flagged: asked a second time, a symbol left a
      # `Data` one without the flag would fall through the filter below as not
      # a batch operand -- the launcher and the call site would then disagree
      # about whether it is a parameter, which is a signature mismatch in the
      # caller.
      if getattr(symbol, 'inlined', False):
        symbol.stype = SymbolType.Batch
        symbol.data_view = None
      symbol.inlined = False
    context = self._context
    options = context.get_user_options()
    explicit = context.target.explicit_simd
    hw = context.target.hw
    merged = {id(member) for symbol in scope
              if getattr(symbol.obj, 'is_variant', False)
              for member in getattr(symbol.obj, 'variant_members', ())}
    # A number in the code has no address, and one passed by value another
    # than its parameter's, which a chosen operand's is computed from.
    broadcast = self._broadcast_operands() - self._chosen_from()
    unrolled = self._unrolled_operands(options)
    size = lambda obj: (int(obj.storage_volume())
                        * (obj.datatype or context.fp_type).size())
    # A pointer and an offset per operand, a count and a mask per section,
    # and the sections are not built yet: an allowance, generous on purpose.
    budget = (hw.max_argument_size - 16 * len(scope) - 256
              - sum(size(s.obj) for s in scope if passed_by_value(s)))
    for symbol in scope:
      obj = symbol.obj
      if (symbol.stype != SymbolType.Batch
          or obj.addressing != Addressing.NONE
          or getattr(obj, 'residence', Residence.MEMORY) is not Residence.MEMORY
          or obj.direction != DataFlowDirection.SOURCE
          or getattr(obj, 'is_variant', False) or id(obj) in merged
          or id(obj) not in broadcast):
        continue
      values = obj.storage_values()
      if values is None:
        continue
      if (options.inline_constants > 0 and id(obj) in unrolled
          and sum(1 for v in values if v != 0) <= options.inline_constants):
        # Literals: the symbol reads its numbers as a `Data` one does.
        symbol.stype = SymbolType.Data
        symbol.inlined = True
        symbol.data_view = self._numbers_view(obj)
        continue
      if not options.argument_constants or explicit or size(obj) > budget:
        continue
      symbol.embedded = values
      budget -= size(obj)

  def _unrolled_operands(self, options):
    """The operands whose every reduction the nest unrolls whole.

    A literal has no address, so a loop indexing it at run time has nothing
    to read -- and `_rollable` refuses to roll a reduction over an operand
    that is not in memory, so inlining one the reduction would have been
    rolled over unrolls it after all, however long.  So none where a roll is
    asked for (`k_roll`), and none a reduction longer than `k_unroll_max`
    reaches.
    """
    if options.k_roll:
      return set()
    limit = options.k_unroll_max
    seen, rolled = set(), set()
    for op in (o for d in self._descr_list for o in d.operations()):
      if not (hasattr(op, 'ops') and hasattr(op, 'target')):
        continue
      for sub, target in zip(op.ops, op.target or ()):
        tensor = getattr(sub, 'tensor', sub)
        seen.add(id(tensor))
        box = getattr(sub, 'bbox', None) or tensor.bbox
        if limit and any(t < 0 and box.size(d) > limit
                         for d, t in enumerate(target or ())):
          rolled.add(id(tensor))
    return seen - rolled

  def _param_room(self):
    """What a packing's column table may still take of the kernel's
    arguments (`Options.pack_tables`), and which tables have taken some.

    The same space `_settle_residence` budgets an operand passed by value
    against, and the same allowance for the pointers and sizes that are not
    settled yet -- but asked here, because a table is granted while the
    storage is settled and the residence was settled before that.  Narrow
    on purpose: 4 kB on sm_86 and gfx942, 2 kB on PVC, which three tables
    of a 96-column operator would be over on their own.

    A table that does not fit is not an error and does not change the form:
    it goes into the generated file at namespace scope instead
    (`packing_table_definitions`), where it costs no argument space and no
    shared memory.  `given` maps a table's name onto where it went, which
    is what keeps a second reader of the same operand from being charged
    for the table the first one was granted.
    """
    scope = list(self._scopes.get_global_scope().values())
    hw = self._context.target.hw
    spent = sum(int(s.obj.storage_volume())
                * (s.obj.datatype or self._context.fp_type).size()
                for s in scope if passed_by_value(s))
    return {'left': max(hw.max_argument_size - 16 * len(scope) - 256 - spent,
                        0),
            'given': {}}

  def _check_arguments(self, params):
    """Refuse operands passed by value where the kernel cannot take them."""
    from tensorforge.generators.kernel_params import ValueParam
    passed = [p for p in params if isinstance(p, ValueParam)]
    if not passed:
      return
    if self._context.target.explicit_simd:
      # ESIMD reads a batch-constant operand with block loads, which address
      # device memory; the struct an argument is passed as is not there.
      raise GenerationError(
          f'{", ".join(p.name for p in passed)}: passed by value, which the '
          f'explicit-SIMD backend does not read yet')
    hw = self._context.target.hw
    # Whatever else the kernel takes of an operand is a pointer or a size:
    # eight bytes each.
    lexic = self._context.target.lexic
    total = (sum(p.byte_size() for p in passed)
             + 8 * sum(p.declaration(lexic) is not None
                       for p in params if not isinstance(p, ValueParam)))
    if total > hw.max_argument_size:
      raise GenerationError(
          f'{", ".join(p.name for p in passed)}: passed by value, the kernel '
          f'takes {total} bytes of arguments, more than the '
          f'{hw.max_argument_size} {hw.model} admits')

  def _pack_estimate(self, obj, level=None) -> int:
    """Elements `obj` would occupy once packed, before the offer is made.

    A static answer, from the operand's numbers alone (`matrix.packing`),
    and deliberately so: the offer needs the instruction stream -- the lane
    count, the plan, who else reads the operand -- and the prologue that
    sizes the images runs before there is one.  So the prologue works with
    what the form *would* cost and `_settle_storage` checks what it does;
    an estimate that proves optimistic costs a rebuild, which is the loop
    it already sits in.

    At one row to a lane, which is the other thing not known yet: a wide
    lead rounds the runs out and the form comes out a few per cent larger
    (`Packing.granule`).  Optimistic in the same direction and for the same
    reason, and caught in the same place.
    """
    kind = self._context.get_user_options().pack_operands
    if kind == 'off' or getattr(obj, 'storage_order', None) is not None:
      return int(obj.storage_elements())
    if kind == 'fit':
      kinds = fit_kinds(self._pack_level if level is None else level)
    elif kind == 'auto':
      kinds = tuple(reversed(('rows', 'runs', 'bits')))
    else:
      kinds = (kind,)
    for name in kinds:
      try:
        found = pack_operand(obj, name)
      except ValueError:
        return int(obj.storage_elements())
      if found is not None:
        return found.elements
    return int(obj.storage_elements())

  def _pack_saving(self, obj) -> int:
    """Elements packing takes off `obj`, in the unit `shmem_load` counts."""
    return max(0, int(obj.storage_elements()) - self._pack_estimate(obj))

  def _choose_pack_level(self, candidates, cap) -> None:
    """Under `pack_operands='fit'`, the loosest form that still lets the
    block stage every candidate.

    The preference the option names, decided in the one place where both
    halves are known: what the forms cost is the operands' business and what
    there is room for is the block's.  The tightest form where none fits, so
    that a block that cannot stage everything at least stages as much as it
    can -- `preload_partial` then takes the first fit of *that*.

    Never looser than a retry has tightened to (`_pack_floor`).  Every
    attempt asks again, and the estimate it asks is the one that admitted the
    attempt that did not fit; from level zero it would hand back that level
    and undo the step.  Where the images fit by the estimate but leave no room
    for one multiplication -- SeisSol's order-8 single-precision volume kernel
    on gfx942 -- that was an endless loop, every round leaving its symbols
    behind: 16 GB after ten minutes.
    """
    if self._context.get_user_options().pack_operands != 'fit':
      return
    size = self._context.fp_type.size()
    for level in range(self._pack_floor, FIT_LEVELS + 1):
      total = sum(self._pack_estimate(symbol.obj, level)
                  for symbol in candidates)
      if total * size < cap:
        self._pack_level = level
        return
    self._pack_level = FIT_LEVELS

  def _tighten_packing(self) -> bool:
    """Ask for the next tighter packing, or say there is none.

    `pack_operands='fit'` names a preference and not a form: the loosest one
    that lets the block stage what it wanted to.  Which that is cannot be
    known when the offer is made -- the images are sized from the operands
    and the block's limit is checked after -- so it is found by trying, and
    this is the step between two tries.  Every other setting names a form
    outright and has nothing to tighten.
    """
    if self._context.get_user_options().pack_operands != 'fit':
      return False
    if not self._section.preload or self._pack_level >= FIT_LEVELS:
      return False
    self._pack_level += 1
    self._pack_floor = self._pack_level
    return True

  def _preload_selection(self, candidates, cap):
    """The operands `preload_partial` stages: first fit, in the order the
    kernel declares them, under the block's shared memory in bytes -- less
    the last `_preload_drop` of those, which a retry has dropped again.

    At the packed size, not the dense one: what is being decided is how much
    room the images take, and `_choose_pack_level` has just said which form
    they will be stored in."""
    size = self._context.fp_type.size()
    chosen, used = [], 0
    for symbol in candidates:
      need = (self._pack_estimate(symbol.obj) * symbol.obj.storage_parts
              * size)
      if used + need < cap:
        chosen.append(symbol)
        used += need
    return chosen[:max(0, len(chosen) - self._preload_drop)]

  def _emit_global_ir(self):
    # A section after a launch boundary is the first of its kernel: no
    # section ahead of it in the block, and nothing to wait for but what the
    # end of the launch before ordered already.
    nonfirst_block = (len(self._sections) > 0
                      and not self._sections[-1].launch_cut)
    last_barrier = len(self._sections) > 0 and self._sections[-1].barrier
    self._preloaded = set()
    self._preload_left = set()

    shmbuilder = ShrMemAllocBuilder(self._context, self._scopes)

    self._scopes.add_scope()
    # allocate shared memory
    shmbuilder.build(size=None)
    self._section.shr_mem_obj = shmbuilder.get_resultant_obj()
    self._section.global_ir.extend(shmbuilder.get_instructions())

    # load globals to shared memory (if requested)
    if self._preload_globals:
      load_ir = []
      shmem_load = 0

      if nonfirst_block:
        load_ir.append(SyncBlock(self._context))

      self._scopes.add_scope()

      builder = GlobalLoaderBuilder(self._context, self._scopes, self._section.shr_mem_obj, self._num_threads)
      # A stand-in of a merged run is not an argument: which member it is
      # changes per iteration, through a table over the members.  Preloading
      # the stand-in would take the address of a name no kernel declares;
      # preloading its members would make that table select between shared
      # copies while its binding claims global memory -- a wrong address space
      # that only a target spelling the space in the type (AMD) notices.  So a
      # merged run reads its members from global, as it does where nothing is
      # preloaded.
      scope = self._scopes.get_global_scope()
      merged = {id(member) for symbol in scope.values()
                if getattr(symbol.obj, 'is_variant', False)
                for member in getattr(symbol.obj, 'variant_members', ())}
      shmem_cap = self._context.target.hw.max_local_mem_size_per_block
      memory = [symbol for symbol in scope.values()
                if not getattr(symbol.obj, 'is_variant', False)
                and id(symbol.obj) not in merged
                and symbol.obj.addressing == Addressing.NONE
                and symbol.stype != SymbolType.Data]
      # What is not staged at all is read where it is, as what
      # `preload_partial` leaves out is: an operand passed by value already
      # lives where kernel arguments do, and `preload_roles` may leave the
      # operands read along the lead index in global memory.  Under
      # `preload_by_section`, nor are the operands the section does not read:
      # bound to global memory, where nothing reads them.
      candidates = [symbol for symbol in memory if self._preload_admits(symbol)
                    and self._reads_here(symbol)]
      # Which packing, before the images are sized from it: the operands are
      # packed where the operations are settled, which is after this, so a
      # cap checked against the dense size would refuse to stage what the
      # packed form fits comfortably.  `_choose_pack_level` answers it from
      # the operands alone, which is all `matrix.packing` needs.
      self._choose_pack_level(candidates, shmem_cap)
      chosen = (self._preload_selection(candidates, shmem_cap)
                if self._preload_partial else candidates)
      for symbol in chosen:
        shmem_load += builder.build(symbol)
        load_ir.extend(builder.get_instructions())
        self._preloaded.add(id(symbol.obj))
      self._preload_left = ({id(s.obj) for s in memory}
                            - {id(s.obj) for s in chosen})

      # Bytes against bytes: `shmem_load` counts elements, the cap is the
      # hardware's figure in bytes.  Compared as they are, 57600 floats of
      # preloaded operators (local_flux at b = 120, 225 KB) would pass a 64 KB
      # cap on gfx942 -- and FP64 at b = 56 (98 KB) with it -- and the launch
      # would ask for more LDS than the device has.
      staged = shmem_load - sum(self._pack_saving(symbol.obj)
                                for symbol in chosen)
      if chosen and staged * self._context.fp_type.size() < shmem_cap:
        # Waited for before the barrier that publishes them.  A barrier orders
        # the threads, not the copies they issued: without the waits the
        # block would go past `__syncthreads()` with the transfers still in
        # flight wherever they are asynchronous -- on NVIDIA, every one of
        # them.
        from tensorforge.backend.instructions.memory.load import (
            GlbToShrLoader, LoadWait)
        load_ir += [LoadWait(instr) for instr in load_ir
                    if isinstance(instr, GlbToShrLoader)]
        if last_barrier:
          load_ir.append(SyncGrid(self._context))
        else:
          load_ir.append(SyncBlock(self._context))
        self._section.global_ir += load_ir
        # The operands `preload_partial` left out are read from global memory,
        # bound as they are where nothing is staged -- here, since this branch
        # returns before that binding below.
        ptrs = GetElementPtrBuilder(self._context, self._scopes)
        for symbol in memory:
          if id(symbol.obj) in self._preload_left:
            ptrs.build(symbol)
            self._section.global_ir.extend(ptrs.get_instructions())
        # One body for the lot, so that a transfer, the pointer it reads and
        # the wait that retires it are values of the same body -- the
        # condition for the structured `copy.async`.  A transfer whose source
        # is not a value of its body moves its bytes with ordinary loads.
        self._section.preload = load_ir
        return True
      else:
        # make sure to clean up all new symbols that didn't get added
        self._scopes.remove_scope()
        self._preload_globals = False
        self._preloaded = set()
        self._preload_left = set()

    builder = GetElementPtrBuilder(self._context, self._scopes)
    for symbol in self._scopes.get_global_scope().values():
      if getattr(symbol.obj, 'is_variant', False):
        # A stand-in is not a parameter: it is bound inside the merged loop,
        # from the table, and `_emit_ir` skips it for the same reason.  Bound
        # here as well it would come out as `glb_v0 = &v0[0]` over a name
        # nothing declares -- and `get_symbol` would then find that binding
        # for the table, naming the loop's own one `glb_glb_v0`.
        continue
      if symbol.obj.addressing == Addressing.SCALAR or (symbol.obj.addressing == Addressing.NONE and (symbol.stype == SymbolType.Data or not self._preload_globals or id(symbol.obj) in self._preload_left)):
        builder.build(symbol)
        self._section.global_ir.extend(builder.get_instructions())

    # pipelines
    for symbol in self._scopes.get_global_scope().values():
      if symbol.obj.addressing in [Addressing.STRIDED, Addressing.PTR_BASED]:
        pass

    if not self._preload_globals:
      if last_barrier:
        self._section.global_ir.append(SyncGrid(self._context))
      elif nonfirst_block:
        self._section.global_ir.append(SyncBlock(self._context))

    return False

  def _emit_ir(self, descr_list):
    # find local data from batches
    # The slot form reads its elements from global memory where the other
    # kernels read their copies, and gains by a compiler that knows it: 1 % on
    # GB200 over 156 kernels, and accesses of 32 bytes (`slot_widths`).  The
    # per-element ones lose as much, up to 20 % (Horizon 155712).
    builder = GetElementPtrBuilder(
        self._context, self._scopes,
        hinted=(self._element_group is not None and
                element_group.plan_form(self._element_group) == 'slots'))
    self._scopes.add_scope()
    for symbol in self._scopes.get_global_scope().values():
      if getattr(symbol.obj, 'is_variant', False):
        # Bound inside the loop, from the table, once per iteration.  A
        # binding here would name one member for the whole run.
        continue
      firstptr = symbol.obj.addressing == Addressing.SCALAR or symbol.obj.addressing == Addressing.NONE
      if not firstptr:
        builder.build(symbol)
        self._section.ir.extend(builder.get_instructions())

    self._scopes.add_scope()
    if self._element_group is not None:
      self._emit_element_group(descr_list)
      return
    # Both of these belong to the section rather than to any one builder.
    #
    # The plan is the section's read/write geometry, computed once from the
    # descriptor list; the temporaries are where its buffers and their names
    # come from.  What an operation stages and computes in registers is its
    # build's own, and its result goes to memory behind it
    # (`OperationBuilder.record_result`).
    plan = SectionPlan(descr_list, self._scopes)
    temporaries = self._temporaries = Temporaries(
        self._context, self._scopes, self._num_threads)
    # Every register image this section allocates is blocked the same way, so
    # the factory carries it rather than each caller passing it along.
    temporaries._lead_width = self._lead_width

    # One builder per kind of operation, all sharing the section's plan and
    # temporaries.  The list is ordered: `GemmDescr` is a
    # `MultilinearDescr`, so the first match wins rather than the exact type.
    common = (self._context, self._scopes,
              self._scopes.get_symbol(self._section.shr_mem_obj),
              self._num_threads, plan, temporaries,
              self._lead_width)
    of_the_launch = BatchReductionBuilder(*common)
    builders = [
        # a type, or a test: a contraction that sums nothing is zeros and no
        # multiplication, and one without destination axes is a
        # `MultilinearDescr` the multilinear path cannot distribute
        (ZeroBuilder.accepts, ZeroBuilder(*common)),
        (ScalarBuilder.accepts, ScalarBuilder(*common)),
        (MultilinearDescr, MultilinearBuilder(*common)),
        (OneCall, CallBuilder(*common)),
        (ElementwiseDescr, ElementwiseBuilder(*common)),
        (ReductionDescr, ReductionBuilder(*common)),
        (BatchReductionDescr, of_the_launch),
    ]

    # Expanded, like the section's plan above: a descriptor that stands for
    # several operations is built as those operations.  While that is all a
    # loop lowers to, a rolled list and the same list written out generate the
    # same body, which is the state the loop's own lowering has to be measured
    # against before it replaces this.
    #
    # Neighbors under one guard become one region rather than one region
    # each: the condition is then read once, and a body that is skipped is
    # skipped as a whole.
    ahead = self._conditions_ahead(descr_list)
    if ahead is not None:
      self._section.ir.append(ahead)
    guard = _GuardGrouping(self._context, self._scopes, self._section.ir,
                           ahead)
    zeros_behind = closing(descr_list, lambda tensor: self._scopes.get_symbol(
        tensor).start_align_bytes())

    def built(descr):
      for kind, builder in builders:
        if (isinstance(descr, kind) if isinstance(kind, type) else kind(descr)):
          builder.build(descr)
          return builder.get_instructions()
      raise InternalError(f'{type(descr)} has no registered builder.')

    for outer in called_once(descr_list):
      if isinstance(outer, ForDescr) and self._emit_loops:
        guard.flush()
        self._emit_closed_loop(outer, builders)
        continue
      if isinstance(outer, RepeatDescr):
        guard.begin(outer)
        guard.add(outer, [self._repeated(outer, builders)])
        continue
      for descr in called_once(outer.operations()):
        guard.begin(descr)
        for dest in descr.written():
          if (plan.zero_ahead(dest.tensor)
              and self._scopes.get_symbol(dest.tensor) is None):
            # The first write of a temporary which not every element runs, and
            # an element that does not reads cells nothing it runs defines.
            guard.ahead(built(zeros_over(dest.tensor,
                                         plan.dest_union(dest.tensor))))
        guard.add(descr, built(descr))
        for one in descr.operations():
          for zeros in zeros_behind.get(id(one), ()):
            guard.begin(zeros)
            guard.add(zeros, built(zeros))

    guard.flush()
    self._section.global_ir += of_the_launch.ahead
    self._section.post_ir += of_the_launch.behind
    self._check_rotation(descr_list)

  def _conditions_ahead(self, descr_list) -> Optional[ReadConditions]:
    """The read of the element's own numbers that say which operations run,
    ahead of all of them; None where there is none.  Not of one that an
    operation writes."""
    written = {id(op.writes().tensor) for outer in descr_list
               for op in outer.operations() if op.writes() is not None}
    asked = {id(literal.tensor.tensor): literal.tensor.tensor
             for outer in descr_list for op in outer.operations()
             for literal in getattr(op, 'condition', None) or ()
             if literal.READ}
    symbols = [self._scopes.get_symbol(tensor) for key, tensor in asked.items()
               if key not in written
               and tensor.addressing is not Addressing.SCALAR]
    return (ReadConditions(self._context, symbols, self._num_threads)
            if symbols else None)

  def _check_rotation(self, descr_list) -> None:
    """Refuse the section where a temporary its merged runs turn through
    shared buffers is read and the buffer holds something else.

    What the list does to its temporaries is played through, trip by trip, on
    what was built (`analysis.rotation`): the buffer a run's table hands each
    trip, and for every name the view its accesses are addressed by.  The view
    as it is behind the build, since that is the one they are emitted with: a
    store that lays a buffer out anew does so for those ahead of it as well.
    Nothing is taken from `_rotate_members`, so that what it assumes is not
    assumed here.

    An error, since the code would be wrong.  `merge_variants='auto'` then
    builds the kernel written out, and warns (`_merge_by_written_out`); asked
    for with `merge_variants=1`, a failure is a failure.

    What this does not see is what the passes make of the section: which bytes
    the allocator gives a buffer, and what they move or keep in registers.
    """
    from tensorforge.backend.instructions.ptr_manip import (GetElementPtr,
                                                            VariantLoop)
    loops = [instr for instr in self._section.ir
             if isinstance(instr, VariantLoop)]
    if not loops:
      return
    tables = {id(symbol): instr._table for loop in loops
              for region in loop.regions() for instr in region
              if isinstance(instr, GetElementPtr) and instr._table is not None
              for symbol in instr.defs()}
    played = rotation.steps(descr_list)
    turned = {id(use.tensor) for step in played for use in step.uses()
              if use.name is not use.tensor}

    def place(use, trip):
      if id(use.tensor) not in turned:
        return None
      symbol = self._scopes.get_symbol(use.name)
      # No table where one buffer serves every trip: the name is that
      # buffer's own (`_bind_holes`).
      table = tables.get(id(symbol))
      buffer = symbol if table is None else table.reachable()[trip]
      view = symbol.data_view
      return rotation.Place(id(buffer), view.get_bbox(),
                            tuple(view.get_dim_strides()),
                            buffer.get_first_user().stage_size())

    fault = rotation.first_fault(played, place)
    if fault is not None:
      raise InternalError(f'a merged run turns temporaries through shared '
                          f'buffers, and {fault}')

  def _emit_element_group(self, descr_list) -> None:
    """The section of a kernel in the multi-element layout: its operators
    staged ahead of the loop, and its steps over the loop's element group,
    each by its lowering (`compute.multi_element`) -- in place of one
    builder an operation."""
    import dataclasses
    from tensorforge.backend.instructions.compute.multi_element import (
        MultiElementOperators, MultiElementRelease, MultiElementSection,
        tmem_columns)
    from tensorforge.backend.instructions.ptr_manip import GetElementPtr
    # The section's own classification: the plan's was made of the
    # descriptions as the generator was handed them, and the section's
    # symbols are the ones its operations name.
    flat = [op for descr in descr_list for op in descr.operations()]
    section, why = element_group.classify(
        flat, rows=bool(self._element_group.section.by_rows))
    classified = section
    if section is not None:
      planned = self._element_group.section
      if planned.alike:
        section = next(
            once for once in element_group.written_once(section, self._context)
            if len(once.alike) == len(planned.alike))
      # The engine the plan's tiling is on: mma_sync's where the fill rule
      # held a tiling of the target's asynchronous engine to it.
      engine = (None if element_group.asynchronous(planned)
                else 'mma_sync')
      section = element_group.lower(
          section, self._context, matrix=element_group.tiled(planned),
          split=element_group.split(planned),
          lanes=self._element_group.lanes is not None, engine=engine,
          streamed=element_group.streamed(planned),
          double=planned.doubled > 0, ring=planned.ring,
          registers=planned.registers,
          halves=element_group.halves(planned),
          prepared=element_group.prepared(planned), star=planned.star,
          output=element_group.output_of(planned), roles=planned.roles)
      if planned.tile is not None:
        # The high-order tile's own lowering (`element_group.tile_plan`).
        section = element_group.tile_lowered(classified, self._context,
                                             planned.tile, planned.ring,
                                             planned.ring_slots)
    if section is None or section.shape() != self._element_group.section.shape():
      raise InternalError(f'a section of a multi-element kernel is not the '
                          f'one its plan was made for: {why or "another"}')
    # An F32 plan reads every operand in both TF32 halves, unless the options
    # let it trade (`element_group.tf32_refusal`).
    refused = element_group.tf32_refusal(section, self._context)
    if refused is not None:
      raise InternalError(f'a multi-element plan reads an operand in TF32 '
                          f'alone: {refused}')
    # The stages the plan sized as prepared and streamed, and no others.
    staged = [[(st.tensor.alias, st.window, st.prepared, st.streamed)
               for st in s.stages]
              for s in (section, self._element_group.section)]
    if staged[0] != staged[1]:
      raise InternalError(f'a multi-element section stages {staged[0]}, its '
                          f'plan {staged[1]}')
    # The buffers the plan sized with A's TF32 halves, and no others.
    halved = [[b.tensor.alias for b in s.intermediates if b.halves]
              for s in (section, self._element_group.section)]
    if halved[0] != halved[1]:
      raise InternalError(f'a multi-element section holds A in halves in '
                          f'{halved[0]}, its plan in {halved[1]}')
    group = dataclasses.replace(self._element_group, section=section)
    symbols = {id(t): self._scopes.get_symbol(element_group.stored_as(t))
               for t in (list(section.operators) + list(section.outputs)
                         + [b.tensor for b in section.inputs]
                         + [t for part in section.by_rows
                            for t in (*part.inputs(), *part.results)]
                         + [t for t in section.scalars
                            if not t.has_values()]
                         + section.flags + section.others)}
    # What each member of a family has for itself is reached through a pointer
    # that a loop over them chooses, not through these.
    chosen = {id(symbols[id(t)]): id(t) for each in section.alike
              for members in each.own.values() for t in members}
    pointers = {}
    conditional = element_group.under_conditions(section)
    late = {id(symbols[t]) for t in conditional}
    for instruction in self._section.ir:
      if not isinstance(instruction, GetElementPtr):
        continue
      binds = id(instruction.dest)
      if binds in chosen:
        pointers[chosen[binds]] = instruction
      if binds in late or binds in chosen:
        instruction.late = True
    operators = None
    if group.lanes is None:
      # The lanes form stages no operator: its nonzeros are literals.
      operators = MultiElementOperators(
          self._context, group, [symbols[id(t)] for t in section.operators])
      self._section.global_ir.append(operators)
      if tmem_columns(section):
        # The tensor memory the prologue allocated, freed behind the loop.
        self._section.post_ir.append(MultiElementRelease(self._context,
                                                         operators))
    self._section.ir.append(
        MultiElementSection(self._context, group, symbols, operators,
                            pointers))

  def _emit_closed_loop(self, loop, builders) -> None:
    """A merged run whose trips hand each other nothing but memory.

    The body is built once and runs on every trip, so whatever its build
    left in registers would be what the next trip starts from.  Here that is
    nothing, as between any two operations: each stores what it computes
    behind it (`OperationBuilder.build`), and the next reads its operands
    where their symbols say -- the next trip, and the code behind the loop,
    included.  A table reads memory in any case.

    So there is nothing to arrange around the back edge -- no first trip to
    build beside the loop, no destination to make resident ahead of it, no
    register to rename to close a chain -- and the body's registers are
    declared where its operations declare them, afresh on every trip.  What
    it costs -- an accumulator stored and read again on every trip -- the
    pseudo-IR takes back wherever it can show that the trips may share
    registers instead (`pir.carry`).
    """
    from tensorforge.backend.instructions.ptr_manip import VariantLoop

    body, variants = loop.decompose()
    self._rotate_members(loop, variants)
    written = {id(d.writes().tensor) for d in body if d.writes() is not None}
    # What the body reads: its operands, and the destination of an operation
    # that accumulates onto it.  A stand-in in both sets is read and written
    # through one hole -- `x += term` onto the slot the previous trip left,
    # as an in-place recurrence `x_t = x_{t-1} + term` is built -- and its
    # table has to say both (`DeclareOperandTable`).
    read = {id(v.tensor) for d in body for v in d.reads()
            if getattr(v, 'tensor', None) is not None}
    read |= {id(d.writes().tensor) for d in body
             if d.writes() is not None and getattr(d, 'add', False)}
    # The tables take their members as the scope has them.  What the run
    # writes through one goes where the table says, and by the name of the
    # hole: a copy that an operation ahead of the run staged of the tensor
    # would take the result, and nothing would say that the caller's memory is
    # owed it as well (`OperationBuilder._home_symbol`).  So these are read
    # and written in memory, by the run and by what is behind it.
    targets = {id(view.tensor) for variant in variants
               if id(variant.stand_in.tensor) in written
               for view in variant.members}
    self._scopes.forget_copies(
        {obj: symbol for obj, symbol in self._scopes.bound().items()
         if id(obj) not in targets})
    counter = f'{GeneralLexicon.BATCH_ID_NAME}v{len(self._section.ir)}'
    tables, region = self._bind_holes(variants, written, counter, read)
    for descr in called_once(body):
      for kind, builder in builders:
        if (isinstance(descr, kind) if isinstance(kind, type)
                else kind(descr)):
          builder.build(descr)
          region.extend(builder.get_instructions())
          break
      else:
        raise InternalError(
            f'no builder for {descr.__class__.__name__}: {descr}')
    self._section.ir.append(
        VariantLoop(self._context, counter, loop.iterations, region, tables))

  def _repeated(self, loop: RepeatDescr, builders) -> RepeatedRegion:
    """A loop that a lane leaves when its cells are done: the operations of
    one trip, each of which stores what it computes, where the next trip and
    what is behind the loop find it."""
    if _explicit_simd_lowering(self._context):
      raise NotImplementedError(
          f'{loop}: no loop that each cell leaves for itself under the '
          f'explicit vector, whose rows run together')
    region = []
    for descr in called_once(loop.body):
      if isinstance(descr, RepeatDescr):
        region.append(self._repeated(descr, builders))
        continue
      builder = next(builder for kind, builder in builders
                     if (isinstance(descr, kind) if isinstance(kind, type)
                         else kind(descr)))
      builder.lanes_part = True
      builder.build(descr)
      builder.lanes_part = False
      region.extend(builder.get_instructions())
    done = SymbolView(self._scopes.get_symbol(loop.done.tensor),
                      loop.done.bbox, loop.done.offset)
    limit = (self._scopes.get_symbol(loop.limit.tensor)
             if hasattr(loop.limit, 'tensor') else int(loop.limit))
    return RepeatedRegion(self._context, done, limit, region,
                          self._num_threads)

  def _bind_holes(self, variants, written, counter: str, read=None):
    """The tables a merged run reaches its varying operands through, and the
    bindings that open its body: `(tables, region)`.

    One table per hole that selects anything, over the members' symbols, and
    a binding that reads it at `counter`.  A hole whose member the block
    copies in a trip at a time (`_stages`) is bound the same: the copy is the
    shards' (`pir.shards`), at the head of the trip and of what its body
    reads.  `written` holds id() of the stand-ins the body writes, whose
    tables are not `const`; `read` id() of those it reads (None: every
    stand-in it does not write), so that a table written *and* read -- the
    hole of an in-place recurrence -- claims its slots both ways.
    """
    from tensorforge.backend.instructions.ptr_manip import (
        DeclareOperandTable, TableForm)
    from tensorforge.backend.instructions.builders.ptr_manip_builder import \
        GetElementPtrBuilder

    tables, region = [], []
    pointers = GetElementPtrBuilder(self._context, self._scopes)
    for variant in variants:
      members = [self._member_symbol(view) for view in variant.members]
      stand_in = self._member_symbol(variant.stand_in)
      # A hole whose members all resolve to one symbol selects nothing.  A
      # table over them would be a chain whose every arm is that symbol and
      # a binding naming a pointer to read it through -- and the stand-in
      # already resolves there, so the body reads it where it is.
      if all(m is stand_in for m in members):
        continue
      # The members are the bindings, not the parameters: `glb_m5` is
      # already `&m5[batchId][offset]`, one element's data, whatever the
      # parameter's addressing was -- and the binding after the table reads
      # it as such.  So the table holds plain data pointers, which is what a
      # batch-invariant operand's are.  Typed by the stand-in's addressing it
      # would declare `const float **` over `const float *` members.
      # A member staged into shared memory (`s0`, the first one of a
      # preloaded run) is a data pointer as much as a binding is: left out,
      # SeisSol's `gpu_localFluxAll` would type its table `const float **`
      # over `s0` and `glb_m5`, which nvcc refuses.
      resolved = all(m.name.startswith(GeneralLexicon.GLOBAL_MEM_PREFIX)
                     or m.stype == SymbolType.SharedMem for m in members)
      # A scalar stays a scalar: its bindings are values, and a table of them
      # is a select over values -- typed as data pointers because they are
      # named `glb_`, it would declare `const float *` over `float`s.  And a
      # table over members the loop writes is not `const`.
      if stand_in.obj.addressing == Addressing.SCALAR:
        addressing = Addressing.SCALAR
      else:
        addressing = Addressing.NONE if resolved else stand_in.obj.addressing
      # Named after the stand-in *tensor* where that is not the symbol's
      # own name.  A rotated stand-in resolves to its family's first slot,
      # so two holes of one family share a symbol -- the hole that reads
      # `dQane_d` and the hole that writes `dQane_{d+1}` -- and both tables
      # would be `s11Table`, which is one declaration of two things.
      table_name = (variant.stand_in.tensor.name
                    if stand_in.obj is not variant.stand_in.tensor
                    else stand_in.name)
      table = DeclareOperandTable(
          self._context, f'{table_name}Table', members,
          addressing,
          stand_in.obj.datatype,
          writable=id(variant.stand_in.tensor) in written,
          read=(id(variant.stand_in.tensor) in read if read is not None
                else id(variant.stand_in.tensor) not in written),
          form=(TableForm.SELECT
                if len(members) <= DeclareOperandTable.SELECT_LIMIT
                else TableForm.ARRAY),
          variant=counter, stand_in=stand_in)
      tables.append(table)
      streamed = self._stages(stand_in, written)
      if streamed:
        self._section.streams = True
      # A rotated stand-in resolves to its family's first slot, so two
      # holes of one family share a symbol and would name one pointer
      # twice -- the hole that reads `dQane_d` and the hole that writes
      # `dQane_{d+1}` are two bindings on the same pass.  The stand-in
      # tensor's own name (`v0`, `v1`) is what tells them apart, and it is
      # the name a stand-in that is no temporary would have given anyway.
      rotated = stand_in.obj is not variant.stand_in.tensor
      pointers.build(stand_in, table=table, variant=counter,
                     name=(getattr(variant.stand_in.tensor, 'name', None)
                           if rotated else None),
                     obj=variant.stand_in.tensor if rotated else None)
      region.extend(pointers.get_instructions())
      # On the binding, which is what the run's operations find for the
      # stand-in from here on, not on the stand-in it replaces in the scope.
      self._scopes.get_symbol(variant.stand_in.tensor).streamed = streamed

    return tables, region

  def _rotate_members(self, loop, variants) -> None:
    """Give a run's temporary members one buffer per *slot*, not per member.

    A merged run reaches its members through a table of their addresses, and
    a temporary has none until an operation asks for its buffer -- so a run
    that selects one per iteration used to be left written out
    (`rolling._selects_a_temporary`).  Handing each member a buffer of its
    own would not do: SeisSol's anelastic derivative has 35 temporaries
    worth 89 kB per multiplication, which the allocator aliases down to 8;
    tabling them apart puts all 35 live at once and there is no such block.

    What makes it work is that the run *carries* them, and that nothing reads
    a member later than `distance` passes after it is written, which
    `rolling._rotatable` has seen to.  So `distance + 1` buffers suffice and
    the members take them in turn: the fifth derivative is written where the
    third was, because by then nothing wants the third.  Two buffers for the
    anelastic chain, where five members would have been.

    The ends need no special case, which is the point of rotating by the
    member's own position.  The value the prologue leaves in member one *is*
    slot zero, which the first pass reads; the last pass writes the member
    the epilogue reads, in whichever slot that member sits.  Both fall out
    of the mapping rather than being arranged around it.

    A hole and the hole it feeds are one family and must share the slots --
    `dQane_1..4` read and `dQane_2..5` written are five tensors, not two
    sets of four -- so the variants are merged wherever their members
    overlap.  Shapes within a family have to agree, since a slot is one
    buffer: this refuses rather than letting two extents address one
    allocation.

    So have the layouts of its buffers, which the shape does not settle.  The
    body addresses every slot as the first one is laid out, and that one the
    store ahead of the run lays out over the rows it writes: 35 of the 40 that
    SeisSol stores of a derivative at order 5.  What this reserves is laid out
    the same, or the code behind the run would look for the last member at
    other addresses than the run left it at.  Whether all of it holds is
    played through once the section is built (`_check_rotation`).
    """
    from tensorforge.backend.instructions.memory.store import ReserveShrMem
    distance = getattr(getattr(loop, 'dependence', None), 'distance', None)
    if not distance or distance < 1:
      return
    from tensorforge.generators.rolling import rotation_families
    families = rotation_families(
        [[v.tensor for v in variant.members
          if getattr(v.tensor, 'is_tmp', False)] for variant in variants])

    for family in families:
      # In the order the run names them, which is the order they are
      # written in: the slot is the member's position in the chain.
      shapes = {(tuple(int(x) for x in t.get_actual_shape()),
                 tuple(int(x) for x in t.get_bbox().lower()),
                 tuple(int(x) for x in t.get_bbox().upper())) for t in family}
      if len(shapes) != 1:
        raise InternalError(
            f'a merged run rotates {len(family)} temporaries through '
            f'{distance + 1} buffers, and they do not agree on a shape: '
            f'{sorted(str(s) for s in shapes)}')
      asked = self._context.get_user_options().rotate_slots
      width = asked if asked else distance + 1
      slots: Dict[int, Symbol] = {}
      for position, tensor in enumerate(family):
        slot = position % width
        if self._scopes.get_symbol(tensor) is not None:
          # Already placed -- by an earlier run over the same family, or
          # because it is no temporary after all.  Its buffer stands.
          slots.setdefault(slot, self._scopes.get_symbol(tensor))
          continue
        owner = slots.get(slot)
        if owner is None:
          slots[slot] = self._temporaries.shared_symbol(tensor)
        else:
          self._scopes.alias_symbol(tensor, owner)
      for symbol in slots.values():
        # Marked, so that the binding declares *these* buffers occupied and
        # no others: a table over staged members is shared too, and saying
        # the same of those moves a fence the loop depends on.
        symbol.rotation_slot = True

      # A slot nobody else writes has no first user to declare its window,
      # and every other buffer gets one from a store or a load
      # (`temporaries`).  The rotation introduces its own, which is the one
      # thing that knows their size.  A slot the prologue already writes --
      # the family's first member, which is slot zero -- has a user and is
      # left alone, and what is reserved is laid out as that one is; over
      # what the members are stored in where none is laid out yet.
      box = next((symbol.data_view.get_bbox()
                  for _, symbol in sorted(slots.items())
                  if symbol.data_view is not None), family[0].get_bbox())
      for slot, symbol in sorted(slots.items()):
        if symbol.get_user_list():
          continue
        self._section.ir.append(ReserveShrMem(
            self._context, symbol,
            self._scopes.get_symbol(self._section.shr_mem_obj), box))

    # The stand-in resolves to slot zero, and that is all it needs to be.
    # `GetElementPtrBuilder` *reads* it and names a pointer of its own
    # (`glb_s13`) which the loop rebinds from the table on every pass -- so
    # what the stand-in has to be is a defined symbol of the family's shape,
    # not a buffer.  Slot zero is both, and the pointer's new name is why
    # this is no circle: the table's entries are the slots, the binding is
    # not one of them.
    #
    # A symbol of its own would be neither defined nor declared: nothing
    # writes it, so the verifier would report a read with no definition,
    # and nothing sizes it, so `_declare_buffers` would have no window.
    for variant in variants:
      tensor = variant.stand_in.tensor
      if (not getattr(tensor, 'is_tmp', False)
              or self._scopes.get_symbol(tensor) is not None):
        continue
      members = [v.tensor for v in variant.members]
      family = next((f for f in families
                     if any(t is u for t in f for u in members)), None)
      if family:
        self._scopes.alias_symbol(tensor, self._scopes.get_symbol(family[0]))

  def _member_symbol(self, view):
    """The symbol a merged run reaches an operand through.

    A kernel argument has one from the prologue.  A temporary does not until
    an operation asks for its buffer, so a run that selects one per iteration
    has nothing to build a table from -- `rolling.roll` refuses such a run
    before it becomes a loop, and reaching here with nothing means that
    refusal was bypassed rather than that a buffer should be invented.
    """
    symbol = self._scopes.get_symbol(view.tensor)
    if symbol is None:
      raise InternalError(
          f'{getattr(view.tensor, "alias", None) or view.tensor}: a merged '
          f'run selects it per iteration and it has no symbol to select '
          f'through; a temporary cannot be a member (`rolling.roll`)')
    return symbol

  def _stages(self, stand_in, written) -> bool:
    """Whether the block copies a merged run's hole in a trip at a time
    (`stage_members`): a batch-constant operand the body only reads, in a
    kernel whose blocks loop over the batch -- the copy is the shards', at
    the head of a trip of that loop (`pir.shards`), which decide what of it
    and how much."""
    obj = stand_in.obj
    split = self._mult_layout()
    return bool(self._context.get_user_options().stage_members
                and self._streams_ok
                and self._persistent_threading
                and not _explicit_simd_lowering(self._context)
                and (split.contiguous or split.whole_waves)
                and obj is not None
                and obj.addressing == Addressing.NONE
                and id(obj) not in written
                and stand_in.stype != SymbolType.Data)

  def _stage_group(self) -> int:
    """Multiplications per block under `stage_members`: `stage_group`,
    rounded up to whole waves, and down to the multiplications the block can
    tell apart by their barriers (`Target.separable_mults`)."""
    target = self._context.target
    wave = target.hw.vec_unit_length
    base = (wave // self._num_threads if self._num_threads < wave
            else mults_per_group(self._num_threads, wave))
    base = max(1, base)
    want = max(1, int(self._context.get_user_options().stage_group))
    group = -(-want // base) * base
    limit = target.separable_mults(self._num_threads)
    if limit is not None and group > limit:
      group = max(base, limit - limit % base)
    return group

  def _mults_for(self, global_size: int, size_per_mult: int,
                 stages: bool = False):
    """How many multiplications the section's block holds where its arena
    takes `global_size` elements and each multiplication's `size_per_mult`,
    and whether one fits at all; `stages` sizes it as a block that holds a
    copy of operator data (`set_stages`)."""
    policy = self._thread_block_policy_type(self._context,
                                            global_size,
                                            size_per_mult,
                                            self._num_threads,
                                            self._lead_width
                                            * self._context.get_user_options().lead_blocking)
    # The barriers of the members a trip copies in come with the shards, after
    # the block is sized (`pir.shards`): the block is one group for them, or a
    # second group's last trip of the batch would leave the first waiting.
    policy.set_has_barrier(self._has_barrier(self._section.stream)
                           or self._section.streams)
    if self._section.streams:
      policy.set_barrier_group(self._stage_group())
    if stages:
      policy.set_stages()
    if self._lanes_apart:
      policy.set_apart()
    num_mults_per_block = policy.get_num_mults_per_block()
    if self._mults_cap is not None:
      # The fewest any section of the kernel planned (`_generate_bound`).
      num_mults_per_block = min(num_mults_per_block, self._mults_cap)
    fits = num_mults_per_block >= 1
    if self._element_group is not None:
      # One group a block, whatever the policy would hold: the group's
      # barriers reach the block, and its staging is sized for E elements --
      # or, in the lanes form, the warps that share the group's elements.
      group = self._element_group.warps
      size = self._context.fp_type.size()
      hw = self._context.target.hw
      return group, ((global_size + group * size_per_mult) * size
                     <= hw.max_local_mem_size_per_block
                     and group * self._num_threads
                     <= hw.max_threads_per_block)
    if self._section.streams and fits:
      # The block is one group, whose loop the copies' block barriers stand
      # in, and the rounding below takes the whole group whatever the policy
      # would rather: the group within what a block can have at all, or the
      # section is built without (`_streams_ok`).  Only where one
      # multiplication would fit: a block past the limit with one -- the
      # operators preloaded whole, say -- is the placement's to retry
      # (`generate`), and not the group's.
      hw = self._context.target.hw
      group = self._stage_group()
      size = self._context.fp_type.size()
      cap = hw.max_local_mem_size_per_block
      if ((global_size + size_per_mult) * size <= cap
          and ((global_size + group * size_per_mult) * size > cap
               or group * self._num_threads > hw.max_threads_per_block)):
        fits = False
        self._group_unfit = True
    # A block holds whole groups or the group is not a unit.  Rounding down
    # rather than up, because up would exceed whatever bound produced the
    # number -- shared memory, threads, or the barrier cap itself.
    group = self._group_size(len(self._sections), self._section_traversal(
        len(self._sections))[0])
    if group > 1:
      num_mults_per_block = max(group, num_mults_per_block
                                - num_mults_per_block % group)
      # Taken whole where the bounds hold less than one group as well, but not
      # past what a block can have at all: no device launches that.
      hw = self._context.target.hw
      asked = ((global_size + num_mults_per_block * size_per_mult)
               * self._context.fp_type.size())
      fits = (fits and asked <= hw.max_local_mem_size_per_block
              and num_mults_per_block * self._num_threads
              <= hw.max_threads_per_block)
    return num_mults_per_block, fits

  def _deduce_mults_per_block(self):
    obj = self._section.shr_mem_obj
    num_mults_per_block, fits = self._mults_for(obj.get_global_size(),
                                                obj.get_size_per_mult())
    self._section.shr_mem_obj.set_mults_per_block(num_mults_per_block)
    # The loop reads it to answer how far its body is uniform, and the answer
    # is what `verify` weighs a barrier against.  Over the optimized stream
    # rather than the loop this method's caller built: a pass may have
    # replaced it.
    for instr in self._section.stream:
      if isinstance(instr, BatchLoop):
        instr.set_mults_per_block(num_mults_per_block)
    return fits

  @staticmethod
  def _has_barrier(stream) -> bool:
    """Whether the section will hold a barrier: one in the stream already,
    or a write to shared memory or a one-lane store, which is what the body's
    barrier placement (`pir.barriers`) meets with one.  Asked before the body
    exists, so it answers for every write rather than for the ones that turn
    out to be read across lanes."""
    from tensorforge.backend.instructions.memory import AbstractShrMemWrite

    def walk(instrs):
      for instr in instrs:
        if (instr.barrier_scope() is not None
                or isinstance(instr, AbstractShrMemWrite)):
          return True
        if any(walk(region) for region in instr.regions()):
          return True
      return False
    return walk(stream) or bool(_one_lane_stores(stream))

  @_of_the_build
  def get_kernel(self):
    return self._kernel

  @_of_the_build
  def get_launcher(self):
    return self._launcher

  @_of_the_build
  def get_header(self):
    return self._header

  def _name_operands(self, gemm_list: List[OperationDescription]):
    tmp_counter = 0
    op_counter = 0

    pre_matrix_list = {}
    for gemm in gemm_list:
      local_list = gemm.matrix_list()

      # gather all matrices
      for matrix in local_list:
        # dict preserves ordering starting with 3.7
        pre_matrix_list[matrix.tensor] = None

      # A guard's operands are not operands of the operation -- no builder
      # resolves them, and `matrix_list` deliberately does not name them --
      # but the kernel still reads them, so they are parameters like any
      # other and need a name and a symbol.
      for view in gemm.side_reads():
        pre_matrix_list[view.tensor] = None

    self._matrix_list = list(pre_matrix_list.keys())

    variant_counter = 0
    copy_counter = 0
    member_counter = 0
    for matrix in self._matrix_list:
      if getattr(matrix, 'selection', None) is not None:
        # Nor is one that each element chooses of a family: the family is a
        # parameter, and the number it is chosen by.
        matrix.name = f'c{member_counter}'
        member_counter += 1
      elif getattr(matrix, 'residence', None) is Residence.MODULE:
        # Not a parameter either: an `m` number would move the parameters
        # after it along.  Named after its numbers once they are ordered,
        # which is after the bodies spell this (`_name_module_operands`).
        matrix.name = f'{Generator.COPY_PLACEHOLDER}{copy_counter}'
        copy_counter += 1
      elif getattr(matrix, 'is_variant', False):
        # Its own series: a stand-in is not a parameter, so letting it take an
        # `m` number would move every later parameter along by one and change
        # the signature of a kernel that has nothing to do with it.
        matrix.name = f'v{variant_counter}'
        variant_counter += 1
      elif matrix.is_tmp:
        matrix.name = f't{tmp_counter}'
        tmp_counter += 1
      else:
        matrix.name = f'm{op_counter}'
        op_counter += 1

  def _collect_tmp_matrices(self):
    self._tmp_list = []
    for matrix in self._matrix_list:
      if matrix.is_tmp and matrix not in self._tmp_list:
        self._tmp_list.append(matrix)

  def _populate_global_scope(self):
    """
    Add non-tmp matrices to the global scope
    :return:
    """
    for matrix in self._matrix_list:
      if matrix not in self._tmp_list:
        if getattr(matrix, 'residence', Residence.MEMORY) is Residence.CODE:
          # Its numbers are the operand, whatever its rank: there is no
          # parameter and no address, so `Data` is the only symbol it can be.
          stype = SymbolType.Data
        elif matrix.addressing == Addressing.SCALAR:
          # known scalars will always be inlined
          if matrix.has_values():
            stype = SymbolType.Data
          else:
            stype = SymbolType.Scalar
        else:
          stype = SymbolType.Batch
        # If the tensor was constructed without an explicit datatype,
        # inherit the context's. This makes Symbol.get_fptype()'s
        # resolution path well-defined for the common case where a
        # user-facing description (csa.py, four_matrices.py, …) only
        # specifies dtype on the Context.
        if getattr(matrix, 'datatype', None) is None:
          matrix.datatype = self._context.fp_type
        symbol = Symbol(obj=matrix,
                      name=matrix.name,
                      stype=stype)
        if stype == SymbolType.Data:
          symbol.data_view = self._numbers_view(matrix)
        self._scopes.add_to_global(symbol)

  @_of_the_build
  def unnamed_source(self) -> str:
    """Everything this kernel contributes to a file, with the name left out.

    The three surfaces in the order a translation unit sees them, plus the
    includes they need.  What identifies a kernel is what a compiler is given
    for it, so the question the name has to answer -- are these two kernels
    the same program -- is answered here by comparing exactly that, with the
    name itself replaced by a fixed token so that it does not answer its own
    question.

    Two kernels agreeing on this string differ in nothing a compiler reads,
    which is what makes one symbol for both correct rather than merely
    convenient: the routine cache emitting one and discarding the other loses
    nothing.
    """
    parts = [
        '\n'.join(self.get_helper_headers()),
        self._header or '',
        self._launcher or '',
        self._kernel or '',
    ]
    source = '\n'.join(parts)
    if self._base_kernel_name:
      source = source.replace(self._base_kernel_name,
                              Generator.NAME_PLACEHOLDER)
    return source

  def _resolve_identity(self, pinned: bool) -> None:
    """Name the kernel after its source, then put that name into the source.

    Where the caller pinned a name, keep it: `set_kernel_name` exists so that
    a frontend can address a kernel by a name of its own, and a caller doing
    that is answering for its uniqueness.  The registry holds it to that.
    """
    if not pinned:
      sha = hashlib.new('md5', usedforsecurity=False)
      sha.update(self.unnamed_source().encode())
      digest = sha.hexdigest()[:Generator.NAME_ENCODING_LENGTH]
      name = f'kernel_{digest}'

      for attr in ('_kernel', '_launcher', '_header'):
        text = getattr(self, attr)
        if text is not None:
          setattr(self, attr, text.replace(Generator.NAME_PLACEHOLDER, name))
      self._base_kernel_name = name

    # Not yet where `generate` has to settle which build is the kernel: it
    # announces the one it keeps (`_check_outputs`, `_announce`).
    if self._announce_identity and not self._defer_announce:
      registry().register(self._base_kernel_name,
                          self.unnamed_source(),
                          self._descr_list)

  @_of_the_build
  def get_base_name(self):
    return self._base_kernel_name

  @_of_the_build
  def entry_functions(self) -> Tuple[str, ...]:
    """The kernel's own functions as the file names them, a launch each
    (`_generate_kernel_proto`), and not the others it may hold: the one small
    batches run, the one on fewer lanes (`_append_kernels_beside`) and the
    one large batches do (`_write_large_function`)."""
    name = f'kernel_{self._base_kernel_name}'
    return tuple(name + self._launch_suffix(launch)
                 for launch in range(len(self._launch_groups())))

  @_of_the_build
  def param_table_types(self) -> List[str]:
    """The by-value types the signature names, for whoever writes the file."""
    return [table.struct_definition() for table in self._param_tables]

  def _packing_tables(self, symbol_list):
    """`(name, tensor)` for every packing table of this kernel, once each.

    Over every symbol and not only the ones that become parameters: a
    stand-in has none -- its members are a table of pointers -- and the
    numbers are the stand-in's, since its members share one packing.  The
    name is what deduplicates, because that is what the reads spell.
    """
    seen = set()
    for symbol in symbol_list:
      name = getattr(symbol.obj, 'packing_table', None)
      if name is None or name in seen:
        continue
      seen.add(name)
      yield name, symbol.obj

  def packing_table_definitions(self) -> List[str]:
    """The column tables that did not fit the kernel's arguments, as
    namespace-scope arrays, for whoever writes the file.

    Beside `param_table_types` and for the same reason: the kernel names
    them and the file has to have them first.
    """
    lexic = self._context.target.lexic
    return [lexic.module_constant(str(Datatype.I32), name,
                                  obj.packing.columns_table())
            for name, obj in self._packing_tables(
                self._scopes.get_global_scope().values())
            if not getattr(obj, 'packing_table_param', True)]

  def module_table_definitions(self) -> List[str]:
    """The numbers instructions read by name at namespace scope
    (`module_tables`), as definitions, for whoever writes the file.

    Each guarded by its name.  yateto appends every kernel of a file to one
    translation unit, and the names say which numbers they hold
    (`tables.module_table_name`): a second kernel with the same numbers
    finds them defined, and one with other numbers names others.
    """
    tables = {}

    def walk(instrs):
      for instr in instrs:
        if hasattr(instr, 'module_tables'):
          tables.update(instr.module_tables())
        for region in instr.regions():
          walk(region)
    for section in self._sections:
      walk(section.stream)
    lexic = self._context.target.lexic
    definitions = []
    copies = getattr(self, '_module_tables', {}) or {}
    for name in sorted(set(tables) | set(copies)):
      entry = tables[name] if name in tables else copies[name]
      datatype, values = entry[:2]
      numbers = (list(values) if datatype is Datatype.I32
                 else [datatype.literal(v) for v in values])
      guard = f'TENSORFORGE_TABLE_{name.upper()}'
      # An operator copy is read by fragments, sixteen bytes a lane at once
      # and 512 a warp, adjacent: aligned to less than a cache line, every
      # such read spans one sector more than it fills -- as a buffer from the
      # allocator, at 256, does not (`COPY_ALIGN`).  An instruction's table
      # states its own where it needs one: a bulk copy's source starts on
      # sixteen bytes (`multi_element`'s prepared operators).
      align = (COPY_ALIGN if name in copies
               else entry[2] if len(entry) > 2 else None)
      # Where the table is, where its instruction says (the high-order
      # tile's loop on tcgen05, `Options.tile_tables`): constant memory.
      space = entry[3] if len(entry) > 3 else None
      table = lexic.module_constant(str(datatype), name, numbers,
                                    align=align, space=space)
      definitions.append(
          f'#ifndef {guard}\n#define {guard}\n{table}\n#endif')
    return definitions

  #: How a plan below the class asked for computes -- or one that splits,
  #: under `ffma-strict` -- for the kernel's comment (`_accuracy_notes`), by
  #: its name (`plan.terms.ACCURACY`).
  ACCURACY_WORDS = {
      '3xtf32': ('3xTF32', 'they accumulate with RZ, 4x to 9x FFMA\'s '
                 'normwise error on SeisSol\'s volume from o4 to o14, '
                 'growing with the contraction'),
      '3xtf32/b': ('3xTF32 in two chains rounded to nearest',
                   '0.87x to 1.44x FFMA\'s normwise error, 3.45e-7 and '
                   '5.13e-7 measured at o6 and o8'),
      '2xtf32': ('A\'s TF32 halves by B whole in TF32',
                 'B rounded to TF32\'s ten bits of mantissa, about 2^-11 '
                 'relative a product, past 3xTF32\'s error'),
      '6xbf16': ('6xBF16 into one accumulator',
                 'they accumulate with RZ, 4.4x to 7.2x FFMA\'s normwise '
                 'error on SeisSol\'s volume from o6 to o14 by the tz2 '
                 'model, 0.76x to 0.93x 3xTF32\'s'),
      '6xbf16/2': ('6xBF16 into two accumulators',
                   'they accumulate with RZ: by the tz2 model on SeisSol\'s '
                   'volume at o6 and o8 0.49x and 0.37x FFMA\'s normwise '
                   'error with D big drained every block of K, 0.74x and '
                   '0.53x every two, 0.92x and 0.76x every three, 0.92x and '
                   '1.32x never (matrix_split_restart)'),
      '6xbf16/block': ('6xBF16 of one accumulator a block',
                       'they accumulate with RZ: by the tz2 model on '
                       'SeisSol\'s volume at o6, o8, o10 and o12 0.51x, '
                       '0.41x, 0.34x and 0.27x FFMA\'s normwise error, D '
                       'drained every block of K and its products issued '
                       'term by term over the chain')}

  #: The options that ask for a matrix path themselves, which the kernel's
  #: comment names where it is below the class asked for, or splits under
  #: `ffma-strict` (`_accuracy_notes`).
  ACCURACY_REQUESTS = ('matrix_tile', 'multi_element', 'matrix_engine',
                       'tensor_cores', 'matrix_tf32_operands', 'matrix_split',
                       'matrix_split_restart', 'sycl_dpas', 'amd_matrix_k4',
                       'amd_matrix_k4_emulate')

  def _accuracy_notes(self) -> List[str]:
    """What the kernel's comment says of its arithmetic where it is below
    what `Options.accuracy` asks for (`pir.term_checks.body_accuracy`,
    `plan.terms.admits`): only what the options ask for themselves is --
    `auto`'s table and the tuner keep to the class (`element_group.
    auto_plan`, `tuning._relaxed_refused`) -- and it is built as asked.  The
    plan that sets the class, the options that asked for it, and its error;
    under `ffma-strict` a split plan of any class too.  Under `better`,
    where no product of an F32 kernel is of the better class, that FFMA's
    class stands in for it (`element_group.accuracy_split`); F64's
    arithmetic is the same under every value."""
    from tensorforge.backend.pir import term_checks
    from tensorforge.plan import terms
    options = self._context.get_user_options()
    asked = getattr(options, 'accuracy', 'ffma')
    if terms.admits(asked, 'relaxed'):
      return []
    vendor = getattr(self._context.target.hw, 'vendor', None)
    bodies = [s.body for s in self._sections if s.body is not None]
    level, plan = term_checks.body_accuracy(bodies, vendor)
    split = term_checks.body_split(bodies) if asked == 'ffma-strict' else None
    if terms.admits(asked, level) and split is None:
      if asked == 'better' and self._context.fp_type == Datatype.F32 \
          and not term_checks.body_better(bodies, vendor):
        return ['FFMA\'s class here, not better: no product of this kernel '
                'is of the better class, the high-order tile\'s in 6xbf16/2 '
                'drained every block of K, which tcgen05 builds at o4 to o8 '
                'and wgmma at every order (multi_element=auto, '
                'matrix_tile=high)']
      return []
    if split is not None and terms.admits(asked, level):
      plan, level = split, 'split arithmetic'
    name = plan.name[:-len('/each')] if plan.name.endswith('/each') \
        else plan.name
    what, error = Generator.ACCURACY_WORDS.get(
        name, (f'the {name} split', 'its rounding unmeasured'))
    if level == 'split arithmetic':
      error = ('its terms\' splits turn an infinity into a NaN and are exact '
               'from 2^-110 on alone')
    by = [kv for kv in options.label().split(',')
          if kv.split('=')[0] in Generator.ACCURACY_REQUESTS]
    by = ', '.join(by) or 'the matrix path\'s deployment switch'
    maker = {'nvidia': 'NVIDIA', 'amd': 'AMD', 'intel': 'Intel'}.get(
        vendor, vendor)
    return [f'{what} on {maker}\'s matrix engines ({by}), {level}, below '
            f'accuracy={asked}: {error}']

  def _write_kernel_meta_data(self, writer):
    writer(f'// generated with TensorForge. Version: {get_version()}')
    # What was asked for, so that a file found on its own says which of several
    # configurations of one workload it is.
    writer(f'// options: {self._context.get_user_options().describe()}')
    if self._pvc_note:
      writer(f'// pvc table: {self._pvc_note}')
    for note in self._accuracy_notes():
      writer(f'// accuracy: {note}')
    if self._merge_note is not None:
      writer(f'// merge_variants=auto: {self._merge_note}')
    if self._form_note is not None:
      writer(f'// form: {self._form_note}')
    if self._tuned is not None:
      writer(f'// tuned: {self._tuned.label()}')
    if self._small is not None and self._small_pick is not None:
      writer(f'// batch_dispatch: below '
             f'{self._context.get_user_options().batch_dispatch!r} x the '
             f'elements held resident, {self._small._base_kernel_name} '
             f'({self._small_pick[0].label()})')
    if self._dispatch_row is not None:
      writer(f'// form_dispatch: {self._dispatch_note()}')
    if self._narrow is not None:
      far = (f' and past {self._narrow_least} elements, whose data fill half '
             f'of its cache' if self._narrow_least else '')
      writer(f'// lanes_dispatch: past {narrow.ROUNDS} round of what the '
             f'device holds of this kernel{far}, '
             f'{self._narrow._base_kernel_name}, on '
             f'{self._narrow._num_threads} lanes instead of '
             f'{self._num_threads} and with tables of its own for the '
             f'operators -- where that spills no more than {narrow.SPILL} B a '
             f'thread on top of this one')
    if self._ceiling is not None:
      writer(f'// ceiling_dispatch: where the device needs fewer rounds of '
             f'it than of this function, '
             f'kernel_{self._base_kernel_name}{Generator.LARGE_SUFFIX}, the '
             f'same body in at most {self._ceiling.registers} registers a '
             f'thread, {self._ceiling.blocks} blocks an SM -- where that '
             f'spills no more than {self._ceiling.spill} B a thread on top '
             f'of this one')
    elif (self._ceiling_refused is not None and self._context
          .get_user_options().ceiling_dispatch != 'auto'):
      # Asked for by number.
      writer(f'// ceiling_dispatch: one function ({self._ceiling_refused})')
    if self._launch is not None:
      writer(f'// launch: {self._launch.describe()}')
    if self._element_group is not None:
      # Where the asynchronous engines' B comes from where the options ask
      # for it prepared: the table of the description's numbers -- the
      # operators' pointers not read for it -- or why it is not.
      for note in element_group.ring_notes(self._element_group.section,
                                           self._context):
        writer(f'// operator ring: {note}')
      for note in element_group.star_notes(self._element_group.section,
                                           self._context):
        writer(f'// star step: {note}')
      for note in element_group.precision_notes(
          self._element_group.section, self._context):
        writer(f'// matrix engine: {note}')
      for note in element_group.output_notes(self._element_group.section,
                                             self._context):
        writer(f'// output: {note}')
      for note in element_group.roles_notes(self._element_group,
                                            self._context):
        writer(f'// roles: {note}')
      for note in element_group.row_notes(self._element_group):
        writer(f'// rows: {note}')
      for note in element_group.alike_notes(self._element_group):
        writer(f'// alike: {note}')
      for note in element_group.tile_notes(self._element_group,
                                           self._context):
        writer(f'// tile: {note}')
      if self._element_group.form_note:
        writer(f'// multi_element=auto: {self._element_group.form_note}')
    elif self._group_refusal:
      writer(f'// per element: {self._group_refusal}')
    groups = self._launch_groups()
    if len(groups) > 1:
      writer(f'// launches: {len(groups)}, cut at the grid barriers, one after '
             f'the other on the stream: sections '
             + ' | '.join(', '.join(map(str, g)) for g in groups))
    writer('// operands:')
    for matrix in self._scopes.get_global_scope().values():
      writer(f'//   {matrix.obj.gen_descr()}')
    writer('// operations:')
    for item in self._descr_list:
      text = item.summary() if hasattr(item, 'summary') else str(item)
      for line in text.splitlines():
        writer(f'//   {line}')
    # The same, as data, on one line: what `kernel_info` returns, for a tool
    # that reads a kernel back without the generator (`parse_generated`).
    import json
    writer('// tensorforge-meta: '
           + json.dumps(self.kernel_info(), sort_keys=True,
                        separators=(',', ':'), ensure_ascii=False))
    writer.new_line()

  @_of_the_build
  def kernel_info(self) -> dict:
    """What this kernel is, as data: the operands, every operation (a merged
    run's written out, its loop kept beside) and the launch.  The
    `tensorforge-meta` line of the kernel's comment block carries it.
    Deterministic, since it is part of the source the kernel is named after.

    Not the options or the tuning label: those have lines of their own, and a
    comparison of two kernels that differ only in how they were asked for
    (`test_wrap_loads`, `test_full_lane_tails`) strips exactly those.  Nor
    the kernel's name or the target: the name is the prototype's, and a
    kernel whose source named its target would be a different kernel on a
    target it is the same program for (`test_syntax`'s f128 check)."""

    def operand(symbol):
      obj = symbol.obj
      box = obj.get_bbox()
      row = dict(name=obj.name, alias=obj.alias,
                 shape=[int(d) for d in obj.shape],
                 bbox=[[int(v) for v in box.lower()],
                       [int(v) for v in box.upper()]],
                 addressing=str(obj.addressing),
                 parts=int(obj.storage_parts),
                 ordered=obj.storage_order is not None,
                 variant=bool(getattr(obj, 'is_variant', False)))
      # Only where the caller passes numbers where an address would be, or
      # passes nothing because the file defines them (`operator_copies`): the
      # key is part of the source every kernel is named after.
      if (getattr(obj, 'passed_by_value', False)
              or getattr(obj, 'residence', None) is Residence.MODULE):
        row['residence'] = str(obj.residence)
      if id(obj) in self._own_tables:
        row['residence'] = str(Residence.MODULE)
      # The elements of the batch its last axis holds side by side
      # (`Options.stack_elements`): what the caller passes is still elements
      # of the shape without that axis.
      if stacking.factor(obj) > 1:
        row['stack'] = stacking.factor(obj)
      # Its rows in blocks, one after another (`Tensor.row_blocks`): the
      # caller's tensor of one more axis, which the kernel writes as a
      # matrix.
      if getattr(obj, 'row_blocks', None) is not None:
        row['row_blocks'] = [int(v) for v in obj.row_blocks]
      # Where each element chooses it (`Tensor.selection`): of which operand,
      # by the entries of which, and how far apart the members lie.
      if getattr(obj, 'selection', None) is not None:
        from tensorforge.common.matrix.selection import cell
        row['family'] = obj.selection.family.name
        row['by'] = [[choice.number.tensor.name, list(cell(choice.number)),
                      choice.apart] for choice in obj.selection.by]
      # An element may leave it out, by a null pointer (`Tensor.optional`).
      if obj.optional:
        row['optional'] = True
      # The kernel takes the description's numbers for it, and the pointer
      # the caller still passes is not read (`argument_constants`).
      if getattr(symbol, 'embedded', None) is not None:
        row['embedded'] = True
      # ... or as literals (`inline_constants`).
      if getattr(symbol, 'inlined', False):
        row['inlined'] = True
      return row

    # An operation names its operands rather than restating them: the
    # tensors are under `operands`, and a view is which one and which part.
    def ref(view):
      return {k: view[k] for k in ('name', 'shape', 'bbox', 'offset',
                                   'addressing', 'is_tmp')}

    def compact(row):
      row = dict(row)
      for name in ('dest', 'until', 'unless', 'limit'):
        if isinstance(row.get(name), dict):
          row[name] = ref(row[name])
      if 'ops' in row:
        row['ops'] = [ref(o) for o in row['ops']]
      if 'body' in row:
        row['body'] = [compact(b) for b in row['body']]
      return row

    operations, loops = [], []
    for descr in self._descr_list:
      if isinstance(descr, (ForDescr, RepeatDescr)):
        loops.append(compact(descr.to_dict()))
      for op in descr.operations():
        operations.append(compact(op.to_dict()) if hasattr(op, 'to_dict')
                          else dict(kind=str(op)))
    info = dict(version=get_version(),
                fp=self._context.fp_as_str(),
                launch=self._launch.to_dict() if self._launch else None,
                operands=[operand(s)
                          for s in self._scopes.get_global_scope().values()],
                operations=operations,
                loops=loops)
    groups = self._launch_groups()
    if len(groups) > 1:
      # The sections of each launch (`_launch_groups`): only where a launch
      # boundary cut the kernel, so that one launch's line reads as before.
      info['launches'] = groups
    if self._dispatch_row is not None:
      # The per-element kernel up to the row's rounds of it
      # (`Options.form_dispatch`).
      info['dispatch'] = dict(rounds=self._dispatch_row.rounds,
                              small='element')
      if self._small is not None:
        info['dispatch']['launch'] = self._small._launch.to_dict()
      else:
        info['dispatch']['refused'] = self._small_refused
    elif self._small is not None:
      info['dispatch'] = dict(
          below=self._context.get_user_options().batch_dispatch,
          small=self._small_pick[0].label(),
          launch=self._small._launch.to_dict())
    elif self._small_refused is not None:
      info['dispatch'] = dict(small=self._small_pick[0].label(),
                              refused=self._small_refused)
    if self._narrow is not None:
      # The kernel on fewer lanes past the rounds of this one
      # (`Options.lanes_dispatch`).
      info['narrow'] = dict(rounds=narrow.ROUNDS, least=self._narrow_least,
                            spill=narrow.SPILL,
                            launch=self._narrow._launch.to_dict())
    if self._ceiling is not None:
      # The function large batches run (`Options.ceiling_dispatch`).
      info['ceiling'] = dict(blocks=self._ceiling.blocks,
                             registers=self._ceiling.registers,
                             spill=self._ceiling.spill)
    return info

  def _dispatch_note(self) -> str:
    """What the kernel's comment says of `Options.form_dispatch`: up to which
    batch the launcher runs which kernel, built how, and by which row -- or
    why it does not."""
    row = self._dispatch_row
    form = element_group.FORM_WORDS[row.form]
    if self._small is None:
      return (f'not taken ({self._small_refused}); the {form} at every '
              f'batch ({row.table}: {row.why})')
    owns = self._small._owns_operators
    built = ', '.join(
        f'{name}={int(value) if isinstance(value, bool) else value}'
        for name, value in (ELEMENT_OPTIONS if owns
                            else ELEMENT_STORED).items())
    stored = ('with tables of its own for the operators' if owns
              else 'every operand as this kernel stores it')
    return (f'the per-element kernel {self._small._base_kernel_name} ({built}: '
            f'{stored}) up to '
            f'{row.rounds} round{"" if row.rounds == 1 else "s"} of what the '
            f'device holds of it, the {form} past that '
            f'({row.table}: {row.why})')

  def register_param_table(self, table) -> None:
    """Take a table into the kernel's signature in place of its members.

    Only the kernel's.  The launcher keeps taking the members one by one and
    assembles the value itself, so the interface a caller sees does not move --
    the substitution lives entirely between two pieces of generated code, which
    is the only reason it can be made at all without touching SeisSol.
    """
    self._param_tables.append(table)
    for member in table.get_operands():
      self._table_member[member.name] = table

  def _base_params(self, symbol_list, substitute_tables=False):
    """The kernel's parameters, once, as parameters.

    Four callers read this one list and ask each entry what it looks like on
    their surface, so that nothing but the list has to keep the four in step.
    """
    params = []
    emitted_tables = set()
    for symbol in symbol_list:
      if getattr(symbol.obj, 'is_variant', False):
        continue
      if getattr(symbol.obj, 'selection', None) is not None:
        # The family is passed, and the number that chooses of it.
        continue
      if getattr(symbol.obj, 'residence', None) is Residence.MODULE:
        # A table the file defines: nobody passes it.
        continue
      table = self._table_member.get(symbol.name) if substitute_tables else None
      if table is not None:
        # In place of the first member, once; the rest of them vanish.
        if id(table) not in emitted_tables:
          emitted_tables.add(id(table))
          params.append(KernelParam.table(table))
        continue
      if symbol.stype == SymbolType.Data:
        # Its numbers are in the kernel, so there is nothing to pass and no
        # offset into anything. One statement of that, for every rank and
        # every addressing a `Data` symbol can come from.  Except that where
        # the generator took them from the description (`inline_constants`),
        # the launcher keeps the pointer the caller passes, and ignores it.
        if getattr(symbol, 'inlined', False):
          params.append(KernelParam.host_only(
              symbol, symbol.obj.datatype or self._context.fp_type))
        continue
      datatype = self._context.fp_type if symbol.obj.datatype is None else symbol.obj.datatype
      if id(symbol.obj) in self._own_tables:
        # In a table of the file: the kernel takes no pointer, and the
        # launcher ignores the caller's.
        params.append(KernelParam.host_only(symbol, datatype))
        continue
      if passed_by_value(symbol):
        # Its numbers, by value: nothing to offset into.
        params.append(KernelParam.value(symbol, datatype))
        continue
      param = KernelParam.of_symbol(symbol, datatype)
      # Of the kind, so that an operand with an offset of its own keeps the
      # promise, and `INDEXED_POINTER` gets it: what it passes is an array
      # of pointers the kernel never writes, as `PTR_BASED`'s is.
      if (symbol.obj.addressing.kind in (Addressing.PTR_BASED,
                                         Addressing.INDEXED_POINTER)
              and self._promise_arrays()):
        param = dataclasses.replace(param, promise=True)
      if symbol.obj.addressing in (Addressing.SCALAR, Addressing.NONE):
        params.append(param)
        continue
      offset = get_extra_offset_name(symbol)
      if symbol.obj.addressing.one_pointer():
        params += [dataclasses.replace(param, offset=offset),
                   KernelParam.added(offset)]
      else:
        params += [param, KernelParam.size(offset)]
      # The address parameters bound at run time, beside the extra offset
      # they add to (`ElementAddressing`).
      element = symbol.obj.element_addressing()
      if element is not None and element.runtime('stride'):
        params.append(KernelParam.size(get_stride_name(symbol)))
      if element is not None and element.runtime('slot'):
        params.append(KernelParam.size(get_slot_name(symbol)))
    self._check_arguments(params)

    # The per-column numbers of a packing read at a column the kernel
    # computes (`Options.pack_tables`).  Not tied to the operand's own
    # parameter: a stand-in has none -- its members are a table of pointers
    # and it is skipped above -- and the numbers are the stand-in's, since
    # its members share one packing.  So the scan is over every symbol and
    # the name is what deduplicates.
    for name, obj in self._packing_tables(symbol_list):
      if getattr(obj, 'packing_table_param', True):
        params.append(KernelParam.numbers(
            name, Datatype.I32, obj.packing.columns_table()))

    for i in self.count_heads():
      params.append(KernelParam.size(f'{GeneralLexicon.NUM_ELEMENTS}{i}'))

    if self._reads_index_list(symbol_list):
      # One list for the launch, beside the count it is as long as.
      params.append(dataclasses.replace(
          KernelParam.indices(GeneralLexicon.ELEMENT_INDICES),
          promise=self._promise_arrays()))

    if self._flags is not FlagMode.ABSENT:
      # A mask the kernel dereferences unconditionally has no default: the
      # signature is where "you have to pass one" is stated.
      default = ' = nullptr' if self._flags is FlagMode.OPTIONAL else ''
      for i in self.count_heads():
        params.append(dataclasses.replace(
            KernelParam.flags(f'{GeneralLexicon.FLAGS_NAME}{i}', default),
            promise=self._promise_arrays()))

    return params

  @staticmethod
  def _reads_index_list(symbol_list) -> bool:
    """Whether an operand of the kernel is reached through the launch's
    index list (`Addressing.INDEXED`, `INDEXED_POINTER`).  A stand-in is not
    a parameter, and its members are in the list themselves."""
    return any(getattr(symbol.obj, 'addressing', None) is not None
               and symbol.obj.addressing.indexed()
               and not getattr(symbol.obj, 'is_variant', False)
               for symbol in symbol_list)

  def _promise_arrays(self) -> bool:
    """Whether the kernel promises its arrays of pointers and its flags
    unwritten and unaliased (`restrict_batch_arrays`, `KernelParam.promise`).

    CUDA and HIP spell the promise with `__restrict__`.  The SYCL kernels
    carry `kernel_args_restrict` already, and the other backends take no
    pointer to an array of pointers.
    """
    return (self._context.get_user_options().restrict_batch_arrays
            and self._context.target.backend in ('cuda', 'hip'))

  def _declare(self, params, with_defaults=False, host=False):
    lexic = self._context.target.lexic
    # `None` is a parameter this surface does not have (`HostOnlyParam`).
    declared = [p.declaration(lexic, with_default=with_defaults, host=host)
                for p in params]
    return [d for d in declared if d is not None]

  def _generate_kernel_base_args(self, writer=None):
    """The arguments of the launcher's call into the kernel.

    With `writer`, the locals they need first (`KernelParam.binding`): a
    pointer the kernel declares in a space the launcher's does not carry.
    """
    global_symbols = self._scopes.get_global_scope().values()
    lexic = self._context.target.lexic
    params = self._base_params(global_symbols, substitute_tables=True)
    if writer is not None:
      for p in params:
        bound = p.binding(lexic)
        if bound is not None:
          writer(bound)
    return [a for a in (p.argument(lexic) for p in params) if a is not None]

  def _launch_suffix(self, launch: int) -> str:
    """What a launch's kernel and its `launch_config_` carry after the
    kernel's name: nothing for the first (`_launch_groups`)."""
    return f'_launch{launch}' if launch else ''

  def _least_blocks(self) -> int:
    """How many blocks an SM has to be able to hold at once, for which
    `ptxas` sizes the registers (`Options.min_blocks_per_sm`): under `auto`
    one, and as many as have `lane_config.APART_HELD` waves together where
    each point has a lane (`lane_config.in_small_blocks`)."""
    asked = self._context.get_user_options().min_blocks_per_sm
    if asked != 'auto':
      return asked
    target = self._context.target
    if not self._lanes_apart or not lane_config.in_small_blocks(target):
      return 1
    threads = self._num_threads * self._launch.mults_per_block
    waves = -(-threads // target.hw.vec_unit_length)
    return max(1, lane_config.APART_HELD // waves)

  def _generate_kernel_proto(self, writer, launch: int = 0,
                             large: bool = False):
    global_symbols = self._scopes.get_global_scope().values()

    params = self._base_params(global_symbols, substitute_tables=True)
    str_params = ', '.join(self._declare(params))

    mults_per_block = self._launch.mults_per_block
    shr_total_size = self._launch.shared_elements

    total_num_threads_per_block = self._num_threads * mults_per_block

    lexic = self._context.target.lexic

    launch_bounds = (total_num_threads_per_block,)
    # A block the SM can always hold, so that ptxas sizes the registers for
    # that and not for an occupancy it guesses (`min_blocks_per_sm`).
    min_blocks = self._least_blocks()
    if large:
      # What the function for large batches is: more blocks an SM, and so
      # fewer registers a thread (`Options.ceiling_dispatch`).
      min_blocks = self._ceiling.blocks
    if min_blocks and self._context.target.min_blocks_bound():
      launch_bounds += (min_blocks,)
    # HIP's own reading of the second argument: waves a SIMD, which hipcc
    # sizes the registers for (`amd_waves_per_eu`).
    waves = self._context.get_user_options().amd_waves_per_eu
    if waves and self._context.target.waves_per_eu_bound():
      launch_bounds += (waves,)

    grf = self._context.get_user_options().sycl_grf
    if self._element_group is not None and self._element_group.lanes:
      # The lanes form is sized for the large register file on Intel
      # (`element_group.lane_grf`).
      grf = element_group.lane_grf(self._context) or grf
    elif grf == 'default' and scratch.serves(self._context.target):
      grf = scratch.register_file(self) or grf
    # Where the multi-element layout's producer gives registers to the
    # element warps, the kernel's entry is fixed (`element_group.
    # register_budgets`, `__maxnreg__`).
    budgets = (None if self._element_group is None
               else element_group.register_budgets(self._element_group))
    extra = {} if budgets is None else {'maxnreg': budgets[0]}
    if getattr(lexic, 'takes_captures', False):
      extra['captures'] = [p.name for p in params
                           if p.declaration(lexic) is not None]
    return lexic.kernel_definition(writer, launch_bounds,
                                   self._base_kernel_name
                                   + (Generator.LARGE_SUFFIX if large else '')
                                   + self._launch_suffix(launch),
                                   str_params, self._context.fp_as_str(),
                                         shr_total_size, global_symbols,
                                         lanes=self._num_threads,
                                         grf=grf, **extra)

  def _generate_launcher_proto(self, with_defaults=True):
    global_symbols = self._scopes.get_global_scope().values()

    params = self._base_params(global_symbols)
    params.append(KernelParam.opaque(
        'void*', GeneralLexicon.STREAM_PTR_STR,
        ' = nullptr' if with_defaults else ''))
    str_params = ', '.join(self._declare(params, with_defaults=with_defaults,
                                         host=True))
    return f'void launcher_{self._base_kernel_name}({str_params})'

  @_of_the_build
  def get_target_headers(self) -> List[str]:
    """The target's headers (`Target.headers`) for the context this kernel
    is built with: the PVC table's where a row chose (`pvc_table.apply`), the
    tuner's where it picked (`_autotune`), whose DPAS or lanes form may need
    a header the caller's context does not name.  A translation unit takes
    these and `get_helper_headers`."""
    return self._context.target.headers()

  @_of_the_build
  def get_helper_headers(self):
    headerset = set()
    for section in self._sections:
      for irinst in section.global_ir:
        for header in irinst.get_headers():
          headerset.add(header)
      for irinst in section.ir + section.post_ir:
        for header in irinst.get_headers():
          headerset.add(header)
    for kernel in self._beside():
      headerset.update(kernel.get_helper_headers())
    # Sorted, not set order.  Iteration over a set of strings depends on
    # `PYTHONHASHSEED`, so the include list this produces varies between
    # processes -- which puts a run-to-run difference into the emitted file,
    # and into the name derived from it.
    return sorted(headerset)

  @_of_the_build
  def generate_call_site(self,
                         mat_name_map,
                         offset_name_map,
                         param_name_map=None):
    """The launcher's call, with the caller's names for what it passes.

    `param_name_map` names an operand's address parameters bound at run time
    (`ElementAddressing`), by the operand's alias and then by `'stride'` or
    `'slot'`; only an operand that has one needs an entry.
    """
    args = []
    param_name_map = param_name_map or {}

    # add tensors
    symbols = list(self._scopes.get_global_scope().values())
    for symbol in symbols:
      if symbol.stype == SymbolType.Data and not getattr(symbol, 'inlined',
                                                         False):
        # nothing is passed for it, so the call site names nothing either --
        # unless the generator inlined it itself (`inline_constants`): the
        # launcher keeps that pointer (`HostOnlyParam`), and a call without
        # it is one argument short of the signature
        continue
      if symbol.obj.alias in mat_name_map:
        args.append(mat_name_map[symbol.obj.alias])
        if symbol.obj.addressing not in [Addressing.SCALAR, Addressing.NONE]:
          args.append(offset_name_map[symbol.obj.alias])
          # In the order `_base_params` declares them, behind the offset.
          element = symbol.obj.element_addressing()
          for role in ('stride', 'slot'):
            if element is not None and element.runtime(role):
              args.append(param_name_map[symbol.obj.alias][role])

    flags = []
    regions = 0
    indices = GeneralLexicon.ELEMENT_INDICES
    for desc in self._descr_list:
      if isinstance(desc, RegionDescription):
        if regions == 0:
          indices = f'{desc.name}.{GeneralLexicon.ELEMENT_INDICES}'
        regions += 1
        args.append(f'{desc.name}.numElements')
        flags.append(f'{desc.name}.flags')
    if regions == 0:
      args.append('numElements')
      flags.append('flags')

    if self._reads_index_list(symbols):
      args.append(indices)

    # The element counts are always arguments; the masks beside them are only
    # arguments when the signature has parameters for them.
    if self._flags is not FlagMode.ABSENT:
      args += flags

    args.append('streamPtr')

    args = ', '.join(args)
    return f'launcher_{self._base_kernel_name}({args});'

  def _get_2d_block_id(self, block=None):
    """Where a thread's traversal starts, as text the IR carries as an operand.

    Parenthesized, like the stride beside it, because it is a *sum* and the
    reader decides the precedence.  It reaches the loop as `lo`, and a pass
    that puts `lo` in the induction's place, as a peeled iteration's address
    would, reads `lo * stride`, which without the parentheses would parse as
    `threadIdx.y + blockDim.y * blockIdx.x * stride` -- the right element for
    row 0 and the wrong one for every other row.
    """
    lexic = self._context.target.lexic
    if block is None:
      block = lexic.block_idx_x
    return f'({lexic.thread_idx_y} + {lexic.block_dim_y} * ({block}))'

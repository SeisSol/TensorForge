# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

"""Pseudo-IR: the passes over one body, run by the pass manager.

Every pass in `passes` is a function ``body -> body``; what this module adds
is what the functions cannot say about themselves.  Which facts a pass leaves
behind and which it needs is declared once, on the pass, and checked by
`PassManager` when the pipeline is assembled and again when it runs:

``flat``       no anonymous scope hides a statement from the passes
               (`flatten_scopes`).  The prefetch pass needs it: a transfer
               two rawblocks deep is one it cannot see.
``scheduled``  every `wait` counts what is outstanding in the final issue
               order (`schedule_async`).  Anything that moves a statement
               invalidates it, and the emitter relies on it -- so the pipeline
               delivers it, and a pass registered behind the scheduler is
               refused at the end of the run rather than emitted with stale
               counts.
``pinned``     what comes of a cross-lane read is pinned ahead of every lane
               guard it enters, where the target asks for that
               (`pin_crosslane_sources`).  Delivered on the same terms: a
               guard added behind the pass would be one it has not seen.

Under `ir_debug` the body is verified after every pass, and a finding is
reported with the name of the pass that introduced it; with `dump` in the
option each pass's output is printed as well.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, List, Optional, Sequence, Tuple, Union

from tensorforge.backend.passmanager import Pass, PassContext, PassManager

from .asyncmem import schedule_async
from .allocate import allocate
from .atomics import accumulate_atomically
from .forward import drop_promises, forward_memory
from .immediates import scale_sums
from .arms import branch_arms
from .sink import sink_numbers
from .barriers import place_barriers
from .blocks import RegisterBlocks
from .carry import carry_trips, keep_own
from .core import BrokenRule, IRError, Stmt, dump
from .move import cap_cover, move_loads
from .transfers import memory_path
from .prefetch import prefetch_hints
from .rows import group_rows
from .shards import shard_loads
from .trips import trip_reads, trip_shards
from .values import check_crosslane_pins, pin_crosslane_sources
from .wrap import wrap_loads
from .passes import (converge_crosslane, cse, dce, flatten_scopes, fold,
                     if_convert, licm, load_cse, verify)


class BodyContext(PassContext):
    """One body, and what is known about it."""

    def __init__(self, body: Tuple[Stmt, ...], *, explicit_simd: bool = False,
                 convert_guards: bool = False, register_blocks: bool = False,
                 register_values: bool = False, register_spill: str = 'off',
                 where: str = '', lanes: Optional[int] = None):
        super().__init__()
        self.body = body
        #: What built the body, for the findings reported about it.
        self.where = where
        #: How many lanes a multiplication has, where the caller said
        #: (`passes.verify`).
        self.lanes = lanes
        #: Whether the lane is in the type, where a guard over a lane-varying
        #: condition is a mask with no branch to lower it to.
        self.explicit_simd = explicit_simd
        #: Whether such a guard is converted under SPMD too, where it could be
        #: a branch (`Options.convert_lane_guards`).
        self.convert_guards = convert_guards
        #: Whether a register image is declared as blocks, the loops it is
        #: addressed through written out first (`Options.register_blocks`).
        self.register_blocks = (register_blocks or register_values
                                or register_spill != 'off')
        #: Whether the blocks are taken to values (`Options.register_values`).
        self.register_values = register_values or register_spill != 'off'
        #: What is done where more is live than the register budget
        #: (`Options.register_spill`).
        self.register_spill = register_spill
        #: Whether the kernel is refused whatever becomes of its body
        #: (`PastHelp`).
        self.past_help = False
        #: What `schedule_async` could not determine statically.
        self.diagnostics: List[str] = []
        self._reported: frozenset = frozenset()

    def must_hold(self, stage: str) -> None:
        insist(self.body, self.where if stage == 'build'
               else f'{self.where} after {stage}', self.lanes)

    def check(self, stage: str, debug: str) -> None:
        found = verify(self.body, strict=False, lanes=self.lanes)
        prefix = f'pir: {self.where}: ' if self.where else 'pir: '
        for finding in found:
            if finding not in self._reported:
                print(prefix + (finding if stage == 'build'
                                else f'after {stage}: {finding}'))
        self._reported = frozenset(found)
        if 'dump' in debug:
            print(f'// pir after {stage}\n{dump(self.body)}')


def insist(body: Tuple[Stmt, ...], where: str,
           lanes: Optional[int] = None) -> None:
    """Raise `BrokenRule` where `body` breaks a rule of the verifier
    (`passes.verify`): `where` says which body it is."""
    found = verify(body, strict=False, lanes=lanes)
    if found:
        raise BrokenRule(f'{where}: ' + '\n  '.join(found))


class Rewrite(Pass):
    """A function ``body -> body`` as a pass.

    A fact in `provides` is one the function establishes of its output; a
    fact in `preserves` is one it leaves standing if it held before.
    """

    is_transform = True

    def __init__(self, name: str, fn: Callable[[Tuple[Stmt, ...]], Tuple[Stmt, ...]],
                 *, requires: Sequence[str] = (), provides: Sequence[str] = (),
                 preserves: Sequence[str] = (),
                 when: Optional[Callable[[BodyContext], bool]] = None):
        self.name = name
        self.requires = tuple(requires)
        self.provides = tuple(provides)
        self.preserves = tuple(preserves)
        self._fn = fn
        self._when = when

    def enabled(self, pc: BodyContext) -> bool:
        return self._when is None or self._when(pc)

    def run(self, pc: BodyContext) -> None:
        pc.body = self._fn(pc.body)
        for fact in self.provides:
            pc.put(fact, True)


class ScheduleAsync(Pass):
    """Place the commits and count what every `wait` waits for."""

    name = 'async'
    provides = ('scheduled',)
    preserves = ('flat',)
    is_transform = True

    def run(self, pc: BodyContext) -> None:
        pc.body, found = schedule_async(pc.body)
        pc.diagnostics.extend(found)
        pc.put('scheduled', True)


class PinCrosslane(Pass):
    """Hand what comes of a cross-lane read through an asm ahead of the lane
    guard it enters (`values.pin_crosslane_sources`).  The fact it leaves is
    what it found out of the body, which `CheckPins` goes by."""

    name = 'pin-crosslane'
    provides = ('pinned',)
    preserves = ('flat', 'scheduled')
    is_transform = True

    def __init__(self, where: str):
        self._where = where

    def run(self, pc: BodyContext) -> None:
        known: list = []
        pc.body = pin_crosslane_sources(pc.body, self._where, known)
        pc.put('pinned', known)


class CheckPins(Pass):
    """Refuse a body in which what comes of a cross-lane read enters a lane
    guard unpinned (`values.check_crosslane_pins`)."""

    name = 'check-pins'
    requires = ('pinned',)

    def run(self, pc: BodyContext) -> None:
        check_crosslane_pins(pc.body, where=pc.where, known=pc.get('pinned'))


class PlaceBuffers(Pass):
    """Give every shared buffer its offset (`allocate`).

    Behind everything that moves a statement, since where a buffer may go
    depends on when it is occupied, and ahead of the barriers, which ask what
    shares memory with what.  What it arrived at is kept in `layout`.
    ``share_block`` lets the block's buffers share bytes by occupancy too
    (`allocate`): for a pipeline whose barriers are placed behind this pass.
    ``front`` elements stay free ahead of them.
    """

    name = 'place'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, arenas, align: int = 1, block_align: int = 1,
                 unit: int = 0, share_block: bool = False, front: int = 0):
        self._arenas = dict(arenas)
        self._align = align
        self._block_align = block_align
        self._unit = unit
        self._share_block = share_block
        self._front = front
        self.layout = None

    def run(self, pc: BodyContext) -> None:
        pc.body, self.layout = allocate(pc.body, arenas=self._arenas,
                                        align=self._align,
                                        block_align=self._block_align,
                                        unit=self._unit,
                                        share_block=self._share_block,
                                        front=self._front)


class PlaceBarriers(Pass):
    """Put a barrier wherever the lanes have to meet (`barriers`).

    Behind everything that moves a statement, since where a barrier is
    needed depends on the order the accesses end up in, and ahead of the
    scheduler, which counts outstanding copies and does not care where the
    lanes meet.
    """

    name = 'barriers'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, arena, make_barrier, arrival, lanes: int = 1,
                 report: Optional[List[str]] = None):
        self._arena = arena
        self._make_barrier = make_barrier
        self._arrival = arrival
        self._lanes = lanes
        self._report = report

    def run(self, pc: BodyContext) -> None:
        pc.body = place_barriers(pc.body, arena=self._arena,
                                 make_barrier=self._make_barrier,
                                 arrival=self._arrival, lanes=self._lanes,
                                 report=self._report)


class MoveLoads(Pass):
    """Issue every transfer up to `distance` transfers of its pipeline ahead
    of where it was written (`move.move_loads`); `pipeline` keys a transfer
    to its pipeline (`transfers.PIPELINES`).

    First of all, ahead of ``flatten``: the statements of an instruction
    still stand in the scope it opened, and a transfer crosses the
    instruction as one statement rather than one by one.  And ahead of the
    wrap, which takes the first transfers of the body where this one left
    them.
    """

    name = 'move'
    is_transform = True

    def __init__(self, distance: int = 1, pipeline=memory_path,
                 cover: int = 0):
        self._distance = distance
        self._pipeline = pipeline
        #: The most cover a transfer keeps behind `flatten` (`cap_cover`).
        self.cover = cover

    def cap(self, body: Tuple[Stmt, ...]) -> Tuple[Stmt, ...]:
        return cap_cover(body, self.cover, self._pipeline)

    def run(self, pc: BodyContext) -> None:
        pc.body = move_loads(pc.body, distance=self._distance,
                             pipeline=self._pipeline)


class PastHelp(Pass):
    """Ask of the body as the moves leave it whether the kernel is refused
    whatever becomes of it (`asked`), for the passes that are left out then:
    the forwards and what goes by them, which take more than half of the
    pipeline's time.  The body they leave alone is a whole one: how long it is
    may still be asked (`Generator._auto_merge`).  Not of a body with a loop
    that each lane leaves for itself: no barrier can stand there, and the
    forwards are what it needs none for."""

    name = 'past-help'

    def __init__(self, asked: Callable[[Tuple[Stmt, ...]], bool]):
        self._asked = asked

    def run(self, pc: BodyContext) -> None:
        pc.past_help = self._asked(pc.body)


class WrapLoads(Pass):
    """Issue a batch loop's first transfers one element ahead, and those of
    a loop whose trips are counted one trip ahead (`wrap.wrap_loads`).

    Behind everything that cleans the body up -- the transfers sit in the
    scopes the loaders open until ``flatten`` has removed them -- and ahead
    of the allocator and the barriers, which have to see where the moved
    transfer ended up.  `scratch` makes the builder the added statements are
    built with, `stages` is how many copies of a shared buffer a moved
    transfer may have, and `report` collects what moved and why the rest did
    not.

    `trip_reads` first makes transfers of what the trips of a counted loop
    read from global memory in place (`trips.trip_reads`), for the wrap to
    issue a trip ahead.  Not under the explicit vector, whose loads are
    vectors a slot does not hold.  `trip_shards`, where given, is what
    `trips.trip_shards` takes besides the body, which copies such reads into
    shared memory a shard a trip ahead of that.  `outputs` and `price` are
    what becomes of an accumulated output's read that asks to go ahead
    (`wrap.WRAP_OUTPUT`, `Options.wrap_outputs`).
    """

    name = 'wrap'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, distance: int = 1, stages: int = 1,
                 report: Optional[List[str]] = None, pipeline=memory_path,
                 early: bool = False, cover: int = 0,
                 pointer_stage: bool = False, trip_reads: bool = False,
                 trip_shards: Optional[dict] = None, carry: str = 'always',
                 outputs: str = 'never', price=None):
        self._scratch = scratch
        self._distance = distance
        self._stages = stages
        self._report = report
        self._pipeline = pipeline
        self._early = early
        self._cover = cover
        self._pointer_stage = pointer_stage
        self._trip_reads = trip_reads
        self._trip_shards = trip_shards
        self._carry = carry
        self._outputs = outputs
        self._price = price

    def run(self, pc: BodyContext) -> None:
        if self._trip_shards is not None and not pc.explicit_simd:
            pc.body = trip_shards(pc.body, self._scratch, report=self._report,
                                  **self._trip_shards)
        if self._trip_reads and not pc.explicit_simd:
            pc.body = trip_reads(pc.body, self._scratch, report=self._report)
        pc.body = wrap_loads(pc.body, self._scratch, distance=self._distance,
                             stages=self._stages, report=self._report,
                             pipeline=self._pipeline, early=self._early,
                             cover=self._cover,
                             explicit_simd=pc.explicit_simd,
                             pointer_stage=self._pointer_stage,
                             carry=self._carry, outputs=self._outputs,
                             price=self._price)


class Prefetch(Pass):
    """Hint the next element's pointers and data (`prefetch.prefetch_hints`).

    Right behind ``flatten``, which brings the transfers out of the scopes
    the loaders open, and ahead of everything else: the pointers bound for
    the next element and the guard around the hints go through the cleanup
    and, under the explicit vector, through ``if_convert`` like the rest of
    the body.  Ahead of the wrap, which moves what the hints only ask for.
    """

    name = 'prefetch'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, pointers: bool = False, data: bool = False,
                 level: str = 'l2', line_bytes: int = 128,
                 report: Optional[List[str]] = None, spread: int = 1,
                 surfaces: bool = False):
        self._scratch = scratch
        self._surfaces = surfaces
        self._pointers = pointers
        self._data = data
        self._level = level
        self._line_bytes = line_bytes
        self._report = report
        self._spread = spread

    def run(self, pc: BodyContext) -> None:
        # The lanes go round the spans under SPMD alone: under the explicit
        # vector one work-item is the multiplication, and its runs go out as
        # one gather already (`Lexic.prefetch_runs`).
        pc.body = prefetch_hints(pc.body, self._scratch,
                                 pointers=self._pointers, data=self._data,
                                 level=self._level,
                                 line_bytes=self._line_bytes,
                                 report=self._report,
                                 spread=(1 if pc.explicit_simd
                                         else self._spread),
                                 surfaces=(self._surfaces
                                           and not pc.explicit_simd))


class CarryTrips(Pass):
    """Keep in registers what the trips of a merged run hand each other
    through memory (`carry.carry_trips`).

    Behind everything that cleans the body up -- the load at the head of a
    trip and the store at its tail are transfers and nests the loaders and
    the stores open, which `flatten` brings out -- and behind the forward of
    memory, which takes away what a trip stores and loads back itself; ahead
    of the wrap, which would otherwise issue the next trip's load at the
    tail of this one.
    Not under the explicit vector, whose register images are vectors a slot
    does not hold.  `threads` is how many lanes a multiplication spans,
    `arena` the multiplication's own arena in shared memory, whose buffers a
    lane may keep to itself in registers, and `report` collects what was
    carried and why the rest was not.
    """

    name = 'carry'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, threads: int, arena: Optional[str] = None,
                 report: Optional[List[str]] = None):
        self._scratch = scratch
        self._threads = threads
        self._arena = arena
        self._report = report

    def run(self, pc: BodyContext) -> None:
        if pc.explicit_simd:
            return
        pc.body = carry_trips(pc.body, self._scratch, threads=self._threads,
                              arena=self._arena, report=self._report)


class Atomics(Pass):
    """Add an accumulation into global memory atomically where nothing
    reads the sum (`atomics.accumulate_atomically`).

    Behind the carry, which hands the trips of a merged run their
    accumulator in registers and leaves one load ahead of the loop and one
    store behind it -- the chain this asks about, and one it would not find
    with a load and a store on every trip in between, each read by the
    next.  Ahead of the wrap, which issues a load ahead of the iteration
    that reads it: a load this takes away is one the wrap need not move.
    Not under the explicit vector, whose registers are vectors a store of
    one element does not name.  `supported(value)` says whether the target
    adds such a value atomically; `threads`, `arena` and `report` are what
    the carry takes.
    """

    name = 'atomics'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, supported, threads: int, arena: Optional[str] = None,
                 report: Optional[List[str]] = None):
        self._supported = supported
        self._threads = threads
        self._arena = arena
        self._report = report

    def run(self, pc: BodyContext) -> None:
        if pc.explicit_simd:
            return
        pc.body = accumulate_atomically(pc.body, threads=self._threads,
                                        arena=self._arena,
                                        supported=self._supported,
                                        report=self._report)


class Forward(Pass):
    """Take a load from where its own lane's store took the value, and drop
    the stores nothing reads (`forward.forward_memory`).

    Behind the atomics, whose adds that take the bias alone leave the sum a
    copy of the terms, which this takes from the terms; and behind the wrap
    (`standard_pipeline`).  Under the explicit vector a load takes only the
    same vector, and never another lane's (`forward_memory` with `simd`).
    `scratch` makes the builder new statements are built with; `threads`,
    `arena` and `report` are what the carry takes; `exchange` how many lanes
    one exchange reaches, where a load of what one other lane stored is read
    from that lane's register.
    """

    name = 'forward'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, threads: int, arena: Optional[str] = None,
                 report: Optional[List[str]] = None, registers: bool = True,
                 exchange: Optional[int] = None,
                 fetches: Optional[bool] = None,
                 sub_group: Optional[int] = None,
                 unguard: bool = False):
        self._scratch = scratch
        self._threads = threads
        self._arena = arena
        self._report = report
        #: Whether loads of registers are taken too, or only loads of memory
        #: (`standard_pipeline`, ahead of the atomics).
        self._registers = registers
        #: Whether a load of memory is taken from what its lanes loaded
        #: before; None, as `registers` says (`forward_memory`).
        self._fetches = fetches
        #: How many lanes one exchange reaches, where a load of what another
        #: lane stored is read across the lanes (`forward_memory`).
        self._exchange = exchange
        #: The sub-group a SYCL kernel states, where a broadcast is known to
        #: read one lane of it (`demand.Demand`); None reads every lane.
        self._sub_group = sub_group
        #: Whether the flow these lanes give is also asked which stores into
        #: registers need no guard (`RegisterBlocks.unguard`,
        #: `Options.register_unguard`).
        self.unguard = unguard
        if not registers:
            self.name = 'forward-memory'

    @property
    def lanes(self) -> Tuple[int, Optional[str], Optional[int]]:
        """`(threads, arena, sub_group)`: what a flow of the body is run
        over, and what its broadcasts read (`RegisterBlocks.unguard`)."""
        return self._threads, self._arena, self._sub_group

    def enabled(self, pc: BodyContext) -> bool:
        return not pc.past_help

    def run(self, pc: BodyContext) -> None:
        pc.body = forward_memory(pc.body, self._scratch,
                                 threads=self._threads, arena=self._arena,
                                 registers=self._registers,
                                 fetches=self._fetches,
                                 exchange=self._exchange,
                                 simd=pc.explicit_simd,
                                 sub_group=self._sub_group,
                                 report=self._report)


class SinkNumbers(Pass):
    """Take a store of a number nothing reads to the end of its list
    (`sink.sink_numbers`).

    Behind the forward, which drops the stores nothing reads and takes the
    loads that read what a store wrote: what is left of a padding is what
    the body ends with.  `threads` and `arena` are what the forward takes.
    """

    name = 'sink'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, threads: int, arena: Optional[str] = None,
                 report: Optional[List[str]] = None):
        self._threads = threads
        self._arena = arena
        self._report = report

    def enabled(self, pc: BodyContext) -> bool:
        return not pc.past_help

    def run(self, pc: BodyContext) -> None:
        pc.body = sink_numbers(pc.body, threads=self._threads,
                               arena=self._arena, simd=pc.explicit_simd,
                               report=self._report)


class KeepOwn(Pass):
    """Keep a buffer of the multiplication's own arena that every lane reads
    only what it wrote itself in a register image of every lane's own
    (`carry.keep_own`).

    Behind the forward of memory and its cleanup, which leave of a buffer
    the loads that read another lane's store and what no register holds any
    more; ahead of the allocator, which then lays out the arena without it.
    Not under the explicit vector, whose register images are vectors a
    slot does not hold.  The arguments are those of `CarryTrips`, and
    `leaving` and `apart` those of `carry.keep_own`.
    """

    name = 'own'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, threads: int, arena: Optional[str] = None,
                 report: Optional[List[str]] = None, leaving: bool = False,
                 apart: bool = False):
        self._scratch = scratch
        self._threads = threads
        self._arena = arena
        self._report = report
        self._leaving = leaving
        self._apart = apart

    def enabled(self, pc: BodyContext) -> bool:
        return not pc.past_help

    def run(self, pc: BodyContext) -> None:
        if pc.explicit_simd:
            return
        pc.body = keep_own(pc.body, self._scratch, threads=self._threads,
                           arena=self._arena, report=self._report,
                           leaving=self._leaving, apart=self._apart)


class BranchArms(Pass):
    """Form what one arm of a selection alone needs under its condition,
    where that is dear (`arms.branch_arms`).

    Behind everything that merges computations or takes a load from where a
    lane stored it, the register images and their values among them: who
    reads what an arm is formed of is settled there.  Under the explicit
    vector a condition of the lanes' own is a mask, which has no branch.
    `report` collects what was branched.
    """

    name = 'arms'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, report: Optional[List[str]] = None):
        self._report = report

    def run(self, pc: BodyContext) -> None:
        pc.body = branch_arms(pc.body, report=self._report)


class ScaleSums(Pass):
    """Make a sum's numbers ones its instructions hold
    (`immediates.scale_sums`).

    Behind the blocks and their values, which bring the links of a sum
    together where a register image stood between them, and behind everything
    else that merges, moves or takes away a computation: what is counted is
    what the emitter writes.  `holds(datatype, number)` says which numbers an
    instruction holds (`Target.holds_number`), `scratch` makes the builder new
    statements are built with, and `report` collects what was scaled.
    """

    name = 'numbers'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, holds, report: Optional[List[str]] = None):
        self._scratch = scratch
        self._holds = holds
        self._report = report

    def run(self, pc: BodyContext) -> None:
        pc.body = scale_sums(pc.body, self._scratch, holds=self._holds,
                             report=self._report)


class ShardLoads(Pass):
    """Read the shards of the batch-constant operands that fit from the
    block's shared memory (`shards.shard_loads`).

    Behind everything that cleans the body up, so that the loads are the
    ones that remain and their indices are values; ahead of the wrap, which
    moves the transfers that are left, of the allocator, which places the
    buffers this adds, and of the barriers, which see the copies and the
    barrier behind them.  `spec` is what the pass takes besides the body
    (`shard_loads`), and `report` collects what of each operand is held.
    """

    name = 'shards'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, spec: dict,
                 report: Optional[List[str]] = None):
        self._scratch = scratch
        self._spec = dict(spec)
        self._report = report

    def run(self, pc: BodyContext) -> None:
        pc.body = shard_loads(pc.body, self._scratch, report=self._report,
                              **self._spec)


class KeepUnsharded(Pass):
    """Keep the body as it stands where `ShardLoads` takes it, in `kept`:
    what tells whoever placed it without shards whether it would hold any
    (`shards.holds_shards`), which ahead of this the body does not depend on.
    It stands in that pass's place and changes nothing.
    """

    name = 'unsharded'
    requires = ('flat',)
    preserves = ('flat',)

    def __init__(self, kept: List[Tuple[Stmt, ...]]):
        self._kept = kept

    def run(self, pc: BodyContext) -> None:
        self._kept.append(pc.body)


class GroupRows(Pass):
    """Read each multiplication's row of a group as the wave's, with what
    reads memory through it (`rows.group_rows`).

    Behind the wrap and its cleanup, whose copies of the bindings for the
    first group and the next read through the rows as well, and ahead of the
    allocator and the barriers, which the copies do not concern: they read
    global memory only.  `pick` spells the choice of a lane's own copy
    (`Lexic.pick`).
    """

    name = 'rows'
    requires = ('flat',)
    preserves = ('flat',)
    is_transform = True

    def __init__(self, scratch, pick):
        self._scratch = scratch
        self._pick = pick

    def run(self, pc: BodyContext) -> None:
        pc.body = group_rows(pc.body, self._scratch, self._pick)


def standard_pipeline(debug: str = '',
                      wrap: Optional[WrapLoads] = None,
                      place: Optional[PlaceBuffers] = None,
                      barriers: Optional[PlaceBarriers] = None,
                      move: Optional[MoveLoads] = None,
                      prefetch: Optional[Prefetch] = None,
                      shards: Union[ShardLoads, KeepUnsharded, None] = None,
                      rows: Optional[GroupRows] = None,
                      carry: Optional[CarryTrips] = None,
                      atomics: Optional[Atomics] = None,
                      forward: Optional[Forward] = None,
                      early_forward: Optional[Forward] = None,
                      own: Optional[KeepOwn] = None,
                      blocks: Optional[RegisterBlocks] = None,
                      numbers: Optional[ScaleSums] = None,
                      pin_crosslane: str = '',
                      explicit_simd: bool = False,
                      handed_on: Optional[List[Stmt]] = None,
                      picks: Optional[Callable] = None,
                      arms: Optional[BranchArms] = None,
                      check: str = 'off',
                      past_help: Optional[PastHelp] = None) -> PassManager:
    """The passes every body goes through, in their order.

    ``fold`` runs first: it turns expressions into constants and removes
    identity operations, which gives ``cse`` more equal keys to merge and
    ``licm`` fewer statements to consider.  Once is enough.  Hoisting could
    bring two constants into one scope for a second run to combine; on the
    corpus for four targets and on SeisSol at order 4 for two, such a run
    after ``licm`` changes none of 18,490 bodies, at 3 % of the pipeline's
    time.  It is told whether the body is lowered as an explicit vector,
    ``explicit_simd``: a value is as wide as its lanes there.

    ``if_convert`` runs only under the explicit vector, and there it is not an
    optimization.  A guard over a lane-varying condition is a mask in that
    model and there is no branch to lower it to, so the conversion is the
    only legal path rather than a trade of one shared brace for several.  It
    runs before ``fold``, so that the predicates it attaches take part in the
    same simplification as everything else.

    ``picks``, where asked for, runs right behind ``flatten``: a loop whose
    index picks what a trip does is written out (`picks.write_out_picks`).
    Ahead of ``if_convert``, which leaves a guard around a branch as it is.

    ``load_cse`` runs after ``cse`` and before ``licm``: it removes the loads
    that would otherwise be hoisting candidates, so ``licm`` sees fewer
    statements.  It wants ``cse`` at its fixed point in front of it, since a
    load is keyed on the *value* its address is, not on the expression that
    spells it.  A second run after ``cse2`` finds 32 more loads out of ~2900
    on ``local_flux`` at order 6, which does not pay for another sweep of the
    whole body, so it is not in the pipeline.  ``handed_on`` takes the loads
    its runs find one operation of the body to take over from another.

    ``move`` issues each transfer ahead of where its builder wrote it, up to
    `move_distance` transfers, and stops at what it may not cross and at a
    pointer binding.  It runs first.  Ahead of ``flatten``, since the scopes
    the instructions open are what it crosses: one statement each, where
    flattened they are hundreds -- on `chain_five` the pass takes 0.26 s in
    front of ``flatten`` and 0.6 s behind it.  And ahead of ``load_cse``: a
    copy the hardware carries out on its own publishes memory the per-thread
    model cannot see, so a read of shared memory behind it is not taken over
    from one in front of it -- which, where the copy comes to stand between
    two products that read one window, is what keeps the first product's
    operands from staying live through the second: on `chain_five`, 504
    values per thread.

    `schedule.hoist_issues` and `schedule.sink_waits` are deliberately *not*
    here.  Both are correct, and behind ``move`` they find almost nothing: on
    the corpus for five targets they change 21 of 505 outputs, all but three
    in where a comment stands, and those three by a statement.  ``move``
    leaves each issue right behind what stopped it -- the binding it reads,
    the transfer before it -- and the wait where the builder wrote the
    transfer, in front of the first read.

    That is worth knowing rather than working around.  The distance that is
    missing is not reachable by any local swap: more than half the transfers
    have five statements or fewer of cover, and getting more means moving an
    issue across the loop back edge, which is a different transformation with
    a distance parameter and a prologue -- `wrap`, where it is asked for,
    which goes behind everything that cleans the body up: the transfers sit
    in the anonymous scopes the loaders open until ``flatten`` has removed
    them.

    ``cap``, where ``move`` asks for one, runs behind the carry and the
    forward of memory: there the statements of an instruction stand on their
    own, and a transfer issued further ahead of its first read than its
    cover needs goes back down among them (`move.cap_cover`).  What it counts
    as cover is what the emitter will emit, and a result a lane stores and
    loads back is none of it once the forward has taken the round trip away.
    Right behind ``flatten`` it would count every such round trip, and the
    operations of a list hand their results through memory: there is one
    behind every operation.

    ``past_help``, where asked for, runs right behind ``move``: where the
    kernel is refused for what its body holds by then, the forwards, ``sink``
    and ``own`` are left out (`PastHelp`).

    ``prefetch``, where asked for, runs right behind ``flatten``: the hints
    for the next element are statements of the body like any other, and go
    through the cleanup with it (`Prefetch`).

    ``early_forward``, where asked for, runs behind the cleanup as well: a
    load of memory that reads what its own lane stored is read from the
    registers the store took it from (`Forward` without registers).  Ahead
    of the carry, which then finds what a trip hands the next one and not
    the round trips the trip makes itself -- a result stored and staged back
    by the next operation stands between the load at the head of a trip and
    the store at its tail; of the atomics, which see a result handed to the
    accumulation behind it as the chain it is; and of ``cap`` and the wrap,
    which count the work ahead of a transfer's first read.

    ``carry``, where asked for, runs behind the forward of memory: what the
    trips of a merged run hand each other through memory goes into registers
    where it may (`CarryTrips`), and a ``dce`` takes the address arithmetic
    of the stores it took out.  Ahead of ``shards`` and the wrap, which see
    the load it moved ahead of the loop as a load of the body like any other.

    ``atomics``, where asked for, runs behind the carry: the accumulator a
    merged run's trips hand each other in registers is then one load ahead
    of the loop and one store behind it, the chain it asks about
    (`Atomics`).  Ahead of the wrap, which has a load less to move for every
    bias it takes away.

    ``shards``, where asked for, runs behind the cleanup: it moves the loads
    of the batch-constant operands that remain to shared memory, as much of
    them as the budget it is handed admits (`ShardLoads`), or only keeps the
    body it would ask (`KeepUnsharded`).

    ``forward``, where asked for, runs behind the wrap and its cleanup: a
    load that reads what its own lane stored reads it where the store took
    it, and a store nothing reads goes (`Forward`).  Behind the wrap,
    because the wrap places a transfer by the work it counts ahead of the
    first read (`issue_cover`), and the register copies this takes away are
    work the compiler would not have left either: taken away first, they
    would move the transfer further ahead than its latency asks for, and its
    registers with it.  The loads it takes away read what the iteration
    stored, which no wrap moves.

    ``own``, where asked for, runs behind the forward and the promises: a
    buffer of the multiplication's own arena that every lane reads only what
    it wrote itself goes into registers (`KeepOwn`), and a ``dce`` takes
    the address arithmetic of its accesses.  What it finds is what the
    forward left: no load it took away, and no store nothing reads.

    ``rows``, where asked for, runs behind the wrap and its cleanup: the
    copies of the bindings for the first group and the next are there to be
    given a copy per multiplication as well (`GroupRows`).  Each copy holds
    its multiplication's place as a constant, zero for the first, so a
    ``fold`` follows -- and a ``dce`` for the lane's element that no binding
    reads any more.

    ``blocks``, where the body asks for it (`BodyContext.register_blocks`),
    runs behind all of these and ahead of the allocator: the loops a register
    image is addressed through are written out, and an image every access of
    which then lands inside one block is replaced by its blocks
    (`blocks.RegisterBlocks`).  Behind them, because they make the accesses
    an image ends up with: the carry and ``own`` give buffers registers of
    their own, the forward takes loads away and the stores nothing reads
    with them, and the wrap and ``rows`` copy statements.  The split asks of
    every access to an image whether it lands inside one block, and an
    access a later pass added would not have been asked.  Ahead of the
    allocator and the barriers, because a written-out loop is its copies,
    and which statement touches shared memory where is what those two
    decide from -- and of the scheduler, which counts in the final order.  A
    ``dce`` follows for the arithmetic only the old offsets read; the
    copies' own is folded where they are written out, and nothing else is
    (`blocks._fold_offsets` says why not ``fold``).

    ``values``, where the body asks for it (`BodyContext.register_values`),
    runs right behind the blocks: each becomes what it holds, a value a
    store defines and a load reads (`values.block_values`).  It needs the
    blocks as the split leaves them -- every access at an offset that is
    known, nothing else touching them -- and nothing behind it may add an
    access to one.  A ``dce`` follows for the zeros and the parts nothing
    reads, and for what was stored where nothing read it.

    ``remat``, where the body asks for it (`BodyContext.register_spill`),
    runs behind the values, which make the columns what it decides over,
    and last of everything that adds or moves a value: where more is live
    than the register budget, a value that is a load of memory nothing
    writes is loaded again before its next read, where that pays
    (`budget.rematerialize`) -- and where nothing but constants would be,
    the body goes on as it came to the blocks, its images whole
    (`RegisterBlocks.remat`).  Ahead of the allocator and the barriers,
    which the loads it adds read nothing of, and of the scheduler.

    ``arms``, where asked for, runs behind all of these: what one arm of a
    selection alone needs is formed under its condition (`BranchArms`).
    Ahead of the barriers and the scheduler: it moves statements, though none
    that touches more than a lane's registers.

    ``numbers``, where asked for, runs behind them: a sum whose
    numbers the instruction does not hold is formed with integers and one
    factor (`ScaleSums`).  Ahead of the allocator, the barriers and the
    scheduler, which it does not concern: it touches no memory and moves no
    statement.

    ``schedule_async`` runs last on purpose: the wait counts depend on the
    final issue order, so anything that may still move statements has to have
    happened already.

    ``pin-crosslane``, where asked for, is the one pass behind it, and moves
    nothing: it hands what comes of a cross-lane read through an asm ahead
    of the lane guard it enters (`values.pin_crosslane_sources`).  It
    takes the guards as they come out, whatever put them there, so a pass
    that adds one has to run ahead of it.  ``pinned`` is delivered like
    ``scheduled``, and ``check-pins`` refuses a body with a value left out.
    """
    pm = PassManager(debug=debug, verify=check, delivers=(
        ('scheduled', 'pinned') if pin_crosslane else ('scheduled',)))
    folded = partial(fold, vector=explicit_simd)
    loads = partial(load_cse, handed_on=handed_on)
    if move is not None:
        pm.add(move)
    if past_help is not None:
        pm.add(past_help)
    pm.add(Rewrite('flatten', flatten_scopes, provides=('flat',)))
    if picks is not None:
        pm.add(Rewrite('picks', picks, preserves=('flat',)))
    if prefetch is not None:
        pm.add(prefetch)
    pm.add(Rewrite('if_convert',
                   lambda body: if_convert(body, sink_into_loops=True),
                   preserves=('flat',),
                   when=lambda pc: pc.explicit_simd or pc.convert_guards))
    for name, fn in (('converge', converge_crosslane), ('fold', folded),
                     ('cse', cse)):
        pm.add(Rewrite(name, fn, preserves=('flat',)))
    for name, fn in (('loads', loads), ('licm', licm), ('cse2', cse),
                     ('dce', dce)):
        pm.add(Rewrite(name, fn, preserves=('flat',)))
    if early_forward is not None:
        pm.add(early_forward)
        for name, fn in (('forward-memory-fold', folded),
                         ('forward-memory-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',)))
    if carry is not None:
        pm.add(carry)
        pm.add(Rewrite('carry-dce', dce, preserves=('flat',)))
    if move is not None and move.cover > 0:
        pm.add(Rewrite('cap', move.cap, requires=('flat',),
                       preserves=('flat',)))
    if atomics is not None:
        pm.add(atomics)
        for name, fn in (('atomics-fold', folded), ('atomics-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',)))
    if shards is not None:
        pm.add(shards)
    if wrap is not None:
        pm.add(wrap)
        # What the moved transfers read is computed again for the elements
        # they are for, and what of it does not depend on the element is
        # the same computation twice: hoisted, merged, and the originals
        # nobody reads any more gone.
        for name, fn in (('wrap-licm', licm), ('wrap-cse', cse),
                         ('wrap-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',)))
    if forward is not None:
        pm.add(forward)
        # A load taken from a register can make two computations one: the
        # same register read twice, where two loads were.
        for name, fn in (('forward-fold', folded), ('forward-loads', loads),
                         ('forward-cse', cse), ('forward-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',)))
        pm.add(SinkNumbers(forward._threads, forward._arena,
                           report=forward._report))
    # What the producers promised was said for the forward pass; behind it,
    # it only keeps the lane conditions it stands under alive.
    pm.add(Rewrite('promises', drop_promises, preserves=('flat',)))
    if own is not None:
        pm.add(own)
        pm.add(Rewrite('own-dce', dce, preserves=('flat',)))
    if rows is not None:
        pm.add(rows)
        for name, fn in (('rows-fold', folded), ('rows-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',)))
    if blocks is not None:
        for name, fn in (('blocks-unroll', blocks.unroll),
                         ('blocks-split', blocks.split),
                         ('blocks-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',),
                           when=lambda pc: pc.register_blocks))
        for name, fn in (('values-unguard', blocks.unguard),
                         ('values', blocks.as_values), ('values-dce', dce)):
            pm.add(Rewrite(name, fn, preserves=('flat',),
                           when=lambda pc: pc.register_values))
        pm.add(Rewrite('remat', blocks.remat, preserves=('flat',),
                       when=lambda pc: pc.register_spill in ('remat',
                                                             'shared')))
    if arms is not None:
        pm.add(arms)
    if numbers is not None:
        pm.add(numbers)
    if place is not None:
        pm.add(place)
    if barriers is not None:
        pm.add(barriers)
    pm.add(ScheduleAsync())
    if pin_crosslane:
        # Last: nothing behind it moves a statement, and what it adds reads a
        # value without adding a use any pass would need to know of.
        pm.add(PinCrosslane(pin_crosslane))
        pm.add(CheckPins())
    return pm


def optimize(body: Tuple[Stmt, ...], *, explicit_simd: bool = False,
             convert_guards: bool = False, register_blocks: bool = False,
             register_values: bool = False, register_spill: str = 'off',
             register_budget=None,
             folded_crosslane: bool = False,
             predicated_values: bool = True,
             pin_crosslane: str = '',
             scratch=None, unroll_fence: int = 0,
             debug: str = '', diagnostics: Optional[List[str]] = None,
             move: Optional[MoveLoads] = None,
             wrap: Optional[WrapLoads] = None,
             place: Optional[PlaceBuffers] = None,
             barriers: Optional[PlaceBarriers] = None,
             prefetch: Optional[Prefetch] = None,
             shards: Union[ShardLoads, KeepUnsharded, None] = None,
             rows: Optional[GroupRows] = None,
             carry: Optional[CarryTrips] = None,
             atomics: Optional[Atomics] = None,
             forward: Optional[Forward] = None,
             early_forward: Optional[Forward] = None,
             own: Optional[KeepOwn] = None,
             arms: Optional[BranchArms] = None,
             numbers: Optional[ScaleSums] = None,
             handed_on: Optional[List[Stmt]] = None,
             picks: Optional[Callable] = None,
             where: str = '', lanes: Optional[int] = None,
             check: str = 'off',
             past_help: Optional[PastHelp] = None) -> Tuple[Stmt, ...]:
    """`body` through the standard pipeline (`standard_pipeline`).

    ``diagnostics`` collects what the scheduler could not determine;
    ``move`` adds the transfers issued ahead within their list, ``wrap`` the
    ones moved across the back edge, ``rows`` a copy per multiplication of
    what a row of a group reads, ``place`` the placement of shared memory and
    ``barriers`` the barriers behind all of them; ``carry`` keeps in
    registers what the trips of a merged run hand each other through memory,
    ``atomics`` adds an accumulation atomically where nothing reads the
    sum, and ``forward`` takes a load from where its own lane's store took
    the value -- ``early_forward`` a load of memory, ahead of the atomics
    and of the cover's count; ``own`` keeps a buffer every lane reads only
    what it wrote itself in registers; ``arms`` forms what one arm of a
    selection alone needs under its condition; ``numbers`` makes a sum's
    numbers ones the instruction holds;
    ``convert_guards`` lowers a lane guard to selects under SPMD as well
    (`Options.convert_lane_guards`);
    ``register_blocks`` declares a register image as blocks
    (`Options.register_blocks`), which takes ``scratch``, the builder of the
    statements it adds (`IRBuilder.scratch`), and writes a fence of the mask
    ``unroll_fence`` between written-out trips under the explicit vector
    (`Options.esimd_unroll_fence`); ``register_values`` takes the blocks to
    values, and implies them (`Options.register_values`); ``register_spill``
    says what is done where more is live than ``register_budget`` holds
    (`budget.Budget`), and implies the values (`Options.register_spill`),
    counted as `pressure` counts them, a cross-lane read an operand where
    ``folded_crosslane``; ``predicated_values`` False keeps a block an
    access under a predicate reaches as it is rather than a select
    (`RegisterBlocks.select_predicated`); ``pin_crosslane`` says where what
    comes of a cross-lane read is pinned that enters a lane guard -- ahead of
    the guard, `use`, or behind its definition -- or '' for nowhere
    (`values.pin_crosslane_sources`); the lanes of ``forward`` are what the
    stores into registers no read needs guarded are found over
    (`RegisterBlocks.unguard`);
    ``handed_on`` takes the loads one operation of the body takes over from
    another (`load_cse`); ``picks`` writes out the loops whose index picks
    what a trip does (`Options.write_out_picks`); ``past_help`` asks whether
    the kernel is refused already (`PastHelp`);
    ``where`` names what built the body in the findings `debug` reports.
    ``check`` is where a finding is an error (`Options.ir_verify`), and
    ``lanes`` how many lanes a multiplication has, for the verifier.
    """
    if register_spill != 'off' and register_budget is None:
        register_spill = 'off'
    if (register_blocks or register_values
            or register_spill != 'off') and scratch is None:
        raise IRError('register blocks add statements, and no builder for '
                      'them was given (`scratch`)')
    pc = BodyContext(body, explicit_simd=explicit_simd,
                     convert_guards=convert_guards,
                     register_blocks=register_blocks,
                     register_values=register_values,
                     register_spill=register_spill, where=where, lanes=lanes)
    blocks = (RegisterBlocks(scratch, explicit_simd=explicit_simd,
                             fence=unroll_fence,
                             values=pc.register_values,
                             budget=register_budget,
                             folded_crosslane=folded_crosslane,
                             select_predicated=predicated_values,
                             pin_crosslane=pin_crosslane,
                             lanes=forward.lanes if forward is not None
                             else None,
                             unguard=forward is not None and forward.unguard)
              if scratch is not None else None)
    standard_pipeline(debug, wrap, place, barriers, move, prefetch,
                      shards, rows, carry, atomics, forward,
                      early_forward, own, blocks, numbers,
                      pin_crosslane, explicit_simd, handed_on, picks,
                      arms, check, past_help).run(pc)
    if diagnostics is not None:
        diagnostics.extend(pc.diagnostics)
    return pc.body

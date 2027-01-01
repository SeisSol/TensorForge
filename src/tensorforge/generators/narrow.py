# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A second kernel on fewer lanes, for large batches
(`Options.lanes_dispatch`).

A per-element kernel spreads an element's rows over lanes, 32 of them on
NVIDIA where the rows fill as many: a warp then computes one element.  What it
issues once for all of its lanes -- the read of a number that every row is
multiplied by, a shuffle between lanes, a barrier -- serves that one element,
and rows that do not fill the last round of lanes leave some of them idle.  On
eight lanes a warp computes four elements side by side.  Each of those
instructions serves four, and at most seven lanes of eight are idle.  On GB200
SeisSol's projection of the traces onto a dynamic rupture face then issues
4,434 instead of 6,422 warp instructions an element at order 6, and at order 5
the elastic predictor 1,968 instead of 3,593 and the plasticity 1,940 instead
of 3,381.  In return an element's chain is as much longer as there are more
rounds of lanes.

So the wide mapping is the shorter launch as long as the device holds the
whole batch at once, and the narrow one is from the second round on, where
only the work of an element counts.  The kernel is built twice, and the
launcher hands the batches past one round of the wide one, as many elements as
the runtime says the device holds of it, to the narrow one (`ROUNDS`).

Whether the narrow kernel gains is a question of what binds.  Where the device
waits for its memory, the instructions are free; and four elements a warp hold
up to four times the registers, which may not be there.  `cost` prices a build
by three counts it knows without a compiler: the warp instructions of an
element, the bytes an element reads and writes, and the global accesses of a
warp times the elements they serve -- each element's data is in cache lines
of its own.  The rates (`RATES`) are a fit to 1,200 builds of SeisSol's nodal
branch on GB200, elastic and acoustic kernels of orders 2 to 8 on 32, 16 and 8
lanes, by the wall clock at 65536 and 262144 elements (Horizon 156711,
156731).  They miss a build by 0.2 in the logarithm, and rates fitted to the
elastic kernels alone rank the acoustic ones as well as their own do.

The narrow kernel gets every batch past that round where the instructions are
at least 0.55 of the wide one's cost (`ISSUE`), it costs at most 0.85 of it
(`MARGIN`), its registers do not outgrow the file by much (`NEED`) and an SM
holds blocks enough of it (`BLOCKS`).  Of GB200's 338 per-element kernels of
those two jobs these are 81.  They take 0.58 of the time at 65536 and 262144
elements, geometric mean, and none of them longer.  Up to one round of the
wide kernel they take 1.20 times as long, which is why the launcher leaves
those batches to it.  What it takes past them with both, over the wide kernel
alone (Horizon 156794), by the batch in rounds of that one:

    rounds   1-1.5   1.5-2    2-3    3-4    4-8   8-16  16-64   more
    time      0.87    0.79   0.83   0.75   0.71   0.63   0.58   0.53

A launch whose data come from memory is another matter.  Each read takes
longer, and what the wide kernel then lacks is elements that wait side by
side: of a kernel that issues little an SM holds as many elements as its
blocks do, and those of the narrow one are up to four times as many.  So where
the instructions are but 0.40 of the cost (0.30 on GH200, `FAR_ISSUE`), or the
narrow kernel costs up to as much as the wide one, it gets the launches that
move more than half of what the cache holds (`least`): a smaller one may find
its data in the cache, and then it would take longer.  Of those kernels, 82 of
the grid, the narrow one over the wide one, by the bytes a launch moves past
its first round, with the data of every launch in memory (Horizon 156920) and
with those of the launch before still in the cache as far as they fit (Horizon
156711, 156731):

    MB        up to 16   16-32   32-63   63-126   more
    memory      0.92      0.92    0.90     0.87   0.86
    cache       1.04      1.08    1.03     0.91   0.84

GH200 has rates of its own, from 313 kernels of orders 2 to 8 on their own
lanes and on eight, with the data of every launch in memory (Vista 1270817).
A warp's reads cost no more there than their bytes, and its stores ten times
what an access does on GB200: the narrow kernels of SeisSol's changes of
basis, whose instructions are few beside the four elements they write at once,
take up to twice as long.  The rule takes 76 of the 313, 21 of them from the
first round on.  At 65536 elements and more those take 0.79 of the time, one
of them 1.24 times as long, five 1.05 to 1.11 times and the rest 1.03 at most;
all 313, those left to one kernel among them:

    elements    4096   8192  16384  32768  65536  131072  262144
    rule        0.98   0.97   0.97   0.96   0.95    0.94    0.94
    best        0.96   0.94   0.94   0.93   0.92    0.91    0.91

What the compiler spills for a narrow kernel no estimate says, and one that
spills takes up to 2.7 times as long as the wide one.  The runtime says it, at
the first launch, and the launcher then leaves that kernel out (`SPILL`).  Of
162 units with a narrow kernel, SeisSol's master and its nodal branch, those
on GH200 take 0.91 of the wide kernels' time at 4096 elements, 0.82 at 16384,
0.80 at 65536 and 0.79 at 131072.  With all of the narrow kernels launched,
and a second function for each of them (`SECOND`), it is 0.90, 0.87, 0.83 and
0.81, and with the fastest function for each batch 0.88, 0.80, 0.77 and 0.75
(Vista 1273343).

The operators: the host stores each in one order, the one the wide kernel
offers it (`layout_offerings`), and a kernel on fewer lanes reads another --
interleaved by its lanes, say.  Stored plain, as both can read them, single
narrow kernels took 1.35 times as long (Horizon 156733).  So the narrow kernel
reads tables of its own, which the generated file defines from the numbers of
the description (`Generator._settle_own_operands`), and what the wide kernel
is and reads does not change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, TypeVar

#: The lanes an element takes in the narrow kernel.  With sixteen to choose
#: as well, and a third build, all kernels would be at 0.877 instead of 0.879.
LANES = 8

#: What an element costs at a large batch on the whole device, in nanoseconds,
#: by architecture, by prefix, and by the bytes of a number: a warp
#: instruction, 1000 bytes of the element's own tensors read or written, and a
#: global read and a global store of a warp for every element it serves
#: (`cost`).  Where an architecture has none, nothing was measured, and no
#: narrow kernel is built.  With rates of their own the stores alone would
#: carry the accesses of GB200, too (0.0030 and 0.0038): the fit is as much
#: better as on GH200, and what the rule then takes is not.
RATES: Dict[str, Dict[int, Tuple[float, float, float, float]]] = {
    'sm_90': {4: (0.000672, 0.229, 0.0, 0.00713),
              8: (0.000995, 0.237, 0.0, 0.0047)},
    'sm_100': {4: (0.000663, 0.117, 0.000534, 0.000534),
               8: (0.00118, 0.0962, 0.000575, 0.000575)}}

#: The bytes the L2 cache of a device holds, by architecture, by prefix
#: (NVIDIA's tuning guides for Hopper and Blackwell).
CACHE = {'sm_90': 50e6, 'sm_100': 126e6}

#: The least share of the instructions in what the wide kernel costs for which
#: the narrow one gets every batch past a round: below it the memory binds.
#: With the 13 kernels between 0.5 and this that the rest of the rule takes,
#: the launcher took 1.03 to 1.12 of the time from 4096 to 32768 elements, up
#: to 1.49 for one of them, 0.93 at 65536 and 0.80 at 262144 (Horizon 156794).
ISSUE = 0.55

#: The registers a thread of the wide kernel needs at most, by the estimate
#: (`abstract_instruction.registers_needed`), for the narrow one to be built.
#: A narrow kernel needs 1.4 times as many in the median, and beside the 40
#: wide ones past this at least 323, which is more than `NEED`.
WIDE_NEED = 230

#: What the narrow kernel costs at most, over the wide one's cost.
MARGIN = 0.85

#: The share of the instructions from which on a narrow kernel is built for
#: the launches whose data the cache does not hold (`least`), by architecture,
#: by prefix.  On GB200 those from 0.30 to 0.40, ten more, take as long as
#: before in the mean, up to 1.24 times, and without those up to 0.50, which
#: are 37, all kernels of the grid would be at 0.86 instead of 0.85 there
#: (Horizon 156920).  On GH200 the thirty from 0.30 to 0.40 take 0.93 of the
#: time, and the nine from 0.20 to 0.30 as long as before (Vista 1270817).
FAR_ISSUE = {'sm_90': 0.30, 'sm_100': 0.40}

#: What a narrow kernel may cost for those launches, over the wide one's cost,
#: without a look at its registers, and those it may need where it costs more,
#: up to as much as the wide one: the model does not see the elements that
#: wait side by side, and 27 such kernels take 0.82 of the time, but one that
#: needs 227 spills and takes 1.8 times as long (Horizon 156920).
FAR_MARGIN = 0.90
FAR_NEED = 220

#: The registers a thread of the narrow kernel needs at most, by the same
#: estimate.  A thread has 255, and the estimate is high for these bodies.
#: With three kernels that need 323 to 355 the launcher took 1.13 to 1.25 of
#: the time from 4096 to 10240 elements and still 0.95 at 262144; far past it
#: the narrow kernels took up to 2.9 times as long as the wide ones, for all
#: the instructions they save.
NEED = 310

#: The blocks an SM holds of the narrow kernel at least, by its threads and
#: its shared memory (`Generator._resident_blocks`).
BLOCKS = 6

#: The rounds of the wide kernel the launcher keeps for it.
ROUNDS = 1

#: The local memory the narrow kernel may take on top of the wide one's, in
#: bytes a thread, for the launcher to hand it any batch: what the compiler
#: spilled for it, which no estimate says and the runtime does, at the first
#: launch.  The narrow kernels of 162 units on GH200 over the wide ones, by
#: that memory, geometric means with the data of every launch in memory
#: (Vista 1273343):
#:
#:     bytes      kernels    4096  16384  65536  131072 elements
#:     none           124    0.91   0.79   0.77    0.75
#:     1 to 48         15    0.80   0.79   0.82    0.80
#:     to 128           7    0.88   0.93   0.94    0.93
#:     more            16    1.02   1.49   1.49    1.48
#:
#: Of the seven one takes 1.46 times as long, with 64 bytes: SeisSol's flux
#: over the faces of an element at order 6 in F32, its matrices premultiplied.
SPILL = 48

#: The architectures, by prefix, on which the narrow kernel has a second
#: function of its own for large batches (`Options.ceiling_dispatch`) and the
#: wide one beside it none, whose batches would be the narrow one's: GB200,
#: on which the rule was fitted that way.  On GH200 the wide one keeps its own
#: and the narrow one has none.  Told to get by with fewer registers, ptxas
#: moves loads down to where their numbers are used, and one element then
#: waits for the memory several times in turn: over the first function of 70
#: narrow kernels their second one took 1.06 of the time at 16384 elements, up
#: to 1.7, and 0.98 from 65536 on, up to 2.3 (Vista 1273343).
SECOND = ('sm_100',)


@dataclass(frozen=True)
class Cost:
    """What an element costs a build at a large batch, in nanoseconds on the
    whole device: its instructions, its bytes and its global accesses."""

    issue: float
    stream: float
    accesses: float

    @property
    def total(self) -> float:
        return self.issue + self.stream + self.accesses


_T = TypeVar('_T')


def _by_model(table: Dict[str, _T], context) -> Optional[_T]:
    """What `table`, keyed by the prefix of an architecture, has for
    `context`'s."""
    model = str(context.target.hw.model)
    return next((entry for prefix, entry in table.items()
                 if model.startswith(prefix)), None)


def rates(context) -> Optional[Tuple[float, float, float, float]]:
    """The rates of `context`'s architecture and element type (`RATES`), or
    None where nothing was measured."""
    return (_by_model(RATES, context) or {}).get(context.fp_type.size())


def second(context) -> bool:
    """Whether the narrow kernel is the one of the two that has a second
    function for large batches (`SECOND`)."""
    return str(context.target.hw.model).startswith(SECOND)


def cost(gen, stream: Optional[float] = None) -> Optional[Cost]:
    """What an element costs the build `gen`, written, at a large batch; None
    where it has no rates or did not count its instructions.  `stream`, where
    it is known, the share of the bytes, which is the same on any lanes."""
    from tensorforge.analysis import pipeline
    known, mix = rates(gen._context), gen._metrics.issue_mix
    if known is None or not mix:
        return None
    hw, lanes = gen._context.target.hw, gen._num_threads
    issued = pipeline.instructions_per_element(mix, hw, lanes)
    served = max(1, hw.vec_unit_length // lanes)
    instruction, kilobyte, read, store = known
    if stream is None:
        stream = kilobyte / 1000 * pipeline.stream_bytes(
            gen._given, gen._context.fp_type)
    return Cost(issue=instruction * sum(issued.values()), stream=stream,
                accesses=served * (read * issued.get('global.load', 0)
                                   + store * issued.get('global.store', 0)))


def _need(gen) -> float:
    """The registers a thread of the build `gen` is expected to need."""
    from tensorforge.backend.instructions.abstract_instruction import (
        registers_needed)
    return max(registers_needed(gen._context, section.body, gen._num_threads)
               for section in gen._sections)


def no_use(gen, wide: Cost) -> Optional[str]:
    """Why a narrow build beside `gen`, the wide kernel, which costs `wide`,
    is not worth its time, or None where it may be: the memory binds the
    kernel (`ISSUE`), or no such build is taken.  That is one that needs far
    more registers than there are (`WIDE_NEED`), and one of a kernel whose
    shared memory leaves an SM fewer blocks than its threads: four elements a
    warp take up to four times of it, and of 28 such kernels 27 were left
    with five narrow blocks or fewer."""
    if wide.issue < _by_model(FAR_ISSUE, gen._context) * wide.total:
        return 'the memory binds it'
    need = _need(gen)
    if need > WIDE_NEED:
        return f'{need:.0f} registers a thread'
    hw = gen._context.target.hw
    threads = gen._num_threads * gen._launch.mults_per_block
    blocks = gen._resident_blocks()
    if blocks < min(hw.max_block_per_sm, hw.max_threads_per_sm // threads):
        return f'{blocks} blocks an SM'
    return None


def refusal(gen, wide: Cost) -> Optional[str]:
    """Why the narrow build `gen` does not get the large batches of a kernel
    that costs `wide`, or None where it does.  One that was cut short is not
    the kernel that it would be, and needs more than `NEED` in full
    (`Context.cut_short`)."""
    if gen._context.cut_short:
        return f'over {NEED} registers a thread'
    need, own = _need(gen), cost(gen, wide.stream)
    if own is None or own.total > wide.total:
        return 'the cost'
    if need > (NEED if own.total <= FAR_MARGIN * wide.total else FAR_NEED):
        return f'{need:.0f} registers a thread'
    return None


def least(gen, wide: Cost) -> int:
    """The elements a launch has to have more of, besides the round it leaves
    the wide kernel (`ROUNDS`), for the narrow build `gen` to gain on the
    kernel that costs `wide`: none where the instructions bind that one and
    an SM holds blocks enough of this one, and everywhere else as many as fill
    half of the cache with what they read and write.  What a launch reads was
    written by one before it, which moved about as much; past the half the
    cache does not hold both."""
    from tensorforge.analysis import pipeline
    if (wide.issue >= ISSUE * wide.total and gen._resident_blocks() >= BLOCKS
            and cost(gen, wide.stream).total <= MARGIN * wide.total):
        return 0
    return math.ceil(_by_model(CACHE, gen._context) / 2 / max(
        1, pipeline.stream_bytes(gen._given, gen._context.fp_type)))

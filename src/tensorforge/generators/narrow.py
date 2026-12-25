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

The narrow kernel is built where the instructions are at least 0.55 of the
wide one's cost (`ISSUE`) and the wide one leaves it registers and shared
memory (`no_use`).  It is taken where it costs at most 0.85 of the wide one
(`MARGIN`), its registers do not outgrow the file by much (`NEED`) and an SM
holds blocks enough (`BLOCKS`).  Of the 338 per-element kernels of those two
jobs 124 are built twice and 81 get the narrow kernel.  These take 0.58 of the
time at 65536 and 262144 elements, geometric mean, and none of them longer;
all 338 are at 0.88, where the better of the two for each would be 0.82.  Up
to one round of the wide kernel they take 1.20 times as long, which is why the
launcher leaves those batches to it.  What it takes past them with both, over
the wide kernel alone (Horizon 156794), by the batch in rounds of that one:

    rounds   1-1.5   1.5-2    2-3    3-4    4-8   8-16  16-64   more
    time      0.87    0.79   0.83   0.75   0.71   0.63   0.58   0.53

The operators: the host stores each in one order, the one the wide kernel
offers it (`layout_offerings`), and a kernel on fewer lanes reads another --
interleaved by its lanes, say.  Stored plain, as both can read them, single
narrow kernels took 1.35 times as long (Horizon 156733).  So the narrow kernel
reads tables of its own, which the generated file defines from the numbers of
the description (`Generator._settle_own_operands`), and what the wide kernel
is and reads does not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

#: The lanes an element takes in the narrow kernel.  With sixteen to choose
#: as well, and a third build, all kernels would be at 0.877 instead of 0.879.
LANES = 8

#: What an element costs at a large batch on the whole device, in nanoseconds,
#: by architecture, by prefix, and by the bytes of a number: a warp
#: instruction, 1000 bytes of the element's own tensors read or written, and a
#: global access of a warp for every element it serves (`cost`).  Where an
#: architecture has none, nothing was measured, and no narrow kernel is built.
RATES = {'sm_100': {4: (0.000663, 0.117, 0.000534),
                    8: (0.00118, 0.0962, 0.000575)}}

#: The least share of the instructions in what the wide kernel costs for which
#: the narrow one is built at all: below it the memory binds.  With the 13
#: kernels between 0.5 and this that the rest of the rule takes, the launcher
#: took 1.03 to 1.12 of the time from 4096 to 32768 elements, up to 1.49 for
#: one of them, 0.93 at 65536 and 0.80 at 262144 (Horizon 156794).
ISSUE = 0.55

#: The registers a thread of the wide kernel needs at most, by the estimate
#: (`abstract_instruction.registers_needed`), for the narrow one to be built.
#: A narrow kernel needs 1.4 times as many in the median, and beside the 40
#: wide ones past this at least 323, which is more than `NEED`.
WIDE_NEED = 230

#: What the narrow kernel costs at most, over the wide one's cost.
MARGIN = 0.85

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


def rates(context) -> Optional[Tuple[float, float, float]]:
    """The rates of `context`'s architecture and element type (`RATES`), or
    None where nothing was measured."""
    for prefix, by_size in RATES.items():
        if str(context.target.hw.model).startswith(prefix):
            return by_size.get(context.fp_type.size())
    return None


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
    accesses = sum(issued.get(category, 0)
                   for category in ('global.load', 'global.store'))
    instruction, kilobyte, access = known
    if stream is None:
        stream = kilobyte / 1000 * pipeline.stream_bytes(
            gen._given, gen._context.fp_type)
    return Cost(issue=instruction * sum(issued.values()), stream=stream,
                accesses=access * accesses * served)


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
    if wide.issue < ISSUE * wide.total:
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
    that costs `wide`, or None where it does."""
    need = _need(gen)
    if need > NEED:
        return f'{need:.0f} registers a thread'
    blocks = gen._resident_blocks()
    if blocks < BLOCKS:
        return f'{blocks} blocks an SM'
    own = cost(gen, wide.stream)
    if own is None or own.total > MARGIN * wide.total:
        return 'the cost'
    return None

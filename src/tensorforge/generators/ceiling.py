# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel's second function, whose threads hold fewer registers
(`Options.ceiling_dispatch`).

A multiprocessor of NVIDIA has four parts, each with a scheduler and 512
registers a lane, which the warps it holds share.  Told that one block of 128
threads has to fit, ptxas gives a thread what the body can use, up to 255, and
the two warps that then fit a part take turns: while both wait for a load, the
part does nothing.  At 168 registers it holds three warps, at 128 four and at
96 five.  Fewer registers make one element's chain longer, so which is faster
is a question of the batch.  In a launch of few rounds -- as many elements as
the device holds at once, each round -- the chain is what lasts; in a long one
there is always a next element, and the warps that hide each other's waits win.

So the kernel is written twice, one body under two launch bounds, and the
launcher takes the second function for a batch of more than `ROUNDS` rounds
of the first.  How far down the body can go is estimated when it is generated
(`choose`).  Whether the compiler spilled for it is known when the kernel is
there: the runtime says how much local memory each function takes and how many
of its blocks an SM holds, and a second function that takes more or holds no
more is never launched (`Generator._generate_large_from`).

Launched so, 152 of SeisSol's per-element kernels -- elastic and acoustic,
orders 4 to 8, single and double precision, those among them that have the
one function alone -- take over the time of the first function, in geometric
mean, the worst of them, and what a time step launches one after the other:

    elements           4096    16384    65536   262144
    GB200, mean       0.993    0.979    0.923    0.911
           worst      1.152    1.090    1.056    1.068
           a step     0.991    0.981    0.932    0.921
    GH200, mean       0.997    0.954    0.925    0.923
           worst      1.186    1.030    1.006    1.006
           a step     0.997    0.962    0.931    0.930

At 262144 elements by order, in single / double precision: 0.78 / 0.84,
0.79 / 0.94, 0.89 / 0.93, 0.98 / 1.00 and 1.00 / 1.00 on GB200, 0.79 / 0.86,
0.84 / 0.92, 0.92 / 0.94, 0.98 / 1.00 and 1.00 / 1.00 on GH200 (Horizon
152949, Vista 1264881).

The figures below are from builds with one ceiling each, of 116 kernels of
orders 4 to 7 without a loop inside of the element's body, at batches of 64
to 262144 elements.

An RTX 3080 has less than half of GH200's memory bandwidth for each SM and
clock.  The same rule took 39 kernels there, of orders 4 to 6 in single
precision, to 1.02 of the time from 8192 elements on, the best to 0.94 and the
worst to 1.6.  So the rule holds where it was measured to gain (`ARCHS`), and
elsewhere a second function is written for a number of blocks alone.

The slot form (`multi_element`), four warps a block with elements of its own
each, launches the blocks of the whole batch in most kernels, and its second
function is written for three blocks an SM (`SLOT_BLOCKS`).  Of 140 kernels in
that form, SeisSol's of orders 4 to 8, 91 take more than the 168 registers
that leaves, and 45 of those can be built within them for no more than `SPILL`
of local memory; the others lose by it.  The device holds 3,648 elements of an
elastic kernel at once on GB200 and 9,728 of an acoustic one, all the blocks of
a launch last about as long, and what the second function saves is whole
rounds of them.  A batch of 1.1 rounds of the first is a single one of the
second: 4,096 elements of the elastic kernels take 0.66 of the time in single
precision.  One of 1.7 rounds is two of either: 16,384 elements of the acoustic
ones would take 1.04 of it.  So the launcher takes the second function where
the device needs fewer rounds of it for the batch
(`Generator._generate_fewer_rounds`).
By that rule, over the 43 kernels that have one and gain, on GB200 in
geometric mean (Horizon 153557):

    elements           4096     8192    16384    32768    65536   262144
    elastic           0.809    0.851    0.855    0.866    0.865    0.856
    acoustic          1.000    1.000    1.000    0.952    0.930    0.901

GH200, which holds 3,168 and 8,448 elements, gains in single precision, over
15 kernels (Vista 1266044):

    elastic           0.752    0.900    0.905    0.935    0.950    0.959
    acoustic          1.000    1.000    1.000    0.965    0.951    0.933

In double precision the rule would launch it for 23 there, at 0.97 of the time
for the elastic ones and 1.03 for the acoustic ones past 16,384 elements, and
two of those at 1.4 to 1.8.  Their estimates, registers and spills are those
of kernels that gain, so none gets a second function (`SLOT_NEED`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from tensorforge.backend.pir.core import Op, Stmt, walk_stmts

#: The architectures, by prefix, on which the rule was measured to gain.
ARCHS = ('sm_90', 'sm_100')

#: The rounds of the first function past which the launcher takes the second.
#: From one round on some kernels lose up to a third at 2048 to 4096 elements
#: (1.02 in the mean at 3072 on GH200, 1.005 at 4096 on GB200); from three on
#: none loses more than 15 % on GB200 and 19 % on GH200, and the mean stays
#: at or below 1.00 at every batch.
ROUNDS = 3

#: How far below the estimate of what ptxas needs
#: (`abstract_instruction.registers_needed`) a ceiling may lie, in registers.
#: The estimate is 29 off on average and rather high for these kernels.  With
#: none allowed the gain past 65536 elements is a tenth smaller on GH200 and a
#: fifth on GB200, and between 20 and 40 it is the same.
MARGIN = 20

#: The least estimate a second function is written for.  Below it none was
#: measured, and a body that small takes few registers unasked: each of the
#: measured ones took more than the 96 of the lowest ceiling.
LEAST = 84

#: The warps a part of the multiprocessor holds at the lowest ceiling asked
#: for: five, 96 registers a thread.
WARPS = 5

#: The parts of a multiprocessor, each with a register file and a scheduler
#: of its own.
PARTS = 4

#: The local memory the second function may take on top of the first one's, in
#: bytes a thread.  Past it the spills use up what the warps gain: with no
#: bound the kernels run at 1.05 to 1.10 of the time at 4096 elements and at
#: 0.92 to 0.98 from 131072 on, and with nothing allowed at 0.95 to 0.97 there.
SPILL = 64


#: The blocks an SM has to hold of the slot form's second function.  Four and
#: five of them, 128 and 96 registers a thread, spill or lose for most.
SLOT_BLOCKS = 3

#: The estimates, by the architecture's prefix and the bytes of an element of
#: the tensors, between which the slot form gets one.  The estimate is made
#: for per-element kernels and is too high for most of these, up to twentyfold
#: where many literals are at work, and still tells them apart: of the 46
#: kernels below the lower bound three take more than 168 registers and one
#: gains; of the 27 above the upper one, in double precision, one gains, 1.4 %,
#: and the others spill; in between are 67, and 43 of them gain on GB200.
SLOT_NEED = {('sm_90', 4): (240, float('inf')),
             ('sm_100', 4): (240, float('inf')), ('sm_100', 8): (240, 380)}


@dataclass(frozen=True)
class Ceiling:
    """What the second function's launch bounds ask for."""

    #: The blocks an SM has to be able to hold at once.
    blocks: int
    #: What that leaves a thread.
    registers: int


def _warps(hw, threads: int) -> int:
    """The warps a block of `threads` threads is."""
    return -(-threads // hw.vec_unit_length)


def registers(hw, threads: int, blocks: int) -> int:
    """The registers a thread has where an SM is to hold `blocks` blocks of
    `threads` threads: what a part of it has a lane over the warps of the
    fullest part, in the steps of eight registers are given out in, and no
    more than a thread can name."""
    held = -(-blocks * _warps(hw, threads) // PARTS)
    # A count of registers, as NVIDIA's row of the table states the file.
    a_lane = hw.max_reg_per_block // PARTS // hw.vec_unit_length
    return min(hw.max_reg_per_thread // 4, a_lane // held // 8 * 8)


def slot_blocks(hw, need: float, fp_type) -> int:
    """The blocks an SM is to hold of the slot form's second function, for a
    body of the estimate `need` over elements of `fp_type`: `SLOT_BLOCKS`, or
    one, for which there is no second function (`choose`)."""
    bands = [band for (arch, size), band in SLOT_NEED.items()
             if str(hw.model).startswith(arch) and size == fp_type.size()]
    return (SLOT_BLOCKS if any(least <= need <= most for least, most in bands)
            else 1)


def choose(hw, threads: int, need: float, held: Optional[int] = None,
           blocks: Optional[int] = None) -> Optional[Ceiling]:
    """The ceiling for a body that ptxas is expected to need `need` registers
    for, in blocks of `threads`: the lowest that lies no more than `MARGIN`
    below that, or the one of `blocks` blocks an SM where the caller names
    them.  None where there is none, or the need is below what was measured.
    `held`, where given, is how many of the blocks an SM has room for by its
    shared memory and its threads: a ceiling makes no room there."""
    most = blocks or WARPS * PARTS // _warps(hw, threads)
    if held is not None:
        most = min(most, held)
    if blocks is None and need < LEAST:
        return None
    for count in range(most, 1, -1):
        left = registers(hw, threads, count)
        if blocks is not None or left >= need - MARGIN:
            # No ceiling where a thread keeps all it can name.
            return (None if left >= hw.max_reg_per_thread // 4
                    else Ceiling(count, left))
    return None


def rolled(body: Tuple[Stmt, ...]) -> bool:
    """Whether `body` keeps a loop inside of the loop over the batch: a rolled
    reduction or a merged run, and not one the source has unrolled, as the
    transfers' are.  What the compiler needs for one is not what the estimate
    says -- it unrolls the loop, or holds its values apart -- and a ceiling is
    a gamble there: over 36 kernels past 65536 elements 0.995 of the time on
    GB200 and 1.02 on GH200 in the mean, and 1.4 to 1.5 for the worst at
    4096."""
    return any(s.op in (Op.FOR, Op.WHILE) and s.attr('unroll') is not True
               for loop in walk_stmts(body)
               # The loop over the batch, as a value or as text
               # (`BatchLoop`), and none that fills shared memory ahead of it.
               if loop.attr('next') is not None or loop.attr('batch')
               for region in loop.regions for s in walk_stmts(region.body))

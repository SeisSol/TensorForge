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
is a question of the batch.  The device works through one in rounds, as many
elements at a time as it holds, and each lasts about as long as the chain.

So the kernel is written twice, one body under two launch bounds, and the
launcher takes the second function for a batch the device needs fewer rounds
of it for (`Generator._generate_fewer_rounds`): 1.1 rounds of the first are a
single one of the second, 1.7 are two of either, and of many there is always
one less.  How far down the body can go is estimated when it is generated
(`choose`).  Whether the compiler spilled for it is known when the kernel is
there: the runtime says how much local memory each function takes and how many
of its blocks an SM holds, and a second function that takes too much more or
holds no more is never launched.

The per-element kernels and the slot form (`multi_element`), whose blocks have
four warps as well, follow one rule.  Measured on GB200, launched one after
another by the wall clock: SeisSol's kernels, those of its master at orders 4
to 8 and of a run of its nodal branch at orders 2 to 8, elastic and acoustic,
those without a loop inside of the element's body.  The time over the first
function's, geometric mean over the kernels, one that gets no second function
counted as 1 (Horizon 155725, 155740):

    elements                      2048    4096   16384   65536  262144
    per element, 99 in F32       0.981   0.963   0.933   0.877   0.861
                 64 in F64       0.985   0.985   0.944   0.884   0.877
    slot form,   72 in F32       1.000   0.990   0.985   0.978   0.974
                 56 in F64       1.000   0.994   0.985   0.974   0.970

From 4096 elements on none takes more than 1.18 times as long in the first
form and 1.10 in the second.  GH200, on older builds of 152 per-element kernels
of orders 4 to 7: 0.96 at 4096 elements in F32 and 1.01 in F64, 0.94 and 0.97
at 16384, 0.90 and 0.95 at 65536 (Vista 1264257).

One kind of kernel follows a rule of its own on GB200: a chained section in
the slot form whose code is longer than the instruction cache, as SeisSol's
predictors of orders 7 and 8 are (`LONG_CHAIN`).  Every round fetches that
code anew, and fewer rounds pay for what the second function spills.

An RTX 3080 has less than half of GH200's memory bandwidth for each SM and
clock.  There a second function for 39 kernels, of orders 4 to 6 in single
precision, took 1.02 of the time from 8192 elements on, the best 0.94 and the
worst 1.6.  So the rule holds where it was measured to gain (`ARCHS`), and
elsewhere a second function is written for a number of blocks alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from tensorforge.backend.pir.core import Op, Stmt, walk_stmts

#: The architectures, by prefix, on which the rule was measured to gain.
ARCHS = ('sm_90', 'sm_100')

#: The warps a part of the multiprocessor holds of the second function, each
#: with the largest estimate of what ptxas needs
#: (`abstract_instruction.registers_needed`) it is written for: five, 96
#: registers a thread, four at 128, three at 168.  The estimate is 29 off on
#: average and rather high for these kernels: with four warps up to 130 instead
#: of 178 the per-element kernels gain 0.8 % less in F32 and as much in F64,
#: with five up to 116 the older builds of both GPUs 0.8 and 1.0 % less.
WARPS = ((5, 96), (4, 178), (3, float('inf')))

#: The same in the slot form, by the bytes of an element of the tensors.
#: There a second function that spills is never launched (`SLOT_SPILL`), and
#: with four warps where three would do a kernel keeps the first one, which
#: often leaves room for two: SeisSol's joined corrector and predictor of
#: order 3 in F64, whose estimate is 140, spills 16 bytes at 128 registers and
#: takes 2.1 times as long as with three warps, while kernels that spill
#: nothing gain 2 to 5 % by the fourth.  Over 115 kernels in F32 and 97 in
#: F64 on GB200, each built for three warps and for four (Vista 1291289),
#: these bounds leave 1.023 and 1.008 of the better one's time at 65,536
#: elements, and those of `WARPS` 1.027 and 1.019.
SLOT_FITS = {4: ((5, 96), (4, 177), (3, float('inf'))),
             8: ((5, 96), (4, 138), (3, float('inf')))}

#: The least estimate a second function is written for.  Below it none was
#: measured, and a body that small takes few registers unasked.
LEAST = 84

#: The least one in the slot form on GH200, by the bytes of an element of the
#: tensors.  In F32, with three blocks an SM, 15 of SeisSol's kernels took 0.75
#: to 0.96 of the time from 4096 elements on, the elastic ones, and the
#: acoustic ones 0.93 to 0.97 from 32768 on; in F64 the elastic ones took 0.97
#: and the acoustic ones 1.03, two of them 1.4 to 1.8 (Vista 1266044), and none
#: is written.
SLOT_LEAST_SM90 = {4: 240, 8: float('inf')}

#: The parts of a multiprocessor, each with a register file and a scheduler
#: of its own.
PARTS = 4

#: The local memory the second function may take on top of the first one's, in
#: bytes a thread.  Past it the spills use up what the warps gain: with no
#: bound the kernels run at 1.05 to 1.10 of the time at 4096 elements and at
#: 0.92 to 0.98 from 131072 on, and with nothing allowed at 0.95 to 0.97 there.
SPILL = 64

#: The same in the slot form.  Two predictors in F64 spill 16 and 32 bytes and
#: take 1.7 and 1.5 times as long, and of the kernels that gain one alone
#: spills, a flux of a dynamic rupture face at order 8.
SLOT_SPILL = 0

#: What a chained section of the slot form gets where its code is longer than
#: the instruction cache (`overlong`), by architecture, by prefix, and by the
#: bytes of an element of the tensors: the warps a part of the multiprocessor
#: holds of the second function, and the local memory that one may take on top
#: of the first one's.  On GB200 SeisSol's eight predictors of orders 7 and 8,
#: elastic and acoustic, 9,200 to 30,000 instructions long, took 0.73, 0.72
#: and 0.70 of the first function's time in F32 at 16384, 65536 and 131072
#: elements, 1.09 the worst, where the second one spills 88 to 480 bytes; in
#: F64 0.90 and 0.87 at the last two, three of them with 416 to 1,216 bytes
#: more than the first.  The fourth spills 2,864 bytes more, took 1.04 and is
#: not launched (Horizon 156409).  Elsewhere they go by the estimate as every
#: other kernel does: not measured.
LONG_CHAIN = {'sm_100': {4: (4, 512), 8: (3, 2048)}}

#: The statements of a body that become instructions of their own, and how
#: many of these one is in the slot form, the shuffles, the addresses and the
#: moves among them: 1.06 to 1.13 in F32 and 1.17 to 1.28 in F64 over
#: SeisSol's predictors of orders 7 and 8, counted in what nvcc made of them.
MACHINE = frozenset({Op.LOAD, Op.STORE, 'fma', 'mul', 'add', 'sub', 'select'})
A_STATEMENT = 1.1


@dataclass(frozen=True)
class Ceiling:
    """What the second function's launch bounds ask for."""

    #: The blocks an SM has to be able to hold at once.
    blocks: int
    #: What that leaves a thread.
    registers: int
    #: The local memory it may take on top of the first one's, in bytes a
    #: thread.
    spill: int = SPILL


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


def slot_least(hw, fp_type) -> float:
    """The least estimate the slot form gets a second function for, over
    elements of `fp_type` (`SLOT_LEAST_SM90`, `LEAST`)."""
    if not str(hw.model).startswith('sm_90'):
        return LEAST
    return SLOT_LEAST_SM90.get(fp_type.size(), float('inf'))


def overlong(hw, bodies: Iterable[Tuple[Stmt, ...]]) -> bool:
    """Whether the code the slot form's `bodies` become is longer than the
    instruction cache, by their statements (`MACHINE`): a kernel then fetches
    it anew for every round of elements, and is the faster the more blocks
    share one fetch."""
    if not hw.icache_size:
        return False
    count = sum(s.op in MACHINE for body in bodies for s in walk_stmts(body))
    return count * A_STATEMENT * hw.instruction_bytes > hw.icache_size


def slot_rule(hw, threads: int, fp_type, chained: bool,
              bodies: Iterable[Tuple[Stmt, ...]]) -> Dict[str, Any]:
    """What `choose` takes beside the estimate for a kernel in the slot form,
    in blocks of `threads` over elements of `fp_type`: `chained`, whether it
    runs the phases of a chained section."""
    long = next((sizes.get(fp_type.size())
                 for arch, sizes in LONG_CHAIN.items()
                 if str(hw.model).startswith(arch)), None)
    if chained and long is not None and overlong(hw, bodies):
        warps, spill = long
        return dict(blocks=warps * PARTS // _warps(hw, threads), spill=spill)
    return dict(least=slot_least(hw, fp_type), spill=SLOT_SPILL,
                table=SLOT_FITS.get(fp_type.size(), WARPS))


def choose(hw, threads: int, need: float, held: Optional[int] = None,
           blocks: Optional[int] = None, least: float = LEAST,
           spill: int = SPILL, table: Sequence[Tuple[int, float]] = WARPS
           ) -> Optional[Ceiling]:
    """The ceiling for a body that ptxas is expected to need `need` registers
    for, in blocks of `threads`: the one that leaves room for as many warps as
    `table` gives such a body, or for `blocks` blocks an SM where the caller
    names them.  None where that is no more than a thread can name anyway, or
    the need lies below `least`.  `held`, where given, is how many of the
    blocks an SM has room for by its shared memory and its threads: a ceiling
    makes no room there.  `spill`: what the function may take of local memory
    on top of the first one's."""
    if blocks is None:
        if need < least:
            return None
        warps = next(count for count, most in table if need <= most)
        blocks = warps * PARTS // _warps(hw, threads)
    if held is not None:
        blocks = min(blocks, held)
    if blocks < 2:
        return None
    left = registers(hw, threads, blocks)
    return (None if left >= hw.max_reg_per_thread // 4
            else Ceiling(blocks, left, spill))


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

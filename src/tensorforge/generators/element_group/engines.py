# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The matrix engines of the layout's tiles: what an instruction takes at a
time (`matrix_shape`), the threads and slots a tile runs on (`TileUnits`),
the splits of an F32 operand that make it exact enough (`TF32_HALVES_BY_WHOLE`,
`BF16X6_PLAN`), and when any of it is on (`matrix_enabled`, `tf32_operands`).
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from tensorforge.backend.pir import terms
from tensorforge.common.basic_types import Datatype
from tensorforge.generators.element_group.model import (
    ASYNC_LOWERINGS, BF16X6_2, BF16X6_BLOCK, MATRIX, MATRIX_LOWERINGS,
    MIN_ELEMENTS, Buffer, GroupSection, Kind, Product, Stage, Step, Terms)

if TYPE_CHECKING:
    from tensorforge.generators.element_group.tile import ElementGroup


#: A warpgroup's warps: a wgmma step's group is whole warpgroups of them,
#: a warp an element (`engine_elements`).
WARPGROUP_WARPS = 4

#: tcgen05's rows, its M at one CTA: the group's rows of a step, elements
#: by the destination's columns, at most these (`engine_elements`).
TCGEN05_ROWS = 128

#: An instruction's N at most, for either engine: a step's rows past it
#: stay on mma_sync (`_async_engine`).
ASYNC_N = 256

#: The ring an asynchronous step streams B through where its stages do not
#: fit a block whole (`Stage.streamed`): slots of `RING_CHUNK` rows of K
#: each -- a chunk the block converts into the canonical order while the
#: engine multiplies the last -- `RING_SLOTS` of them.
RING_SLOTS = 2
RING_CHUNK = 32

#: The splits of an F32 product the high-order tile takes (`Options.
#: matrix_split`, `TileRows.split`): 3xTF32 -- both operands in two TF32
#: halves, `nvidia.TF32_PLAN` -- and 6xBF16 -- in three BF16 terms,
#: `BF16X6_PLAN` into one accumulator, `bf16x6_2_plan` into two (`6xbf16/2`,
#: `BF16X6_2`), `BF16X6_BLOCK_PLAN` into one a block (`6xbf16/block`,
#: `BF16X6_BLOCK`).  Every other matrix path splits in 3xTF32.
SPLITS = ('3xtf32', '6xbf16', '6xbf16/2', '6xbf16/block')

#: The splits whose partial the epilogue drains into the staged D's total
#: (`multi_element._tile_drain`): D big under `6xbf16/2`, D under
#: `6xbf16/block`.
DRAINED_SPLITS = (BF16X6_2, BF16X6_BLOCK)
SPLIT_ROWS = {'3xtf32': 8, '6xbf16': 16, BF16X6_2: 16, BF16X6_BLOCK: 16}

#: What a part of a block of K takes a row whatever the split: 32 bytes --
#: eight TF32 or sixteen BF16, the BF16 terms two to a 32-bit word, the
#: lower K in the low half (`forms.BF16_PACKED`) -- eight four-byte words of
#: shared memory a row of N, eight columns of tensor memory a row of A.  So
#: the tile's offsets within a part are every split's; the split changes
#: the parts, the rows of K a block and the instruction's K.
PART_UNITS = 8


def split_of(section) -> str:
    """The split of the section's asynchronous products (`SPLITS`): the
    high-order tile's (`TileRows.split`), 3xTF32 without the tile."""
    tile = getattr(section, 'tile', None)
    return tile.split if tile is not None else '3xtf32'


def block_rows(section) -> int:
    """The rows of K a block of the folded star step holds of every
    product -- what a slot of A's ring holds, and a chunk of B's prepared
    ring (`STAR_ROWS` for 3xTF32): its split's (`split_of`,
    `SPLIT_ROWS`)."""
    return SPLIT_ROWS[split_of(section)]


def matrix_shape(lowering: str, sm: int,
                 split: str = '3xtf32') -> Tuple[int, int, int]:
    """`(m, n, k)` of the instruction a matrix step issues: `m16n8k8` over
    TF32 halves for F32, and for F64 `m16n8k4` from sm_90 on, `m8n8k4`
    before; wgmma `m64nNk8` and tcgen05 `m128nNk8`, N the step's rows
    rounded to the `n` given here, 8 and 16 -- `m64nNk16` and `m128nNk16`
    over BF16 terms (`split` 6xBF16, `SPLIT_ROWS`)."""
    if lowering == 'mma_sync':
        return 16, 8, 8
    if lowering == 'wgmma':
        return 64, 8, SPLIT_ROWS[split]
    if lowering == 'tcgen05':
        return TCGEN05_ROWS, 16, SPLIT_ROWS[split]
    return (16, 8, 4) if sm >= 90 else (8, 8, 4)


def _round(value: int, step: int) -> int:
    return -(-value // step) * step


def _staged(section: GroupSection, sm: int, split: bool = False,
            sparse: bool = True, aligned: bool = False,
            streamed: bool = False, prepared: bool = False,
            form: str = '3xtf32', restart: int = 0) -> GroupSection:
    """The section with its operators' stages, for the steps' lowerings:
    an operator as stored where an FMA form reads it, a B a window where a
    matrix step does -- in TF32 halves where `split` asks, an asynchronous
    step's in the split `form` (`Stage.form`, `6xbf16/2`'s with its
    `restart`), its tiles of
    zeros left out where `sparse` lets the operator's pattern say which
    (`kept_tiles`), its N grid from the step's first row or, `aligned`,
    from that rounded down to a tile; an asynchronous step's halves
    prepared at generation where `prepared` asks and every operator of the
    step carries its numbers (`Stage.prepared`, `prepared_refusal`)."""
    stages: List[Stage] = []

    def add(stage):
        # By the tensor's identity: two operators alike in shape compare
        # equal as tensors.
        key = (id(stage.tensor), stage.window, stage.n0)
        if not any((id(s.tensor), s.window, s.n0) == key for s in stages):
            stages.append(stage)

    for step in section.steps:
        matrix = step.lowering in MATRIX_LOWERINGS
        if step.lowering == 'lane':
            # The lanes form stages nothing: its operators are literals or
            # read where they are stored, and each lane reads its own
            # element where it is stored.
            continue
        # A step's B prepared where every operator of it carries its
        # numbers: one ring a step, of prepared chunks or converted ones.
        ready = (prepared and split and step.lowering in ASYNC_LOWERINGS
                 and step_refusal(step) is None)
        for p in step.products:
            t = p.first.tensor if p.kind is Kind.OPERATOR else None
            if t is None:
                continue
            if not matrix:
                # A step that walks its operators' nonzeros reads those,
                # packed by the block (`Terms`), and not the operators.
                if step.terms is None:
                    add(Stage(t))
                continue
            asynchronous = step.lowering in ASYNC_LOWERINGS
            # The split's instruction: an asynchronous step's of `form`.
            shape = form if asynchronous and split else '3xtf32'
            _, n, k = matrix_shape(step.lowering, sm, shape)
            # An asynchronous engine's B is whole, from the step's first
            # row: its descriptors walk every tile (`Stage`).
            n0 = step.rows[0] - (step.rows[0] % n
                                 if aligned and not asynchronous else 0)
            depth = _round(p.depth[1] - p.depth[0], k)
            width = _round(step.rows[1] - n0, n)
            add(Stage(t, (p.rows, p.depth), n0, depth, width, k,
                      split and step.lowering in ('mma_sync',)
                      + ASYNC_LOWERINGS,
                      tuple(sorted(kept_tiles(
                          p, n0, k, depth, width,
                          sparse and not asynchronous))),
                      'canonical' if asynchronous else 'fragments',
                      streamed and asynchronous, ready, shape,
                      restart if shape == BF16X6_2 else
                      1 if shape == BF16X6_BLOCK else 0))
    return dataclasses.replace(section, stages=tuple(stages))


def step_refusal(step: Step) -> Optional[str]:
    """Why an asynchronous step's B cannot be prepared at generation
    (`Stage.prepared`), or None: an operator of it that carries no numbers
    -- the halves are made from the description's, not read from the
    operator's memory."""
    for p in step.products:
        tensor = p.first.tensor
        if not tensor.has_values():
            return f'{tensor.alias} carries no numbers'
    return None


def kept_tiles(product: Product, n0: int, k: int, depth: int, width: int,
               sparse: bool = True) -> Set[Tuple[int, int]]:
    """The tiles of a matrix product's B, `(kt, nt)` -- `k` x 8, on the
    grid from the window's first column and from `n0` -- where its
    operator has an entry inside the product's window
    (`Tensor.nonzero_pattern`): all of them where `sparse` is off
    (`Options.skip_known_zeros`) or the pattern says nothing."""
    tiles = {(kt, nt) for kt in range(depth // k) for nt in range(width // 8)}
    pattern = getattr(product.first.tensor, 'nonzero_pattern', None)
    if not sparse or pattern is None:
        return tiles
    (r0, r1), (k0, k1) = product.rows, product.depth
    return {((kk - k0) // k, (i - n0) // 8) for i in range(r0, r1)
            for kk in range(k0, k1) if pattern.is_nz((i, kk))}


#: What the walk's balance weighs a unit by (`tile_units`): an MMA over TF32
#: halves is three, an A tile read for a k-block and split two, a B tile one.
TILE_COSTS = {'mma_sync': (3, 2, 1), 'dmma': (1, 1, 1)}

#: The accumulator registers a lane gives a group's tiles of D at most
#: (`tile_units`): the slots times the M tiles walked together, times a
#: tile's registers.
TILE_REGISTERS = 32

#: What a unit costs a warp besides its tiles (`tile_units`), in the units
#: of `TILE_COSTS`: reading it from the tables and starting its walk.
TILE_UNIT = 4

#: The most N tiles a warp holds for a unit (`tile_units`), or None for as
#: many as pay.  A second slot keeps A over the slots, but each slot's
#: tiles then stand under a test of their own, which on sm_120 cost more
#: than the A reads they save (o6 F32: 6.55 ms with three slots, 4.50 ms
#: with one).
TILE_SLOTS: Optional[int] = 1

#: The least an entry of the walk takes (`tile_units`), in the units of
#: `TILE_COSTS`: its A and B in flight and a tile's three products one
#: after another, which the M tiles walked together hide.
TILE_LATENCY = 12

#: Into how many parts a set's entries may go (`tile_units`), each its own
#: unit, where the step adds into its output: the heaviest N tiles' walks
#: shared by two or more warps.  Each part adds its D on its own, a
#: reduction a cell, which on sm_120 cost more than the balance gained
#: (o6 F32: 4.98 ms split four ways, 4.47 ms whole).
TILE_SPLIT = 1


@dataclass(frozen=True)
class TileUnits:
    """A matrix step's tiles of D over the block's warps (`tile_units`).

    A unit is a range of M tiles, `(first, last)`, and the N tiles of the
    `slots` a warp holds for it, -1 in a slot left empty.  `warps[w]` are
    the units warp `w` takes, in turn, and a warp walks a unit's M tiles
    `group` at a time: D of the group's M tiles and the slots' N tiles in
    registers, A read once an M tile and k-block and kept over the slots,
    B once a slot and k-block and kept over the M tiles.  `entries`, by
    unit and product, are what the walk reads: a k-block of the product's
    B and, a slot each, its stored tile there (`Stage.tile`) -- -1 for a
    tile of zeros -- only the k-blocks where a slot has one."""

    slots: int
    group: int
    units: Tuple[Tuple[int, int, Tuple[int, ...]], ...]
    warps: Tuple[Tuple[int, ...], ...]
    entries: Tuple[Tuple[Tuple[Tuple[int, Tuple[int, ...]], ...], ...], ...]


def tile_units(section: GroupSection, step: Step, warps: int,
               sm: int) -> TileUnits:
    """How a matrix step's tiles of D go to the block's `warps`, fixed at
    generation (`TileUnits`): the N tiles in sets of `slots`, each set a
    warp's, the heaviest tiles spread first; the M tiles in parts; where
    the step adds into its output, a set's entries -- its kept k-blocks,
    product after product -- in parts as well, each part's D added on its
    own (split K); the units -- a set, an M part and a part of its entries
    -- to the warps the costliest first (LPT), by their MMAs, the A tiles
    they read and the B tiles (`TILE_COSTS`), an entry at least its
    latency (`TILE_LATENCY`).  Of every form, the one whose busiest warp
    walks the fewest entries, then costs least."""
    m_, n_, _ = matrix_shape(step.lowering, sm)
    mtiles = -(-(warps * (step.cols[1] - step.cols[0])) // m_)
    stages = [section.stage(p.first.tensor, (p.rows, p.depth))
              for p in step.products]
    ntiles = stages[0].width // n_
    blocks = [range(st.depth // st.k) for st in stages]
    mma, a_read, b_read = TILE_COSTS[step.lowering]
    regs = m_ * n_ // 32 * (2 if section.dtype is Datatype.F64 else 1)
    # Two warps may hold one tile of D only where each adds its share into
    # the output (`red.global.add`): a store or an intermediate's
    # read-modify-write would race.
    split = not step.dest.is_tmp and not step.assigns

    def walk(nset):
        """A set's entries, `(product, kt)`, where a slot keeps a tile."""
        return [(p, kt) for p, (st, ks) in enumerate(zip(stages, blocks))
                for kt in ks if any(st.tile(kt, nt) >= 0 for nt in nset)]

    def tiles(nset, part):
        return sum(stages[p].tile(kt, nt) >= 0 for p, kt in part
                   for nt in nset)

    def cost(lo, hi, nset, part, group):
        # Each M group walks the part's entries: at least the latency of
        # one, which the group's M tiles share, else its MMAs; its A tiles
        # and its B tiles besides.
        held, total = tiles(nset, part), 0
        for first in range(lo, hi, group):
            m = min(group, hi - first)
            total += (max(TILE_LATENCY * len(part), mma * m * held)
                      + a_read * m * len(part) + b_read * held)
        return total

    best = None
    for slots in range(1, min(ntiles, TILE_SLOTS or ntiles) + 1):
        sets: List[List[int]] = [[] for _ in range(-(-ntiles // slots))]
        weight = [len(walk([nt])) for nt in range(ntiles)]
        for nt in sorted(range(ntiles), key=lambda nt: (-weight[nt], nt)):
            min((s for s in sets if len(s) < slots),
                key=lambda s: (sum(weight[x] for x in s), len(s))).append(nt)
        # As many M parts as the warps take whole sets of, and finer, down
        # to an M tile a part: more units than warps let the largest-first
        # assignment even the warps out.
        for count in range(max(1, min(mtiles, warps // len(sets))),
                           mtiles + 1):
            bounds = [mtiles * i // count for i in range(count + 1)]
            parts = [(lo, hi) for lo, hi in zip(bounds, bounds[1:])
                     if lo < hi]
            group = max(1, min(max(hi - lo for lo, hi in parts),
                               TILE_REGISTERS // (slots * regs)))
            for pieces in range(1, (TILE_SPLIT if split else 1) + 1):
                units = []
                for nset in sets:
                    entries = walk(nset)
                    cuts = min(pieces, len(entries)) or 1
                    for c in range(cuts):
                        part = entries[len(entries) * c // cuts:
                                       len(entries) * (c + 1) // cuts]
                        units += [(lo, hi, tuple(sorted(nset)) + (-1,) * (
                            slots - len(nset)), tuple(part))
                            for lo, hi in parts]
                costs = [cost(lo, hi, [nt for nt in nts if nt >= 0], part,
                              group) + TILE_UNIT
                         for lo, hi, nts, part in units]
                load, assign = [0] * warps, [[] for _ in range(warps)]
                for u in sorted(range(len(units)),
                                key=lambda u: (-costs[u], u)):
                    w = min(range(warps), key=lambda w: (load[w], w))
                    load[w] += costs[u]
                    assign[w].append(u)
                # The walks a warp takes -- an entry for each M group of
                # its units -- first: each waits on its own loads and
                # products, where the group's M tiles share the wait.
                walks = max(sum(-(-(units[u][1] - units[u][0]) // group)
                                * len(units[u][3]) for u in taken)
                            for taken in assign)
                if best is None or (walks, max(load)) < best[0]:
                    best = ((walks, max(load)), slots, group, units, assign)
    _, slots, group, units, assign = best
    entries = tuple(
        tuple(tuple((kt, tuple(st.tile(kt, nt) if nt >= 0 else -1
                               for nt in nset))
                    for q, kt in part if q == p)
              for p, st in enumerate(stages))
        for _, _, nset, part in units)
    return TileUnits(slots, group,
                     tuple((lo, hi, nset) for lo, hi, nset, _ in units),
                     tuple(tuple(a) for a in assign), entries)


def _pitched(section: GroupSection) -> GroupSection:
    """The section with a pitch for every buffer an F32 matrix step reads A
    from: ldmatrix takes a fragment's rows 16 bytes at a time
    (`compute.multi_element`), so a column of the buffer -- a row of A --
    starts on a multiple of four floats, and an odd number of 16-byte units
    from the next (four more than a multiple of eight floats), which puts a
    fragment's eight rows on eight different bank groups.  Long enough for
    every step of K a product reads, the padding zero, so that the padded
    end of the contraction multiplies zeros.  The same for the group operand
    a `mix` step reads 16 bytes of a column at a time, its rows in whole
    units of them."""
    need: Dict[int, int] = {}
    unit = 16 // section.dtype.size()
    for step in section.steps:
        if step.lowering in ('mix', 'fused'):
            buffer = section.buffer(step.products[0].first.tensor)
            need[id(buffer.tensor)] = max(
                need.get(id(buffer.tensor), buffer.height),
                _round(buffer.height, unit))
            continue
        # wgmma's A is mma_sync's, by ldmatrix; tcgen05's is read a row a
        # thread, and wants the padding zero all the same.
        if step.lowering not in ('mma_sync',) + ASYNC_LOWERINGS:
            continue
        _, _, k = matrix_shape(step.lowering, 0)
        for p in step.products:
            buffer = section.buffer(p.second.tensor)
            span = (p.depth[0] - buffer.rows[0]) + _round(
                p.depth[1] - p.depth[0], k)
            need[id(buffer.tensor)] = max(
                need.get(id(buffer.tensor), buffer.height), span)

    def pitched(buffer):
        n = need.get(id(buffer.tensor))
        if n is None:
            return buffer
        # The least pitch from `n` on that is an odd number of 16 bytes.
        n = _round(n, unit)
        return dataclasses.replace(
            buffer, stride=n + (unit if (n // unit) % 2 == 0 else 0))

    return dataclasses.replace(
        section, inputs=tuple(map(pitched, section.inputs)),
        intermediates=tuple(map(pitched, section.intermediates)))


#: The lowerings that read A in TF32 halves where the star step writes
#: them (`halvable`): mma_sync's tiling and wgmma by ldmatrix, tcgen05's
#: store of A into tensor memory a row a thread.
HALF_READERS = ('mma_sync',) + ('wgmma', 'tcgen05')


def halvable(section: GroupSection) -> List[Buffer]:
    """The buffers the 3xTF32 tiling can read A from in TF32 halves, as the
    step that writes them splits it (`Buffer.halves`): F32 intermediates
    that only `mix` steps write and only matrix steps read, as A
    (`HALF_READERS`: by ldmatrix, or a row a thread into tcgen05's tensor
    memory; pitched, `_pitched`).  An input keeps the split at its use:
    its copies cannot split.  So do F64, the FMA forms and the lanes form,
    which read no halves.  The buffers whose readers keep the most tiles of
    B first: a reader reads A once an M tile and k-block it keeps a tile
    at, and each such read is a split the halves spare."""
    if section.dtype is not Datatype.F32:
        return []
    reads: Dict[int, int] = {}
    for step in section.steps:
        for p in step.products:
            for sub in p.operands:
                t = sub.tensor
                if not t.is_tmp:
                    continue
                if (step.lowering not in HALF_READERS or sub is not p.second
                        or p.first.tensor is t):
                    reads[id(t)] = -1
                elif reads.get(id(t), 0) >= 0:
                    reads[id(t)] = reads.get(id(t), 0) + len(
                        section.stage(p.first.tensor,
                                      (p.rows, p.depth)).tiles)
    writers: Dict[int, Set[str]] = {}
    for step in section.steps:
        writers.setdefault(id(step.dest), set()).add(step.lowering)
    found = [(-reads[id(b.tensor)], n, b)
             for n, b in enumerate(section.intermediates)
             if b.stride and reads.get(id(b.tensor), -1) > 0
             and writers.get(id(b.tensor)) == {'mix'}]
    return [b for _, _, b in sorted(found, key=lambda x: x[:2])]


def _halved(section: GroupSection, count: int) -> GroupSection:
    """The section with A in TF32 halves in the first `count` buffers that
    can hold it so (`halvable`): their `mix` steps write both halves of
    every value, and the tiling reads both and splits nothing.  The halves
    take twice the buffer's room, which `fill` weighs."""
    chosen = {id(b.tensor) for b in halvable(section)[:count]}
    if not chosen:
        return section
    return dataclasses.replace(section, intermediates=tuple(
        dataclasses.replace(b, halves=True) if id(b.tensor) in chosen else b
        for b in section.intermediates))


#: A's two halves by B whole, B read in TF32 alone: what an asynchronous
#: engine multiplies where B is staged unsplit (`async_plan`), which only
#: `Options.matrix_tf32_operands` lets a plan do (`tf32_refusal`).
TF32_HALVES_BY_WHOLE = terms.plan('2xtf32', terms.Form(Datatype.TF32, 2),
                                  terms.Form(Datatype.TF32, 1),
                                  order='largest')

#: 6xBF16 on NVIDIA's asynchronous engines (`TileRows.split` `6xbf16`): A's
#: three BF16 terms by B's, the six products above F32's rounding, largest
#: first as 3xTF32's, one accumulator -- 3xTF32's accuracy class there
#: (`terms.ACCURACY`: 0.76 to 0.93 of its error from o6 by the tz2 model).
BF16X6_PLAN = terms.bf16x6('largest')


@functools.lru_cache(maxsize=None)
def bf16x6_2_plan(restart: int):
    """6xBF16 into two accumulators on NVIDIA's asynchronous engines
    (`TileRows.split` `6xbf16/2`): the five products below the leading one
    into partial 1 -- D -- over all of K, the leading (0,0) issued last into
    partial 0 -- D big -- drained into a total of its own every `restart`
    blocks of K (`TileRows.restart`, 0 never); D the total and D big, plus
    D (`terms.Epilogue.SUM`).  Its class by the restart
    (`terms.ACCURACY`): better at 1 and 2, FFMA's at 3, 3xTF32's never."""
    return terms.bf16x6('largest', accumulators=2, restart=restart)


#: 6xBF16 of one accumulator a block (`TileRows.split` `6xbf16/block`,
#: `terms.bf16x6_block`): the six products term by term over the members,
#: the five below the leading one first, into D, which starts from nothing
#: every block and is drained into the staged D's total every block --
#: restart 1, fixed (`Options.matrix_split_restart` is 6xbf16/2's alone).
#: better (`terms.ACCURACY`): 1.03x to 1.12x 6xbf16/2 drained every block
#: by the tz2 model on SeisSol's volume, o6 to o12.
BF16X6_BLOCK_PLAN = terms.bf16x6_block()


def async_plan(stage):
    """The emulated product a step of K of an asynchronous engine (wgmma,
    tcgen05) issues for an F32 product (`terms.TermPlan`): 3xTF32
    (`nvidia.TF32_PLAN`) where B is staged in its halves -- 6xBF16
    (`BF16X6_PLAN`) where in its BF16 terms (`Stage.form`), into two
    accumulators where the split says so (`bf16x6_2_plan`, its restart the
    stage's), into one a block under `6xbf16/block` (`BF16X6_BLOCK_PLAN`);
    A's two halves
    by B's one where B is staged whole (`TF32_HALVES_BY_WHOLE`) -- B read in
    TF32 alone, which only `Options.matrix_tf32_operands` lets a plan do
    (`tf32_refusal`).  A is always in every part: split where it is read,
    or written so.  One accumulator, D, or D and D big."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    if stage.split and stage.form == BF16X6_2:
        return bf16x6_2_plan(stage.restart)
    if stage.split and stage.form == BF16X6_BLOCK:
        return BF16X6_BLOCK_PLAN
    if stage.split and stage.form != '3xtf32':
        return BF16X6_PLAN
    return nvidia.TF32_PLAN if stage.split else TF32_HALVES_BY_WHOLE


def async_terms(stage) -> Tuple[Tuple[int, int], ...]:
    """The products of `async_plan`, as `(A's half, B's half)`."""
    return async_plan(stage).products


def tf32_operands(context) -> bool:
    """Whether the options let an F32 plan read an operand in TF32 alone
    (`Options.matrix_tf32_operands`)."""
    return bool(getattr(context.get_user_options(), 'matrix_tf32_operands',
                        False))


def tf32_refusal(section: GroupSection, context) -> Optional[str]:
    """Why a plan of an F32 section is refused for reading an operand in
    TF32 alone -- an asynchronous step whose products are not 3xTF32's
    three (`async_terms`), B staged whole -- or None: the plan keeps F32's
    accuracy, the section is not F32, or the options let it trade
    (`Options.matrix_tf32_operands`).  The fill rule takes no plan this
    refuses, and the generator checks the plan it lowers again: a change
    of the fill cannot bring the trade back without the option.  Its
    split's products all: 3xTF32's three, 6xBF16's six (`Stage.form`)."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    if section.dtype is not Datatype.F32 or tf32_operands(context):
        return None
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        for p in step.products:
            if p.kind is not Kind.OPERATOR:
                continue
            stage = section.stage(p.first.tensor, (p.rows, p.depth))
            full = set(BF16X6_PLAN.products if stage.form != '3xtf32'
                       else nvidia.TF32_TERMS)
            if set(async_terms(stage)) != full:
                return (f'{step.lowering} would read {p.first.tensor.alias} '
                        f'in TF32 alone, two of 3xTF32\'s three products '
                        f'(about 2^-11 relative a product against 2^-22): '
                        f'it needs Options.matrix_tf32_operands')
    return None


def prefer_mma_sync(asynchronous_elements: int, mma_elements: int,
                    cap: int) -> bool:
    """Whether the fill rule takes mma_sync's group over the asynchronous
    engine's, both keeping F32's accuracy: where mma_sync holds the larger
    group -- counted to at most `cap`, the most the asynchronous engine
    takes of the section at all (`engine_elements`: tcgen05's 128 lanes,
    wgmma's whole warpgroups), so that its lane limit alone does not give
    a section to mma_sync.  A rule of thumb standing in for the cost
    model, which is to replace this function: what the asynchronous
    engine at a smaller group costs against mma_sync at a larger one is
    measured nowhere yet (11-21)."""
    return min(mma_elements, cap) > asynchronous_elements


def matrix_enabled(context) -> bool:
    """Whether operator steps are tiled on the matrix engines:
    `Options.tensor_cores` where it is set, `MATRIX` where it is not."""
    asked = context.get_user_options().tensor_cores
    return MATRIX if asked is None else bool(asked)


def _cell(tensor, row: int, col: int) -> int:
    """The storage index of `(row, col)` of a dense operator stored column
    by column over its bounding box -- what `compute.multi_element` reads
    it at."""
    lower = [int(x) for x in tensor.bbox.lower()]
    return (row - lower[0]) + (col - lower[1]) * int(tensor.bbox.sizes()[0])


def nonzero_terms(step: Step) -> Optional[Terms]:
    """An operator step's products by their operators' nonzeros (`Terms`),
    or None where an operator does not carry its numbers.

    The pattern is the operator's own (`Tensor.nonzero_pattern`: its
    numbers, intersected with what it stores) within the product's window;
    the numbers a kernel multiplies by stay the ones in the operator's
    memory.  The rows go in the order of their nonzeros over all the step's
    products, the most first, ties by the row."""
    per = []
    for p in step.products:
        tensor = p.first.tensor
        if not tensor.has_values():
            return None
        pattern = tensor.nonzero_pattern
        (r0, r1), (k0, k1) = p.rows, p.depth
        per.append({i: [k for k in range(k0, k1) if pattern.is_nz((i, k))]
                    for i in range(r0, r1)})
    lo, hi = step.rows
    count = {i: sum(len(rows.get(i, ())) for rows in per)
             for i in range(lo, hi)}
    order = tuple(sorted((i for i in range(lo, hi)
                          if step.assigns or count[i]),
                         key=lambda i: (-count[i], i)))
    return Terms(
        order,
        tuple(tuple(len(rows.get(i, ())) for i in order) for rows in per),
        tuple(tuple(k for i in order for k in rows.get(i, ()))
              for rows in per),
        tuple(tuple(_cell(p.first.tensor, i, k) for i in order
                    for k in rows.get(i, ()))
              for p, rows in zip(step.products, per)))


def engine_elements(section: GroupSection, elements: int) -> Optional[int]:
    """The largest group of at most `elements` the section's asynchronous
    steps take, or None where none of at least `MIN_ELEMENTS` does: wgmma
    a whole number of warpgroups -- a warp an element, `WARPGROUP_WARPS` of
    them a warpgroup -- since its tiles are a warpgroup's, every warpgroup
    taking them in the same trips; tcgen05 the group's rows of each step,
    its elements by the destination's columns, on its `TCGEN05_ROWS` lanes,
    which four warps hold.  A section without them takes any group."""
    for step in section.steps:
        if step.lowering == 'wgmma':
            elements -= elements % WARPGROUP_WARPS
        elif step.lowering == 'tcgen05':
            elements = min(elements,
                           TCGEN05_ROWS // (step.cols[1] - step.cols[0]))
    return elements if elements >= MIN_ELEMENTS else None


def async_staging(context) -> bool:
    """Whether a trip stages its dense operands by asynchronous copies,
    which `pir.wrap` can take a trip ahead: NVIDIA's `cp.async`
    (`Target.async_copy_path`).  AMD's LDS-DMA writes a wave's lanes past
    one base, which a box over its pitch is not to the emitter; there, as
    where there is no such path, a trip stages by loads and stores."""
    return (getattr(context.target.hw, 'vendor', None) == 'nvidia'
            and context.target.async_copy_path())


#: The warps a block's producer takes: one, whose first lane issues and
#: whose lanes take an element each (`compute.multi_element`).
PRODUCER_WARPS = 1

#: The slots of a producer's ring the fill rule tries, the deepest first.
PRODUCER_SLOTS = (3, 2)

#: Registers of the SM a block holds where one block is resident, which a
#: kernel's warpgroups share (`register_budgets`).
SM_REGISTERS = 65536


def register_budgets(group: 'ElementGroup') -> Optional[Tuple[int, int,
                                                               int]]:
    """`(entry, producer, elements)`: the registers a thread holds at the
    kernel's entry -- the block's warps sharing the SM's alike -- and from
    the moves on, a producer's and an element warp's, where the section
    moves them (`GroupSection.registers`): the producer's warpgroup gives
    what it does not keep to the element warps' (`setmaxnreg`, a multiple
    of eight from 24 to 256).  None where nothing moves, or where the
    element warps would gain nothing.

    What the moves draw on is the block's own allocation, `entry`
    registers a thread of it, and not the SM's: the pool `setmaxnreg`
    moves registers within is the block's and zero-sum, and an `inc` past
    it waits forever.  So the element warps share what the block holds at
    its entry less what the producer keeps -- the roles' rule
    (`pir.roles.register_budgets`), the producer and the element warps
    two roles of the block."""
    from tensorforge.backend.pir.roles import register_budgets as moves
    keep = group.section.registers
    if not keep or not group.section.ring:
        return None
    found = moves((('producer', 32 * group.producers),
                   ('elements', 32 * group.elements)), {'producer': keep},
                  registers=SM_REGISTERS)
    if found is None:
        return None
    entry, budgets = found
    return entry, budgets['producer'], budgets['elements']


#: The warps of the three roles' operator producer, and of their mma role
#: on tcgen05: a warpgroup, whose four warps reach the four quarters of
#: tensor memory's lanes (`Options.matrix_roles`).
OPERATOR_WARPS = 1
MMA_WARPS = 4


def roles_asked(context) -> str:
    """The roles the options ask the block in (`Options.matrix_roles`)."""
    return context.get_user_options().matrix_roles

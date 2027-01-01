# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the multi-element layout computes, as values: the operands a section
reads and writes by their `Role`, its `Product`s and the `Step`s they are
lowered in, the shared memory a block stages them through (`Buffer`,
`Stage`), and the section itself (`GroupSection`), with the rows and columns
its steps reach (`Cones`) and what the tables know it by (`slot_signature`,
`operator_work`, `output_columns`).

Nothing here decides anything.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
from dataclasses import dataclass, field
from typing import (TYPE_CHECKING, Dict, FrozenSet, List, NamedTuple, Optional,
                    Sequence, Set, Tuple)

from tensorforge.common.basic_types import Datatype

if TYPE_CHECKING:
    from tensorforge.plan.element_group.tile import TileRows


#: The largest extent of a `SMALL` operand along either axis: an element's
#: own matrix wider than this is no operator over its quantities.
SMALL_EXTENT = 32

#: The group's size by the extent of the basis the section's group operands
#: run over and the precision: what the design settles on for the matrix
#: engines -- for the volume, M = 9E rows of the element-outer product.  A
#: section takes the entry of the smallest basis that holds its own,
#: `DEFAULT_ELEMENTS` past the table.
ELEMENTS = {
    (20, Datatype.F32): 32, (20, Datatype.F64): 16,
    (56, Datatype.F32): 16, (56, Datatype.F64): 16,
    (120, Datatype.F32): 14, (120, Datatype.F64): 8,
}
DEFAULT_ELEMENTS = 16

#: The smallest group worth a block: below it the operator is staged for
#: too few elements to pay for the staging.
MIN_ELEMENTS = 4

#: A warp's lanes in the warp form (`ElementGroup.threads`): the `mix` form
#: takes an element's columns a thread each, at most as many.
WARP_LANES = 32

#: Bytes of a block's shared memory left to the rest of the kernel -- the
#: arena's own windows -- when the group's staging is sized.
SHARED_RESERVE = 1024

#: Bytes of an element's entry in a pointer table (`pointer_tables`): a
#: global address.
POINTER_BYTES = 8

#: The layout's deployment switch for the matrix engines: an operator step
#: is tiled on them where `Options.tensor_cores` asks for it, or where the
#: option is not set and this is on.  On: the layout exists for them, and
#: whether a kernel takes it is an option of its own
#: (`Options.multi_element`).
MATRIX = True

#: The layout's switch for A in TF32 halves (`Buffer.halves`): the fill rule
#: takes them, where the group has the room, only where this is on.  Off: on
#: GH200 they cost the 3xTF32 tiling 12.6 % at o6 F32 and 3.8 % at o8 against
#: the split at every read (11-21).  The walk reads A again for every N tile it
#: keeps, so the halves read it twice as often from shared memory, the HMMAs
#: waiting on ldmatrix where a split hid its latency, and their room shrinks
#: L1 to 22 kB; the FP32 split they spare is cheap there.  On sm_120 they were
#: even.  Kept for what reads A split from shared memory itself (wgmma,
#: tcgen05) and for A held in registers across a warp's N tiles, read once.
HALVES = False

#: The targets the layout is written for: a backend, and the vendor it runs
#: on there.  SYCL is DPC++ under SPMD on Intel, whose kernels state their
#: sub-group (`Target.pinned_sub_groups`): the lanes form's warp is one, and
#: the fences in a range's code are sub-group barriers under a condition
#: only whole sub-groups take.  The explicit vector, and AdaptiveCpp, whose
#: device picks the sub-group, are not.
TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'), ('oneapi', 'intel'))


class Role(enum.Enum):
    """What an element of the batch has of an operand (see the module)."""

    OPERATOR = 'operator'
    GROUP = 'group'
    SMALL = 'small'
    INTERMEDIATE = 'intermediate'
    #: A scalar factor of a scaled copy, passed by value (`Kind.SCALE`).
    SCALAR = 'scalar'


class Kind(enum.Enum):
    """A product, by its operands (see the module)."""

    OPERATOR = 'operator'
    MIXING = 'mixing'
    #: `dest (+)= first`, or `dest (+)= first * s` with `s` a scalar factor
    #: (`second`, None for a plain copy): elementwise, on the window of
    #: `first`.  Into an element's tensor a chained section's copy
    #: (`GroupSection.phases`); into an intermediate a value the lanes forms
    #: compute where it is read (`Cones`, `lanes_only`).
    SCALE = 'scale'


Range = Tuple[int, int]


def _range(sub, axis: int) -> Range:
    return int(sub.bbox.lower()[axis]), int(sub.bbox.upper()[axis])


def _union(ranges: Sequence[Range]) -> Range:
    return min(r[0] for r in ranges), max(r[1] for r in ranges)


def _covers(outer: Range, inner: Range) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


class Flag(NamedTuple):
    """One term of the condition an operation runs under (`plan.descriptions.
    GuardLiteral`): that a number of the element's own is true, or that it is
    not (`negated`), or so a `bit` of the number.  No operation of the kernel
    writes it."""

    view: object
    negated: bool
    bit: Optional[int] = None


def condition(when: Sequence[Flag]) -> FrozenSet:
    """What a condition says, whatever order its terms are in: two that are
    equal hold for the same elements."""
    return frozenset((id(flag.view.tensor), tuple(flag.view.offset),
                      flag.negated, flag.bit) for flag in when)


@dataclass(frozen=True)
class Product:
    """One product of the section, `dest (+)= first x second` with
    `dest(i, j) = sum_k first(i, k) second(k, j)`, and its kind -- or a
    scaled one, `dest (+)= s first x second` (`scalar`).

    The views are the description's (`SubTensor`); `rows`, `cols` and
    `depth` are the ranges of `i`, `j` and `k` it runs over."""

    descr: object
    kind: Kind
    first: object
    second: object
    dest: object
    add: bool
    #: A scaled product's factor, a view over no axis (`_product_factor`):
    #: yateto's alpha -- a number the description holds, or a scalar the
    #: kernel is handed (`Role.SCALAR`) -- None for a product of the two
    #: alone.  A scaled copy's factor is its `second`.
    scalar: object = None
    #: The condition it runs under, () where that is none.
    when: Tuple[Flag, ...] = ()
    #: How many columns further on than `cols`, those the lanes hold of what
    #: it reads, the ones of `dest` lie that it writes: of a slice.
    shift: int = 0

    @property
    def rows(self) -> Range:
        return _range(self.dest, 0)

    @property
    def cols(self) -> Range:
        return _range(self.dest, 1)

    @property
    def depth(self) -> Range:
        return _range(self.first, 1)

    @property
    def group(self):
        """The group operand: what the product's rows run over."""
        return self.second if self.kind is Kind.OPERATOR else self.first

    @property
    def operands(self) -> Tuple:
        """The views the product reads: both, or a plain copy's one."""
        return tuple(sub for sub in (self.first, self.second)
                     if sub is not None)

    @property
    def other(self):
        """The operator, or the small operand."""
        return self.first if self.kind is Kind.OPERATOR else self.second


@dataclass(frozen=True)
class Terms:
    """An operator step's products by their operators' nonzeros: what the
    sparse `fma` form walks (`compute.multi_element`) in place of the
    operators' boxes.

    `order` is the destination's rows in the order the lanes take them: by
    how many nonzeros the step's products have in a row, the most first,
    each row's columns side by side -- so that the lanes of a warp, about
    four rows of their element's columns, walk rows of about one length.
    An accumulating step leaves the rows without any out; an assigning one
    keeps them, to write their zeros.  Per product, in the step's order:
    `counts[p][s]` nonzeros at row `order[s]`, and over all of them, row
    after row of `order`, their contraction indices `cols[p]` and their
    cells in the operator's storage `cells[p]`."""

    order: Tuple[int, ...]
    counts: Tuple[Tuple[int, ...], ...]
    cols: Tuple[Tuple[int, ...], ...]
    cells: Tuple[Tuple[int, ...], ...]

    @property
    def entries(self) -> int:
        """The nonzeros of all products: the tables' length."""
        return sum(len(c) for c in self.cols)

    def base(self, product: int) -> int:
        """Where a product's nonzeros start in the tables."""
        return sum(len(c) for c in self.cols[:product])

    @property
    def stride(self) -> int:
        """Entries of a row's data: the row, then each product's first
        nonzero and count."""
        return 1 + 2 * len(self.counts)

    def rows_table(self) -> Tuple[int, ...]:
        """The row data, `stride` entries a row of `order`."""
        firsts = []
        for p, counts in enumerate(self.counts):
            at, mine = self.base(p), []
            for n in counts:
                mine.append(at)
                at += n
            firsts.append(mine)
        return tuple(x for s, row in enumerate(self.order)
                     for x in (row, *(v for p in range(len(self.counts))
                                      for v in (firsts[p][s],
                                                self.counts[p][s]))))

    @property
    def volume(self) -> int:
        """Elements of the block's arena the tables take: a value and an
        index a nonzero, and the row data -- an index takes an element of
        the arena's type whatever its own width (`pir.allocate`)."""
        return 2 * self.entries + len(self.order) * self.stride


@dataclass(frozen=True)
class Step:
    """Products into one destination, lowered together (see the module).

    The first may assign; every other accumulates.  `rows` and `cols` are
    the union of the products' windows of the destination, each product
    adding only into its own.  `lowering` is the fill rule's: `fma` for an
    operator product so far, `rows` for a mixing one.  `terms` are the
    operators' nonzeros where an `fma` step reads only those (`lower`)."""

    products: Tuple[Product, ...]
    lowering: str
    terms: Optional[Terms] = None
    #: How a matrix step adds D into its output where not by a reduction a
    #: cell: `bulk`, a bulk reduction a column of the element's output;
    #: `box`, one over its whole box (`Options.matrix_output`,
    #: `output_refusal`); '' by a reduction a cell.
    output: str = ''

    @property
    def kind(self) -> Kind:
        return self.products[0].kind

    @property
    def dest(self):
        return self.products[0].dest.tensor

    @property
    def when(self) -> Tuple[Flag, ...]:
        """The condition its products run under, one for all."""
        return self.products[0].when

    @property
    def shift(self) -> int:
        """How far the columns it writes are moved, one for all."""
        return self.products[0].shift

    @property
    def assigns(self) -> bool:
        return not self.products[0].add

    @property
    def rows(self) -> Range:
        return _union([p.rows for p in self.products])

    @property
    def cols(self) -> Range:
        return _union([p.cols for p in self.products])

    def reads(self) -> List:
        return [sub.tensor for p in self.products for sub in p.operands]


@dataclass(frozen=True)
class Buffer:
    """The group's copy of one operand in shared memory: per element, the
    box `rows` x `cols` of it, column by column -- an element's rows of a
    group operand side by side, its basis contiguous -- and the elements
    one after another.

    `stride` is how far one column starts from the next where a reader
    wants more than the box's rows -- the matrix tiling's ldmatrix, whose
    rows are 16 bytes, and the `mix` form, which reads a column 16 bytes at
    a time (`_pitched`); `pitch` is the distance either way.
    The elements past the rows are padding, zero.

    `halves`: the buffer holds each value as the two TF32 halves the 3xTF32
    tiling multiplies, split once by the step that writes it rather than by
    the tiling at every read (`_halved`).  The upper halves are laid out as
    the values would be, the lower ones the same way after the whole
    group's upper ones (`half_offset`): each half's rows of a group lie on
    the banks as the values' would, across elements too -- a block per
    element instead would set the next element's rows a block further
    along, which in a fragment's eight rows over an element's end meets a
    bank group twice."""

    tensor: object
    role: Role
    rows: Range
    cols: Range
    stride: int = 0
    halves: bool = False
    #: An intermediate the star step folded into its reader writes where
    #: the engine reads A, never into shared memory as values
    #: (`GroupSection.star`): no room of the group's.
    held: bool = False

    @property
    def height(self) -> int:
        return self.rows[1] - self.rows[0]

    @property
    def pitch(self) -> int:
        return self.stride or self.height

    @property
    def per_element(self) -> int:
        """How far one element's box starts from the next's: its columns
        over the pitch -- of the upper halves, where the buffer holds
        `halves`."""
        return self.pitch * (self.cols[1] - self.cols[0])

    @property
    def room(self) -> int:
        """What an element takes of the group's buffer: its box, and as
        much again for the lower halves where the buffer holds them --
        nothing where the buffer is held by the engine (`held`)."""
        if self.held:
            return 0
        return self.per_element * (2 if self.halves else 1)

    def half_offset(self, elements: int) -> int:
        """Where a cell's lower TF32 half is from its upper one, in a group
        of `elements`: past the upper halves of the whole group."""
        return elements * self.per_element


@dataclass(frozen=True)
class Stage:
    """A batch-constant operator in the block's shared memory, staged once a
    block: as stored (`window` None), for the FMA forms, or as one matrix
    product's B.

    B is the product's window of the operator, transposed onto the
    instruction's axes -- `B(k, n) = K(n0 + n, k0 + k)`, `k0` the window's
    first column, `n0` the step's first row -- zero wherever the product
    has no entry, the contraction padded to `depth` (a multiple of the
    instruction's `k`) and the step's rows to `width` (of its n, 8).  The
    zeros past the window's contraction are load-bearing: the tilings'
    padded steps of K multiply them by the group's rows past the product's
    depth, and an input's padding there holds its column's first row, not
    zero (`compute.multi_element.MultiElementSection._stage`) -- so every
    engine's B has them, staged or streamed through a ring.  It is
    stored in the order the instruction's fragments are read: tile after
    tile of `k` x 8, and in a tile lane after lane, each lane's registers
    of B side by side (`regs`) -- one load a lane and fragment.  `split`
    stores each value as its two TF32 halves, the upper ones first, which
    the 3xTF32 products then read prepared (`fill`).

    The tiles are those of `tiles`, `(kt, nt)` on the stage's grid -- K
    from the window's first column in steps of `k`, N from `n0` in steps
    of 8 -- in the order stored: only those where the operator has an entry
    in the window of a product the stage serves (`kept_tiles`), so that a
    tile of zeros is neither stored nor multiplied.  `n0` is the grid's
    origin: the step's first row, or that rounded down to a tile
    (`_staged`'s `aligned`), where a consumer's tiles have to line up with
    another step's.

    An asynchronous engine reads B through a descriptor instead (`order`
    `canonical`, `ASYNC_LOWERINGS`): the canonical K-major layout of core
    matrices, eight rows of N by four TF32 of K, 128 contiguous bytes each,
    the ones along K 128 bytes apart and those along N `depth` x 32
    (`canonical_offset`); split, the upper halves' layout whole, then the
    lower halves'.  Whole: its descriptors walk every tile, and its N grid
    is the step's first row on, D's columns the step's rows.  Split in
    6xBF16 (`form`, the high-order tile's `TileRows.split`), three parts of
    BF16 terms in turn, a core matrix eight rows by eight terms of K, those
    along N `depth` x 16 bytes apart, the terms two to a 32-bit word.

    `prepared`: such a B, split, made at generation from the description's
    numbers (`Options.matrix_ring` `prepared`) -- the operator carries them
    -- in the order the engine reads it, a table of the generated file
    (`prepared_table`) the block copies by bulk copies: once, where the
    stage is resident; a chunk at a time through the step's prepared ring
    (`ring_chunks`), where it is streamed.  The operator's own memory is
    not read for it."""

    tensor: object
    window: Optional[Tuple[Range, Range]] = None
    n0: int = 0
    depth: int = 0
    width: int = 0
    k: int = 0
    split: bool = False
    tiles: Tuple[Tuple[int, int], ...] = ()
    #: `fragments` (`mma_sync`, `dmma`) or `canonical` (`ASYNC_LOWERINGS`).
    order: str = 'fragments'
    #: Streamed through the step's ring rather than staged whole ahead of
    #: the loop (`RING_SLOTS`, `ring_volume`): nothing of it is in shared
    #: memory between the trips.
    streamed: bool = False
    #: Prepared at generation and bulk-copied (see above).
    prepared: bool = False
    #: The split, where `split` holds the stage in parts (`SPLITS`): the
    #: high-order tile's for an asynchronous step, 3xTF32 otherwise.
    form: str = '3xtf32'
    #: The blocks of K the leading accumulator of `6xbf16/2` lives between
    #: two drains (`TileRows.restart`, `async_plan`); 0 otherwise.
    restart: int = 0

    @property
    def parts(self) -> int:
        """The parts a value is held in: its split's (`SPLIT_PARTS`), one
        where the stage holds it whole."""
        return SPLIT_PARTS[self.form] if self.split else 1

    @property
    def size(self) -> int:
        """Bytes of a part's element: a BF16 term's two, a float's or a
        TF32 half's four."""
        return SPLIT_BYTES[self.form] if self.split else 4

    @property
    def regs(self) -> int:
        """A lane's registers of B a fragment, both halves where split."""
        return (self.k // 4) * (2 if self.split else 1)

    @property
    def volume(self) -> int:
        if self.window is None:
            return int(self.tensor.storage_volume())
        if self.streamed:
            return 0
        if self.order == 'canonical':
            # In four-byte words: BF16's terms two to a word.
            return self.parts * self.depth * self.width * self.size // 4
        return len(self.tiles) * self.k * 8 * (2 if self.split else 1)

    def tile(self, kt: int, nt: int) -> int:
        """Where B's tile `(kt, nt)` is stored, in tiles, or -1 where the
        stage leaves it out: a tile of zeros."""
        try:
            return self.tiles.index((kt, nt))
        except ValueError:
            return -1

    def canonical_offset(self, n: int, k: int) -> int:
        """Where `B(k, n)` is in the canonical K-major layout (`order`
        `canonical`): its core matrix's eight rows of N, its sixteen bytes
        of K -- four TF32, eight BF16 terms --, then its place in it, row
        by row -- one part's layout, in the part's elements."""
        e = 16 // self.size
        return ((n // 8) * self.depth * 8 + (k // e) * 8 * e + (n % 8) * e
                + k % e)

    @property
    def leading(self) -> int:
        """Bytes between core matrices next to each other along K, the
        descriptor's leading byte offset: one core matrix, 128."""
        return 128

    @property
    def stride(self) -> int:
        """Bytes between core matrices next to each other along N, the
        descriptor's stride byte offset: eight rows of the whole depth."""
        return self.depth * 8 * self.size


@dataclass(frozen=True)
class Phase:
    """A phase of a chained section (`GroupSection.phases`): its mixing
    and operator steps into one output of the element (`main`, none in a
    phase of copies alone), and the scaled copies (`scales`) that read that
    output -- or, without `main`, what no step writes."""

    main: Tuple['Step', ...]
    scales: Tuple['Step', ...]


@dataclass(frozen=True)
class Alike:
    """Phases of a chained section that do for every member of a family what
    they do for its first, and are there for that one alone
    (`alike.written_once`): what SeisSol's cells hand to their first face,
    say, for all four.  An element goes through them for each member that it
    takes part in, one after the other, whichever another element of the warp
    is at (`multi_element.turns`)."""

    #: Its steps are `GroupSection.steps` from `first` up to `end`.
    first: int
    end: int
    #: By member, the condition that an element takes part in it under.
    whens: Tuple[Tuple[Flag, ...], ...]
    #: For a tensor of the first member's own, by its `id`, those of all.
    own: Dict[int, Tuple[object, ...]] = field(compare=False)
    #: For a row that the first member reads of a tensor that all of them
    #: read, by the tensor's `id`, the rows that they do.
    rows: Dict[int, Dict[int, Tuple[int, ...]]] = field(compare=False)

    def united(self, tensor: int) -> Set[int]:
        """The rows any member reads of the tensor of that `id`."""
        return {row for rows in self.rows[tensor].values() for row in rows}

    def held(self, tensor: int) -> int:
        """The numbers that a lane has in registers of the tensor of that `id`
        where it holds what any member reads: every such row, and those that
        stand for the first's."""
        return len(self.united(tensor)) + sum(
            len(set(rows)) > 1 for rows in self.rows[tensor].values())

    def shape(self) -> Tuple:
        """What of it a section's lowering depends on
        (`GroupSection.shape`)."""
        return (self.first, self.end,
                tuple(tuple(map(_said, when)) for when in self.whens),
                tuple(tuple(t.alias for t in members)
                      for members in self.own.values()),
                tuple(tuple(sorted(each.items()))
                      for each in self.rows.values()))


def _said(flag: Flag) -> Tuple:
    return (flag.view.tensor.alias, tuple(flag.view.offset), flag.negated,
            flag.bit)


def _feeding(run: Sequence['Step']) -> Set[int]:
    """The `id`s of the steps of `run` whose values its last step reads,
    directly or through other steps of `run`: a product reads the value the
    last step ahead of it wrote, and a step that adds onto an intermediate
    reads the one before it as well (`Cones.prior`).  Every step of `run`
    where one left out reads an intermediate a kept step writes after it:
    moved behind, it would read the later value."""
    needed = {id(run[-1])}
    wanted = {id(t) for t in run[-1].reads()}
    for step in reversed(run[:-1]):
        if not step.dest.is_tmp or id(step.dest) not in wanted:
            continue
        needed.add(id(step))
        if step.assigns:
            wanted.discard(id(step.dest))
        wanted |= {id(t) for t in step.reads()}
    for i, step in enumerate(run):
        if id(step) in needed:
            continue
        reads = {id(t) for t in step.reads() if t.is_tmp}
        if any(id(later.dest) in reads for later in run[i + 1:]
               if id(later) in needed):
            return {id(s) for s in run}
    return needed


@dataclass(frozen=True)
class GroupSection:
    """A section as the multi-element layout runs it (`classify`): its
    steps in order, the operators staged once, the element's operands
    staged a trip (`inputs`), the intermediates, and the outputs."""

    steps: Tuple[Step, ...]
    operators: Tuple[object, ...]
    inputs: Tuple[Buffer, ...]
    intermediates: Tuple[Buffer, ...]
    outputs: Tuple[object, ...]
    dtype: Datatype
    #: The operators as the block stages them (`Stage`, `lower`).
    stages: Tuple[Stage, ...] = ()
    #: How many of the inputs, in the order a trip stages them, take a
    #: second stage: those `pir.wrap` may copy a trip ahead (`lower`).
    doubled: int = 0
    #: The scaled copies' factors, scalars passed by value (`Kind.SCALE`).
    scalars: Tuple[object, ...] = ()
    #: The slots of the ring a producer warp fills the inputs through, its
    #: trips ahead of the element warps' (`producer_refusal`); 0 where each
    #: element's warp stages its own element.
    ring: int = 0
    #: The registers a thread of the producer keeps where its warpgroup
    #: gives the rest to the element warps (`register_budgets`), 0 where
    #: every warp keeps what the kernel's entry gives it.
    registers: int = 0
    #: The prepared operator ring of the steps whose B streams prepared
    #: (`Stage.prepared`, `Options.matrix_ring_slots`, `matrix_ring_rows`):
    #: its slots and the rows of K a piece of a product holds; 0 where no
    #: stage streams prepared.
    ring_slots: int = 0
    ring_rows: int = 0
    #: How many chunks the products hold a slot of the prepared ring for
    #: (`Options.matrix_ring_hold`, `ring_hold`); 0 where each engine
    #: holds its own (`RING_HOLDS`).
    ring_hold: int = 0
    #: `engine` where the star step is folded into the asynchronous steps
    #: that read its intermediates as A (`Options.matrix_star`, `fuse`):
    #: those steps compute A themselves, a block of K of every product at a
    #: time, into the engine's operand memory (`Buffer.held`).
    star: str = ''
    #: Why the fill rule took mma_sync over the target's asynchronous
    #: engine, for the kernel's comment (`precision_notes`); '' where it
    #: did not.
    engine_note: str = ''
    #: `three` where the block runs the section in three roles of its warps
    #: (`Options.matrix_roles`, `roles_refusal`): the element warps
    #: staging and computing A, an operator producer behind them, and the
    #: warpgroup that issues and writes D behind that; '' where the element
    #: warps do everything.
    roles: str = ''
    #: The high-order tile's rows where the section takes it (`TileRows`,
    #: `Options.matrix_tile`): on wgmma the block's own layout -- consumer
    #: warpgroups over dense rows and producer warps, no warp an element's --
    #: and on tcgen05 the three roles' (`roles`); None elsewhere.
    tile: Optional['TileRows'] = None
    #: Whether an output's products were handed over as a sum an
    #: intermediate gathers, which the output takes once (`_gathered`): the
    #: value it held is added last then, whatever the form.
    gathered: bool = False
    #: What the slot form's lanes compute by rows ahead of the steps, which
    #: read it as tensors nothing stores (`rowpart.RowPart`); None where the
    #: lanes hold a quantity throughout.
    rows: Optional[object] = None
    #: And behind them, of what they leave in shared memory for it.
    tail: Optional[object] = None
    #: The phases that stand for those of every member of a family.
    alike: Tuple[Alike, ...] = ()

    @property
    def chained(self) -> bool:
        """Whether the section reads back an output it wrote, or copies one
        scaled -- or reads a tensor of the element it then adds into: phases
        one after another (`phases`), each reading what the ones before it
        wrote -- SeisSol's derivative, an order a phase.  A scaled copy into
        an intermediate is no such copy: a value its readers compute
        (`Cones`), the nodal branch's jump of a face's two traces.  And one
        with a step under a condition, which its phase asks for, or that
        moves the columns it writes."""
        written = {id(s.dest) for s in self.steps if not s.dest.is_tmp}
        return self.tail is not None or any(
            s.when or s.shift for s in self.steps) or any(
            s.kind is Kind.SCALE and not s.dest.is_tmp
            for s in self.steps) or any(
            id(t) in written for s in self.steps for t in s.reads())

    def phases(self) -> Tuple['Phase', ...]:
        """The section as its phases run (`Phase`): a phase of the scaled
        copies that come after no other step's write of what they read or
        write, first, where there are such; then each run of steps into an
        output of the element -- the mixing steps and the operator steps
        that read them, and the scaled copies into intermediates they read
        -- with the scaled copies after it that read or add
        to what it, or a copy after it, wrote: SeisSol's Taylor sum of an
        order, a kernel's `Q += P` after the product into `Q`.  An output is
        whole when its phase ends: a later phase reads it from where it was
        written.  An element's tensor read and then added into (`classify`)
        is read by phases ahead of the first that adds into it: the nodal
        branch's fused predictor reads `Q` in the copies' phase and the first
        order's, and adds each order's term into it in that order's phase.
        A run's phase holds the steps whose values its output step reads
        (`_feeding`), by data flow and not by where `_steps` closed them: a
        step that waits for a later output step's phase is the Bernstein
        basis' predictor's volume sum, as SeisSol hands it over, which closes
        ahead of the time integral's step and is read by `Q`'s alone."""
        first: List['Step'] = []
        runs: List[List] = []
        run: List['Step'] = []
        # The phase that last wrote each tensor of the element: -1 the
        # copies' own, else a run's (`runs`).
        writer: Dict[int, int] = {}
        for step in self.steps:
            if step.kind is Kind.SCALE and not step.dest.is_tmp:
                at = max((writer.get(id(t), -1) for t in (
                    step.products[0].first.tensor, step.dest)), default=-1)
                (first if at < 0 else runs[at][1]).append(step)
                writer[id(step.dest)] = at
                continue
            run.append(step)
            if not step.dest.is_tmp:
                # The steps of the run whose values the output step reads,
                # through the run's intermediates (`_feeding`): the rest wait
                # for the output step that reads them -- the Bernstein basis'
                # volume sums, which close after the time integral's step.
                mine = _feeding(run)
                writer[id(step.dest)] = len(runs)
                runs.append([tuple(s for s in run if id(s) in mine), []])
                run = [s for s in run if id(s) not in mine]
        if run:
            runs.append([tuple(run), []])
        phases = [Phase((), tuple(first))] if first else []
        return tuple(phases + [Phase(main, tuple(scales))
                               for main, scales in runs])

    def phase_section(self, phase: 'Phase') -> 'GroupSection':
        """The section of one phase's mixing and operator steps, into its
        one output."""
        return dataclasses.replace(self, steps=phase.main,
                                   outputs=(phase.main[-1].dest,), alike=())

    def in_turn(self, phase: 'Phase') -> Optional[Alike]:
        """The family whose members the phase is there for, or None."""
        one = (phase.main or phase.scales)[0]
        return next((each for each in self.alike if any(
            step is one for step in self.steps[each.first:each.end])), None)

    @property
    def others(self) -> List[object]:
        """The tensors of the families' members that no step names."""
        out: List[object] = []
        for each in self.alike:
            for members in each.own.values():
                out += [t for t in members[1:]
                        if not any(o is t for o in out)]
        return out

    @property
    def products(self) -> List[Product]:
        return [p for s in self.steps for p in s.products]

    @property
    def flags(self) -> List[object]:
        """The tensors that say whether an element's steps run."""
        out: List[object] = []
        for when in (*(p.when for p in self.products),
                     *(when for each in self.alike for when in each.whens)):
            for flag in when:
                if not any(t is flag.view.tensor for t in out):
                    out.append(flag.view.tensor)
        return out

    @property
    def pointer_tables(self) -> Tuple[object, ...]:
        """The outputs a matrix step adds into: the block keeps a table of
        the group's pointers to each, every warp its element's -- a tile's
        rows are several elements', and the lane that holds a cell of D adds
        it through its row's element's pointer."""
        return tuple(t for t in self.outputs
                     if any(s.dest is t and s.lowering in MATRIX_LOWERINGS
                            for s in self.steps))

    @property
    def basis(self) -> int:
        """The largest extent of the basis the group operands run over: what
        sizes the group (`ELEMENTS`)."""
        return max([s.rows[1] for s in self.steps]
                   + [b.rows[1] for b in self.inputs + self.intermediates
                      if b.role is not Role.SMALL])

    def buffer(self, tensor) -> Buffer:
        """The group's buffer of `tensor`, an input or an intermediate."""
        for b in self.inputs + self.intermediates:
            if b.tensor is tensor:
                return b
        raise KeyError(tensor.alias)

    def stage(self, tensor, window=None) -> Stage:
        """The staged form of an operator: as stored, or one window's B."""
        for st in self.stages:
            if st.tensor is tensor and st.window == window:
                return st
        raise KeyError((tensor.alias, window))

    def role(self, tensor) -> Role:
        if any(t is tensor for t in self.operators):
            return Role.OPERATOR
        if any(t is tensor for t in self.outputs):
            return Role.GROUP
        return self.buffer(tensor).role

    def shape(self) -> Tuple:
        """What the section's lowering depends on, in the description's
        terms: two classifications of one section agree on it."""
        return tuple((s.kind, s.lowering, s.dest.alias, s.assigns,
                      tuple((p.first.tensor.alias,
                             None if p.second is None
                             else p.second.tensor.alias,
                             p.rows, p.cols, p.depth) for p in s.products),
                      s.terms, s.output, tuple(map(_said, s.when)), s.shift)
                     for s in self.steps) + tuple(
                         (n, *part.shape())
                         for n, part in enumerate((self.rows, self.tail))
                         if part is not None) + tuple(
                             each.shape() for each in self.alike)

    @property
    def by_rows(self) -> List[object]:
        """What the lanes compute by rows, ahead of the steps and behind
        them."""
        return [part for part in (self.rows, self.tail) if part is not None]


def unstored(tensor) -> bool:
    """Whether `tensor` is an order of a chain that nothing stores
    (`_unstored_orders`): the lanes of the slot form hold it in registers or
    in shared memory, and no other form of the layout takes the section."""
    return getattr(tensor, 'unstored', False)


def unread(tensor) -> bool:
    """Whether no pass of the layout finds `tensor` in the element's memory:
    nothing stores it (`unstored`), or some elements have no place for it
    (`Tensor.optional`)."""
    return unstored(tensor) or tensor.optional


def why_unread(tensor) -> str:
    """What a refusal says of a tensor that no pass finds in memory
    (`unread`)."""
    return (f'{tensor.alias}, an order of the chain, is stored nowhere'
            if unstored(tensor) else
            f'{tensor.alias} is an output that an element may leave out')


def taken_up(section: GroupSection, tensor) -> bool:
    """Whether a step of `section` reads `tensor`, or adds to it, behind the
    one that writes it first."""
    return (sum(step.dest is tensor for step in section.steps) > 1
            or any(t is tensor for step in section.steps
                   for t in step.reads()))


def _stand_in(tensor, value):
    """The tensor of the element's that nothing stores which stands for a
    `value` of `tensor`, an intermediate -- the first it is assigned, the
    second, or what the lanes took by rows (`rowpart`): one for all
    classifications of a description, whose plan and lowering tell tensors
    apart by identity."""
    standing = vars(tensor).setdefault('stand_ins', {})
    if value not in standing:
        order = copy.copy(tensor)
        order.is_tmp, order.unstored = False, True
        standing[value] = order
    return standing[value]


#: The asynchronous matrix engines' lowerings, F32 as 3xTF32 (TF32 halves
#: of A and B, `TF32_TERMS`): wgmma, a warpgroup's on sm_90a, A from
#: registers by ldmatrix and D in them; tcgen05, one thread's on sm_100a, A
#: and D in tensor memory.  B is read through descriptors, in the canonical
#: K-major order (`Stage.order`).
ASYNC_LOWERINGS = ('wgmma', 'tcgen05')

MATRIX_LOWERINGS = ('mma_sync', 'dmma') + ASYNC_LOWERINGS

#: The split of two accumulators, the leading one restarted (`TileRows.
#: restart`): D big beside D (tcgen05's tensor memory, wgmma's registers).
BF16X6_2 = '6xbf16/2'

#: The split of one accumulator a block of K, drained every block into the
#: total of the bulk epilogue's staged D (`terms.bf16x6_block`): D the
#: block's partial, no D big -- 6xBF16's tensor memory, where 6xbf16/2's
#: does not fit (o10, o12).  tcgen05's alone so far.
BF16X6_BLOCK = '6xbf16/block'

#: By split (`SPLITS`): the parts an operand is held in, the bytes of a
#: part's element, and the rows of K one step of the engine's K takes --
#: a block of the folded star step (`block_rows`).  Either way a block is
#: 32 bytes of K a row.
SPLIT_PARTS = {'3xtf32': 2, '6xbf16': 3, BF16X6_2: 3, BF16X6_BLOCK: 3}
SPLIT_BYTES = {'3xtf32': 4, '6xbf16': 2, BF16X6_2: 2, BF16X6_BLOCK: 2}


def operator_nonzeros(product: Product) -> Dict[int, List[Tuple[int, float]]]:
    """An operator product's nonzeros in its window by row, `(k, value)`:
    the pattern the operator's own (`Tensor.nonzero_pattern`), the values
    the description's -- NaN where it gives the operator none, whose pattern
    is what it stores: such a section has rows and products all the same
    (`slot_signature`), and no lanes form takes it (`_lanes_plan`,
    `_slots_plan`)."""
    import numpy as np
    tensor = product.first.tensor
    data = np.asarray(tensor.get_values()) if tensor.has_values() else None
    (r0, r1), (k0, k1) = product.rows, product.depth
    rows = {i: [] for i in range(r0, r1)}
    for i, k in tensor.nonzero_pattern.entries_in((r0, k0), (r1, k1)):
        rows[i].append((k, float('nan') if data is None
                        else float(data[i, k])))
    return rows


class Cones:
    """What the lanes form asks of a section's output rows (`Lanes`): the
    rows of every value they need, the work and the registers a column of
    them takes -- over the operators' nonzeros, found once.

    A value is what one step writes: an intermediate written again -- a
    merged run's temporary, reused for every member -- is another value
    each time, and a product reads the one the last step ahead of it wrote
    (`source`).  So the values are keyed by the step that writes them.  A
    step that adds into an intermediate another step wrote adds onto that
    one's value (`prior`): the nodal branch's corrector copies a face's own
    trace into its jump, then adds the neighbour's, reflected, to it.  A
    scaled copy into an intermediate is a value as an operator step's is,
    each of its rows the source's row times the factor."""

    def __init__(self, section: GroupSection):
        self.section = section
        self.nonzeros = {id(p): operator_nonzeros(p)
                         for s in section.steps for p in s.products
                         if p.kind is Kind.OPERATOR}
        #: The step whose destination a product reads (`operand`), by the
        #: product's `id`: the last one ahead of it to write the tensor, or
        #: None for an element's own operand read from memory.
        self.sources: Dict[int, Optional[Step]] = {}
        #: The step whose value a step adds onto (`prior`), by the step's
        #: `id`: the last one ahead of it to write the intermediate it
        #: accumulates into.
        self.priors: Dict[int, Step] = {}
        last: Dict[int, Step] = {}
        for step in section.steps:
            for p in step.products:
                self.sources[id(p)] = last.get(id(self.operand(p).tensor))
            if (step.dest.is_tmp and not step.assigns
                    and id(step.dest) in last):
                self.priors[id(step)] = last[id(step.dest)]
            last[id(step.dest)] = step
        #: How many products and accumulating steps read each step's value,
        #: by the step's `id` (`walks_into`).
        self.readers: Dict[int, int] = {}
        for step in section.steps:
            reads = [self.sources[id(p)] for p in step.products]
            reads.append(self.priors.get(id(step)))
            for source in reads:
                if source is not None:
                    self.readers[id(source)] = (
                        self.readers.get(id(source), 0) + 1)
        #: `need` of each output row alone, and the works of the ranges a
        #: lane holds (`costs`), found once.
        self._each: Optional[Dict[int, Dict[int, Set[int]]]] = None
        self._costs: Dict[tuple, Dict[Range, int]] = {}

    @staticmethod
    def operand(product: Product):
        """What a product reads at a row of its contraction: an operator
        product's group operand, a mixing product's mixed one."""
        return (product.second if product.kind is Kind.OPERATOR
                else product.first)

    def source(self, product: Product) -> Optional[Step]:
        return self.sources[id(product)]

    def prior(self, step: Step) -> Optional[Step]:
        """The step whose value `step` adds onto, or None where it assigns
        what it writes, or writes the output: the last one ahead of it to
        write the intermediate it accumulates into -- the corrector's copy
        of a face's own trace into the jump the neighbour's is added to."""
        return self.priors.get(id(step))

    def walks_into(self, step: Step, product: Product) -> bool:
        """Whether a scaled copy's operand, an operator step's value, is
        walked into the copy's own column rather than held beside it
        (`multi_element._LaneTrip.copied`): a copy of it unscaled, the step
        assigning what it writes, and nothing else reading it -- the
        corrector's jump, its own trace and `-R faceTracesNeighbor` added,
        one column of a face's rows rather than two."""
        source = self.source(product)
        return (step.kind is Kind.SCALE and product.second is None
                and source is not None and source.kind is Kind.OPERATOR
                and id(source) not in self.priors
                and self.readers.get(id(source), 0) == 1)

    @property
    def outputs(self) -> List[Step]:
        """The steps that write the section's output, in order."""
        output = self.section.steps[-1].dest
        return [step for step in self.section.steps if step.dest is output]

    @property
    def rows(self) -> Range:
        """The output's rows its steps write."""
        return _union([step.rows for step in self.outputs])

    @property
    def cols(self) -> Range:
        """The output's columns its steps write."""
        return _union([step.cols for step in self.outputs])

    def breadth(self, step: Step) -> Range:
        """The columns of the value `step` adds into: of the output what all
        its steps write, of an intermediate what the one that assigns it
        does, which has those of every later one (`classify`)."""
        if step.dest is self.section.steps[-1].dest:
            return self.cols
        prior = self.prior(step)
        return step.cols if prior is None else self.breadth(prior)

    def written(self, rows) -> List[int]:
        """Those of the output's `rows` its steps write: all of them where
        the first assigns them, else the ones an operator product has a
        nonzero in or another product adds into."""
        steps = self.outputs
        if steps[0].assigns:
            return list(rows)
        touched: Set[int] = set()
        for step in steps:
            for p in step.products:
                touched |= {i for i in rows
                            if (self.nonzeros[id(p)].get(i)
                                if p.kind is Kind.OPERATOR
                                else p.rows[0] <= i < p.rows[1])}
        return sorted(touched)

    def need(self, rows) -> Dict[int, Set[int]]:
        """The rows of every value, by the `id` of the step that writes it,
        the output needs at `rows`: an operator product's operand at the
        contraction indices of its nonzeros in the rows it adds to, a mixing
        product's at those rows, a scaled copy's at those of them it copies
        -- and the value a step adds onto (`prior`) at the step's own."""
        steps = self.section.steps
        need: Dict[int, Set[int]] = {id(step): set(rows)
                                     for step in self.outputs}
        for step in reversed(steps):
            mine = need.get(id(step), set())
            prior = self.prior(step)
            if prior is not None:
                need.setdefault(id(prior), set()).update(mine)
            for p in step.products:
                source = self.source(p)
                if source is None:
                    continue
                here = {i for i in mine if p.rows[0] <= i < p.rows[1]}
                if p.kind is Kind.OPERATOR:
                    nonzeros = self.nonzeros[id(p)]
                    here = {k for i in here for k, _ in nonzeros.get(i, ())}
                elif p.kind is Kind.SCALE:
                    low, high = _range(p.first, 0)
                    here = {i for i in here if low <= i < high}
                need.setdefault(id(source), set()).update(here)
        return need

    def work(self, rows) -> int:
        """Multiply-adds a column of the output's `rows` takes a lane: each
        operator product's nonzeros at the rows the cone needs, each mixing
        product's contraction there, a scaled copy's one a row it copies."""
        need = self.need(rows)
        total = 0
        for step in self.section.steps:
            mine = need.get(id(step), set())
            for p in step.products:
                here = [i for i in mine if p.rows[0] <= i < p.rows[1]]
                if p.kind is Kind.OPERATOR:
                    nonzeros = self.nonzeros[id(p)]
                    total += sum(len(nonzeros.get(i, ())) for i in here)
                elif p.kind is Kind.SCALE:
                    low, high = _range(p.first, 0)
                    total += sum(1 for i in here if low <= i < high)
                else:
                    total += len(here) * (p.depth[1] - p.depth[0])
        return total

    def live(self, rows, tile: int = 1, columns: int = 1,
             need: Optional[Dict[int, Set[int]]] = None) -> int:
        """The values a lane holds live for `columns` columns of the
        output's `rows`, in elements: the rows it adds into, and at the
        costliest point either a column some product reads materialized --
        with what its own products hold -- or what the walk over the
        computed entries holds: each mixing product's column of its small
        operand and the rows of the operand it mixes one read brings in
        (`tile`), which the products and the columns share; and a few
        temporaries.  A column a scaled copy computes is held as an operator
        step's is -- one it walks an operator step's value into
        (`walks_into`) that step's own walk -- and the value a step adds
        onto (`prior`) is computed ahead of its own products, into the
        rows it adds into.  `need`: the rows' cone where it is found
        already."""
        need = self.need(rows) if need is None else need

        def held(step, own):
            materialized, small, row = 0, 0, 0
            for p in step.products:
                if p.kind is Kind.MIXING:
                    small += p.depth[1] - p.depth[0]
                    row = max(row, p.depth[1] - p.depth[0])
                    continue
                source = self.source(p)
                if source is None:
                    continue
                if source.kind is not Kind.MIXING:
                    materialized = max(materialized, held(
                        source, 0 if self.walks_into(step, p)
                        else len(need.get(id(source), ()))))
                    continue
                small += sum(q.depth[1] - q.depth[0]
                             for q in source.products)
                row = max([row] + [q.depth[1] - q.depth[0]
                                   for q in source.products])
            peak = (own * columns
                    + max(materialized, small * columns + row * tile))
            prior = self.prior(step)
            return peak if prior is None else max(peak, held(prior, own))

        return max(held(step, len(rows)) for step in self.outputs) + 4

    def mixed_rows(self, need: Optional[Dict[int, Set[int]]] = None) -> int:
        """The most rows the slot form holds of an intermediate it mixes
        (`multi_element._LaneTrip.hold`): the column a lane holds of each,
        at the rows its mixing reads, for the shuffles that bring it to the
        other lanes of its element -- the corrector's jump of a face, 21
        rows at o6 and 36 at o8 -- and what the column it is computed from
        holds beside it, where a copy does not walk that one into it
        (`walks_into`).  0 where it mixes none.  `need`: the output's cone
        where it is found already."""
        need = self.need(range(*self.rows)) if need is None else need

        def beneath(step):
            prior = self.prior(step)
            most = 0 if prior is None else beneath(prior)
            for p in step.products:
                source = self.source(p)
                if source is None or source.kind is Kind.MIXING:
                    continue
                own = (0 if self.walks_into(step, p)
                       else len(need.get(id(source), ())))
                most = max(most, own + beneath(source))
            return most

        most = 0
        for step in self.section.steps:
            for p in step.products:
                source = self.source(p)
                if (p.kind is Kind.MIXING and p.first.tensor.is_tmp
                        and source is not None):
                    most = max(most, len(need.get(id(source), ()))
                               + beneath(source))
        return most

    def costs(self, limit: Optional[int] = None, tile: int = 1,
              columns: int = 1) -> Dict[Range, int]:
        """The work (`work`) of every range of the output's rows a lane
        holds within `limit` elements (`live`; every range where None):
        each range grown from its first row a row at a time, its cone the
        union of its rows' -- `need` maps row by row -- until a lane no
        longer holds it, as no longer range does."""
        key = (limit, tile, columns)
        if key in self._costs:
            return self._costs[key]
        lo, hi = self.rows
        if self._each is None:
            self._each = {r: self.need((r,)) for r in range(lo, hi)}
        # What a row of each value costs: `work`, row by row.
        weights: Dict[int, Dict[int, int]] = {}
        for step in self.section.steps:
            weight = weights.setdefault(id(step), {})
            for p in step.products:
                if p.kind is Kind.SCALE:
                    for i in range(*_range(p.first, 0)):
                        weight[i] = weight.get(i, 0) + 1
                    continue
                for i in range(*p.rows):
                    weight[i] = weight.get(i, 0) + (
                        len(self.nonzeros[id(p)].get(i, ()))
                        if p.kind is Kind.OPERATOR
                        else p.depth[1] - p.depth[0])
        costs: Dict[Range, int] = {}
        for a in range(lo, hi):
            need: Dict[int, Set[int]] = {}
            work = 0
            for b in range(a + 1, hi + 1):
                for value, rows in self._each[b - 1].items():
                    mine = need.setdefault(value, set())
                    weight = weights.get(value, {})
                    work += sum(weight.get(i, 0) for i in rows - mine)
                    mine |= rows
                if (limit is not None and self.live(
                        range(a, b), tile, columns, need) > limit):
                    break
                costs[(a, b)] = work
        self._costs[key] = costs
        return costs

    def ranges(self, count: int, limit: Optional[int] = None,
               tile: int = 1, columns: int = 1
               ) -> Optional[Tuple[Range, ...]]:
        """The output's rows in `count` contiguous ranges a lane holds each
        (`costs`), the ones whose work, all of it and the costliest range's
        added, is least, then the earliest cuts: the block's warps compute
        all of it -- rows of a value two ranges need, each computes, so a
        cut costs least where the cones it parts share least -- and the
        block is done when its costliest range is.  None where no `count`
        ranges are held."""
        costs = self.costs(limit, tile, columns)
        lo, hi = self.rows
        # The rows up to each row in as many ranges as cut so far: every
        # (total, costliest, cuts) no other is below in both.
        best: Dict[int, List[tuple]] = {lo: [(0, 0, ())]}
        for _ in range(count):
            reach: Dict[int, List[tuple]] = {}
            for (a, b), work in costs.items():
                for total, top, cuts in best.get(a, ()):
                    reach.setdefault(b, []).append(
                        (total + work, max(top, work), cuts + (b,)))
            best = {}
            for b, taken in reach.items():
                front, least = [], None
                for t in sorted(taken):
                    if least is None or t[1] < least:
                        front.append(t)
                        least = t[1]
                best[b] = front
        if hi not in best:
            return None
        cuts = (lo,) + min(best[hi], key=lambda t: (t[0] + t[1], t[2]))[2]
        return tuple(zip(cuts, cuts[1:]))


def slot_signature(section: GroupSection
                   ) -> Tuple[bool, int, int, int, bool]:
    """What `FORM_CHOICES` knows a section by: chained or not, its mixing
    and its operator products, the rows of its output, and whether an
    operand of its mixing is stored sparse -- SeisSol's stars as its GPU
    builds store them, which take the derivative at o6 in F64 on GH200 from
    1.01x d's time in the slot form to 0.83x (Vista 1161223 and 1167207)."""
    products = [p for step in section.steps for p in step.products]
    kinds = [p.kind for p in products]
    sparse = any(not p.other.tensor.is_dense() for p in products
                 if p.kind is Kind.MIXING)
    return (bool(section.chained), kinds.count(Kind.MIXING),
            kinds.count(Kind.OPERATOR), Cones(section).rows[1], bool(sparse))


def operator_work(section: GroupSection) -> int:
    """The operator work an element of `section`: its operator products'
    boxes, the rows they write times the depth they contract, summed -- the
    multiply-adds a column the dense operators take, and the high-order
    tile's MMA work a trip.  What a row of `FORM_CHOICES` that states the
    work it measured is keyed by besides the signature (`FormChoice.work`,
    `WORK_SPAN`): neighboringFlux at o8 120 x 120 = 14400, SeisSol's DR
    nodalFlux of the same signature 120 x 61 = 7320."""
    return sum((p.rows[1] - p.rows[0]) * (p.depth[1] - p.depth[0])
               for p in section.products if p.kind is Kind.OPERATOR)


def operator_numbers(section: GroupSection) -> int:
    """The nonzeros the operator products of `section` hold together, in
    their windows: the multiply-adds a column of the slot form.  What a row
    of `FORM_CHOICES` that holds for sparse operators alone is keyed by
    (`FormChoice.numbers`): localFluxAll premultiplied at o6 holds 3836, and
    7063 with the products' rounding in the place of their zeros."""
    return sum(len(row) for p in section.products
               if p.kind is Kind.OPERATOR
               for row in operator_nonzeros(p).values())


def mixes_intermediate(section: GroupSection) -> bool:
    """Whether a mixing product of `section` mixes an intermediate -- in the
    slot form a lane holds its column of it in registers and shuffles the
    others (`Cones.mixed_rows`), where the per-element kernel stages it
    through shared memory: the nodal branch's corrector, its jump of a
    face's traces."""
    return any(p.kind is Kind.MIXING and p.first.tensor.is_tmp
               for p in section.products)


def mixed_projections(section: GroupSection) -> int:
    """How many mixing products of `section` mix what an operator step
    computes: a flux on its faces, behind the operator that takes the
    element there."""
    cones = Cones(section)
    sources = [cones.source(p) for p in section.products
               if p.kind is Kind.MIXING]
    return sum(1 for step in sources
               if step is not None and step.kind is Kind.OPERATOR)


def separate_results(section: GroupSection) -> bool:
    """Whether `section` writes several of the element's tensors that it does
    not read again: SeisSol's `projectFaultLoad`, what a face of a fault is
    under at each point in time.  A chain has one, its last order."""
    read = {id(t) for step in section.steps for t in step.reads()}
    return len({id(step.dest) for step in section.steps
                if not step.dest.is_tmp and id(step.dest) not in read}) > 1


def output_columns(section: GroupSection) -> int:
    """The columns of the output the section's steps span (`Cones.cols`):
    an element's quantities, nine elastic and four acoustic."""
    first, last = Cones(section).cols
    return last - first


def accuracy_asked(context) -> str:
    """The least accurate class the options let TensorForge choose
    (`Options.accuracy`, `plan.terms.ACCURACY_CLASSES`): `ffma` unless
    asked."""
    return getattr(context.get_user_options(), 'accuracy', 'ffma')


def raises_orders(section: GroupSection) -> bool:
    """Whether the steps that every element runs read back what one of them
    wrote, the orders of a predictor, whatever the kernel computes besides
    for some of the elements alone."""
    steps = [step for step in section.steps if not step.when]
    written = {id(step.dest) for step in steps if not step.dest.is_tmp}
    return any(id(t) in written for step in steps for t in step.reads())


def read_then_added(section: GroupSection):
    """The first of the element's tensors `section` reads and then adds into
    (`classify`'s `updated`): a step writes it that an earlier step read
    before anything wrote it -- the nodal branch's fused predictor's `Q`.
    None where there is none."""
    read: Set[int] = set()
    written: Set[int] = set()
    for step in section.steps:
        dest = step.dest
        if not dest.is_tmp and id(dest) in read and id(dest) not in written:
            return dest
        read |= {id(t) for t in step.reads()
                 if not t.is_tmp and id(t) not in written}
        if not dest.is_tmp:
            written.add(id(dest))
    return None

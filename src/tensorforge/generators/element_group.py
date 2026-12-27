# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Several elements of the batch in one block, side by side: the
multi-element layout (`Options.multi_element`).

Every kernel TensorForge writes otherwise gives each element a
multiplication of its own: lanes over the element's rows, a block holding
as many multiplications as fit, each of them reading the batch-constant
operators by itself.  A matrix engine wants the other arrangement -- many
elements in one instruction's rows, the operator read once for all of
them -- and so does an operator too large to be read again for every
element.  The multi-element layout gives a block a *group* of E elements:
E warps, taking E consecutive elements on every trip of the batch loop
together (the loop's `Trip.ELEMENT_GROUP`), their operands side by side in
shared memory, the operators once for the block.

The layout takes a whole section or nothing, and nothing in it is a kernel
of its own: `classify` sorts the section's operands and products, and the
lowering (`compute.multi_element`) has one form per kind of product.

*Operands*, by what an element of the batch has of them (`Role`):

* `OPERATOR`: batch-constant (`Addressing.NONE`), staged once a block.
* `GROUP`: an element's own matrix over the basis (axis 0) and the
  quantities (axis 1) -- SeisSol's degrees of freedom.  Read ones are
  staged a trip; written ones are the section's outputs, written back per
  element, under its mask, read-modify-write where the description
  accumulates.
* `SMALL`: an element's own small matrix over quantities -- a star --
  staged a trip.
* `INTERMEDIATE`: a temporary between products, in a shared buffer of the
  group, element-outer, in the layout its consumer reads: plain rows for
  the FMA forms; the matrix engines' A ring follows.

*Products*, by their operands (`Kind`):

* `OPERATOR`: an operator times a group operand, `C = K x G`, contracting
  the basis: the matrix tiling on `MATRIX_MAC` (`mma_sync`, 3xTF32, for
  F32; `dmma` for F64), the group's rows -- an element's quantities,
  element after element -- along M, the operator's rows along N, the
  contraction along K; or the FMA form, a lane an output, where the matrix
  engines are off (`matrix_enabled`) -- over the operator's nonzeros alone
  where it carries its numbers (`Terms`).
* `MIXING`: a group operand times a small one, `C = G x S`, contracting
  the quantities: each element's rows mixed by its own operand, on the FMA
  units, a lane an output.

Products into one destination with nothing between them that reads it
are one `Step`, lowered together: the matrix tiling concatenates them
along K and keeps D in registers across them, the FMA forms sum them per
output.  The matrix tiling reads each product's operator as a `Stage` --
its window, zero elsewhere, padded to the instruction's tiles -- and
hands D to its consumer's buffer, or adds it into the output straight
from the accumulators: a tile's rows are several elements', so each warp
shares its element's pointer to the output with the block
(`pointer_tables`), and a lane adds each of its cells through its row's.
In F32 both operands can come in the TF32 halves its 3xTF32 products
multiply, split once rather than at every read where the group has the
room: B as staged (`Stage.split`), A as the star step writes it
(`Buffer.halves`) where the layout's switch takes that (`HALVES`, off).

The *lanes form* (`Options.multi_element_fma` `lanes`, `Lanes`) is the
other arrangement of the FMA units: a lane an element rather than an
output, a warp's lanes the group, and the block's warps each a share of
the one output -- its columns of a class, at its range of rows.  Nothing
is staged: each lane reads its own element through its own pointers, a
mixing step's entries are computed where a product reads them, an
operator step's column is held in registers while a product reads it, and
only the operators' nonzeros are multiplied by -- literals of the code, or
read from the operator's memory at addresses every lane shares
(`lane_literals`).  Every step's lowering is `lane`.  Its *slot form*
(`slots`, `SlotMapping`, `slots_plan`) lays a warp's lanes out by a lead
over (element, quantity) instead: a lane one column of its element, nine
lanes an element -- three elements a warp of 32 on CUDA, on RDNA and on
gfx125x, seven a wave of 64 on CDNA -- each warp its own, and a mixing
product's other columns brought by shuffles planned at generation
(`plan_exchange`).

The layout is written for CUDA on NVIDIA, HIP on AMD and DPC++ under SPMD
on Intel (`TARGETS`), and the forms say "warp" for what the target has:
the warp form's warp is 32 lanes everywhere -- half a wave on CDNA, a
sub-group of 32 on Intel, as the kernel states it -- and the lanes form's
is the target's own, a wave or a sub-group of its vector unit's width
(`lane_elements`).  Only the block's barriers reach across warps.  The
matrix tiling is NVIDIA's (`lower`).

`plan` decides whether and how a section takes the layout: every product
classified or none, E for the section, and each step's lowering -- the
fill rule (`fill`), static so far, each refusal with its reason.

`multi_element` is `auto` by default under CUDA on GH200 and GB200, and off
elsewhere.  `force` takes the layout wherever the rule finds a plan; `auto`
in the form measured to pay (`auto_plan`): on NVIDIA by a table
(`FORM_CHOICES`) and the slot form where no row of it names the section, on
Intel at F32 the lanes form, where its plan holds the output in one row range
(`AUTO_LANES`).
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import functools
from dataclasses import dataclass, field
from typing import (ClassVar, Dict, FrozenSet, List, NamedTuple, Optional,
                    Sequence, Set, Tuple)

from tensorforge.backend.pir import terms
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.matrix.tensor import SubTensor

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

    @property
    def chained(self) -> bool:
        """Whether the section reads back an output it wrote, or copies one
        scaled -- or reads a tensor of the element it then adds into: phases
        one after another (`phases`), each reading what the ones before it
        wrote -- SeisSol's derivative, an order a phase.  A scaled copy into
        an intermediate is no such copy: a value its readers compute
        (`Cones`), the nodal branch's jump of a face's two traces."""
        written = {id(s.dest) for s in self.steps if not s.dest.is_tmp}
        return any(s.kind is Kind.SCALE and not s.dest.is_tmp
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
                                   outputs=(phase.main[-1].dest,))

    @property
    def products(self) -> List[Product]:
        return [p for s in self.steps for p in s.products]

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
                      s.terms, s.output)
                     for s in self.steps)


@dataclass(frozen=True)
class ElementGroup:
    """How a section takes the multi-element layout: E elements a block,
    one warp each, and the section as it runs (`GroupSection`, each step
    with its lowering) -- or, in the lanes form (`lanes`, a `Lanes`), E
    elements on the lanes of a warp and `lanes.warps` warps that all take
    them, each a share of the output; in its slot form (`Lanes.mapping`)
    each of the `lanes.warps` warps takes elements of its own, E all of
    them, several lanes an element."""

    elements: int
    section: GroupSection
    shared_bytes: int
    lanes: Optional['Lanes'] = None
    #: Why the section did not take the high-order tile the options asked
    #: for (`tile_plan`), for the kernel's comment (`tile_notes`); '' where
    #: it did or nobody asked.
    tile_note: str = ''
    #: The form `Options.multi_element` `auto` took the section in where a
    #: row of `FORM_CHOICES` named the tile, and why (`auto_plan`), for the
    #: kernel's comment; '' elsewhere.
    form_note: str = ''

    @property
    def threads(self) -> int:
        """A warp's lanes: `WARP_LANES`, or in the lanes form the group's
        elements, a lane each (`lane_elements`) -- in its slot form the
        warp its lead wraps over (`SlotMapping.width`)."""
        if self.lanes is not None and self.lanes.mapping is not None:
            return self.lanes.mapping.width
        return self.elements if self.lanes is not None else WARP_LANES

    @property
    def producers(self) -> int:
        """The block's producer warps: one where the section's inputs come
        through a ring (`GroupSection.ring`), behind the element warps -- a
        warpgroup where it gives its registers to them, as `setmaxnreg`
        moves a warpgroup's (`GroupSection.registers`).  In the high-order
        tile's own layout on wgmma (`rowless`) every warp of the block: none
        is an element's, and each takes the group's trips as a producer's
        does (the batch loop's `producer_rows`)."""
        if rowless(self.section):
            return self.warps
        if self.section.roles:
            # The operator producer's warp and the mma role's warpgroup
            # behind the element warps (`roles_refusal`).
            return OPERATOR_WARPS + MMA_WARPS
        if not self.section.ring:
            return 0
        return WARPGROUP_WARPS if self.section.registers else PRODUCER_WARPS

    @property
    def warps(self) -> int:
        """The block's warps: one an element and the producer's, or the lanes
        form's shares -- in the high-order tile's layout on wgmma its
        consumer warpgroups and the producer's warps (`tile_warps`)."""
        if self.lanes is not None:
            return self.lanes.warps
        if rowless(self.section):
            return tile_warps(self.section.tile)
        return self.elements + self.producers

    @property
    def rows(self) -> int:
        """The block's rows that are an element's own, the batch loop's
        (`BatchLoop`'s `element_rows`): a warp an element, the producer's
        rows past them -- none in the high-order tile's layout on wgmma,
        whose rows are the engine's (`rowless`)."""
        return 0 if rowless(self.section) else self.elements


def _operations(descrs: Sequence) -> list:
    out = []
    for descr in descrs:
        ops = getattr(descr, 'operations', None)
        out.extend(ops() if ops is not None else [descr])
    return out


def _addressed(tensor) -> Optional[Role]:
    """The role a tensor's kind gives it before the products say which an
    element's own one plays: None for an element's own."""
    if tensor.is_tmp:
        return Role.INTERMEDIATE
    if tensor.addressing.kind is Addressing.NONE:
        return Role.OPERATOR
    return None


def _whole(sub) -> bool:
    """Whether a view is its tensor's whole box."""
    box = sub.tensor.bbox
    return (tuple(int(x) for x in sub.bbox.lower())
            == tuple(int(x) for x in box.lower())
            and tuple(int(x) for x in sub.bbox.upper())
            == tuple(int(x) for x in box.upper()))


def own_number(view) -> bool:
    """Whether a factor -- a view over no axis -- is one number of a matrix
    each element has of its own, at the view's offset: the geometry the
    derivatives along the reference axes are taken to the physical ones by."""
    tensor = view.tensor
    return (len(view.bbox.lower()) == 0 and tensor.bbox is not None
            and len(tensor.bbox.lower()) == len(view.offset) > 0
            and _addressed(tensor) is None and tensor.is_dense())


def known_number(view) -> float:
    """A factor's number, where the description holds it: its tensor's, or of
    a matrix the entry at the view's offset."""
    import numpy as np
    values = np.asarray(view.tensor.get_values())
    at = tuple(int(x) for x in view.offset)
    return float(values[at] if at and len(at) == values.ndim
                 else values.reshape(-1)[0])


def _scaled(op) -> Optional[Tuple[object, object]]:
    """A scaled copy -- `dest (+)= src`, or `dest (+)= src * s` with `s` a
    scalar -- as `(src, s)`, `s` None for a plain copy; else None."""
    target = [list(t) for t in op.target]
    permute = [list(p) for p in op.permute]
    if len(op.ops) == 1 and target == [[0, 1]] and permute == [[0, 1]]:
        return op.ops[0], None
    if (len(op.ops) == 2 and target == [[0, 1], []]
            and permute == [[0, 1], []]
            and len(op.ops[1].bbox.lower()) == 0):
        return op.ops[0], op.ops[1]
    return None


def _product_factor(op) -> Optional[object]:
    """A scaled product's factor -- `dest (+)= s first x second`, yateto's
    alpha as the frontend hands it on: one more operand over no axis, last,
    its target and permutation empty (`frontend.yateto`, `GemmDescr`) -- or
    None."""
    if (len(op.ops) == 3 and len(op.ops[2].bbox.lower()) == 0
            and not list(op.target[2]) and not list(op.permute[2])):
        return op.ops[2]
    return None


def classify(descrs: Sequence) -> Tuple[Optional[GroupSection], str]:
    """The section of `descrs` as the multi-element layout runs it, or None
    and why not -- every product classified, or none."""
    from tensorforge.generators.descriptions import MultilinearDescr
    ops = _operations(descrs)
    if not ops:
        return None, 'the section has no operations'
    dtype = None
    roles: Dict[int, Role] = {}

    def claim(tensor, role):
        known = roles.setdefault(id(tensor), role)
        if known is not role:
            return (f'{tensor.alias} is both {known.value} and '
                    f'{role.value}')
        return None

    products: List[Product] = []
    # Assignments of a window of an element's tensor: a chained section's
    # (SeisSol's derivatives, an order's rows of its buffer) -- what the
    # rest holds nothing reads -- and refused in any other.
    windows: List[str] = []
    for n, op in enumerate(ops):
        if not isinstance(op, MultilinearDescr):
            return None, (f'operation {n} is a {type(op).__name__}, which '
                          f'the layout does not lower yet')
        if op.guarded():
            return None, f'operation {n} is guarded'
        scaled = _scaled(op)
        if scaled is not None:
            first, scalar = scaled
            for sub in (first, op.dest):
                t = sub.tensor
                if len(sub.bbox.lower()) != 2:
                    return None, f'{t.alias} is no matrix'
                if not t.is_tmp and _addressed(t) is not None:
                    return None, (f'operation {n} copies {first.tensor.alias}'
                                  f' into {op.dest.tensor.alias}: a scaled '
                                  f'copy is of an element\'s own matrices '
                                  f'and intermediates')
                if not t.is_dense():
                    return None, f'{t.alias} is stored sparse'
                if getattr(t, 'storage_order', None) is not None:
                    return None, f'{t.alias} is stored in an order of its own'
                if getattr(sub, 'sliced', False):
                    return None, f'{t.alias} is read or written as a slice'
                if dtype is None:
                    dtype = t.datatype
                elif t.datatype is not dtype:
                    return None, 'the operands are of more than one type'
            if scalar is not None and (
                    scalar.tensor.addressing is not Addressing.SCALAR
                    and not scalar.tensor.has_values()
                    and not (own_number(scalar)
                             and scalar.tensor.datatype is dtype)):
                return None, (f'operation {n} scales by '
                              f'{scalar.tensor.alias}, which is no scalar '
                              f'the kernel is handed or holds')
            rows, cols = _range(first, 0), _range(first, 1)
            dest_rows, dest_cols = _range(op.dest, 0), _range(op.dest, 1)
            if cols != dest_cols or not _covers(dest_rows, rows) or (
                    not op.add and rows != dest_rows):
                return None, (f'operation {n} copies a window of '
                              f'{first.tensor.alias} onto another of '
                              f'{op.dest.tensor.alias}')
            # Into an intermediate, a copy is a value the lanes forms compute
            # where it is read (`Cones`), as the nodal branch's corrector
            # forms its jump, `faceTraces - R faceTracesNeighbor`; out of one
            # into an element's tensor it is the end of a sum (`_gathered`),
            # or would be a phase's copy of what no memory holds.
            why = ((not first.tensor.is_tmp
                    and claim(first.tensor, Role.GROUP))
                   or (not op.dest.tensor.is_tmp
                       and claim(op.dest.tensor, Role.GROUP))
                   or (scalar is not None
                       and claim(scalar.tensor, Role.SCALAR)))
            if why:
                return None, why
            if (not op.add and not op.dest.tensor.is_tmp
                    and not _whole(op.dest)):
                windows.append(f'operation {n} assigns a window of '
                               f'{op.dest.tensor.alias}, whose rest it would '
                               f'have to zero')
            products.append(Product(op, Kind.SCALE, first, scalar, op.dest,
                                    op.add))
            continue
        factor = _product_factor(op)
        if len(op.ops) != (2 if factor is None else 3):
            return None, (f'operation {n} is not a product of two matrices '
                          f'(another arity)')
        if ([list(t) for t in op.target][:2] != [[0, -1], [-1, 1]]
                or [list(p) for p in op.permute][:2] != [[0, 1], [0, 1]]):
            return None, (f'operation {n} is not a product of two matrices '
                          f'into a matrix in their order')
        first, second = op.ops[:2]
        if factor is not None:
            # yateto's alpha: a number the description holds, or a scalar
            # the kernel is handed, as a scaled copy's factor is.
            if (factor.tensor.addressing is not Addressing.SCALAR
                    and not factor.tensor.has_values()):
                return None, (f'operation {n} scales its product by '
                              f'{factor.tensor.alias}, which is no scalar '
                              f'the kernel is handed or holds')
            why = claim(factor.tensor, Role.SCALAR)
            if why:
                return None, why
        for sub in (first, second, op.dest):
            t = sub.tensor
            if len(sub.bbox.lower()) != 2:
                return None, f'{t.alias} is no matrix'
            if getattr(t, 'storage_order', None) is not None:
                return None, f'{t.alias} is stored in an order of its own'
            if getattr(sub, 'sliced', False):
                return None, f'{t.alias} is read or written as a slice'
            if dtype is None:
                dtype = t.datatype
            elif t.datatype is not dtype:
                return None, 'the operands are of more than one type'
        if dtype not in (Datatype.F32, Datatype.F64):
            return None, f'{dtype} is not a floating type the layout takes'
        if _range(first, 1) != _range(second, 0):
            return None, f'operation {n} contracts over two extents'
        if (_range(first, 0) != _range(op.dest, 0)
                or _range(second, 1) != _range(op.dest, 1)):
            return None, (f'operation {n} writes another window than its '
                          f'operands span')
        a, b = _addressed(first.tensor), _addressed(second.tensor)
        if a is Role.OPERATOR and b is not Role.OPERATOR:
            kind = Kind.OPERATOR
            why = claim(first.tensor, Role.OPERATOR)
            if b is None:
                why = why or claim(second.tensor, Role.GROUP)
        elif a is not Role.OPERATOR and b is None:
            kind = Kind.MIXING
            extents = [hi - lo for lo, hi in (_range(second, 0),
                                              _range(second, 1))]
            if max(extents) > SMALL_EXTENT:
                return None, (f'{second.tensor.alias} is an element\'s own '
                              f'and too large for a small operand')
            why = claim(second.tensor, Role.SMALL)
            if a is None:
                why = why or claim(first.tensor, Role.GROUP)
        else:
            return None, (f'operation {n} multiplies {first.tensor.alias} '
                          f'and {second.tensor.alias}: neither an operator '
                          f'times a group operand nor a group operand times '
                          f'an element\'s small one')
        # Stored sparse, only an element's small operand: its stored cells
        # are read where they are, the rest are zeros (SeisSol's `star`
        # under its GPU memory layout, 24 of 81).  And an operator that
        # carries its numbers, whose nonzeros the lanes forms walk where it
        # stores them -- the nodal branch's reflection of a face's trace,
        # stored by its entries (`lanes_only`: the warp form and the
        # tilings read an operator as a box).  A group operand stored so,
        # or an operator without its numbers, the layout does not read.
        walked = (first if kind is Kind.OPERATOR
                  and first.tensor.has_values() else None)
        for sub in (first, second, op.dest):
            if sub is walked:
                continue
            if (not sub.tensor.is_dense()
                    and not (kind is Kind.MIXING and sub is second)):
                return None, f'{sub.tensor.alias} is stored sparse'
        if why:
            return None, why
        dest = op.dest.tensor
        if _addressed(dest) is Role.OPERATOR:
            return None, f'operation {n} writes the batch\'s {dest.alias}'
        if _addressed(dest) is None:
            why = claim(dest, Role.GROUP)
            if why:
                return None, why
            if not op.add and not _whole(op.dest):
                windows.append(f'operation {n} assigns a window of '
                               f'{dest.alias}, whose rest it would have to '
                               f'zero')
        products.append(Product(op, kind, first, second, op.dest, op.add,
                                scalar=factor))

    # The sums an intermediate gathers for an element's tensor, as products
    # into that tensor; `at`, the operation each product is of.
    read = _read_later(products)
    products, at, why = _gathered(_unstored_orders([products[n]
                                                    for n in read]))
    if why:
        return None, why
    gathered = len(at) < len(read)
    at = [read[n] for n in at]
    # An element's own tensor the section writes and reads: every write
    # ahead of every read, and read only where written -- an output read back
    # whole by a later phase (`GroupSection.phases`), the order before as
    # SeisSol's derivative reads it.  Or every read ahead of every write
    # (`updated`): the element's tensor read as it is stored, then added into
    # -- the nodal branch's fused predictor reads `Q` as the derivative's
    # order 0 and adds the volume's sum of the orders into it last -- or
    # assigned as a whole, as that predictor does where the corrector ahead
    # of it is part of the same section, whose sum with `Q` is the order 0.
    # Its phases read it before the first of them writes it, each lane the
    # columns of its own element.
    writes: Dict[int, List[int]] = {}
    spans_of: Dict[int, List[Tuple[Range, Range]]] = {}
    for n, p in enumerate(products):
        if not p.dest.tensor.is_tmp:
            writes.setdefault(id(p.dest.tensor), []).append(n)
            spans_of.setdefault(id(p.dest.tensor), []).append(
                (_range(p.dest, 0), _range(p.dest, 1)))
    updated = {key for key, ns in writes.items()
               if (all(products[m].add for m in ns)
                   or not products[ns[0]].add
                   and any(id(sub.tensor) == key for q in products[:ns[0]]
                           for sub in q.operands))
               and not any(id(sub.tensor) == key for q in products[ns[0]:]
                           for sub in q.operands)}
    rereads = False
    for n, p in enumerate(products):
        for sub in p.operands:
            t = sub.tensor
            if t.is_tmp or id(t) not in writes:
                continue
            if id(t) in updated:
                # Read before anything adds into it: as stored.
                continue
            if max(writes[id(t)]) > n:
                return None, (f'{t.alias} is written and read in the '
                              f'section, read before its last write')
            rows, cols = _range(sub, 0), _range(sub, 1)
            if not any(_covers(r, rows) and _covers(c, cols)
                       for r, c in spans_of[id(t)]):
                return None, (f'operation {at[n]} reads {t.alias} where '
                              f'nothing wrote it')
            rereads = True
    chained = rereads or any(p.kind is Kind.SCALE and not p.dest.tensor.is_tmp
                             for p in products)
    if windows and not chained:
        return None, windows[0]
    # Intermediates: assigned before anything reads or adds to them, and
    # read only where written.
    assigned: Dict[int, List[Tuple[Range, Range]]] = {}
    for n, p in enumerate(products):
        for sub in p.operands:
            t = sub.tensor
            if not t.is_tmp:
                continue
            spans = assigned.get(id(t))
            if spans is None:
                return None, (f'operation {at[n]} reads {t.alias} before '
                              f'anything writes it')
            rows, cols = _range(sub, 0), _range(sub, 1)
            if not any(_covers(r, rows) and _covers(c, cols)
                       for r, c in spans):
                return None, (f'operation {at[n]} reads {t.alias} where '
                              f'nothing wrote it')
        t = p.dest.tensor
        if t.is_tmp:
            if p.add and id(t) not in assigned:
                return None, (f'operation {at[n]} adds into {t.alias}, '
                              f'which nothing assigned')
            assigned.setdefault(id(t), []).append(
                (_range(p.dest, 0), _range(p.dest, 1)))
    if updated:
        products = _raised_first(products)
    section = _section(_steps(products), dtype)
    if gathered:
        section = dataclasses.replace(section, gathered=True)
    return section, ''


def _gathered(products: Sequence[Product]
              ) -> Tuple[List[Product], List[int], str]:
    """`products` with each sum an intermediate gathers for an element's
    tensor taken as products into that tensor -- `T = A0 X0; T += A1 X1; ...;
    Q += T` as `Q += A0 X0; Q += A1 X1; ...` -- and the operation each is of;
    and why an intermediate copied into an element's tensor is no such sum,
    or ''.

    The nodal branch's corrector hands its four faces over so, to have their
    contributions, which nearly cancel, summed before the cell's much larger
    value takes them: in F32 a wave drifts otherwise, face after face
    rounded to that value.  A step's products are summed before its output
    takes them in every form of the layout -- the slot form's columns start
    from zero, a matrix tiling's D and a warp's outputs are whole when they
    are added, and the lanes form's columns are where the section says so
    (`GroupSection.gathered`) -- so that the sum's products are one step into
    the output, and the intermediate is nothing the section holds.

    Of products alone, all of one kind and one step (`_steps`): the copy
    unscaled and the intermediate's one reader, nothing touching the output
    between the first product and the copy, and every product within the
    window the copy takes; an assigning copy's first product over all of the
    output, which it then assigns."""
    out: List[Tuple[int, Product]] = list(enumerate(products))
    for n, copy in enumerate(products):
        if (copy.kind is not Kind.SCALE or not copy.first.tensor.is_tmp
                or copy.dest.tensor.is_tmp):
            continue
        held, dest = copy.first.tensor, copy.dest.tensor
        refused = (f'operation {n} copies the intermediate {held.alias} into '
                   f'{dest.alias}: an intermediate is copied into an '
                   f'intermediate alone, but at the end of a sum of products '
                   f'it gathers -- ')
        begins = [m for m in range(n) if products[m].dest.tensor is held
                  and not products[m].add]
        if not begins:
            return [], [], f'{refused}nothing assigns it before'
        first = begins[-1]
        behind = next((m for m in range(n + 1, len(products))
                       if products[m].dest.tensor is held
                       and not products[m].add), len(products))
        members = [m for m in range(first, n)
                   if products[m].dest.tensor is held]
        window = [_range(copy.first, axis) for axis in (0, 1)]
        why = ''
        if copy.second is not None:
            why = 'the copy is scaled'
        elif (len({products[m].kind for m in members}) > 1
              or products[first].kind is Kind.SCALE):
            why = 'it is more than products of one kind'
        for m in range(first, behind):
            q = products[m]
            if m != n and any(sub.tensor is held for sub in q.operands):
                why = why or f'operation {m} reads it too'
            if m > n and q.dest.tensor is held:
                why = why or f'operation {m} adds into it behind the copy'
            if first <= m < n and (q.dest.tensor is dest or any(
                    sub.tensor is dest for sub in q.operands)):
                why = why or (f'operation {m} touches {dest.alias} before '
                              f'the copy')
        if not why and not all(
                _covers(window[axis], _range(products[m].dest, axis))
                for m in members for axis in (0, 1)):
            why = 'the copy leaves cells of it'
        if not why and not copy.add and not all(
                _range(products[first].dest, axis) == window[axis]
                == _range(copy.dest, axis) for axis in (0, 1)):
            why = f'its first product leaves cells of {dest.alias}'
        if why:
            return [], [], refused + why
        taken = {m: dataclasses.replace(
            products[m], dest=SubTensor(dest, products[m].dest.bbox),
            add=copy.add or m != first) for m in members}
        out = [(m, taken.get(m, p)) for m, p in out if m != n]
        # What a later product writes over closes the step that reads it
        # (`_steps`), and the forms other than the lanes' add step by step.
        steps = [s for s in _steps([p for _, p in out])
                 if any(p is q for p in s.products for q in taken.values())]
        if len(steps) > 1:
            return [], [], (f'{refused}its products read an intermediate '
                            f'written anew between them')
    return [p for _, p in out], [m for m, _ in out], ''


def unstored(tensor) -> bool:
    """Whether `tensor` is an order of a chain that nothing stores
    (`_unstored_orders`): the lanes of the slot form hold it in registers or
    in shared memory, and no other form of the layout takes the section."""
    return getattr(tensor, 'unstored', False)


def _stand_in(tensor, value: int):
    """The tensor of the element's that nothing stores which stands for a
    `value` of `tensor`, an intermediate -- the first it is assigned, or the
    second: one for all classifications of a description, whose plan and
    lowering tell tensors apart by identity."""
    standing = vars(tensor).setdefault('stand_ins', {})
    if value not in standing:
        order = copy.copy(tensor)
        order.is_tmp, order.unstored = False, True
        standing[value] = order
    return standing[value]


def _read_later(products: Sequence[Product]) -> List[int]:
    """The places of the `products` a kernel needs: those that write a tensor
    of the element's, and an intermediate that one of them reads further on.
    The others are no part of a section: a phase of theirs would have no
    output (`GroupSection.phases`)."""
    needed: Set[int] = set()
    places = []
    for n in reversed(range(len(products))):
        dest = products[n].dest.tensor
        if dest.is_tmp and id(dest) not in needed:
            continue
        places.append(n)
        needed.update(id(sub.tensor) for sub in products[n].operands
                      if sub.tensor.is_tmp)
    return places[::-1]


def _unstored_orders(products: Sequence[Product]) -> List[Product]:
    """`products` with each intermediate that is an order of a chain taken as
    a tensor of the element's that nothing stores (`unstored`): what a
    mixing product computes, or what is computed from one, and that is read
    for more than one output, an order among them -- the derivatives of the
    nodal branch's fused predictor where no neighbor asks for them,
    `gpu_derivative[1]`, which its next order, `I` and `Q` read.  So the
    section has the phases it has where they are stored
    (`GroupSection.phases`), and its slot form holds from one to the next
    what no memory does (`slot_carry`).

    Not an intermediate that a single output's steps read: they compute it,
    or hold its column to mix it (`Cones`).  A name assigned again is another
    intermediate from there on."""
    assigned: Dict[int, int] = {}

    def value(sub):
        """The intermediate that `sub` is a window of, `(id, value)`: None
        for the element's tensors."""
        if sub is None or not sub.tensor.is_tmp:
            return None
        return id(sub.tensor), assigned.get(id(sub.tensor), 0)

    # The intermediates each product reads and writes, and those computed
    # from one that is mixed.
    named, mixed = [], set()
    for p in products:
        first, second = value(p.first), value(p.second)
        if p.dest.tensor.is_tmp and not p.add:
            key = id(p.dest.tensor)
            assigned[key] = assigned.get(key, 0) + 1
        dest = value(p.dest)
        named.append((first, second, dest))
        if dest is not None and (p.kind is Kind.MIXING or first in mixed
                                 or second in mixed):
            mixed.add(dest)
    # What each is read for, from the last product back.
    read_for: Dict[tuple, Set[object]] = {}
    orders: Dict[tuple, object] = {}
    for p, (first, second, dest) in zip(reversed(products), reversed(named)):
        into = {id(p.dest.tensor)} if dest is None else read_for.get(dest,
                                                                     set())
        if dest in mixed and len(into) > 1:
            orders.setdefault(dest, _stand_in(p.dest.tensor, dest[1]))
        if dest in orders:
            into = {dest}
        for each in (first, second):
            if each is not None:
                read_for.setdefault(each, set()).update(into)
    if not orders:
        return list(products)

    def taken(sub, key):
        if key not in orders:
            return sub
        return SubTensor(orders[key], sub.bbox, sub.offset, sub.sliced)

    return [dataclasses.replace(p, **{
        name: taken(getattr(p, name), key)
        for name, key in zip(('first', 'second', 'dest'), keys)})
            for p, keys in zip(products, named)]


def _raised_first(products: Sequence[Product]) -> List[Product]:
    """`products` with each copy that assigns an element's tensor and the
    product right after it that adds into it taken the other way round --
    `X = a Y; X += A B` as `X = A B; X += a Y` -- where both write the same
    window and neither reads `X`: the same two terms, the sum in the other
    order.  Asked of a section that reads an element's tensor and then adds
    into it (`classify`'s `updated`): the Bernstein basis' predictor, whose
    `I = power(0) Q; I += elevateDegree x taylorSum_1` otherwise runs the
    copy in a phase of copies ahead of the orders -- `I` written there,
    read back five phases on and written again -- where the product then
    assigns `I` and the copy adds into it in the same column pass, `I` read
    back right after the pass wrote it (`multi_element._scaled`), from the
    cache rather than from memory.  What SeisSol's hornerTaylor writes with the
    two terms swapped (BP1's `sw`, 0.983x and 0.967x of the order as handed
    over at o6 in F32 on GB200, elastic and acoustic, Horizon 140606).  The
    Taylor expansion, of the same pair but nothing read and added into,
    keeps its order, as it was measured."""
    out = list(products)
    for n in range(len(out) - 1):
        copied, raised = out[n], out[n + 1]
        dest = copied.dest.tensor
        if (copied.kind is not Kind.SCALE or copied.add or dest.is_tmp
                or raised.kind is Kind.SCALE or not raised.add
                or raised.dest.tensor is not dest
                or _range(raised.dest, 0) != _range(copied.dest, 0)
                or _range(raised.dest, 1) != _range(copied.dest, 1)
                or any(sub.tensor is dest
                       for sub in copied.operands + raised.operands)):
            continue
        out[n] = dataclasses.replace(raised, add=False)
        out[n + 1] = dataclasses.replace(copied, add=True)
    return out


#: Each kind's lowering, so far.
LOWERING = {Kind.OPERATOR: 'fma', Kind.MIXING: 'rows', Kind.SCALE: 'scale'}


def _steps(products: Sequence[Product]) -> Tuple[Step, ...]:
    """The products as steps, in the order they run: a product joins the
    open step into its destination where it accumulates, is of the step's
    kind, and nothing since that step opened read its destination or
    wrote what it reads.  A step runs where it closes."""
    out: List[Step] = []
    open_steps: List[List[Product]] = []

    def close(members):
        open_steps.remove(members)
        out.append(Step(tuple(members), LOWERING[members[0].kind]))

    for p in products:
        reads = {id(sub.tensor) for sub in p.operands}
        dest = id(p.dest.tensor)
        for members in list(open_steps):
            read_by = {id(sub.tensor) for m in members for sub in m.operands}
            if id(members[0].dest.tensor) in reads or dest in read_by:
                close(members)
        into = [m for m in open_steps if id(m[0].dest.tensor) == dest]
        # A scaled copy is a step of its own: a chained section's phases take
        # each where what it copies is whole (`GroupSection.phases`).
        if (into and p.add and p.kind is into[0][0].kind
                and p.kind is not Kind.SCALE):
            into[0].append(p)
            continue
        for members in into:
            close(members)
        open_steps.append([p])
    for members in list(open_steps):
        close(members)
    return tuple(out)


def _section(steps: Tuple[Step, ...], dtype) -> GroupSection:
    operators, outputs, scalars = [], [], []
    boxes: Dict[int, Tuple[object, Role, List[Range], List[Range]]] = {}

    def keep(tensor, role, sub):
        entry = boxes.setdefault(id(tensor), (tensor, role, [], []))
        entry[2].append(_range(sub, 0))
        entry[3].append(_range(sub, 1))

    for p in (p for s in steps for p in s.products):
        if p.kind is Kind.SCALE:
            # A copy into an intermediate is no output: a value of the
            # section (`Cones`), as an operator step's intermediate is.
            keep(p.first.tensor, Role.INTERMEDIATE if p.first.tensor.is_tmp
                 else Role.GROUP, p.first)
            if p.second is not None and not any(
                    t is p.second.tensor for t in scalars):
                scalars.append(p.second.tensor)
            if p.dest.tensor.is_tmp:
                keep(p.dest.tensor, Role.INTERMEDIATE, p.dest)
            elif not unstored(p.dest.tensor) and not any(
                    o is p.dest.tensor for o in outputs):
                outputs.append(p.dest.tensor)
            continue
        if p.scalar is not None and not any(
                t is p.scalar.tensor for t in scalars):
            scalars.append(p.scalar.tensor)
        for sub in (p.first, p.second):
            t = sub.tensor
            if t.is_tmp:
                keep(t, Role.INTERMEDIATE, sub)
            elif t.addressing.kind is Addressing.NONE:
                if not any(o is t for o in operators):
                    operators.append(t)
            else:
                small = p.kind is Kind.MIXING and sub is p.second
                keep(t, Role.SMALL if small else Role.GROUP, sub)
        t = p.dest.tensor
        if t.is_tmp:
            keep(t, Role.INTERMEDIATE, p.dest)
        elif not unstored(t) and not any(o is t for o in outputs):
            outputs.append(t)
    inputs, intermediates = [], []
    for tensor, role, rows, cols in boxes.values():
        if unstored(tensor):
            continue
        buffer = Buffer(tensor, role, _union(rows), _union(cols))
        (intermediates if role is Role.INTERMEDIATE else inputs).append(
            buffer)
    section = GroupSection(steps, tuple(operators), tuple(inputs),
                           tuple(intermediates), tuple(outputs), dtype,
                           scalars=tuple(scalars))
    return _staged(section, 0)


#: The asynchronous matrix engines' lowerings, F32 as 3xTF32 (TF32 halves
#: of A and B, `TF32_TERMS`): wgmma, a warpgroup's on sm_90a, A from
#: registers by ldmatrix and D in them; tcgen05, one thread's on sm_100a, A
#: and D in tensor memory.  B is read through descriptors, in the canonical
#: K-major order (`Stage.order`).
ASYNC_LOWERINGS = ('wgmma', 'tcgen05')

MATRIX_LOWERINGS = ('mma_sync', 'dmma') + ASYNC_LOWERINGS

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

#: The split of two accumulators, the leading one restarted (`TileRows.
#: restart`): D big beside D (tcgen05's tensor memory, wgmma's registers).
BF16X6_2 = '6xbf16/2'

#: The split of one accumulator a block of K, drained every block into the
#: total of the bulk epilogue's staged D (`terms.bf16x6_block`): D the
#: block's partial, no D big -- 6xBF16's tensor memory, where 6xbf16/2's
#: does not fit (o10, o12).  tcgen05's alone so far.
BF16X6_BLOCK = '6xbf16/block'

#: The splits whose partial the epilogue drains into the staged D's total
#: (`multi_element._tile_drain`): D big under `6xbf16/2`, D under
#: `6xbf16/block`.
DRAINED_SPLITS = (BF16X6_2, BF16X6_BLOCK)

#: By split (`SPLITS`): the parts an operand is held in, the bytes of a
#: part's element, and the rows of K one step of the engine's K takes --
#: a block of the folded star step (`block_rows`).  Either way a block is
#: 32 bytes of K a row.
SPLIT_PARTS = {'3xtf32': 2, '6xbf16': 3, BF16X6_2: 3, BF16X6_BLOCK: 3}
SPLIT_BYTES = {'3xtf32': 4, '6xbf16': 2, BF16X6_2: 2, BF16X6_BLOCK: 2}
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


def _halves_order(lowerings: Sequence[GroupSection]) -> List[GroupSection]:
    """`fill`'s lowerings again with A in TF32 halves (`_halved`), in its
    order of preference: the inputs' second stage first, and within each
    stage, a run of lowerings at a time, as many of A's buffers in halves as
    the run's sections hold first, each count over the run in its order --
    a section whose star step is folded (`fuse`) holds A in no buffer and
    keeps its place between the runs.  So where the fold is refused for one
    of B's tilings (`fuse_refusal`: B streamed through the converting
    ring), that tiling takes the halves in its place, behind the folded ones
    ahead of it and ahead of those behind it.  On the asynchronous engines
    a run's tilings of B in halves come before those of B whole, whatever
    the count: B whole is B in TF32 there (`multi_element._terms`), and A's
    halves spare work, not precision."""
    out: List[GroupSection] = []
    for doubled in sorted({t.doubled for t in lowerings}, reverse=True):
        run: List[GroupSection] = []

        def flush():
            parts = ([[t for t in run if split(t)],
                      [t for t in run if not split(t)]]
                     if run and asynchronous(run[0]) else [list(run)])
            for part in parts:
                most = max((len(halvable(t)) for t in part), default=0)
                out.extend(_halved(t, n) for n in range(most, -1, -1)
                           for t in part)
            run.clear()
        for t in lowerings:
            if t.doubled != doubled:
                continue
            if t.star:
                flush()
                out.append(t)
            else:
                run.append(t)
        flush()
    return out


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


def _async_engine(step: Step, context, engine: Optional[str],
                  wide: bool = False) -> Optional[str]:
    """The asynchronous matrix engine an F32 operator step takes on the
    context's target, or None: where the choice is the target's
    (`Options.matrix_engine` `auto`, unless `engine` holds it), wgmma on
    sm_90a and tcgen05 on sm_100a (`Target.wgmma`, `Target.tcgen05`).  An
    instruction's N is at most `ASYNC_N`, so the step's rows are; and
    tcgen05's rows hold a group's columns of the step, so that the
    smallest group, `MIN_ELEMENTS` of them, has to fit `TCGEN05_ROWS`.
    The group's own size is the fill rule's (`engine_elements`).  `wide`:
    the high-order tile's, whose tcgen05 products split a step wider than
    an instruction (`multi_element.TCGEN05_N_MAX`) -- N to what tensor
    memory holds beside A's two slots (`tile_tmem`)."""
    choice = engine or context.get_user_options().matrix_engine
    if choice != 'auto':
        return None
    target = context.target
    if wide and step.rows[1] - step.rows[0] > ASYNC_N:
        # The high-order tile's: on wgmma its passes over N (`tile_passes`),
        # on tcgen05 its products cut at 256 where tensor memory holds D.
        return _wide_engine(step, target)
    if step.rows[1] - step.rows[0] > ASYNC_N:
        return None
    if target.wgmma():
        return 'wgmma'
    width = step.cols[1] - step.cols[0]
    if target.tcgen05() and MIN_ELEMENTS * width <= TCGEN05_ROWS:
        return 'tcgen05'
    return None


def _wide_engine(step: Step, target) -> Optional[str]:
    """The asynchronous engine a step wider than an instruction's N takes
    in the high-order tile (`_async_engine`'s `wide`): wgmma, its passes
    over N; tcgen05 where its group's columns fit the lanes and tensor
    memory holds D beside A's two slots (`tile_tmem`)."""
    if target.wgmma():
        # Its passes over N (`tile_passes`).
        return 'wgmma'
    width = step.cols[1] - step.cols[0]
    rows = -(-(step.rows[1] - step.rows[0]) // 16) * 16
    if (target.tcgen05() and MIN_ELEMENTS * width <= TCGEN05_ROWS
            and tile_tmem(rows, len(step.products)) is not None):
        return 'tcgen05'
    return None


def _lowering(step: Step, dtype, context, sm: int, matrix: bool,
              engine: Optional[str] = None, wide: bool = False) -> str:
    """A step's lowering on the context's target: an operator step on the
    matrix engines where they are on (`matrix`, `matrix_enabled`) and the
    target has them (sm_80 on) and its products share the step's columns --
    an element's rows, which the tiling takes whole -- its kind's FMA form
    elsewhere.  F32 goes to the target's asynchronous engine where it has
    one and the step fits it (`_async_engine`), to mma_sync elsewhere and
    where `engine` holds it there."""
    if step.kind is not Kind.OPERATOR:
        return LOWERING[step.kind]
    if (not matrix or not matrix_enabled(context) or sm < 80
            or any(p.cols != step.cols for p in step.products)):
        return LOWERING[step.kind]
    if dtype is not Datatype.F32:
        return 'dmma'
    return _async_engine(step, context, engine, wide) or 'mma_sync'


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


def lower(section: GroupSection, context, matrix: bool = True,
          split: bool = False, lanes: bool = False,
          engine: Optional[str] = None, streamed: bool = False,
          double: bool = True, ring: int = 0,
          registers: int = 0, halves: int = 0,
          prepared: bool = False, star: str = '',
          output: str = 'red', roles: str = '',
          tile: Optional['TileRows'] = None,
          wide: bool = False, form: str = '3xtf32',
          restart: int = 0) -> GroupSection:
    """The section with each step's lowering for the context's target --
    the FMA forms only, where `matrix` is off; the lanes form's `lane` for
    every step, where `lanes` is on -- and the stages those lowerings read,
    B in TF32 halves where `split` asks -- an asynchronous step's in the
    split `form`, the high-order tile's (`TileRows.split`, and `6xbf16/2`'s
    `restart`) -- B streamed
    through a ring where `streamed` does, the inputs a trip ahead in a
    second stage where the options take them there (`second_stages`) and
    `double` does not decline it, and A in TF32 halves in as many as
    `halves` of the buffers that can hold it so (`_halved`).  An `fma` step
    reads only its operators' nonzeros (`nonzero_terms`) where they carry
    their numbers and `Options.skip_known_zeros` is on, as the per-element
    products do.
    `engine` holds F32 to mma_sync where it says so (`_lowering`).  `ring`
    slots of a ring a producer warp fills the inputs through, in place of
    the second stage, where the section takes one (`producer_refusal`).
    `prepared`: an asynchronous step's B halves prepared at generation
    where its operators carry their numbers (`Stage.prepared`), streamed
    through the prepared ring of the options' slots and rows where
    `streamed` asks.  `star` `engine`: the star step folded into each
    asynchronous step that can take it (`fuse`).  `output` `bulk` or `box`:
    D added into the output by bulk reductions where a matrix step can
    (`output_refusal`).  `roles` `three`: the block in the three roles
    where the section takes them (`roles_refusal`).  `tile`: the high-order
    tile's rows (`TileRows`, `tile_plan`, which checks the section takes
    it) -- on tcgen05 in the three roles, on wgmma in its own layout with
    the inputs through a producer's ring of `ring` slots (`rowless`).
    The matrix tiling is NVIDIA's: elsewhere every step takes an FMA form,
    as below sm_80."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    sm = (nvidia.sm_of(context)
          if getattr(context.target.hw, 'vendor', None) == 'nvidia' else 0)
    sparse = context.get_user_options().skip_known_zeros
    steps = []
    for s in section.steps:
        lowering = ('lane' if lanes
                    else _lowering(s, section.dtype, context, sm, matrix,
                                   engine, wide))
        steps.append(dataclasses.replace(
            s, lowering=lowering,
            terms=nonzero_terms(s) if sparse and lowering == 'fma'
            else None))
    if any(s.lowering in MATRIX_LOWERINGS for s in steps):
        # The matrix tiling's mixing steps block-wide, a thread a row of A.
        steps = [dataclasses.replace(s, lowering='mix')
                 if _mixes(s, section) else s for s in steps]
    staged = _staged(dataclasses.replace(section, steps=tuple(steps)), sm,
                     split, sparse, streamed=streamed, prepared=prepared,
                     form=form, restart=restart)
    if star == 'engine':
        staged = fuse(staged, wide)
    if output in ('bulk', 'box'):
        staged = dataclasses.replace(staged, steps=tuple(
            dataclasses.replace(s, output=output)
            if output_refusal(staged, s, context) is None else s
            for s in staged.steps))
    if any(st.prepared and st.streamed for st in staged.stages):
        options = context.get_user_options()
        staged = dataclasses.replace(
            staged, ring_slots=int(options.matrix_ring_slots),
            ring_rows=int(options.matrix_ring_rows))
        staged = _held(staged, context)
    pitched = _pitched(staged)
    if tile is not None and not lanes:
        tiled = dataclasses.replace(pitched, tile=tile, doubled=0)
        return _held(dataclasses.replace(_bulk_pitched(tiled),
                                         ring=int(ring or 1)), context)
    if roles and not lanes:
        roled = dataclasses.replace(pitched, roles=roles, doubled=0)
        if roles_refusal(roled, context) is None:
            return _held(roled, context)
    if ring and not lanes:
        ringed = _bulk_pitched(pitched)
        if producer_refusal(ringed, context) is None:
            return dataclasses.replace(
                ringed, ring=int(ring), doubled=0,
                registers=int(registers)
                if context.target.register_budgets() else 0)
    return _halved(dataclasses.replace(
        pitched, doubled=second_stages(staged, context)
        if double and not lanes else 0), halves)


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


def roles_refusal(section: GroupSection, context) -> Optional[str]:
    """Why the section cannot run in the three roles (`Options.
    matrix_roles`), or None where it can: one asynchronous step, on
    tcgen05 so far, with the star step folded into it (`matrix_star`
    `engine`) -- the element warps compute A into its ring -- and B
    streamed prepared through the operator ring (`matrix_ring`
    `prepared`), which the operator role fills; D added a cell at a time
    by the mma role, not by bulk reductions."""
    if roles_asked(context) == 'off':
        return 'the option is off'
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return f'{len(steps)} asynchronous steps; the roles take one'
    step = steps[0]
    if step.lowering != 'tcgen05':
        return (f'the step is {step.lowering}\'s; three roles are tcgen05\'s '
                f'(sm_100a) so far')
    if not folded(section, step):
        return ('the star step is not folded into the operator step '
                '(`matrix_star` `engine`): the element warps compute A '
                'into its ring')
    others = sorted({s.lowering for s in section.steps
                     if s.lowering not in ASYNC_LOWERINGS + ('fused',)})
    if others:
        return (f'steps of {", ".join(others)} beside the asynchronous one; '
                f'the roles take its folded star and it alone')
    if not all(st.prepared and st.streamed
               for st in _step_stages(section, step)):
        return ('B does not stream prepared (`matrix_ring` `prepared`): the '
                'operator role fills that ring')
    if step.output:
        return ('D is added by bulk reductions; the mma role adds it a cell '
                'at a time')
    return None


def roles_notes(group: 'ElementGroup', context) -> List[str]:
    """What the kernel's comment says of the block's roles where the options
    ask for them (`Options.matrix_roles`): the warps each role takes and
    what it does, or why the block runs in none -- the section's refusal,
    or, where its own plan would take them, the fill rule's choice of
    another plan (`fill`)."""
    asked = roles_asked(context)
    if asked == 'off':
        return []
    section = group.section
    if section.roles:
        e = group.elements
        mma = e + OPERATOR_WARPS
        return [f'the block in three roles, meeting on the rings and on a '
                f'named barrier each: warps 0 to {e - 1} stage their '
                f'elements and compute A into the folded star\'s ring '
                f'(star), warp {e} fills B\'s prepared ring by bulk copies '
                f'(operator), warps {mma} to {mma + MMA_WARPS - 1} issue the '
                f'products and add D into the outputs (mma)']
    why = roles_refusal(dataclasses.replace(section, roles=asked), context)
    if why is None:
        why = ('the roles\' plan does not fit the group the fill rule '
               'chose, which this one does')
    return [f'matrix_roles={asked} declined: {why}']


# -- the high-order tile ------------------------------------------------------ #

@dataclass(frozen=True)
class TileRows:
    """The high-order tile's rows (`Options.matrix_tile` `high`): the
    group's rows -- an element's quantities, element after element -- on
    the engine's rows densely, `per` whole elements a tile of `m` rows,
    `tiles` tiles, a tile's rows past its elements padding.  Row `r` of
    tile `t` is the group's row `used * t + r`: element `per * t + r //
    width`, quantity `r % width` -- an element's rows crossing warps where
    they fall so, each row the mixing's and the epilogue's own.

    On wgmma a tile is a consumer warpgroup's m64 (`Options.
    matrix_consumers` of them), and the block its own layout (`rowless`):
    the consumer warpgroups, each a role of its own, and the producer's
    warps behind them (`tile_warps`), no warp an element's.  On tcgen05 the
    one M of 128 rows, tensor memory's lanes, in the three roles
    (`GroupSection.roles`), `per` elements as many as hold."""

    engine: str
    #: An element's rows: the step's columns, its quantities.
    width: int
    per: int
    tiles: int
    #: What of B a block streams and multiplies (`Options.matrix_spans`,
    #: `tile_chunks`): `kept` spans, or `dense` whole widths.
    spans: str = 'kept'
    #: How the blocks of K are walked (`Options.matrix_groups`,
    #: `tile_groups`): one `loop` whose body dispatches on a block's width,
    #: each product of a block then of that width (`tile_chunks`), or
    #: `unrolled`.
    groups: str = 'unrolled'
    #: tcgen05's: the star role's bands of four warps, each covering
    #: tensor memory's 128 lanes, the blocks of A taken in turn; and D's
    #: slots in tensor memory, two where they fit beside A's ring
    #: (`TMEM_BUDGET`), the epilogue of a trip under the next one's products.
    bands: int = 0
    dslots: int = 1
    #: How the blocks take their tiles (`Options.tile_schedule`): `static`,
    #: or `clc` / `auto` where the target has cluster launch control --
    #: the input warp's lane 0 claims the next tile with try_cancel and
    #: hands it to every warp through a ring (`batch_loop.TileSchedule`).
    schedule: str = 'static'
    #: tcgen05's: the slots of A's ring in tensor memory (`STAR_SLOTS`'s
    #: four where they fit beside D, two at o12: `tile_tmem`) that the
    #: bands own alike -- three of the four at three bands.
    aslots: int = 4
    #: wgmma's passes over N (`Options.matrix_passes`, `tile_passes`): D a
    #: pass's rows at a time, every block's A computed again a pass.
    passes: int = 1
    #: I, the group operand the folded star step reads (`chunked_input`),
    #: in chunks of `chunk` rows of K, every element's a slot of a ring of
    #: `cslots` of its own (`Options.matrix_input_chunks`), streamed in the
    #: order the blocks of K read them, again a pass (`tile_input_rounds`);
    #: 0 where the input ring's slot holds I whole beside the trip's star
    #: matrices.
    chunk: int = 0
    cslots: int = 0
    #: How far apart the elements' chunks lie in a slot (`Options.
    #: matrix_input_stride`, `chunk_floats`): rows of K times I's columns
    #: (`packed`), or rounded up to an odd number of sixteen bytes (`odd`).
    stride: str = 'packed'
    #: How the epilogue adds D into the output (`tile_output`,
    #: `Options.matrix_output`): `red`, or on tcgen05 `bulk` or `box`.
    output: str = 'red'
    #: tcgen05's: which thread of the mma warp issues (`Options.
    #: matrix_issue`, `tile_issue`): the warp's first lane, each wait,
    #: product and commit under its predicate (`thread`), or the lane
    #: `elect.sync` picks, the trip in one branch of its own (`elect`).
    issue: str = 'thread'
    #: tcgen05's group loop: where its tables are (`Options.tile_tables`,
    #: `tile_tables`), global memory (`device`) or constant memory.
    tables: str = 'device'
    #: tcgen05's: how B's ring is numbered (`Options.matrix_slots`,
    #: `tile_slots`): its chunks' rounds counted over the trips (`round`), or
    #: by the trip as A's ring is, block `j` slot `j % slots` every trip, the
    #: group loop's body written out a slot of the rings' depth at a time.
    slots: str = 'round'
    #: Which lane of the input warp (tcgen05) or the producer's first warp
    #: (wgmma) issues the bulk copies of I (`Options.matrix_input_issue`,
    #: `tile_input_issue`): each element's lane its own (`lane`), or the
    #: lane `elect.sync` picks, every element's (`elect`); or, I in chunks,
    #: every lane its share of 16-byte asynchronous copies (`lanes`).
    inputs: str = 'lane'
    #: Where the elected lane's copies of I's chunks take the elements'
    #: pointers from (`Options.matrix_input_pointers`, `tile_input_pointers`):
    #: every lane loads them again each round (`round`), or each element's
    #: lane loads its own once a trip into a table in shared memory that
    #: every round reads (`trip`).
    pointers: str = 'round'
    #: Whether the input warp (tcgen05) or the producer (wgmma) asks L2 for
    #: the next trip's I a trip ahead (`Options.matrix_input_ahead`,
    #: `tile_input_ahead`): `off` or `l2`.
    ahead: str = 'off'
    #: tcgen05's: A's ring and B's (`two`), or one ring for both, B's of
    #: A's slots, a wait and a commit a block (`one`; `Options.
    #: matrix_handoffs`, `tile_handoffs`).
    handoffs: str = 'two'
    #: tcgen05's: how the mma warp waits for a slot (`Options.matrix_wait`):
    #: `try_wait` again (`try`), with a suspend-time hint (`suspend`), or
    #: `test_wait` in a spin (`test`).
    wait: str = 'try'
    #: How the products split F32 (`Options.matrix_split`, `tile_split`,
    #: `SPLITS`): `3xtf32`, or `6xbf16` -- A's three BF16 terms a block of
    #: 16 rows of K into tensor memory or shared memory, B's prepared so,
    #: the six products into D (`BF16X6_PLAN`) -- or `6xbf16/2`, the
    #: leading (0,0) into D big apart (`bf16x6_2_plan`).
    split: str = '3xtf32'
    #: `6xbf16/2`'s: the blocks of K D big lives between two drains
    #: (`Options.matrix_split_restart`, `tile_restart`), 0 for all of K;
    #: 1 for `6xbf16/block`, 0 for the other splits.
    restart: int = 0
    #: `6xbf16/block`'s: how D goes to the epilogue that drains it every
    #: block (`Options.matrix_drain`, `tile_drain`): `halves` -- two halves
    #: of N, an mbarrier pair each -- or `whole`; empty for the other
    #: splits.
    drain: str = ''

    @property
    def granule(self) -> int:
        """The rows of N a span is made of: the engine's N, a multiple of
        8 on wgmma and of 16 on tcgen05 at its M of 128 -- whose D column
        a span starts at, too."""
        return 16 if self.engine == 'tcgen05' else 8

    @property
    def descending(self) -> bool:
        """Whether B's pieces lay their tiles of N last first, each span
        running to its stage's last row (`tile_chunks`): on wgmma, so that
        every span's products start at the accumulators' first register --
        D's fragment gives a register the same column whatever N, but
        ptxas serializes the wgmmas of a chain whose accumulators start
        elsewhere (C7511).  On tcgen05 a span starts at its own column of
        tensor memory instead (`d_column`)."""
        return self.engine == 'wgmma'

    @property
    def m(self) -> int:
        """A tile's rows: the engine's M."""
        return TCGEN05_ROWS if self.engine == 'tcgen05' else 64

    @property
    def elements(self) -> int:
        return self.per * self.tiles

    @property
    def used(self) -> int:
        """A tile's rows its elements take."""
        return self.per * self.width

    def place(self, element: int, quantity: int) -> Tuple[int, int]:
        """`(tile, row)` of the group's element `element`, quantity
        `quantity`."""
        return element // self.per, (element % self.per) * self.width \
            + quantity


#: The producer's warps of the high-order tile on wgmma (`rowless`): the
#: first stages the trip's inputs into the input ring, a bulk copy a column
#: of an element a lane (`compute.multi_element`'s `_produce`), the second
#: fills the prepared operator ring.
TILE_PRODUCER_WARPS = 2


#: The rows of K a chunk of I takes where the options leave it to the tile
#: (`Options.matrix_input_chunks` `auto`): four blocks of K, as the
#: hand-written kernels stream it -- on tcgen05, and on wgmma where I whole
#: keeps fewer elements a trip (`tile_plan`).
TILE_CHUNK = 32

#: The slots of the ring I's chunks stream through (`TileRows.cslots`): two,
#: as the hand-written kernels' (ISTAGES).
TILE_CHUNK_SLOTS = 2


def star_operand(section: GroupSection) -> Optional[Buffer]:
    """The group operand the tile's folded star step reads (I of the
    volume), or None where the section has no such step."""
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return None
    mixes = star_mixes(section, steps[0])
    if not mixes:
        return None
    return section.buffer(mixes[0].products[0].first.tensor)


def chunked_input(section: GroupSection) -> Optional[Buffer]:
    """The input the high-order tile streams in chunks (`TileRows.chunk`),
    or None where the input ring holds every input whole."""
    if section.tile is None or not section.tile.chunk:
        return None
    return star_operand(section)


def chunks_asked(context) -> int:
    """The rows of K the options ask a chunk of I to take (`Options.
    matrix_input_chunks`): 0 for `auto`, `INPUT_CHUNKS_WHOLE` for `whole`,
    else the rows."""
    from tensorforge.common.options import parse_matrix_input_chunks
    return parse_matrix_input_chunks(getattr(
        context.get_user_options(), 'matrix_input_chunks', 0) or 0)


def input_chunk(section: GroupSection, context) -> int:
    """The rows of K a chunk of I takes in the tile of the lowered
    `section` (`TileRows.chunk`) where it takes chunks: the options'
    (`Options.matrix_input_chunks`), or `TILE_CHUNK` where I has more rows
    than that -- 0, I whole, where the options say so, where a bulk copy
    cannot take a column of it (`_bulk_source`), or where its rows do not
    start where the products' contraction does, which the blocks of K count
    from.  On wgmma `auto` takes them only where I whole keeps fewer
    elements a trip (`tile_plan`)."""
    from tensorforge.common.options import (INPUT_CHUNKS_WHOLE,
                                            parse_matrix_input_chunks)
    asked = parse_matrix_input_chunks(getattr(
        context.get_user_options(), 'matrix_input_chunks', 0) or 0)
    if asked == INPUT_CHUNKS_WHOLE:
        return 0
    buffer = star_operand(section)
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if buffer is None or not _bulk_source(buffer):
        return 0
    if steps[0].products[0].depth[0] != buffer.rows[0]:
        return 0
    if not asked and buffer.height <= TILE_CHUNK:
        return 0
    return asked or TILE_CHUNK


def input_stride_asked(context) -> str:
    """How far apart the options ask the elements' chunks of I to lie in a
    slot (`Options.matrix_input_stride`): `auto`, `packed` or `odd`."""
    return getattr(context.get_user_options(), 'matrix_input_stride',
                   'auto')


def tile_input_stride(chunk: int, context) -> str:
    """How far apart the tile's elements' chunks of I lie in a slot
    (`TileRows.stride`): as the options ask where I streams in chunks of
    `chunk` rows of K, `odd` for `auto` -- which a GB200 measured ahead of
    `packed` at every order, with the elected lane's copies 0.978, 0.906
    and 0.985 of its time at o8, o10 and o12, with every lane's 0.926 at o8
    (J7, Horizon 115998), and a GH200 at o10 and o12 with I in chunks,
    0.987 and 0.978, at o8 1.012, the bank conflicts gone there too, where
    wgmma's `auto` keeps I whole (Vista 1187910) -- `packed` where I is
    whole (`chunk` 0)."""
    if not chunk:
        return 'packed'
    asked = input_stride_asked(context)
    return 'odd' if asked == 'auto' else asked


def chunk_floats(tile: 'TileRows', width: int, size: int) -> int:
    """The elements an element's chunk of I takes in a slot of the tile's
    ring of them (`_InputChunks.per_element`): its rows of K times I's
    `width` columns -- `odd`, rounded up to an odd number of sixteen bytes
    of elements of `size` bytes, so that a warp's 16-byte reads of several
    elements' chunks fall on distinct banks."""
    floats = tile.chunk * width
    if tile.stride != 'odd':
        return floats
    unit = 16 // size
    units = -(-floats // unit)
    return (units + 1 - units % 2) * unit


def input_chunks(buffer: Buffer, rows: int) -> Tuple[Tuple[int, int], ...]:
    """I's chunks of `rows` rows of K (`TileRows.chunk`): `(lo, hi)` rows
    of the box each, the last as many as remain."""
    return tuple((lo, min(lo + rows, buffer.rows[1]))
                 for lo in range(buffer.rows[0], buffer.rows[1], rows))


def tile_input_rounds(section: GroupSection, step: Step) -> Tuple[int, ...]:
    """The chunks of I a trip streams, in the order the tile's blocks of K
    read them (`TileRows.chunk`): every chunk in turn; with wgmma's passes
    over N, each pass's again -- those of its blocks (`tile_pass_chunks`),
    a block whose B has no entry in the pass reading none."""
    tile = section.tile
    rows = block_rows(section)
    per = tile.chunk // rows
    chunks = tile_chunks(section, step)
    out: List[int] = []
    for first, count in tile_pass_chunks(section, step):
        seen: List[int] = []
        for chunk in chunks[first:first + count]:
            h = chunk[0][1] // rows // per
            if h not in seen:
                seen.append(h)
        out += seen
    return tuple(out)


def tile_input_reads(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int, bool, bool], ...]:
    """For each of the tile's chunks of B in turn (`tile_chunks`, a block
    of K of a pass each): the chunk of I its block reads, that chunk's
    round in the trip (`tile_input_rounds`), and whether the block is the
    pass's first and its last to read it -- the pass's blocks in the order
    of K, a chunk's consecutive."""
    rows = block_rows(section)
    per = section.tile.chunk // rows
    chunks = tile_chunks(section, step)
    out: List[Tuple[int, int, bool, bool]] = []
    at = 0
    for first, count in tile_pass_chunks(section, step):
        hs = [chunks[j][0][1] // rows // per
              for j in range(first, first + count)]
        if hs != sorted(hs):
            raise ValueError(f'{step.dest.alias}: a pass\'s blocks of K out '
                             f'of order')
        order = sorted(set(hs))
        for i, h in enumerate(hs):
            out.append((h, at + order.index(h), i == 0 or hs[i - 1] != h,
                        i + 1 == len(hs) or hs[i + 1] != h))
        at += len(order)
    return tuple(out)


def tile_asked(context) -> str:
    """The tile the options ask for (`Options.matrix_tile`)."""
    return getattr(context.get_user_options(), 'matrix_tile', 'off')


def split_asked(context) -> str:
    """How the options ask the tile to split F32 (`Options.matrix_split`):
    `auto`, `3xtf32`, `6xbf16`, `6xbf16/2` or `6xbf16/block` -- an old
    spelling the options were given as such, not parsed, refused as the
    parser refuses it (`options.refuse_renamed_split`)."""
    from tensorforge.common.options import refuse_renamed_split
    asked = getattr(context.get_user_options(), 'matrix_split', '3xtf32')
    refuse_renamed_split(asked)
    return asked


def split_chosen(context) -> bool:
    """Whether the options choose the tile's split themselves
    (`Options.matrix_split` asked for, or set apart from its default
    `3xtf32`), and not `auto` -- where they do not, the accuracy class
    asked for chooses it (`accuracy_split`)."""
    asked = split_asked(context)
    if asked == 'auto':
        return False
    getter = getattr(context, 'get_asked_options', None)
    return asked != '3xtf32' or (getter is not None
                                 and 'matrix_split' in getter().asked())


def ffma_split(section: GroupSection, context) -> Optional['SplitChoice']:
    """The first row of `FFMA_SPLITS` that names `section` on the context's
    target -- its signature, its element type, the target's architecture
    among the row's -- or None."""
    arch = str(getattr(context.target.hw, 'model', ''))
    signature = slot_signature(section)
    for entry in FFMA_SPLITS:
        if (entry.signature == signature and section.dtype in entry.dtypes
                and any(arch.startswith(a) for a in entry.archs)):
            return entry
    return None


def bf16x6_2_fits(section: GroupSection) -> bool:
    """Whether `6xbf16/2`'s D, D big and A's two slots fit tcgen05's tensor
    memory for `section` (`tile_tmem`): o4 to o8 at the volume, not o10 or
    o12 -- its N and its products by `slot_signature`."""
    _, _, operators, rows, _ = slot_signature(section)
    return tile_tmem(-(-rows // 16) * 16, operators,
                     parts=SPLIT_PARTS[BF16X6_2], big=True) is not None


def accuracy_split(context, section: Optional[GroupSection] = None) -> str:
    """The tile's split as the accuracy class asked for (`Options.accuracy`)
    chooses it where the options do not (`split_chosen`): under `better`
    `6xbf16/2`, drained every block (`SPLIT_RESTART`) the better class
    (`pir.terms.ACCURACY`), on every target -- where it does not fit (GB200's
    tensor memory at o10 and o12, `bf16x6_2_fits`) the tile declines and
    FFMA's forms take the section; under `ffma` where `FFMA_SPLITS` names
    the section on the target, which none does; 3xTF32 elsewhere --
    `relaxed`'s, and the split `ffma`'s `auto` declines (`auto_plan`),
    `ffma-strict`'s taking no split at all.  `6xbf16/block` and the other
    restarts are the options' to ask for (`matrix_split`,
    `matrix_split_restart`): their error, as small, has a larger sign (the
    tz2 model's beta at o8: -4.8e-8 and, every two blocks, -6.4e-8, against
    -2.6e-8 drained every block)."""
    asked = accuracy_asked(context)
    if asked == 'better':
        return BF16X6_2
    if asked == 'ffma' and section is not None:
        entry = ffma_split(section, context)
        if entry is not None:
            return entry.split
    return '3xtf32'


def tile_split(context, section: Optional[GroupSection] = None) -> str:
    """The split the high-order tile takes (`TileRows.split`, `SPLITS`):
    as the options ask (`split_chosen`), else as the accuracy class asked
    for chooses (`accuracy_split`) -- 3xTF32 under `relaxed` and for
    `auto`."""
    if split_chosen(context):
        return split_asked(context)
    return accuracy_split(context, section)


#: `Options.matrix_split_restart`'s `auto`: D big drained every block, the
#: one restart of the better class (`pir.terms.ACCURACY`).  The tz2 model
#: puts its error furthest below FFMA's (0.49 and 0.37 of it at o6 and o8;
#: every two blocks 0.74 and 0.53) and its sign least: the error along the
#: result, beta, -2.6e-8 at o8 on SeisSol's bulk kernels, every two blocks
#: -6.4e-8, every three -1e-7, never -2.2e-7.  Every two blocks is the
#: faster at o8 on GB200 -- the tile at 1.02x the 3xTF32 tile's time
#: against 1.31x drained every block (J-bf2c, Horizon 133918) -- and
#: relaxed's class.
SPLIT_RESTART = 1


def tile_restart(context, split: str) -> int:
    """The blocks of K `6xbf16/2`'s D big lives between two drains
    (`TileRows.restart`): as the options ask (`Options.
    matrix_split_restart`), `SPLIT_RESTART` for `auto`; 1 for
    `6xbf16/block`, whose D is drained every block whatever the option
    asks -- the restart is the split's (`BF16X6_BLOCK_PLAN`); 0 for the
    other splits, which have no D big."""
    if split == BF16X6_BLOCK:
        return 1
    if split != BF16X6_2:
        return 0
    asked = getattr(context.get_user_options(), 'matrix_split_restart',
                    'auto')
    return SPLIT_RESTART if asked == 'auto' else int(asked)


def tile_drain(context, split: str) -> str:
    """How `6xbf16/block` hands D to the epilogue that drains it every
    block (`TileRows.drain`): as the options ask (`Options.matrix_drain`),
    `halves` for `auto` -- the epilogue draining one half of N while the
    mma warp's products fill the other; empty for the other splits."""
    if split != BF16X6_BLOCK:
        return ''
    asked = getattr(context.get_user_options(), 'matrix_drain', 'auto')
    return 'halves' if asked == 'auto' else asked


def drain_halves(tile_n: int, drain: str) -> Tuple[Tuple[int, int, int],
                                                   ...]:
    """`6xbf16/block`'s parts of D's `tile_n` columns on tcgen05
    (`TileRows.drain`), each `(first, end, slot)` -- `slot` the drains'
    ring's (`multi_element._tile_tcgen05`): `halves` two, the first half of
    N rounded up to 16 columns, a slot each; `whole` one slot, D in parts
    of at most an instruction's N (256: o12's 368 columns in 256 and 112).
    A block's products go into each part apart, the first of them in a
    part writing it from nothing."""
    widest = 256   # tcgen05's N at most (`multi_element.TCGEN05_N_MAX`)
    if drain == 'halves':
        half = -(-tile_n // 32) * 16
        if half > widest:
            raise ValueError(f'a half of {half} columns, past an '
                             f'instruction\'s N')
        return ((0, half, 0), (half, tile_n, 1))
    return tuple((c, min(tile_n, c + widest), 0)
                 for c in range(0, tile_n, widest))


def spans_asked(context) -> str:
    """What of B the options ask the tile to stream (`Options.
    matrix_spans`): whole widths wherever known zeros are not skipped
    (`Options.skip_known_zeros`), as `kept_tiles` keeps every tile then."""
    options = context.get_user_options()
    if not getattr(options, 'skip_known_zeros', True):
        return 'dense'
    return getattr(options, 'matrix_spans', 'kept')


def schedule_asked(context) -> str:
    """How the options ask the tile's blocks to take their tiles
    (`Options.tile_schedule`)."""
    return getattr(context.get_user_options(), 'tile_schedule', 'static')


def tile_schedule(engine: str, context) -> str:
    """The schedule the tile takes: the options' where the target has
    cluster launch control (`Target.launch_control`: sm_100 on, so tcgen05's
    tile, whose input warp claims), else `static`."""
    asked = schedule_asked(context)
    if asked == 'static' or engine != 'tcgen05' \
            or not context.target.launch_control():
        return 'static'
    return asked


#: The registers a wgmma consumer thread gives D in the high-order tile
#: (`tile_passes`): N / 2 of them a pass -- o10's 224 rows 112, o12's 368
#: two passes of 92.
TILE_ACCUMULATORS = 128


def tile_passes(engine: str, rows: int, context, sets: int = 1,
                least: int = 1) -> int:
    """The tile's passes over a step's `rows` rows of N: the options'
    (`Options.matrix_passes`), or the fewest whose D a wgmma consumer
    thread holds in `TILE_ACCUMULATORS` registers -- `sets` sets of them,
    `6xbf16/2`'s three: D, D big and D big's total (o6 one pass, o8 two,
    o10 three, o12 five) -- each pass at most an instruction's 256 rows,
    and `least` of them (`BF16X6_TWO_PASS_ROWS`); one on tcgen05, whose D
    is tensor memory's."""
    asked = int(getattr(context.get_user_options(), 'matrix_passes', 0) or 0)
    if engine != 'wgmma':
        return 1
    if asked:
        return asked
    n = -(-rows // 8) * 8
    return max(-(-sets * n // (2 * TILE_ACCUMULATORS)), -(-n // ASYNC_N),
               least)


#: The rows of N past which wgmma's tile in `6xbf16` takes two passes at
#: least (`tile_passes`): a pass's D half the registers, room for a second
#: consumer warpgroup.  A GH200 ran the volume at o10 -- 220 rows -- in two
#: passes at 29.50 ns an element against one pass's 36.21, one warpgroup of
#: seven elements at 255 registers: 1.254 and 1.540 of the 3xTF32 tile's
#: time (J-bf2d, Vista 1219569).  o8's 120 rows keep one pass, unmeasured;
#: o12 takes two already.
BF16X6_TWO_PASS_ROWS = 128


def tile_pass_bounds(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int], ...]:
    """The tile's passes over N (`TileRows.passes`): `(lo, hi)` rows of the
    step's stages each, in the engine's granules, as even as they allow."""
    tile = section.tile
    width = _step_stages(section, step)[0].width
    passes = tile.passes if tile is not None else 1
    granule = tile.granule if tile is not None else 8
    units = -(-width // granule)
    return tuple((min(width, units * p // passes * granule),
                  min(width, units * (p + 1) // passes * granule))
                 for p in range(passes))


def groups_asked(context) -> str:
    """How the options ask the tile to walk its groups (`Options.
    matrix_groups`): `auto`, `loop` or `unrolled`."""
    return getattr(context.get_user_options(), 'matrix_groups', 'unrolled')


def issue_asked(context) -> str:
    """Which thread of the mma warp the options ask to issue (`Options.
    matrix_issue`): `auto`, `thread` or `elect`."""
    return getattr(context.get_user_options(), 'matrix_issue', 'auto')


def tile_issue(engine: str, context) -> str:
    """Which thread issues the tile's products on `engine` (`TileRows.
    issue`): as the options ask on tcgen05, whose products a thread issues,
    and for `auto` the lane elect.sync picks (J6b: with the tables in
    constant memory 0.95 to 1.02 of the first lane's time on a GB200); on
    wgmma the warpgroup's, `thread` as ever."""
    if engine != 'tcgen05':
        return 'thread'
    asked = issue_asked(context)
    return 'elect' if asked == 'auto' else asked


def slots_asked(context) -> str:
    """How the options ask the tile to number B's ring (`Options.
    matrix_slots`): `round` or `trip`."""
    return getattr(context.get_user_options(), 'matrix_slots', 'round')


def tile_slots(engine: str, context) -> str:
    """How the tile on `engine` numbers B's ring (`TileRows.slots`): as
    the options ask on tcgen05, `round` on wgmma, whose passes walk B's
    chunks again."""
    return slots_asked(context) if engine == 'tcgen05' else 'round'


def input_issue_asked(context) -> str:
    """Which lane the options ask to issue the tile's bulk copies of I
    (`Options.matrix_input_issue`): `auto`, `lane` or `elect`."""
    return getattr(context.get_user_options(), 'matrix_input_issue', 'auto')


def tile_input_issue(engine: str, context, chunk: Optional[int] = None
                     ) -> str:
    """Which lane issues the tile's bulk copies of I on `engine`
    (`TileRows.inputs`): as the options ask, on both engines -- tcgen05's
    input warp and wgmma's producer copy I alike -- every lane's 16-byte
    copies (`lanes`) where I streams in chunks (`chunk` rows of K a
    chunk), and where I is whole (`chunk` 0) the engine's own issue, as
    `auto`'s.  `auto`, on both engines the elected lane where I is
    whole: on tcgen05, which a GB200 measured faster than each element's
    lane (J5: o6 2.37 ns an element against 3.05), and on wgmma, which a
    GH200 measured ahead on SeisSol's premultiplied fluxes (below); where
    I streams in chunks on tcgen05 every lane's copies (J7, below), on
    wgmma each element's lane, which a GH200 measured ahead with I in
    chunks of 32 (J7, Vista 1187910: the elected lane's copies 1.088 to
    1.809 times its time at o8 to o12, every lane's 1.002 to 1.038)."""
    asked = input_issue_asked(context)
    if asked == 'lanes' and chunk == 0:
        # `lanes` declined where I is whole: the engine's own issue, as
        # `auto` takes it -- the elected lane, where on tcgen05 each
        # element's lane's copies ran 1.34x its time at o6 (J7, Horizon
        # 115998: 3.08 against 2.30 ns an element).
        asked = 'auto'
    if asked == 'auto' and engine == 'tcgen05' and chunk:
        # `auto` on tcgen05 where I streams in chunks: every lane's copies,
        # which a GB200 measured ahead of the elected lane's with the odd
        # stride (`tile_input_stride`), o8 4.43 against 5.25 ns an element,
        # o10 8.02 against 8.52, o12 25.50 against 26.37 (J7, Horizon
        # 115998) -- the pointers once a trip with the elected lane 24.96 at
        # o12, within what identical kernels moved there.
        return 'lanes'
    if asked == 'auto' and engine == 'wgmma' and chunk:
        # `auto` on wgmma where I streams in chunks: each element's lane,
        # as a GH200 measured it (J7, above).
        return 'lane'
    if asked == 'auto':
        # The elected lane where I is whole, on wgmma too: a GH200 measured
        # it ahead of each element's lane's copies on SeisSol's premultiplied
        # fluxes, I staged whole at o4 to o8 -- localFluxAll 4.8 % at o6 and
        # 2.1 % at o8, neighboringFlux 9.3, 20.7 and 2.7 % at o4, o6 and o8
        # (Vista 1189236) -- and behind on localFluxAll at o4 alone, 2.5 %,
        # where its written-out copies took 24 B of stack a thread and each
        # element's lane's none; there `auto` takes the slot form
        # (`FORM_CHOICES`).
        return 'elect'
    return asked


def input_pointers_asked(context) -> str:
    """Where the options ask the elected lane's copies of I's chunks to take
    the elements' pointers from (`Options.matrix_input_pointers`): `round`
    or `trip`."""
    return getattr(context.get_user_options(), 'matrix_input_pointers',
                   'round')


def tile_input_pointers(inputs: str, chunk: int, context) -> str:
    """Where the tile's copies of I take the elements' pointers from
    (`TileRows.pointers`): as the options ask where the elected lane copies
    I in chunks (`inputs` `elect`, `chunk` rows of K a chunk); `round`
    where each element's lane copies its own, its pointer in hand, and
    where I is whole, copied once a trip."""
    if inputs != 'elect' or not chunk:
        return 'round'
    return input_pointers_asked(context)


def input_ahead_asked(context) -> str:
    """Whether the options ask the tile to reach for the next trip's I a
    trip ahead (`Options.matrix_input_ahead`): `off` or `l2`."""
    return getattr(context.get_user_options(), 'matrix_input_ahead', 'off')


def tile_input_ahead(schedule: str, context) -> str:
    """Whether the tile reaches for the next trip's I a trip ahead
    (`TileRows.ahead`): as the options ask where the blocks stride over the
    batch, `off` where they take their tiles by claims (`TileRows.schedule`)
    -- the next tile a claim's answer, not a stride on."""
    return input_ahead_asked(context) if schedule == 'static' else 'off'


def handoffs_asked(context) -> str:
    """How the options ask the tile to hand a block's operands over
    (`Options.matrix_handoffs`): `two` or `one`."""
    return getattr(context.get_user_options(), 'matrix_handoffs', 'two')


def tile_handoffs(engine: str, context) -> str:
    """How the tile on `engine` hands a block's operands over
    (`TileRows.handoffs`): as the options ask on tcgen05, `two` on wgmma,
    whose warpgroups each fill their own A."""
    return handoffs_asked(context) if engine == 'tcgen05' else 'two'


def wait_asked(context) -> str:
    """How the options ask the mma warp to wait (`Options.matrix_wait`)."""
    return getattr(context.get_user_options(), 'matrix_wait', 'try')


def tile_wait(engine: str, context) -> str:
    """How the mma warp on `engine` waits (`TileRows.wait`): as the
    options ask on tcgen05, `try` on wgmma."""
    return wait_asked(context) if engine == 'tcgen05' else 'try'


def tile_depth(section: GroupSection) -> int:
    """How many blocks tcgen05's group loop writes out a trip of its body
    where both rings are numbered by the trip (`TileRows.slots` `trip`): a
    slot of A's ring and of B's each, their slots' least common multiple --
    so that each body's slots are numbers; else 1."""
    import math
    tile = section.tile
    if tile is None or tile.slots != 'trip' or tile.engine != 'tcgen05':
        return 1
    return math.lcm(tile.aslots, max(1, section.ring_slots))


def tables_asked(context) -> str:
    """Where the options ask the tile's group loop to read its tables
    (`Options.tile_tables`): `auto`, `device` or `constant`."""
    return getattr(context.get_user_options(), 'tile_tables', 'auto')


def tile_tables(engine: str, groups: str, context) -> str:
    """Where the tile's group loop on `engine` reads its tables
    (`TileRows.tables`): as the options ask on tcgen05's loop, and for
    `auto` constant memory, measured with the elected lane's issue
    (`tile_issue`); `device` where the blocks are written out, which read
    none, and on wgmma."""
    if engine != 'tcgen05' or groups != 'loop':
        return 'device'
    asked = tables_asked(context)
    return 'constant' if asked == 'auto' else asked


#: The rows of D an element up to which `auto` writes wgmma's blocks out
#: for two consumer warpgroups (`tile_groups`): o8's 120.  Past them -- o10
#: and o12 with I in chunks -- the blocks written out do not fit the 168
#: registers ptxas leaves a thread of ten warps (5.7 KB spilled at o10,
#: its products serialized, C7511; 3.5 KB at o12), where one warpgroup
#: holds them (252 and 233 registers, no spill).
TILE_UNROLLED_ROWS = 128


def tile_groups(engine: str, context, tiles: int = 1, rows: int = 0) -> str:
    """How the high-order tile on `engine` walks its groups
    (`TileRows.groups`): as the options ask, and for `auto` written out on
    wgmma -- a GH200 measured them faster than the loop at o6 to o12, one
    warpgroup at o10 and o12 -- but one loop for `tiles` consumer
    warpgroups past `TILE_UNROLLED_ROWS` of D's `rows`, and one loop on
    tcgen05, which a GB200 measured faster at o6 and o8."""
    asked = groups_asked(context)
    if asked != 'auto':
        return asked
    if engine != 'wgmma':
        return 'loop'
    return 'unrolled' if tiles == 1 or rows <= TILE_UNROLLED_ROWS else 'loop'


def kept_span(section: GroupSection, step: Step, product: int, k0: int,
              rows: int, granule: int) -> Optional[Tuple[int, int]]:
    """`(lo, hi)`: the rows of N of product `product`'s stage, from its
    grid's first (`Stage.n0`), that hold an entry of its operator inside
    the product's window at rows `k0` to `k0 + rows` of K -- from the first
    such row to the last, in whole `granule`s, within the stage's width --
    or None where none does; the whole width where the operator's pattern
    says nothing (`Tensor.nonzero_pattern`)."""
    p = step.products[product]
    stage = _step_stages(section, step)[product]
    pattern = getattr(p.first.tensor, 'nonzero_pattern', None)
    if pattern is None:
        return 0, stage.width
    (r0, r1), (d0, d1) = stage.window
    found = pattern.entries_in(
        (max(r0, stage.n0), d0 + k0),
        (min(r1, stage.n0 + stage.width), min(d1, d0 + k0 + rows)))
    if not found:
        return None
    first, last = found[0][0] - stage.n0, found[-1][0] - stage.n0
    hi = min(stage.width, -(-(last + 1) // granule) * granule)
    return first - first % granule, hi


def _tile_pieces(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """`tile_chunks`'s chunks, a block of K with no piece an empty one --
    and with passes over N (`TileRows.passes`), pass after pass, a block's
    pieces of the pass's rows, a block with none there no chunk of it."""
    tile = section.tile
    if tile is not None and tile.passes > 1:
        return tuple(c for p in range(tile.passes)
                     for c in _pass_pieces(section, step, p))
    stages = _step_stages(section, step)
    out = []
    for chunk in ring_chunks(section, step):
        pieces = []
        for p, k0, rows in chunk:
            span = ((0, stages[p].width) if tile is None
                    or tile.spans != 'kept'
                    else kept_span(section, step, p, k0, rows, tile.granule))
            if span is None:
                continue
            if not out and not pieces:
                span = (0, stages[p].width)
            if tile is not None and tile.descending:
                # On to the stage's last row, the first of the descending
                # order (`TileRows.descending`).
                span = (span[0], stages[p].width)
            pieces.append((p, k0, rows) + span)
        if pieces and tile is not None and tile.groups == 'loop':
            # One width a block, the dispatch's key: every product of it
            # the union of their spans, zeros where its own is narrower or
            # it has none.
            lo = min(piece[3] for piece in pieces)
            hi = max(piece[4] for piece in pieces)
            pieces = [(p, k0, rows, lo, hi) for p, k0, rows in chunk]
        out.append(tuple(pieces))
    return tuple(out)


def _pass_pieces(section: GroupSection, step: Step, pass_: int) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """Pass `pass_`'s chunks (`_tile_pieces`): each block's pieces cut to the
    pass's rows `[plo, phi)` (`tile_pass_bounds`) -- on wgmma on to `phi`,
    the pass's tiles laid last first -- the pass's first block's first
    piece whole over the pass, as it writes the pass's D first; a block
    with no piece in the pass none of it."""
    tile = section.tile
    plo, phi = tile_pass_bounds(section, step)[pass_]
    out = []
    for chunk in ring_chunks(section, step):
        pieces = []
        for p, k0, rows in chunk:
            span = (kept_span(section, step, p, k0, rows, tile.granule)
                    if tile.spans == 'kept' else (plo, phi))
            if span is None or span[1] <= plo or span[0] >= phi:
                continue
            span = (max(span[0], plo), min(span[1], phi))
            if not out and not pieces:
                span = (plo, phi)
            if tile.descending:
                span = (span[0], phi)
            pieces.append((p, k0, rows) + span)
        if not pieces:
            continue
        if tile.groups == 'loop':
            lo = min(piece[3] for piece in pieces)
            hi = max(piece[4] for piece in pieces)
            pieces = [(p, k0, rows, lo, hi) for p, k0, rows in chunk]
        out.append(tuple(pieces))
    return tuple(out)


def tile_pass_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[int, int], ...]:
    """Where each pass's chunks start in `tile_chunks` and how many: one
    pass, all of them."""
    tile = section.tile
    if tile is None or tile.passes == 1:
        return ((0, len(tile_chunks(section, step))),)
    out, at = [], 0
    for p in range(tile.passes):
        count = len(_pass_pieces(section, step, p))
        out.append((at, count))
        at += count
    return tuple(out)


def tile_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, ...], ...], ...]:
    """The chunks the high-order tile streams `step`'s B in
    (`ring_chunks`'s, a block of K of every product a chunk), each piece
    `(product, k0, rows, lo, hi)` -- the rows of N `lo` to `hi` of the
    product's stage: its kept span (`kept_span`) where the tile keeps them
    (`TileRows.spans`), its whole width where it does not; on wgmma the
    span on to the stage's last row, its tiles laid last first
    (`TileRows.descending`).  The first
    piece of the first block whole, as its product is the first to write D
    -- every column fresh from it on; a product with no entry in a block
    no piece of it.  A block with none at all, an inactive group, the tile
    refuses for now (`tile_refusal`): the volume's operators have none at
    a pass of the whole of N."""
    chunks = _tile_pieces(section, step)
    if not all(chunks):
        raise ValueError(f'{step.dest.alias}: a block of K with no entry of '
                         f'any product')
    return chunks


def rowless(section: GroupSection) -> bool:
    """Whether the block runs the high-order tile's own layout, no warp an
    element's (`TileRows`): wgmma's consumer warpgroups over dense rows and
    the producer's warps; tcgen05's star bands, epilogue warpgroup and
    input, operator and mma warps (`TILE_TCGEN05`)."""
    return section.tile is not None


def tile_warps(tile: TileRows) -> int:
    """The warps of the high-order tile's own layout: on wgmma a warpgroup a
    tile and the producer's (`TILE_PRODUCER_WARPS`); on tcgen05 the star
    role's bands of four, the epilogue warpgroup and a warp each of the
    input, operator and mma roles (`TILE_TCGEN05`)."""
    if tile.engine == 'tcgen05':
        return WARPGROUP_WARPS * (tile.bands + 1) + len(TILE_TCGEN05) - 2
    return WARPGROUP_WARPS * tile.tiles + TILE_PRODUCER_WARPS


#: The roles of the high-order tile's own layout on tcgen05, in the block's
#: order of warps: the star bands (4 x bands), the epilogue warpgroup -- both
#: on a warpgroup's boundary, each warp reaching its quarter of tensor
#: memory's lanes -- then the input warp (the trip's inputs into their ring,
#: a trip ahead), the operator warp (B's prepared ring) and the mma warp
#: (its first lane issues).
TILE_TCGEN05 = ('star', 'epilogue', 'input', 'operator', 'mma')

#: The star role's bands on tcgen05 (`TileRows.bands`,
#: `Options.matrix_bands`): two -- fewer warps of more registers each,
#: which a GB200 measured faster than three at o6 and o8.
TILE_BANDS = 2

#: The share of the elements a reduction a cell takes that `auto`'s bulk
#: reductions on tcgen05's tile must keep (`tile_plan`): a GB200 measured
#: them faster at o10's twelve elements than a reduction a cell at
#: fourteen (box 13.33 ns an element, bulk 13.28, against 17.11); o12's
#: five of fourteen it has not measured.
TILE_OUTPUT_KEEP = 0.75

#: Shared memory the tile's schedule takes past the static grid's
#: (`batch_loop.TileSchedule`): the tiles' ring of two slots, an id and a
#: pair of mbarriers each, and the claim, a 16-byte response and its
#: mbarrier on sixteen bytes.
SCHEDULE_BYTES = 2 * 4 + 2 * 2 * 8 + 32

#: The columns of tensor memory the high-order tile's plan may take: a
#: block's 512 on sm_100a -- one number, for the target to give later
#: (Rubin: 576).
TMEM_BUDGET = 512


def tile_dslots(tile_n: int, products: int, budget: int = TMEM_BUDGET,
                parts: int = 2) -> int:
    """D's slots in tensor memory for a step of N `tile_n` (rounded to 16):
    two where they fit beside A's ring of `STAR_SLOTS` slots, every part
    of every product a slot (`parts`: both TF32 halves, or three BF16
    terms, `PART_UNITS` columns each) -- o8: 2 x 128 + 192 = 448 of 512 --
    else one (o10: 2 x 224 + 192 = 640; o12: `tile_tmem`)."""
    ring = STAR_SLOTS['tcgen05'] * parts * PART_UNITS * products
    return 2 if 2 * tile_n + ring <= budget else 1


def tile_tmem(tile_n: int, products: int, budget: int = TMEM_BUDGET,
              parts: int = 2, big: bool = False,
              block: bool = False) -> Optional[Tuple[int, int]]:
    """`(D's slots, A's slots)` in tensor memory for a step of N `tile_n`
    (rounded to 16), the most of D's first: two of D where they fit beside
    A's four (`tile_dslots`), else one; A's four, else two -- o12: 368 + 4 x
    48 = 560 past 512, 368 + 96 = 464 -- or None where D alone and A's two
    do not fit, which only passes would make room for.  A slot every part
    of every product's block (`parts`): 3xTF32's 48 columns at the volume,
    6xBF16's 72, whose two slots of 16 rows of K hold the 32 rows of 3xTF32's
    four -- so two of D and two of A before one of D and four (o8: 2 x 128 +
    2 x 72 = 400).  With D big beside D (`big`, `6xbf16/2`: one slot of
    `tile_n` columns), two of D and four of A, one and four, or one and
    two: o4 2 x 32 + 32 + 4 x 72 = 384, o6 2 x 64 + 64 + 4 x 72 = 480, o8
    128 + 128 + 2 x 72 = 400, o10 none (224 + 224 + 144 = 592).
    `6xbf16/block` (`block`): one slot of D -- drained every block, its
    trips do not overlap in a second -- and four slots of A, else two: o8
    128 + 288 = 416, o10 224 + 288 = 512, o12 368 + 144 = 512."""
    slot = parts * PART_UNITS * products
    tries = ((2, STAR_SLOTS['tcgen05']), (1, STAR_SLOTS['tcgen05']), (1, 2))
    if block:
        for dslots, aslots in tries[1:]:
            if dslots * tile_n + aslots * slot <= budget:
                return dslots, aslots
        return None
    if big:
        for dslots, aslots in tries:
            if (dslots + 1) * tile_n + aslots * slot <= budget:
                return dslots, aslots
        return None
    if parts != SPLIT_PARTS['3xtf32']:
        tries = ((2, STAR_SLOTS['tcgen05']), (2, 2),
                 (1, STAR_SLOTS['tcgen05']), (1, 2))
    for dslots, aslots in tries:
        if dslots * tile_n + aslots * slot <= budget:
            if (dslots == 2 and aslots == STAR_SLOTS['tcgen05']
                    and tile_dslots(tile_n, products, budget, parts) != 2):
                continue
            return dslots, aslots
    return None


def scaled_product(section: GroupSection) -> Optional[str]:
    """The first scaled product of `section` (`Product.scalar`), by its
    destination, or None."""
    for p in section.products:
        if p.scalar is not None:
            return (f'{p.dest.tensor.alias} (+)= {p.scalar.tensor.alias} '
                    f'{p.first.tensor.alias} x {p.second.tensor.alias}')
    return None


def tile_refusal(section: GroupSection, context) -> Optional[str]:
    """Why the section cannot take the high-order tile -- asked for
    (`Options.matrix_tile` `high`) or named by `auto`'s table
    (`FORM_CHOICES`) -- or None where it can: an F32 section of one
    asynchronous step -- wgmma or tcgen05 -- with its star step folded in
    (`folded`), the only other steps that fold, and B streamed prepared
    (`Stage.prepared`, the operators carrying their numbers); D added a
    cell at a time, into no output in blocks of rows (`blocked_output`),
    not by bulk reductions (yet); on wgmma a tile holding
    a whole element, its columns at most 64."""
    if section.dtype is not Datatype.F32:
        split = ('3xTF32' if tile_split(context, section) == '3xtf32' else
                 '6xBF16')
        return (f'{section.dtype.name} sections have no asynchronous engine '
                f'(the tile is {split})')
    blocked = blocked_output(section)
    if blocked is not None:
        return blocked
    steps = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return (f'{len(steps)} steps on the asynchronous engines; the tile '
                f'takes one')
    step = steps[0]
    if not folded(section, step):
        why = fuse_refusal(section, step, wide=True)
        return (f'the star step is not folded into {step.dest.alias}\'s '
                f'products' + (f': {why}' if why else ''))
    others = sorted({s.lowering for s in section.steps
                     if s.lowering not in ASYNC_LOWERINGS + ('fused',)})
    if others:
        return (f'steps of {", ".join(others)} beside the asynchronous one; '
                f'the tile takes its folded star and it alone')
    stages = _step_stages(section, step)
    if not all(st.prepared and st.streamed for st in stages):
        return ('B does not stream prepared: '
                + (step_refusal(step) or 'its stages are not split'))
    if step.output == 'box' and step.lowering == 'wgmma':
        return ('D is added by bulk reductions of an element\'s box; the '
                'tile on wgmma adds it a row a reduction (`bulk`)')
    if step.output == 'bulk' and step.lowering == 'wgmma' \
            and section.tile is not None:
        for plo, phi in tile_pass_bounds(section, step):
            if not wgmma_bulk_geometry(section, step, plo, phi)[3]:
                return ('a warp\'s row of D past the warpgroup\'s slots of A, '
                        'which stage it for the bulk reductions')
    width = step.cols[1] - step.cols[0]
    if step.lowering == 'wgmma' and width > 64:
        return f'an element\'s {width} rows are past a warpgroup\'s 64'
    if section.tile is not None:
        empty = [i for i, chunk in enumerate(_tile_pieces(section, step))
                 if not chunk]
        if empty:
            return (f'block{"s" if len(empty) > 1 else ""} '
                    f'{", ".join(map(str, empty))} of K hold no entry of '
                    f'{step.dest.alias}\'s operators: an inactive group, '
                    f'which the tile does not skip yet')
    return None


def tile_lowered(section: GroupSection, context, tile, ring: int = 0,
                 operator_slots: int = 0, split: str = '3xtf32'):
    """The classified `section` lowered for the high-order tile `tile`
    (`lower`), the input ring's `ring` slots, and B's prepared ring's
    `operator_slots` where given (`GroupSection.ring_slots`; the options'
    else): what the plan sized (`tile_plan`) and the generator lowers
    again.  Its B in the tile's split (`TileRows.split`), or in `split`
    where no tile is given yet (the plan's probe)."""
    # The epilogue adds D by bulk reductions where the tile's plan chose
    # them (`tile_output`): tcgen05's a column or an element's box
    # (`multi_element._tile_output`), wgmma's a row of D
    # (`multi_element._wgmma_bulk`).
    output = 'red' if tile is None else tile.output
    # The target's asynchronous engine for the tile's step whatever
    # `Options.matrix_engine` says, as the tile implies the folded star and
    # the prepared ring: the tile is what was asked for.
    lowered = lower(section, context, split=True, engine='auto',
                    streamed=True, prepared=True, star='engine',
                    output=output, tile=tile, ring=ring, wide=True,
                    form=split if tile is None else tile.split,
                    restart=(tile_restart(context, split) if tile is None
                             else tile.restart))
    if operator_slots and lowered.ring_slots:
        lowered = _held(dataclasses.replace(lowered,
                                            ring_slots=operator_slots),
                        context)
    return lowered


def operator_slots_tried(context, split: str = '3xtf32',
                         engine: str = 'wgmma') -> Tuple[int, ...]:
    """B's prepared ring's slots the tile's search tries, the most first:
    the options' (`Options.matrix_ring_slots`) down to two -- at o10 four
    slots of B's chunks take 172 kB -- and on tcgen05 for 6xBF16, whose
    chunk of 16 rows of K is 1.5x 3xTF32's of eight, down to one (o12:
    103.5 kB), which its products give back as they complete (`RING_HOLDS`:
    wgmma's hold a slot for two chunks)."""
    asked = int(context.get_user_options().matrix_ring_slots)
    last = 0 if split != '3xtf32' and engine == 'tcgen05' else 1
    return tuple(range(asked, last, -1)) or (asked,)


def tile_plan(section: GroupSection, context, budget: int) -> Tuple[
        Optional['ElementGroup'], str]:
    """The high-order tile's group of `section` (`Options.matrix_tile`
    `high`), or None and why not.

    The tile's own search, not the table's halving: on wgmma the most
    consumer warpgroups the options give (`matrix_consumers`) and fewer,
    each `64 // w` whole elements (`TileRows`), the input ring's slots the
    deepest first (`PRODUCER_SLOTS`, then one); on tcgen05 as many elements
    as tensor memory's 128 lanes hold, `128 // w`, and one fewer at a time
    down to `MIN_ELEMENTS`.  The first that fits the block's shared memory
    and threads.  The products split as the options ask, else as the
    accuracy class asked for chooses (`tile_split`)."""
    split = tile_split(context, section)
    probe = tile_lowered(section, context, None, split=split)
    steps = [s for s in probe.steps if s.lowering in ASYNC_LOWERINGS]
    if len(steps) != 1:
        return None, (f'{len(steps)} steps on the asynchronous engines; the '
                      f'tile takes one')
    step = steps[0]
    engine = step.lowering
    width = step.cols[1] - step.cols[0]
    m = TCGEN05_ROWS if engine == 'tcgen05' else 64
    per = m // width
    # I in chunks through a ring of its own where it takes them, the input
    # ring a trip's star matrices alone (`TileRows.chunk`): whole blocks of
    # K of the split each -- 32 rows, two blocks of 6xBF16's 16; an asked
    # 8 or 24 rounded up to 16 or 32 there.
    chunk = _round(input_chunk(probe, context), SPLIT_ROWS[split])
    cslots = TILE_CHUNK_SLOTS if chunk else 0
    if engine == 'wgmma' and split == BF16X6_BLOCK:
        # wgmma's two register sets -- D and its total -- are step 11b's.
        return None, ('6xbf16/block is tcgen05\'s alone: on wgmma D and its '
                      'total in registers are not built')
    if split == BF16X6_BLOCK and tile_groups('tcgen05', context) != 'loop':
        # The term-by-term issue and the drain every block are the group
        # loop's (`multi_element._tcgen05_group_block`).
        return None, ('6xbf16/block is built in the group loop alone '
                      '(matrix_groups=loop)')
    if engine == 'wgmma':
        if chunk and chunks_asked(context) == 0:
            # `auto` on wgmma: I whole where it keeps as many elements a trip
            # as I in chunks -- every consumer warpgroup the options give,
            # or no fewer than the chunks' -- which a GH200 measured faster
            # there, o8 10.72 ns an element against the chunks' 11.92 at
            # their odd stride, 11.78 packed and 10.97 packed in the group
            # loop (J7, J7c: Vista 1187910, 1188323); in chunks where whole
            # keeps fewer.  At o10 and o12 whole fits seven elements on one
            # warpgroup, the chunks fourteen on two: a second warpgroup
            # issuing while the first waits on its products (the volume's
            # IPC 0.63 against 1.07 at o10) and B's bytes an element halved,
            # against spills at 168 registers -- the chunks at their odd
            # stride (`tile_input_stride`) 0.78 to 0.87 of whole's time
            # written out, the volume's and localFluxAll's (J7, J7g), packed
            # 0.78 to 0.88, and packed 0.90 to 0.98 of whole's time in the
            # group loop (J7c; `Options.matrix_input_chunks`).
            whole = _wgmma_tile_search(section, context, budget, step, width,
                                       per, (0, 0), split)
            most = max(1, per) * int(getattr(context.get_user_options(),
                                             'matrix_consumers', 2))
            if whole[0] is not None and whole[0].elements >= most:
                return whole
            chosen = _wgmma_tile_search(section, context, budget, step,
                                        width, per, (chunk, cslots), split)
            if whole[0] is not None and (
                    chosen[0] is None
                    or whole[0].elements >= chosen[0].elements):
                return whole
            return chosen
        return _wgmma_tile_search(section, context, budget, step, width, per,
                                  (chunk, cslots), split)
    if per < MIN_ELEMENTS:
        return None, (f'tensor memory\'s {TCGEN05_ROWS} lanes hold {per} '
                      f'elements of {width} rows, fewer than {MIN_ELEMENTS}')
    _, n16, _ = matrix_shape('tcgen05', 100)
    tile_n = -(-(step.rows[1] - step.rows[0]) // n16) * n16
    big = split == BF16X6_2
    found = tile_tmem(tile_n, len(step.products), parts=SPLIT_PARTS[split],
                      big=big, block=split == BF16X6_BLOCK)
    if found is None:
        if big:
            return None, (f'D\'s {tile_n} columns, D big\'s (6xbf16/2) and '
                          f'A\'s two slots past tensor memory\'s '
                          f'{TMEM_BUDGET}: passes over N are not built on '
                          f'tcgen05')
        return None, (f'D\'s {tile_n} columns and A\'s two slots past tensor '
                      f'memory\'s {TMEM_BUDGET}: the passes are not built')
    dslots, aslots = found
    output = tile_output('tcgen05', step.rows[1] - step.rows[0], context)
    if split in DRAINED_SPLITS and output == 'red':
        # D big's drains -- D's under 6xbf16/block -- go into the staged D of
        # the bulk epilogue (`multi_element._tile_drain`): a reduction a cell
        # stages none.
        if output_asked(context) == 'red':
            return None, (f'{split} drains '
                          f'{"D big" if big else "D every block"} into the '
                          f'staged D of the bulk epilogue, which '
                          f'matrix_output=red stages none of')
        output = 'bulk'
    chosen = _tcgen05_tile_choice(section, context, budget, width, per,
                                  (dslots, aslots), (chunk, cslots), output,
                                  split)
    last = input_chunks(star_operand(probe), chunk)[-1] if chunk else None
    if (chunk and chunks_asked(context) == 0 and chosen[0] is not None
            and last[1] - last[0] < SPLIT_ROWS[split]):
        # `auto` on tcgen05: I whole where its last chunk takes less than a
        # block of K -- a round of the chunks' ring for less than a step of
        # the engine's K, and the next trip's first chunk loading under that
        # round alone: a GB200 measured I whole 29 % faster at o6 (35 rows,
        # the last chunk's 3) and alike at o8 (its last 20; J4b), 6 % at
        # o10 asked for a reduction a cell (its last 5; J3b) -- and where
        # whole keeps the elements and the epilogue's form: not o10's bulk
        # reductions (whole leaving the staged D no room).
        whole = _tcgen05_tile_choice(section, context, budget, width, per,
                                     (dslots, aslots), (0, 0), output, split)
        if (whole[0] is not None
                and whole[0].elements >= chosen[0].elements
                and whole[0].section.tile.output
                == chosen[0].section.tile.output):
            return whole
    return chosen


def _tcgen05_tile_choice(section: GroupSection, context, budget: int,
                         width: int, per: int, slots: Tuple[int, int],
                         chunks: Tuple[int, int], output: str,
                         split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s group on tcgen05 for I's `chunks`: the search's with
    the epilogue's `output` -- or, `auto`'s bulk reductions keeping fewer
    than `TILE_OUTPUT_KEEP` of the elements a reduction a cell takes (their
    staged D takes shared memory), the reduction a cell's."""
    chosen = _tcgen05_tile_search(section, context, budget, width, per,
                                  slots, chunks, output, split)
    if (output != 'red' and output_asked(context) == 'auto'
            and split not in DRAINED_SPLITS):
        # `auto`'s bulk reductions where they keep `TILE_OUTPUT_KEEP` of the
        # elements a reduction a cell takes: their staged D takes shared
        # memory.  Not for `6xbf16/2`, whose D big drains into it, nor for
        # `6xbf16/block`, whose D does.
        red = _tcgen05_tile_search(section, context, budget, width, per,
                                   slots, chunks, 'red', split)
        if red[0] is not None and (
                chosen[0] is None or
                chosen[0].elements < TILE_OUTPUT_KEEP * red[0].elements):
            return red
    return chosen


def _wgmma_tile_search(section: GroupSection, context, budget: int,
                       step: Step, width: int, per: int,
                       chunks: Tuple[int, int],
                       split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s search on wgmma: the most consumer warpgroups the
    options give (`matrix_consumers`) and fewer, B's ring's slots and the
    input ring's the deepest first, I's `chunks` (`TileRows.chunk`,
    `cslots`) and the products' `split` given."""
    chunk, cslots = chunks
    hw = context.target.hw
    consumers = int(getattr(context.get_user_options(),
                            'matrix_consumers', 2))
    rows = step.rows[1] - step.rows[0]
    passes = tile_passes('wgmma', rows, context,
                         3 if split == BF16X6_2 else 1,
                         2 if split == '6xbf16' and rows > BF16X6_TWO_PASS_ROWS
                         else 1)
    lowered = tile = None
    for tiles in range(consumers, 0, -1):
        groups = tile_groups('wgmma', context, tiles,
                             step.rows[1] - step.rows[0])
        tile = TileRows('wgmma', width, max(1, per), tiles,
                        spans_asked(context), groups,
                        passes=passes, chunk=chunk, cslots=cslots,
                        stride=tile_input_stride(chunk, context),
                        output=tile_output('wgmma', step.rows[1]
                                           - step.rows[0], context),
                        issue=tile_issue('wgmma', context),
                        tables=tile_tables('wgmma', groups, context),
                        slots=tile_slots('wgmma', context),
                        handoffs=tile_handoffs('wgmma', context),
                        wait=tile_wait('wgmma', context),
                        inputs=tile_input_issue('wgmma', context, chunk),
                        pointers=tile_input_pointers(
                            tile_input_issue('wgmma', context, chunk),
                            chunk, context),
                        ahead=tile_input_ahead('static', context),
                        split=split, restart=tile_restart(context, split))
        for operators in operator_slots_tried(context, split, 'wgmma'):
            for slots in PRODUCER_SLOTS + (1,):
                lowered = tile_lowered(section, context, tile, slots,
                                       operators)
                why = tile_refusal(lowered, context)
                if why is not None:
                    return None, why
                need = shared_bytes(lowered, tile.elements)
                if (need <= budget and 32 * tile_warps(tile)
                        <= hw.max_threads_per_block):
                    return ElementGroup(tile.elements, lowered, need), ''
    return None, (f'no group of the tile fits: one warpgroup\'s '
                  f'{per} elements take '
                  f'{shared_bytes(lowered, tile.elements)} B of shared '
                  f'memory, more than the {budget} B a block has')


def _tcgen05_tile_search(section: GroupSection, context, budget: int,
                         width: int, per: int, slots: Tuple[int, int],
                         chunks: Tuple[int, int], output: str,
                         split: str = '3xtf32') -> Tuple[
        Optional['ElementGroup'], str]:
    """`tile_plan`'s search on tcgen05: as many elements as tensor
    memory's lanes hold and one fewer at a time, B's ring's slots and the
    input ring's the deepest first, D's and A's `slots` of tensor memory,
    I's `chunks` (`TileRows.chunk`, `cslots`), the epilogue's `output`
    (`tile_output`) and the products' `split` given."""
    dslots, aslots = slots
    chunk, cslots = chunks
    hw = context.target.hw
    lowered = None
    for elements in range(min(per, TCGEN05_ROWS // width), MIN_ELEMENTS - 1,
                          -1):
        # A band its own slots of A's ring (`multi_element._Fold`): no more
        # bands than slots, the slots a multiple of them.
        bands = min(int(getattr(context.get_user_options(), 'matrix_bands',
                                TILE_BANDS)), aslots)
        groups = tile_groups('tcgen05', context)
        handoffs = tile_handoffs('tcgen05', context)
        owned = bands * (aslots // bands)
        tile = TileRows('tcgen05', width, elements, 1, spans_asked(context),
                        groups, bands, dslots,
                        tile_schedule('tcgen05', context),
                        owned, chunk=chunk, cslots=cslots,
                        stride=tile_input_stride(chunk, context),
                        output=output, issue=tile_issue('tcgen05', context),
                        tables=tile_tables('tcgen05', groups, context),
                        slots=('trip' if handoffs == 'one'
                               else tile_slots('tcgen05', context)),
                        handoffs=handoffs, wait=tile_wait('tcgen05', context),
                        inputs=tile_input_issue('tcgen05', context, chunk),
                        pointers=tile_input_pointers(
                            tile_input_issue('tcgen05', context, chunk),
                            chunk, context),
                        ahead=tile_input_ahead(
                            tile_schedule('tcgen05', context), context),
                        split=split,
                        restart=tile_restart(context, split),
                        drain=tile_drain(context, split))
        # One ring for A and B (`TileRows.handoffs` `one`): B's of A's
        # slots, a block's slot of each alike.
        for operators in ((owned,) if handoffs == 'one'
                          else operator_slots_tried(context, split,
                                                    'tcgen05')):
            for ring in PRODUCER_SLOTS[1:] + (1,):
                lowered = tile_lowered(section, context, tile, ring,
                                       operators)
                why = tile_refusal(lowered, context)
                if why is not None:
                    return None, why
                need = shared_bytes(lowered, elements)
                if (need <= budget and 32 * tile_warps(tile)
                        <= hw.max_threads_per_block):
                    return ElementGroup(elements, lowered, need), ''
    return None, (f'no group of the tile fits: {MIN_ELEMENTS} elements take '
                  f'{shared_bytes(lowered, MIN_ELEMENTS)} B of shared memory, '
                  f'more than the {budget} B a block has')


def _tile_output_note(section: GroupSection) -> str:
    """How the tcgen05 tile's epilogue adds D into the output: a cell at a
    time, or staged in shared memory and added by bulk reductions -- a
    column, or an element's box, a reduction (`Step.output`)."""
    output = output_of(section)
    if output == 'bulk':
        return 'staged in shared memory, a bulk reduction a column'
    if output == 'box':
        return 'staged in shared memory, a bulk reduction an element'
    return 'a reduction a cell'


def tile_notes(group: 'ElementGroup', context) -> List[str]:
    """What the kernel's comment says of the high-order tile: its rows and
    warps where the section takes it -- asked for (`Options.matrix_tile`)
    or `auto`'s (`FORM_CHOICES`) -- and where the options ask for it and
    the section did not take it, why (`ElementGroup.tile_note`)."""
    asked = tile_asked(context)
    tile = group.section.tile
    if tile is None:
        if asked == 'off':
            return []
        return [f'matrix_tile={asked} declined: '
                f'{group.tile_note or "the plan took another layout"}']
    rows = (f'{tile.elements} elements, {tile.tiles} tile'
            f'{"s" if tile.tiles > 1 else ""} of {tile.per} on '
            f'{tile.used} of {tile.m} rows')
    if tile.engine == 'wgmma':
        c = WARPGROUP_WARPS * tile.tiles
        added = ('D added a row a bulk reduction, staged in its slots of A'
                 if output_of(group.section) == 'bulk' else
                 'D added a cell at a time')
        return [f'the high-order tile: {rows}; warps 0 to {c - 1} its '
                f'consumer warpgroups, each a tile -- A computed into its own '
                f'slots, the products, {added} -- sharing B\'s '
                f'prepared ring; warp {c} stages the inputs into a ring of '
                f'{group.section.ring} slot'
                f'{"s" if group.section.ring > 1 else ""}'
                f'{_chunks_note(group.section)}{_inputs_note(tile)}, warp '
                f'{c + 1} fills '
                f'B\'s ring', _spans_note(group.section)] + \
            _schedule_notes(group.section, context) + \
            _issue_notes(group.section, context) + \
            _pointers_notes(group.section, context) + \
            _ahead_notes(group.section, context)
    b = WARPGROUP_WARPS * tile.bands
    return [f'the high-order tile: {rows}; warps 0 to {b - 1} its star '
            f'bands, A into tensor memory; warps {b} to {b + 3} the epilogue, '
            f'D out of tensor memory under the next trip\'s products '
            f'({tile.dslots} slot{"s" if tile.dslots > 1 else ""} of D), '
            f'{_tile_output_note(group.section)}; '
            f'warp {b + 4} stages the inputs into a ring of '
            f'{group.section.ring} slot'
            f'{"s" if group.section.ring > 1 else ""}'
            f'{_chunks_note(group.section)}{_inputs_note(tile)}, warp '
            f'{b + 5} fills '
            f'B\'s ring{_slots_note(tile)}, warp {b + 6} issues'
            f'{_issue_note(tile)}',
            _spans_note(group.section)] + \
        _schedule_notes(group.section, context) + \
        _pointers_notes(group.section, context) + \
        _ahead_notes(group.section, context)


def _depth_note(section: GroupSection) -> str:
    """The kernel's word on how often the group loop writes its body out
    (`tile_depth`), where it is more than once."""
    depth = tile_depth(section)
    if depth == 1:
        return ''
    return f', its body {depth} times, a slot of the rings\' each'


def _slots_note(tile: TileRows) -> str:
    """The kernel's word on how B's ring is numbered (`TileRows.slots`),
    where it is by the trip, and on A's ring and B's as one
    (`TileRows.handoffs`)."""
    if tile.handoffs == 'one':
        return (', A\'s ring and B\'s one, block j its slot j modulo the '
                'slots every trip, a wait and a commit a block')
    if tile.slots != 'trip':
        return ''
    return ', block j its slot j modulo the slots every trip, as A\'s'


def _issue_note(tile: TileRows) -> str:
    """The kernel's word on which thread of the mma warp issues
    (`TileRows.issue`), where it is not the warp's first lane, and how it
    waits (`TileRows.wait`), where it does not try again."""
    out = ''
    if tile.issue == 'elect':
        out += (' -- the lane elect.sync picks, the trip in one branch of '
                'its own')
    if tile.wait == 'suspend':
        out += ', waiting by try_wait with a suspend-time hint'
    elif tile.wait == 'test':
        out += ', waiting by test_wait in a spin'
    return out


def _issue_notes(section: GroupSection, context) -> List[str]:
    """Why wgmma's tile declined tcgen05's levers of the issue the
    options ask for (`Options.matrix_issue`, `Options.tile_tables`): its
    products are the warpgroup's, and its loop's tables not their
    operands."""
    notes = []
    asked = issue_asked(context)
    if asked not in ('auto', section.tile.issue):
        notes.append(f'matrix_issue={asked} declined: '
                     f'{section.tile.engine}\'s products are the '
                     f'warpgroup\'s')
    tables = tables_asked(context)
    if tables not in ('auto', 'device'):
        notes.append(f'tile_tables={tables} declined: tcgen05\'s group '
                     f'loop\'s alone')
    slots = slots_asked(context)
    if slots != section.tile.slots:
        notes.append(f'matrix_slots={slots} declined: wgmma\'s passes walk '
                     f'B\'s chunks again')
    handoffs = handoffs_asked(context)
    if handoffs != section.tile.handoffs:
        notes.append(f'matrix_handoffs={handoffs} declined: wgmma\'s '
                     f'warpgroups each fill their own A')
    wait = wait_asked(context)
    if wait != section.tile.wait:
        notes.append(f'matrix_wait={wait} declined: tcgen05\'s mma warp\'s '
                     f'alone')
    return notes


def _chunks_note(section: GroupSection) -> str:
    """The kernel's word on how the tile stages I (`TileRows.chunk`): in
    chunks through a ring of their own, or nothing where it is whole."""
    chunked = chunked_input(section)
    if chunked is None:
        return ''
    tile = section.tile
    (step,) = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    rounds = len(tile_input_rounds(section, step))
    count = len(input_chunks(chunked, tile.chunk))
    again = (f', {rounds} a trip over the passes' if rounds != count else '')
    width = chunked.cols[1] - chunked.cols[0]
    size = section.dtype.size()
    apart = (f', an element\'s chunk {chunk_floats(tile, width, size) * size} '
             f'bytes from the next' if tile.stride == 'odd' else '')
    return (f' -- {chunked.tensor.alias} in {count} chunk'
            f'{"s" if count > 1 else ""} of {tile.chunk} rows of K through a '
            f'ring of {tile.cslots}{again}{apart}')


def _inputs_note(tile: TileRows) -> str:
    """The kernel's word on which lane issues the bulk copies of I
    (`TileRows.inputs`), where it is not each element's own, and on the
    next trip's I asked of L2 a trip ahead (`TileRows.ahead`)."""
    out = ''
    if tile.inputs == 'elect':
        out += ', every element\'s bulk copies by the lane elect.sync picks'
    if tile.pointers == 'trip':
        out += (', the elements\' pointers loaded once a trip into a table '
                'every round reads')
    if tile.inputs == 'lanes':
        out += ', I\'s chunks by every lane, 16 bytes a copy'
    if tile.ahead == 'l2':
        out += ', the next trip\'s I asked of L2 a trip ahead'
    return out


def _pointers_notes(section: GroupSection, context) -> List[str]:
    """Why the tile declined to take I's pointers once a trip
    (`Options.matrix_input_pointers`) -- each element's lane copies its
    own, every lane copies its element's share, or I is whole -- and why
    it declined every lane's copies of I (`Options.matrix_input_issue`
    `lanes`) and the chunks' odd stride (`Options.matrix_input_stride`):
    I is whole."""
    asked = input_pointers_asked(context)
    tile = section.tile
    out = []
    if asked != tile.pointers:
        why = ('I is whole, copied once a trip' if not tile.chunk else
               {'lane': 'each element\'s lane issues its own copies, its '
                        'pointer in hand',
                'lanes': 'every lane copies a share of its own element\'s '
                         'chunk, its pointer in hand'}[tile.inputs])
        out.append(f'matrix_input_pointers={asked} declined: {why}')
    if input_issue_asked(context) == 'lanes' and tile.inputs != 'lanes':
        whose = ('every element\'s bulk copies by the lane elect.sync picks'
                 if tile.inputs == 'elect' else
                 'each element\'s lane\'s bulk copies')
        out.append(f'matrix_input_issue=lanes declined: I is whole, {whose}')
    if input_stride_asked(context) not in ('auto', tile.stride):
        out.append(f'matrix_input_stride={input_stride_asked(context)} '
                   f'declined: I is whole')
    return out


def _ahead_notes(section: GroupSection, context) -> List[str]:
    """Why the tile declined to reach for the next trip's I a trip ahead
    (`Options.matrix_input_ahead`): its tiles go by claims."""
    asked = input_ahead_asked(context)
    if asked == section.tile.ahead:
        return []
    return [f'matrix_input_ahead={asked} declined: the tiles go by claims, '
            f'the next one no stride on']


def _schedule_notes(section: GroupSection, context) -> List[str]:
    """The kernel's word on how its blocks take their tiles
    (`TileRows.schedule`), where the options ask for more than the static
    grid."""
    asked = schedule_asked(context)
    if asked == 'static':
        return []
    tile = section.tile
    if tile.schedule == 'static':
        why = (f'no cluster launch control on {context.target.hw.model}'
               if not context.target.launch_control() else
               f'the tile on {tile.engine} claims no tiles')
        return [f'tile_schedule={asked} declined: {why}; the static grid']
    when = ('a block a tile' if tile.schedule == 'clc' else
            'a block a tile from two waves of the device on, the static grid '
            'below')
    return [f'the tiles by cluster launch control: {when}; a block done with '
            f'one cancels a block not yet started and takes its tile, the '
            f'input warp claiming the next while it stages the current one']


def _spans_note(section: GroupSection) -> str:
    """The kernel's word on what of B the high-order tile streams and
    multiplies (`tile_chunks`): the kept spans' share of the dense pieces'
    rows of N and their widths, or B dense."""
    (step,) = [s for s in section.steps if s.lowering in ASYNC_LOWERINGS]
    if section.tile.spans != 'kept':
        return ('B dense, every product\'s whole width a block of K'
                + ('; the blocks one loop' + (
                    ', its tables in constant memory'
                    if section.tile.tables == 'constant' else '')
                   + _depth_note(section)
                   if section.tile.groups == 'loop' else ''))
    stages = _step_stages(section, step)
    chunks = tile_chunks(section, step)
    kept = sum(rows * (hi - lo) for chunk in chunks
               for _, _, rows, lo, hi in chunk)
    dense = sum(rows * stages[p].width for chunk in chunks
                for p, _, rows, _, _ in chunk)
    widths = sorted({hi - lo for chunk in chunks for *_, lo, hi in chunk})
    shown = (f'{len(widths)} widths from {widths[0]} to {widths[-1]}'
             if len(widths) > 1 else f'one width, {widths[0]}')
    walk = (f'; the {len(chunks)} blocks of K one loop, a dispatch on their '
            f'width' + (', its tables in constant memory'
                        if section.tile.tables == 'constant' else '')
            + _depth_note(section)
            if section.tile.groups == 'loop' else '')
    return (f'B in kept spans: {round(100 * kept / dense)} % of the dense '
            f'rows of N, {shown}' + (', each to the stage\'s last row, its '
                                     'tiles last first'
                                     if section.tile.descending else '')
            + walk)


def producer_refusal(section: GroupSection, context) -> Optional[str]:
    """Why a producer warp cannot fill the section's inputs through a ring,
    or None where it can (`Options.element_producer`).

    The producer copies an element's box of an input a column at a time,
    one bulk copy a column (`IRBuilder.copy_bulk` into a `RingSlot`), where
    the copy takes it (`bulk_input`), and a cell an asynchronous copy of
    its first warp otherwise -- of an input stored sparse, SeisSol's `star`
    under its GPU memory layout, the cells it stores, each from its place
    (`compute.multi_element._stored_cells`): the target has the bulk copy
    (sm_90 on), and at least one input takes it -- the producer is there
    for the large ones.  F32 only, as the matrix tiling's group is."""
    options = context.get_user_options()
    if not getattr(options, 'element_producer', False):
        return 'the option is off'
    if not context.target.bulk_copy_path():
        return 'no bulk copy on the target'
    if section.dtype is not Datatype.F32:
        return f'{section.dtype} inputs'
    if not section.inputs:
        return 'no inputs'
    if not any(bulk_input(b) for b in section.inputs):
        return 'no input a bulk copy takes'
    return None


def _bulk_pitched(section: GroupSection) -> GroupSection:
    """The section with each input a bulk copy may take (`bulk_input`)
    pitched for it: its columns on four floats in the group's buffer, the
    rows a copy moves (`bulk_rows`) to each -- a pitch the matrix tiling
    already gave it stays where it holds them."""
    inputs = []
    for buffer in section.inputs:
        rows = bulk_rows(buffer)
        if _bulk_source(buffer) and (buffer.pitch % 4 or buffer.pitch < rows):
            buffer = dataclasses.replace(buffer, stride=_round_up4(max(
                buffer.pitch, rows)))
        inputs.append(buffer)
    return dataclasses.replace(section, inputs=tuple(inputs))


def _round_up4(n: int) -> int:
    return -(-n // 4) * 4


def _bulk_source(buffer: Buffer) -> bool:
    """Whether the input's storage lets a bulk copy take a column of its
    box (`bulk_input`), whatever the group's buffer is pitched to."""
    tensor = buffer.tensor
    if not tensor.is_dense():
        return False
    lower = int(tensor.bbox.lower()[0])
    ld = int(tensor.bbox.sizes()[0])
    first = buffer.rows[0] - lower
    return ((getattr(tensor, 'alignment', 0) or 0) >= 16
            and first % 4 == 0 and ld % 4 == 0
            and first + bulk_rows(buffer) <= ld)


def bulk_input(buffer: Buffer) -> bool:
    """Whether a producer copies an input's box by bulk copies, a column
    each (`producer_refusal`), rather than a cell a copy: the operand
    promises 16 bytes (`alignment`, as `Symbol.linear_align_bytes` reads
    it), a column's first row and the columns' stride in its storage -- the
    bounding box's rows -- are on four floats, the box's rows rounded to
    four stay inside the column, and the pitched buffer's columns are on
    four floats and hold them."""
    rows = bulk_rows(buffer)
    return (_bulk_source(buffer) and buffer.pitch % 4 == 0
            and buffer.pitch >= rows)


def bulk_rows(buffer: Buffer) -> int:
    """The rows a bulk copy of one of the box's columns moves: its rows
    rounded to four floats, 16 bytes (`bulk_input`)."""
    return -(-buffer.height // 4) * 4


def second_stages(section: GroupSection, context) -> int:
    """How many of the section's inputs, in the order a trip stages them,
    `pir.wrap` may copy a trip ahead into a second stage, which the group
    then holds twice: the first `Options.move_distance` -- the transfers it
    moves -- where the options ask for the move and for its second stage
    (`enable_wrap_loads`, `enable_multibuffer`), the copies are the
    hardware's (`async_staging`), and the barrier placement runs
    (`enable_sync_block_opt`): an instruction's own barrier ahead of the
    staging stops the move.  At most that many: an input the pass leaves
    where it is keeps its room unused."""
    options = context.get_user_options()
    if not (options.enable_wrap_loads and options.enable_multibuffer
            and options.enable_sync_block_opt and async_staging(context)):
        return 0
    return min(int(options.move_distance), len(section.inputs))


def _mixes(step: Step, section: GroupSection) -> bool:
    """Whether a mixing step takes the `mix` form (`compute.multi_element.
    _mix`): one product, over the step's window, of a group operand's
    buffer and an element's small operand's, assigned to an intermediate --
    the star step the matrix tiling reads its A from -- whose columns a
    block's warp holds a thread each of."""
    if step.kind is not Kind.MIXING or len(step.products) != 1:
        return False
    p = step.products[0]
    if ((p.rows, p.cols) != (step.rows, step.cols) or not step.assigns
            or not step.dest.is_tmp):
        return False
    try:
        small = section.buffer(p.second.tensor)
        section.buffer(p.first.tensor)
    except KeyError:
        return False
    return small.role is Role.SMALL and p.cols[1] - p.cols[0] <= WARP_LANES


def tiled(section: GroupSection) -> bool:
    """Whether a step of the section is lowered on the matrix engines."""
    return any(s.lowering in MATRIX_LOWERINGS for s in section.steps)


def asynchronous(section: GroupSection) -> bool:
    """Whether a step of the section is lowered on an asynchronous matrix
    engine (`ASYNC_LOWERINGS`)."""
    return any(s.lowering in ASYNC_LOWERINGS for s in section.steps)


def streamed(section: GroupSection) -> bool:
    """Whether the section streams B through its steps' rings."""
    return any(st.streamed for st in section.stages)


#: The rows of K a block of the folded star step holds of every product
#: (`GroupSection.star`): one step of the engines' K -- what a slot of A's
#: ring holds, and a chunk of B's prepared ring.
STAR_ROWS = 8

#: The share of a folded star step's contraction past which `Options.
#: matrix_star_sums` `auto` keeps the tile's sums inline (`star_sums`): the
#: rows of K computed past the contraction, to the end of its last block of
#: `STAR_ROWS`, more than this share of it.  Inline, a warp's sums of such a
#: row are branched around, the branch alike in the warp; named computes them
#: and selects zero.  The volume at o6 contracts 35 rows, five past them in
#: its five blocks, and named lost there (J6b: a GB200 1.02 to 1.04 of
#: inline's time, a GH200 1.10); from o8 on -- 4 of 88 rows past, 3 of 168,
#: 2 of 288 -- and in the fluxes, none past, it won (0.78 to 0.93, a GH200's
#: o12 even).
STAR_SUMS_PAST = 0.1

#: `STAR_SUMS_PAST` for `6xbf16` on wgmma, its blocks of 16 rows: a GH200
#: ran the volume's sums named at o8 -- 12 rows of 84 past -- at 0.965 of
#: inline's time, the spill's requests to local memory down from 22.3M to
#: 22K a launch, and at o6 -- 13 of 35 past -- at 1.015 (J-bf2d, Vista
#: 1219569): a fifth, where 3xTF32's tenth keeps o8's 6xBF16 inline.
STAR_SUMS_PAST_BF16X6 = 0.2

#: The slots of A's ring of the folded star step, by engine: tcgen05's in
#: tensor memory, a block of K of every product each, both halves -- the
#: star step a few blocks ahead of the products; wgmma's in shared memory,
#: a warpgroup's tile of rows of a block each, the next block written while
#: the engine multiplies this one.
STAR_SLOTS = {'tcgen05': 4, 'wgmma': 2}


def star_sums_asked(context) -> str:
    """How the options ask the folded star step to write its sums
    (`Options.matrix_star_sums`): `auto`, `inline` or `named`."""
    return getattr(context.get_user_options(), 'matrix_star_sums', 'auto')


def star_rows(step: Step, block: int = STAR_ROWS) -> Tuple[int, int]:
    """The rows of K a folded star step `step` contracts -- from its first
    product's start to the last one's end -- and those it computes past
    them, to the end of its last block of `block` rows (`block_rows`)."""
    rows = (max(p.depth[1] for p in step.products)
            - step.products[0].depth[0])
    return rows, -rows % block


def sums_spill_inline(section: GroupSection) -> bool:
    """Whether the folded star step's sums written inline spill
    (`star_sums`): on tcgen05's tile in blocks of more than `STAR_ROWS` rows
    of K -- 6xBF16's 16 (`block_rows`), a thread computing its row of the
    whole block (`_star_block`), 48 sums of the volume's three products.
    Inline, every sum is a branch region of its own, and ptxas passes their
    values through the stack: J-bf2 (Horizon 133806) at o6 and o8 a stack
    of 424 to 432 bytes and 1.1 to 1.4 KB of spill stores; at o8 3.3e8
    requests to local memory a launch, three quarters of the star bands'
    samples on the long scoreboard and two fifths of all samples in
    mbarrier waits, a quarter the epilogue warps' -- 3.2 and 5.9 times
    3xTF32's time at o6 and o8; named at o10 and o12 no stack, 0.95 and
    1.08 of it.  3xTF32's blocks of eight spill 16 and 24 bytes inline at
    o6 and o8.  wgmma's star quads hold four rows (`_star_quad`), but
    beside `6xbf16/2`'s three sets of accumulators a pass its sums inline
    spill too: at o6 280 bytes of stack against named's 40, and 6.68 ns an
    element against 4.48 (J-bf2d, Vista 1219569)."""
    tile = getattr(section, 'tile', None)
    return (tile is not None and block_rows(section) > STAR_ROWS
            and (tile.engine == 'tcgen05' or tile.split == BF16X6_2))


def star_sums(section: GroupSection, step: Step, context) -> str:
    """How the folded star step `step` writes its sums (`Options.
    matrix_star_sums`): as the options ask; for `auto` in the high-order
    tile `named` -- whatever the rows past where its sums would spill
    inline (`sums_spill_inline`: tcgen05's 6xBF16, wgmma's 6xbf16/2),
    elsewhere unless the rows it computes past its contraction are more
    than `STAR_SUMS_PAST` of it -- `STAR_SUMS_PAST_BF16X6` in `6xbf16` --
    `inline` there -- and outside the tile `inline`, which no job has
    measured against `named`.  The rows past it to the end of the split's
    last block (`block_rows`): wgmma's 6xBF16 of 16 leave o6's 35 rows 13
    past, inline, and o8's 84 rows 12, named."""
    asked = star_sums_asked(context)
    if asked != 'auto':
        return asked
    if section.tile is None:
        return 'inline'
    if sums_spill_inline(section):
        return 'named'
    rows, past = star_rows(step, block_rows(section))
    return 'inline' if past > _sums_share(section) * rows else 'named'


def _sums_share(section: GroupSection) -> float:
    """The share of the contraction past which `star_sums`' `auto` keeps
    the sums inline: `STAR_SUMS_PAST_BF16X6` in `6xbf16`, `STAR_SUMS_PAST`
    else."""
    return (STAR_SUMS_PAST_BF16X6 if split_of(section) == '6xbf16'
            else STAR_SUMS_PAST)


def _star_sums_note(section: GroupSection, step: Step, context) -> str:
    """The kernel's word on how the tile's folded star step writes its sums
    (`star_sums`) and why."""
    if section.tile is None:
        return ''
    form = star_sums(section, step, context)
    rows, past = star_rows(step, block_rows(section))
    if star_sums_asked(context) != 'auto':
        return f'; its sums {form}, as asked'
    if sums_spill_inline(section):
        return (f'; its sums named: a block of {block_rows(section)} rows '
                f'of K, which inline spills (`matrix_star_sums` `auto`)')
    part = 'a fifth' if split_of(section) == '6xbf16' else 'a tenth'
    share = (f'more than {part} of them' if form == 'inline'
             else f'{part} of them or fewer')
    return (f'; its sums {form}: {past} rows of K past the {rows} it '
            f'contracts, {share} (`matrix_star_sums` `auto`)')


def star_mixes(section: GroupSection, step: Step) -> Optional[List[Step]]:
    """The star steps whose intermediates the products of `step` read as A,
    a step a product, in the products' order -- or None where some
    product's A is no intermediate one `mix` step alone writes."""
    out = []
    for p in step.products:
        t = p.second.tensor
        if not t.is_tmp:
            return None
        writers = [s for s in section.steps if s.dest is t]
        if len(writers) != 1 or writers[0].lowering not in ('mix', 'fused'):
            return None
        out.append(writers[0])
    return out


def fuse_refusal(section: GroupSection, step: Step,
                 wide: bool = False) -> Optional[str]:
    """Why the star step cannot be folded into `step` (`fuse`), or None:
    an asynchronous step whose products read as A the intermediates of one
    run of star steps -- one group operand over one window, each
    intermediate read by this step alone, as A -- over one contraction, the
    products' columns their star steps' own; B resident or streamed
    prepared (the converting ring's chunks are a product's, and the folded
    star walks K a block of every product at a time); on tcgen05, the
    tensor memory for D and A's ring -- `wide`, the high-order tile's, A's
    ring at two slots where four do not fit (`tile_tmem`)."""
    if step.lowering not in ASYNC_LOWERINGS:
        return f'{step.lowering} takes no folded star step'
    mixes = star_mixes(section, step)
    if mixes is None:
        return (f'an A of {step.dest.alias} is no intermediate a star step '
                f'alone writes')
    for p in step.products:
        t = p.second.tensor
        if any(sub.tensor is t for other in section.steps
               for q in other.products for sub in q.operands
               if not (other is step and q is p and sub is p.second)):
            return f'{t.alias} is read besides as the A of {step.dest.alias}'
    if len({(id(m.products[0].first.tensor), m.products[0].rows,
             m.products[0].depth) for m in mixes}) != 1:
        return 'the star steps read different group operands or windows'
    if len({p.depth for p in step.products}) != 1:
        return f'the contractions of {step.dest.alias}\'s products differ'
    for p, mix in zip(step.products, mixes):
        m = mix.products[0]
        if not (m.rows[0] <= p.depth[0] and p.depth[1] <= m.rows[1]
                and p.cols == m.cols):
            return (f'{p.second.tensor.alias} is read past what its star '
                    f'step writes')
    stages = _step_stages(section, step)
    if not all(st.split for st in stages):
        return ('B is read whole, in TF32, where its halves leave the group '
                'no room: the folded star takes B\'s halves')
    if any(st.streamed and not st.prepared for st in stages):
        return ('B streams through the converting ring, a product\'s '
                'chunks at a time, and the folded star walks K a block of '
                'every product at a time: it needs B resident or prepared '
                '(matrix_ring=prepared)')
    if step.lowering == 'tcgen05':
        _, n_, _ = matrix_shape('tcgen05', 100)
        n = _round(step.rows[1] - step.rows[0], n_)
        # A slot every part of every product's block (`tile_tmem`).
        columns = n + (2 if wide else STAR_SLOTS['tcgen05']) * \
            stages[0].parts * PART_UNITS * len(stages)
        if columns > 512:
            return (f'D and A\'s ring take {columns} columns of tensor '
                    f'memory, past its 512')
    return None


def fuse(section: GroupSection, wide: bool = False) -> GroupSection:
    """The section with its star steps folded into the asynchronous steps
    that can take them (`fuse_refusal`): those star steps lowered `fused`
    -- their work the operator step's -- and their intermediates held
    (`Buffer.held`), `star` `engine`; unchanged where none can."""
    folded: Set[int] = set()
    held: Set[int] = set()
    for step in section.steps:
        if fuse_refusal(section, step, wide) is not None:
            continue
        for mix in star_mixes(section, step):
            folded.add(id(mix))
            held.add(id(mix.dest))
    if not folded:
        return section
    steps = tuple(dataclasses.replace(s, lowering='fused')
                  if id(s) in folded else s for s in section.steps)
    return dataclasses.replace(
        section, steps=steps, star='engine',
        intermediates=tuple(dataclasses.replace(b, held=True)
                            if id(b.tensor) in held else b
                            for b in section.intermediates))


def folded(section: GroupSection, step: Step) -> bool:
    """Whether `step` computes its A itself, the star step folded into it
    (`GroupSection.star`)."""
    return (section.star == 'engine' and step.lowering in ASYNC_LOWERINGS
            and bool(star_mixes(section, step))
            and all(m.lowering == 'fused' for m in star_mixes(section, step)))


def star_volume(section: GroupSection, elements: int) -> int:
    """Elements of shared memory the folded star's A takes in a group of
    `elements`: wgmma's ring, `STAR_SLOTS` slots a warpgroup -- its tile of
    64 rows of a block of every product, every part (both halves, or the
    three BF16 terms, `PART_UNITS` words a row a part); tcgen05's is in
    tensor memory, and only its mbarriers take shared memory
    (`shared_bytes`)."""
    total = 0
    for step in section.steps:
        if step.lowering != 'wgmma' or not folded(section, step):
            continue
        # A warpgroup a tile of the high-order tile's (`rowless`), else
        # every warpgroup of the element warps.
        groups = (section.tile.tiles if rowless(section)
                  else max(1, elements // WARPGROUP_WARPS))
        parts = _step_stages(section, step)[0].parts
        total += (groups * STAR_SLOTS['wgmma'] * 64 * PART_UNITS * parts
                  * len(step.products))
    return total


def precision_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of the matrix engine the fill rule
    chose for an F32 section, where it is not the target's asynchronous one
    for the accuracy it keeps (`GroupSection.engine_note`), or of the
    reduced precision the options let it take (`tf32_operands`)."""
    notes = [section.engine_note] if section.engine_note else []
    if section.dtype is Datatype.F32 and tf32_operands(context):
        whole = sorted({p.first.tensor.alias for step in section.steps
                        if step.lowering in ASYNC_LOWERINGS
                        for p in step.products if p.kind is Kind.OPERATOR
                        and not section.stage(p.first.tensor,
                                              (p.rows, p.depth)).split})
        if whole:
            notes.append(f'{", ".join(whole)} read in TF32 alone, two of '
                         f'3xTF32\'s three products (about 2^-11 relative a '
                         f'product): Options.matrix_tf32_operands')
    return notes + split_notes(section, context)


def split_notes(section: GroupSection, context) -> List[str]:
    """The kernel's word on how its asynchronous products split F32 where
    the options ask for another split than 3xTF32 (`Options.matrix_split`),
    or the accuracy class asked for chooses one (`accuracy_split`): the
    high-order tile's in 6xBF16 -- its products, their order and their
    accuracy class (`pir.terms.ACCURACY`) -- or, where the tile does not
    hold the section and the options asked for the split, that the products
    here split in 3xTF32: only the tile takes another split."""
    asked = split_asked(context)
    if section.dtype is not Datatype.F32:
        return []
    chosen = split_chosen(context)
    want = asked if chosen else accuracy_split(context, section)
    if want in ('3xtf32', 'auto'):
        return []
    steps = [s for s in section.steps if s.lowering in MATRIX_LOWERINGS]
    if not steps:
        return []
    split = split_of(section)
    by = (f'matrix_split={asked}' if chosen else
          f'matrix_split={want} for accuracy={accuracy_asked(context)}')
    if split == want:
        stage = _step_stages(section, steps[0])[0]
        plan = async_plan(stage)
        vendor = getattr(context.target.hw, 'vendor', None)
        accuracy = terms.product_accuracy(plan, vendor)
        products = ' '.join(f'({i},{j})' for i, j in plan.products)
        if plan.count == 1 and plan.restart:
            # `6xbf16/block`: the restart is the split's, the option's no
            # concern of it; D handed to the drains as `TileRows.drain`
            # says.
            tile = section.tile
            parts = ('in two halves of N, an mbarrier pair each'
                     if tile is not None and tile.drain == 'halves'
                     else 'whole')
            into = (f'{products} into D, each over every member before the '
                    f'next, D from nothing every block and drained into its '
                    f'total every block {parts}, the total D '
                    f'(matrix_split_restart is 6xbf16/2\'s)')
        elif plan.count == 1:
            into = f'{products} into D'
        else:
            small = ' '.join(f'({i},{j})' for i, j in plan.sequence(1))
            lead = ' '.join(f'({i},{j})' for i, j in plan.sequence(0))
            period = plan.restarted(0)
            every = ('every block' if period == 1 else
                     f'every {period} blocks')
            into = (f'{small} into D, {lead} last into D big, '
                    + (f'drained into its total {every} of K' if period
                       else 'never drained')
                    + ', D the total and D big plus D')
        return [f'{by}: the tile\'s products in 6xBF16, A and '
                f'B in three BF16 terms each, {into}, a block of '
                f'{block_rows(section)} rows of K -- the accuracy class '
                f'{accuracy}']
    if not chosen:
        return []
    return [f'matrix_split={asked} asked: only the high-order tile splits so; '
            f'{", ".join(sorted({s.lowering for s in steps}))} here in 3xTF32']


def star_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its star step where the options
    ask for it folded (`Options.matrix_star` `engine`) or the high-order
    tile implies it (`tile_lowered`): which steps compute their A
    themselves, where it goes, or why a step does not (and takes the halves
    where they fit)."""
    if star_asked(context) != 'engine' and section.tile is None:
        return []
    notes = []
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        if folded(section, step):
            where = ('tensor memory' if step.lowering == 'tcgen05'
                     else 'shared memory, the canonical layout')
            parts = ('halves' if split_of(section) == '3xtf32'
                     else 'three BF16 terms')
            notes.append(f'the star step folded into {step.dest.alias}: A\'s '
                         f'{parts} into {where}, a block of '
                         f'{block_rows(section)} rows '
                         f'of every product at a time through a ring of '
                         f'{STAR_SLOTS[step.lowering]} slots'
                         f'{_star_sums_note(section, step, context)}')
            continue
        unfolded = dataclasses.replace(section, star='', steps=tuple(
            dataclasses.replace(s, lowering='mix') if s.lowering == 'fused'
            else s for s in section.steps))
        why = fuse_refusal(unfolded, step)
        if why is None:
            # A step that takes the fold, the fill rule's choice: the fold
            # does not leave the group room that the unfolded tiling does.
            why = ('the fold does not fit the group the fill rule chose, '
                   'which the unfolded tiling does')
        notes.append(f'matrix_star=engine declined for {step.dest.alias}: '
                     f'{why}; A in TF32 halves where they fit')
    return notes


def output_asked(context) -> str:
    """How the options ask a matrix step to add D into its output
    (`Options.matrix_output`): `auto`, `red`, `bulk` or `box` -- `auto`
    is `red` but on the high-order tile (`tile_output`)."""
    return context.get_user_options().matrix_output


def tile_output(engine: str, rows: int, context) -> str:
    """How the high-order tile's epilogue adds D into the output
    (`TileRows.output`): as the options ask (`Options.matrix_output`), and
    for `auto` on tcgen05 a column's bulk reductions (`bulk`) whatever an
    element's `rows` of D -- `tile_plan` weighing them against a reduction
    a cell; wgmma's a row of D a bulk reduction where `bulk` is asked
    (`multi_element._wgmma_bulk`), a cell at a time else."""
    if engine != 'tcgen05':
        # wgmma's a row of D a bulk reduction where asked, its box declined
        # and `auto` a reduction a cell until a GH200 measures them.
        return 'bulk' if output_asked(context) == 'bulk' else 'red'
    asked = output_asked(context)
    if asked != 'auto':
        return asked
    # A column's bulk reductions at every order, as a GB200 measured them
    # ahead of the element's box at o8 too (J7, Horizon 115998, ns an
    # element): 4.55 against 5.37 with the elected lane's copies, 3.83
    # against 4.43 with every lane's and the odd stride -- the box's stores
    # meeting in the same banks, 7.9 times the ideal wavefronts, bulk's
    # conflict-free -- where `tile_plan` weighs them against a reduction a
    # cell (`TILE_OUTPUT_KEEP`).
    return 'bulk'


def output_refusal(section: GroupSection, step: Step, context) -> Optional[str]:
    """Why a matrix step cannot add D into its output by bulk reductions
    (`Step.output`), or None: it adds -- a store would be a bulk copy, not
    built -- into an output of the element that no other step of the
    section writes (two steps' reductions into one region would land in an
    order of their own, and a check bit for bit would see it) nor reads (the
    kernel waits for the reductions to have read the staged columns, not
    for their writes to land), stored dense,
    on a target with the bulk copy (sm_90 on), its columns on sixteen bytes
    -- the operand promising them (`alignment`) and its column's rows a
    multiple of sixteen bytes -- and the step's columns at most a warp's
    lanes, a lane issuing each.  Not stored in blocks of rows
    (`blocked_output`)."""
    if step.lowering not in MATRIX_LOWERINGS:
        return f'{step.lowering} writes no D'
    tensor = step.dest
    if tensor.is_tmp:
        return f'D goes to the intermediate {tensor.alias}'
    blocked = _blocks_refusal(tensor)
    if blocked is not None:
        return blocked
    if step.assigns:
        return f'the step assigns {tensor.alias}'
    writers = sum(1 for s in section.steps if s.dest is tensor)
    if writers > 1:
        return (f'{writers} steps add into {tensor.alias}: their reductions '
                f'would land in an order of their own')
    if any(sub.tensor is tensor for s in section.steps for p in s.products
           for sub in p.operands):
        return (f'a step reads {tensor.alias}: the reductions\' writes land '
                f'behind the wait for their reads only')
    if not context.target.bulk_copy_path():
        return 'no bulk copy on the target'
    if not tensor.is_dense():
        return f'{tensor.alias} is stored sparse'
    size = section.dtype.size()
    align = int(getattr(tensor, 'alignment', 0) or 0)
    if align < 16:
        return (f'{tensor.alias} promises {align} bytes of alignment, the '
                f'bulk reduction 16')
    ld = int(tensor.bbox.sizes()[0])
    if (ld * size) % 16:
        return (f'a column of {tensor.alias} is {ld * size} bytes, not a '
                f'multiple of 16')
    if step.cols[1] - step.cols[0] > WARP_LANES:
        return (f'{step.cols[1] - step.cols[0]} columns, more than a warp\'s '
                f'lanes issue')
    return None


def output_geometry(section: GroupSection, step: Step) -> Tuple[int, int, int]:
    """`(lo, hi, stride)` of a step's D staged for its bulk reductions
    (`Step.output`): the rows of the output's column a reduction adds, from
    `lo` to `hi` in its storage (from the bounding box's first row), and the
    elements between two columns staged -- `bulk`: the step's rows rounded
    out to sixteen bytes, the stride an odd number of sixteen bytes, so that
    a warp's lanes, a column each, store on distinct banks; `box`: the whole
    column, the stride the output's own, so that an element's columns are
    one contiguous box."""
    tensor = step.dest
    unit = 16 // section.dtype.size()
    ld = int(tensor.bbox.sizes()[0])
    first = int(tensor.bbox.lower()[0])
    if step.output == 'box':
        return 0, ld, ld
    lo = (step.rows[0] - first) // unit * unit
    hi = min(ld, _round(step.rows[1] - first, unit))
    stride = _round(hi - lo, unit)
    if (stride // unit) % 2 == 0:
        stride += unit
    return lo, hi, stride


def wgmma_bulk_geometry(section: GroupSection, step: Step, plo: int,
                        phi: int) -> Tuple[int, int, int, int]:
    """`(lo, hi, stride, rows)` of a pass's D staged for the bulk
    reductions of wgmma's high-order tile (`Step.output` `bulk`,
    `compute.multi_element._wgmma_bulk`): the rows of the output's column a
    reduction of a row of D adds, `lo` to `hi` in its storage (from the
    bounding box's first row) -- the pass's rows `plo` to `phi` of the
    step's stages that are the step's, out to sixteen bytes; the elements
    between two staged rows, an odd number of sixteen bytes; and the rows of
    D a warp stages a round, the most of eight, four, two and one whose four
    warps' fit the warpgroup's slots of A (`STAR_SLOTS`, every part of every
    product `PART_UNITS` words a row), or 0."""
    tensor = step.dest
    unit = 16 // section.dtype.size()
    ld = int(tensor.bbox.sizes()[0])
    first = int(tensor.bbox.lower()[0])
    height = step.rows[1] - step.rows[0]
    lo = (step.rows[0] + plo - first) // unit * unit
    hi = min(ld, _round(step.rows[0] + min(phi, height) - first, unit))
    stride = _round(max(hi - lo, unit), unit)
    if (stride // unit) % 2 == 0:
        stride += unit
    parts = _step_stages(section, step)[0].parts
    room = (STAR_SLOTS['wgmma'] * parts * len(step.products) * 64
            * PART_UNITS)
    rows = next((r for r in (8, 4, 2, 1)
                 if WARPGROUP_WARPS * r * stride <= room), 0)
    return lo, hi, stride, rows


def output_volume(section: GroupSection, elements: int) -> int:
    """Elements of shared memory the steps' staged D takes for their bulk
    reductions in a group of `elements` (`Step.output`), past what tcgen05
    stages anyway (`shared_bytes`)."""
    total = 0
    for step in section.steps:
        if not step.output:
            continue
        if section.tile is not None and section.tile.engine == 'wgmma':
            # Staged in the warpgroups' slots of A (`wgmma_bulk_geometry`).
            continue
        _, _, stride = output_geometry(section, step)
        total += elements * (step.cols[1] - step.cols[0]) * stride
    return total


def output_of(section: GroupSection) -> str:
    """How the section's matrix steps add D into their output: `bulk` or
    `box` where one takes the bulk reductions (`Step.output`), `red`
    where none does."""
    return next((s.output for s in section.steps if s.output), 'red')


def _output_twins(section: GroupSection) -> Tuple[GroupSection, ...]:
    """The section, and where a step of it adds D by bulk reductions the
    same section adding it a cell at a time (`fill`)."""
    if not any(s.output for s in section.steps):
        return (section,)
    return (section, dataclasses.replace(section, steps=tuple(
        dataclasses.replace(s, output='') for s in section.steps)))


def output_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its matrix steps' output where
    the options ask for bulk reductions (`Options.matrix_output`): the rows
    each reduction adds and the +0.0 they add outside the step's windows, or
    why a step keeps its reduction a cell."""
    asked = output_asked(context)
    if asked == 'auto':
        # `red`, but on the high-order tile, whose plan chose
        # (`tile_output`).
        asked = section.tile.output if section.tile is not None else 'red'
    if asked == 'red':
        return []
    notes = []
    for step in section.steps:
        if step.lowering not in MATRIX_LOWERINGS or step.dest.is_tmp:
            continue
        if not step.output:
            why = ('the mma role adds D a cell at a time (`matrix_roles`)'
                   if section.roles else output_refusal(section, step,
                                                        context))
            if why is None:
                # A step that takes them, the fill rule's choice: the
                # group's size, or another of its lowering's choices.
                why = ('its staged columns do not fit beside the group '
                       'the fill rule chose -- its size and its lowering\'s '
                       'other choices kept')
            if section.tile is not None:
                why = (f'the high-order tile on {section.tile.engine} adds D '
                       f'a cell at a time' + (
                           ', or a row a reduction (`bulk`)'
                           if section.tile.engine == 'wgmma' else ''))
            notes.append(f'matrix_output={asked} declined for '
                         f'{step.dest.alias}: {why}; a reduction a cell')
            continue
        lo, hi, _ = output_geometry(section, step)
        first = int(step.dest.bbox.lower()[0])
        what = ('a bulk reduction a column of the element' if step.output ==
                'bulk' else 'one bulk reduction over the element\'s box')
        if section.tile is not None and section.tile.engine == 'wgmma':
            what = ('a bulk reduction a row of D -- a column of the element '
                    '-- a pass at a time, staged in the slots of A')
        notes.append(f'{step.dest.alias} += D by {what}, rows {first + lo} '
                     f'to {first + hi}: the rows the products\' windows leave '
                     f'out there receive exactly +0.0 (a -0.0 becomes +0.0)')
    return notes


def _step_stages(section: GroupSection, step: Step) -> List[Stage]:
    """The stages a matrix step reads, a product each, in its order."""
    return [section.stage(p.first.tensor, (p.rows, p.depth))
            for p in step.products]


def ring_volume(section: GroupSection) -> int:
    """Elements of the rings the section's streamed steps take: for each,
    `RING_SLOTS` slots of a chunk of its B, both halves where split -- or,
    where it streams prepared, the prepared ring's slots of its largest
    chunk (`ring_chunks`) and their pair of mbarriers each, eight bytes
    apiece in elements of the section's type."""
    total = 0
    for step in section.steps:
        if step.lowering not in MATRIX_LOWERINGS:
            continue
        stages = [st for st in _step_stages(section, step) if st.streamed]
        if not stages:
            continue
        if stages[0].prepared:
            total += section.ring_slots * max(
                chunk_volume(section, step, chunk)
                for chunk in (tile_chunks(section, step)
                              if section.tile is not None
                              else ring_chunks(section, step)))
            total += 2 * section.ring_slots * 8 // section.dtype.size()
            continue
        width = max(st.width for st in stages)
        halves = 2 if stages[0].split else 1
        total += RING_SLOTS * RING_CHUNK * width * halves
    return total


#: How many chunks of the prepared ring an engine's products hold a slot
#: for where the options leave it to them (`Options.matrix_ring_hold`,
#: `engines.RingSpec.hold`): wgmma's warps give a chunk's slot back behind
#: the wait that leaves the next chunk's products in flight and retires its
#: own (`multi_element._wgmma_ring`, `wait_group 1`); tcgen05 commits a
#: chunk's products onto its slot's empty side, which they arrive at once
#: complete.
RING_HOLDS = {'wgmma': 2, 'tcgen05': 1}


def ring_hold(section: GroupSection, step: Step) -> int:
    """How many chunks the products of `step` hold a slot of its prepared
    ring for (`engines.RingSpec.hold`): the section's, where the options
    asked and every ring takes it (`hold_refusal`), else the engine's
    own."""
    return section.ring_hold or RING_HOLDS[step.lowering]


def hold_refusal(section: GroupSection, hold: int) -> Optional[str]:
    """Why the prepared rings of the section's streamed steps cannot hold
    their slots for `hold` chunks (`Options.matrix_ring_hold`), or None:
    tcgen05 gives a slot back by the commit of its chunk's products, which
    arrive at once complete -- 1 alone, but in the three roles
    (`GroupSection.roles`), whose mma role may commit a chunk's slot behind
    later chunks' products (`multi_element._tcgen05_roles`); at most the
    ring's slots, a hold past them waiting for a round no slot is free for
    -- and on wgmma 2 where the star step is folded, whose A has two slots
    a warpgroup that the same wait gives back (`STAR_SLOTS`)."""
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        stages = _step_stages(section, step)
        if not (stages[0].prepared and stages[0].streamed):
            continue
        if step.lowering == 'tcgen05' and hold != 1 and not section.roles:
            return ('tcgen05 commits a chunk\'s products onto its slot\'s '
                    'empty side, which they arrive at once complete: a '
                    'hold of 1 alone, but in the three roles '
                    '(`matrix_roles`)')
        if hold > section.ring_slots:
            return (f'a hold of {hold} chunks is past the ring\'s '
                    f'{section.ring_slots} slots')
        if folded(section, step) and hold > STAR_SLOTS[step.lowering]:
            return (f'the folded star\'s A has {STAR_SLOTS[step.lowering]} '
                    f'slots a warpgroup, which the products\' wait gives '
                    f'back with B\'s')
    return None


def _held(section: GroupSection, context) -> GroupSection:
    """The section with the hold the options ask of its prepared rings
    (`Options.matrix_ring_hold`) where they take it (`hold_refusal`), each
    engine's own otherwise (`GroupSection.ring_hold` 0)."""
    hold = context.get_user_options().matrix_ring_hold
    if hold is None or not section.ring_slots:
        return section
    taken = int(hold) if hold_refusal(section, int(hold)) is None else 0
    return dataclasses.replace(section, ring_hold=taken)


def ring_chunks(section: GroupSection, step: Step) -> Tuple[
        Tuple[Tuple[int, int, int], ...], ...]:
    """The chunks a step streams its prepared B through the ring in, in the
    order its products read them: each a slot's worth, pieces `(product,
    k0, rows)` -- `rows` rows of K of the product's stage from `k0` on,
    each piece both halves, the upper ones' canonical layout over its rows
    and then the lower ones' (`_Piece`).  A product's depth in pieces of
    the ring's rows (`GroupSection.ring_rows`), a piece a chunk."""
    stages = _step_stages(section, step)
    if folded(section, step):
        # The folded star's order: a block of K of every product a chunk,
        # what a slot of A's ring holds too -- the split's (`block_rows`).
        depth = max(st.depth for st in stages)
        block = SPLIT_ROWS[stages[0].form]
        return tuple(tuple((p, k0, min(block, st.depth - k0))
                           for p, st in enumerate(stages) if k0 < st.depth)
                     for k0 in range(0, depth, block))
    rows = section.ring_rows or RING_CHUNK
    return tuple(((p, k0, min(rows, st.depth - k0)),)
                 for p, st in enumerate(stages)
                 for k0 in range(0, st.depth, rows))


def chunk_volume(section: GroupSection, step: Step, chunk) -> int:
    """Elements a chunk of a step's prepared ring holds: each piece's rows
    of its stage's width, every part (both halves, or the three BF16 terms
    two to a four-byte word)."""
    stages = _step_stages(section, step)
    # A piece of the high-order tile's names its rows of N (`tile_chunks`).
    return sum(stages[piece[0]].parts * piece[2]
               * ((piece[4] - piece[3]) if len(piece) > 3
                  else stages[piece[0]].width) * stages[piece[0]].size // 4
               for piece in chunk)


def prepared(section: GroupSection) -> bool:
    """Whether a stage of the section is prepared at generation
    (`Stage.prepared`)."""
    return any(st.prepared for st in section.stages)


def star_asked(context) -> str:
    """Where the options ask the star step to put A for the asynchronous
    engines (`Options.matrix_star`): `buffer`, `halves` or `engine`."""
    return context.get_user_options().matrix_star


def ring_asked(context) -> bool:
    """Whether the options ask for the asynchronous engines' B prepared
    (`Options.matrix_ring` `prepared`)."""
    return context.get_user_options().matrix_ring == 'prepared'


def ring_notes(section: GroupSection, context) -> List[str]:
    """What the kernel's comment says of its asynchronous steps' B where the
    options ask for it prepared (`Options.matrix_ring`) or the high-order
    tile implies it (`tile_lowered`): the table each step's B comes from --
    the description's numbers, the operators' pointers not read for it --
    and its ring; or why a step keeps B converted by the element warps."""
    if not ring_asked(context) and section.tile is None:
        return []
    from tensorforge.backend.instructions.compute.primitives import nvidia
    sm = nvidia.sm_of(context)
    notes = []
    for step in section.steps:
        if step.lowering not in ASYNC_LOWERINGS:
            continue
        stages = _step_stages(section, step)
        operators = ', '.join(st.tensor.alias for st in stages)
        if not stages[0].prepared:
            why = step_refusal(step) or ('its B is not split into TF32 '
                                         'halves')
            notes.append(f'matrix_ring=prepared declined for {operators} '
                         f'into {step.dest.alias}: {why}; B converted by '
                         f'the element warps')
            continue
        name, numbers, _ = prepared_table(section, step, sm)
        where = (f'streamed through a ring of {section.ring_slots} slots, '
                 f'{len(ring_chunks(section, step))} chunks a trip'
                 if stages[0].streamed else 'copied once a block')
        if stages[0].streamed and section.ring_hold:
            where += (f', a slot held for {section.ring_hold} '
                      f'chunk{"s" if section.ring_hold > 1 else ""}')
        held = ('floats' if stages[0].form == '3xtf32'
                else 'words of two BF16 terms')
        notes.append(f'B of {operators} into {step.dest.alias} prepared from '
                     f'the description\'s numbers in {name} ({len(numbers)} '
                     f'{held}), {where}; the operators\' pointers are not '
                     f'read for it')
    hold = context.get_user_options().matrix_ring_hold
    why = (hold_refusal(section, int(hold))
           if hold is not None and section.ring_slots else None)
    if why is not None:
        notes.append(f'matrix_ring_hold={hold} declined: {why}; each ring '
                     f'holds its engine\'s own (wgmma {RING_HOLDS["wgmma"]}, '
                     f'tcgen05 {RING_HOLDS["tcgen05"]})')
    return notes


def prepared_table(section: GroupSection, step: Step, sm: int, form=None):
    """`(name, numbers, offsets)`: a step's B prepared at generation
    (`Stage.prepared`) as the table of the generated file its bulk copies
    read -- the description's numbers in the derived form `form`, by
    default the TF32 halves as `splitFloatTF32` splits them on the target
    (`forms.tf32_device_for`) -- and where each piece starts in it, by
    `(product, k0)`.

    Streamed, the ring's chunks one after another (`ring_chunks`); resident,
    each product's stage whole, as `MultiElementOperators._canonical` lays
    it out.  A piece (`forms.lay`): the first part of its rows of K in the
    canonical K-major layout over those rows (`forms.canonical_k_major`) --
    core matrices of eight rows of N by four of K, 128 bytes apart along K
    and `rows` x 32 along N -- then each further part the same way;
    `B(k, n)` the operator's `(n0 + n, k0' + k)` inside the product's
    window and zero outside it, past its contraction too (`Stage`).  Named
    after its numbers (`multilinear._module_table_name`): kernels of one
    file with the same B share it.

    A stage split in 6xBF16 (`Stage.form`): `forms.BF16_PACKED` by
    default, a part's terms in the layout of two-byte elements (eight a
    row of a core matrix) and paired into 32-bit words, the lower address
    in the low half (`table_type`: the words, unsigned) -- what the
    descriptors read, and what a bulk copy moves as it moves floats."""
    import numpy as np
    from tensorforge.backend.instructions.compute.multilinear import \
        _module_table_name
    from tensorforge.common.matrix import forms
    stages = _step_stages(section, step)
    bf16 = stages[0].form != '3xtf32'
    if form is None:
        form = forms.BF16_PACKED if bf16 else forms.tf32_device_for(sm)
    if not all(st.prepared for st in stages):
        raise ValueError(f'{step.dest.alias}: a step whose B is not prepared')
    if stages[0].streamed:
        pieces = [piece for chunk in (tile_chunks(section, step)
                                      if section.tile is not None
                                      else ring_chunks(section, step))
                  for piece in chunk]
    else:
        pieces = [(p, 0, st.depth) for p, st in enumerate(stages)]
    parts, offsets, at = [], {}, 0
    for piece in pieces:
        p, k0, rows = piece[:3]
        stage = stages[p]
        # The rows of N it holds: the stage's width, or the high-order
        # tile's span of it (`tile_chunks`).
        lo, hi = piece[3:] or (0, stage.width)
        values = np.asarray(stage.tensor.get_values(), dtype=np.float64)
        (r0, r1), (d0, d1) = stage.window
        block = np.zeros((rows, hi - lo))
        for k in range(rows):
            col = d0 + k0 + k
            if col >= d1:
                continue
            for n in range(lo, hi):
                row = stage.n0 + n
                if r0 <= row < r1:
                    block[k, n - lo] = values[row, col]
        if section.tile is not None and section.tile.descending:
            # The span's tiles of N last first (`TileRows.descending`).
            block = block.reshape(rows, -1, 8)[:, ::-1, :].reshape(rows, -1)
        laid = forms.lay(form, block,
                         forms.canonical_k_major(rows, hi - lo, stage.size))
        if laid.dtype == np.uint16:
            # Two terms a word, the lower address in the low half: the
            # offsets and the copies count words.
            laid = (laid[0::2].astype(np.uint32)
                    | (laid[1::2].astype(np.uint32) << 16))
        offsets[(p, k0)] = at
        if len(piece) > 3:
            # The high-order tile's piece by itself: with passes over N a
            # block's piece of each pass (`tile_chunks`).
            offsets[tuple(piece)] = at
        at += laid.size
        parts.append(laid)
    whole = np.concatenate(parts)
    numbers = (tuple(int(v) for v in whole) if whole.dtype == np.uint32
               else tuple(float(v) for v in whole))
    return _module_table_name('bk', form.stored, numbers), numbers, offsets


def table_type(section: GroupSection, step: Step):
    """The element of a step's prepared table (`prepared_table`) in the
    generated file: F32 for TF32 halves, U32 words of two BF16 terms for
    6xBF16 (`Stage.form`)."""
    if _step_stages(section, step)[0].form != '3xtf32':
        return Datatype.U32
    return Datatype.F32


def split(section: GroupSection) -> bool:
    """Whether the section's B stages hold TF32 halves."""
    return any(st.split for st in section.stages)


def halves(section: GroupSection) -> int:
    """How many of the section's buffers hold A in TF32 halves
    (`Buffer.halves`, `_halved`)."""
    return sum(b.halves for b in section.intermediates)


def shared_bytes(section: GroupSection, elements: int) -> int:
    """Shared memory a group of `elements` takes: the operators as staged
    -- their stages, the rings B streams through, and the terms of the
    steps that walk them -- each element's copy of every input and
    intermediate, both halves where one holds them (`Buffer.room`), its
    second copy of every input staged a trip ahead
    (`GroupSection.doubled`), and its entry in every pointer table."""
    size = section.dtype.size()
    operators = (sum(st.volume for st in section.stages)
                 + sum(s.terms.volume for s in section.steps
                       if s.terms is not None)
                 + ring_volume(section))
    per_element = sum(b.room for b in section.inputs
                      + section.intermediates
                      + section.inputs[:section.doubled])
    if section.ring:
        # Every slot holds the group's inputs; and a pair of mbarriers a
        # slot.
        per_element += (section.ring - 1) * sum(b.per_element
                                                for b in section.inputs)
        operators += 2 * section.ring * 8 // size
    chunked = chunked_input(section)
    if chunked is not None:
        # The high-order tile's I in chunks (`TileRows.chunk`): in a ring of
        # its own, none of the input ring's slots -- a chunk of every
        # element a slot, and a pair of mbarriers a slot.
        tile = section.tile
        per_element -= chunked.room + (section.ring - 1) * chunked.per_element
        per_element += tile.cslots * chunk_floats(
            tile, chunked.cols[1] - chunked.cols[0], size)
        operators += 2 * tile.cslots * 8 // size
    # The folded star's A: wgmma's ring in shared memory; tcgen05's in
    # tensor memory, a pair of mbarriers a slot here.
    operators += star_volume(section, elements)
    operators += sum(2 * (section.tile.aslots if section.tile is not None
                          else STAR_SLOTS['tcgen05']) * 8 // size
                     for s in section.steps
                     if s.lowering == 'tcgen05' and folded(section, s))
    if section.tile is not None and section.tile.engine == 'tcgen05':
        # The tile's D in its slots of tensor memory: a pair of mbarriers a
        # slot (`compute.multi_element._tile_tcgen05`) -- and D big's one
        # slot under `6xbf16/2`, its pair the drains' (`_tile_drain`); under
        # `6xbf16/block` a pair for each of D's parts drained
        # (`TileRows.drain`: two halves, or D whole).
        drained = (0 if section.tile.split not in DRAINED_SPLITS
                   else 2 if section.tile.drain == 'halves' else 1)
        operators += 2 * (section.tile.dslots + drained) * 8 // size
    if section.tile is not None and section.tile.schedule != 'static':
        # The tiles' ring -- its ids and a pair of mbarriers a slot -- and the
        # claim's response with its mbarrier (`batch_loop.TileSchedule`).
        operators += SCHEDULE_BYTES // size
    # tcgen05's D staged in shared memory for every element warp to write
    # (`compute.multi_element._tcgen05`): the widest step's rows of the
    # element, an odd number of floats apart -- for bulk reductions, the
    # columns of the output they add (`output_geometry`), past the others.
    # Not in the high-order tile, whose roles add D from tensor memory a
    # cell at a time.
    per_element += max(((s.cols[1] - s.cols[0]) * ((s.rows[1] - s.rows[0]) | 1)
                        for s in section.steps if s.lowering == 'tcgen05'
                        and not s.output and section.tile is None),
                       default=0)
    operators += output_volume(section, elements)
    # The high-order tile's pointers are computed where its epilogue needs
    # them (`compute.multi_element._group_pointer`): no table -- but I's,
    # where its chunks' copies take the elements' pointers once a trip
    # (`TileRows.pointers`).
    tables = (len(section.pointer_tables) if section.tile is None
              else int(section.tile.pointers == 'trip'))
    return (size * (operators + elements * per_element)
            + POINTER_BYTES * elements * tables)


def table_elements(section: GroupSection) -> int:
    """The table's size for the section: the entry of the smallest basis
    that holds the section's, of its precision."""
    fitting = [b for b, t in ELEMENTS
               if t is section.dtype and b >= section.basis]
    if not fitting:
        return DEFAULT_ELEMENTS
    return ELEMENTS[(min(fitting), section.dtype)]


# -- the lanes form ---------------------------------------------------------- #

def lane_elements(context) -> int:
    """The lanes form's group on the context's target: a warp's lanes, an
    element each -- the width of the target's vector unit, a CUDA warp of
    32, a wave of 64 on CDNA and of 32 on RDNA, a sub-group of 16 on
    Xe-HPC, which the kernel states as its multiplication's width
    (`reqd_sub_group_size`).  Not wider: two of the block's warps on one
    wave would be two shares of the output, whose ranges' guards diverge."""
    return int(context.target.hw.vec_unit_length)


def lane_grf(context) -> Optional[str]:
    """The register file the lanes form's kernel asks IGC for on Intel, as
    `Options.sycl_grf` spells it: the option's where it is set, and where it
    is not the large file, 256 registers a thread -- the plan holds a
    lane's column in registers and is sized for it, as the explicit vector
    is (and the PVC prototype asked for it explicitly: IGC's own choice ran
    its chained products twice as long).  None off Intel."""
    if getattr(context.target.hw, 'vendor', None) != 'intel':
        return None
    grf = str(context.get_user_options().sycl_grf).strip()
    return '256' if grf == 'default' else grf


def lane_registers(context, elements: int) -> int:
    """Registers, in 32-bit words, the lanes form's plan lets a lane hold
    live on the context's target: `LANE_REGISTERS` of the 255 a CUDA thread
    addresses, and the same share of what a lane addresses elsewhere -- 256
    VGPRs on AMD, the ones an FMA takes as operands (CDNA's AGPRs, which
    share the file from gfx90a on, are the matrix cores' and the spills');
    on Intel the lane's share of its hardware thread's file, which the
    sub-group's `elements` lanes split: 128 words a lane at SIMD16 in the
    small file, 256 in the large one (`lane_grf`)."""
    hw = context.target.hw
    file = getattr(hw, 'max_reg_per_thread', None) or 1020
    if getattr(hw, 'vendor', None) == 'amd':
        file = min(file, 1024)
    if getattr(hw, 'vendor', None) == 'intel':
        # `max_reg_per_thread` is the small file, 128 registers of 64 bytes.
        if lane_grf(context) in ('256', 'auto'):
            file *= 2
        file //= elements
    return LANE_REGISTERS * (file // 4) // 255


#: Where the lanes form takes its operators' nonzeros from by vendor and
#: element type, where `Options.multi_element_values` is `auto`
#: (`lane_values`).  NVIDIA: literals of the code -- an FFMA holds every
#: number, and a DFMA those whose lower half is zero, which
#: `Options.short_literals` makes a sum's where they have a factor in common;
#: any other is moved into registers, 1.3 instructions a use
#: (`pir.immediates`).  From a table in a constant bank, an operand of
#: the DFMA at no instruction, SeisSol's kernels of order 6 in the modal
#: basis ran slower all the same: the corrector 1.22 and 1.28 times its time
#: with the literals, elastic and acoustic, the predictor 1.05 and 1.04
#: (GB200, Horizon 150206).  AMD: literals at F32, which a VOP2
#: `v_fmac_f32` takes as a dword of the instruction, and so does a VOP3 from
#: gfx11 on; the operator's own memory at F64, scalar loads into SGPRs --
#: gfx9 has no VOP3 literal, so a `v_fma_f64` cannot take its number from the
#: code (AMD "CDNA3 ISA", VOP3 encoding, literal constants).  Read from
#: memory at F32, the numbers were what the AMDGPU backend held: the o6 volume
#: spilled 1070 SGPRs on gfx942 and 64 on gfx1150, as literals none.  Intel:
#: an Xe `mad` takes no 32-bit immediate, and a uniform read is a message a
#: number; a table of the numbers in the order they are multiplied by is read
#: a sub-group's width at a time and each handed to the lanes from the lane
#: that holds it, which IGC makes a register region of the `mad` -- the PVC
#: prototype's operands.
LANE_VALUES: Dict[str, Dict[Datatype, str]] = {
    'nvidia': {Datatype.F32: 'literal', Datatype.F64: 'literal'},
    'amd': {Datatype.F32: 'literal', Datatype.F64: 'memory'},
    'intel': {Datatype.F32: 'table', Datatype.F64: 'table'}}

#: The vendors whose lanes form takes every nonzero of an operator as a
#: literal where its numbers are literals (`lane_literals`), and not at most
#: `Options.inline_constants`: that cap is the per-element kernels' -- 64 on
#: AMD, whose literals there are scalar registers -- and the lanes form's
#: literal on AMD is a dword of its FMA.  Elsewhere the option caps them.
LANE_LITERALS = ('amd',)

#: The vendors whose lanes form hands every value it writes through an
#: empty `asm volatile` where it writes it (`lane_holds`,
#: `Lexic.opaque_value`): AMD at F32, where one instruction does two of its
#: FMAs (`v_pk_fma_f32`, `Target.packed_fma_width`: CDNA2 and later, gfx1250
#: and gfx1251).  LLVM's SLP vectorizer starts at what a column writes --
#: four rows packed into one store, a row's sum with the output read -- and
#: pairs the FMA chains behind it into `v_pk_fma_f32`, whose numbers are
#: registers: pairs of SGPRs, gathered ahead of the pairs.  On gfx942 the o6
#: volume's literals took 852 SGPRs of spill so; on gfx1250 and gfx1251, 865
#: pairs at 1024 VGPRs and six spilled.  A held value ends the
#: vectorizer's tree, and costs what turning it off costs: the o4 volume
#: compiles for gfx942 to 428 `v_fmac_f32`, no pair, no spill and 168 VGPRs,
#: 165 with the vectorizer off; the o6 volume to 2507 at 256 VGPRs and 176
#: AGPRs, 178 off; for gfx1250 the o4 volume takes 176 VGPRs (268 paired)
#: and the o6 one 429, no spill (ROCm 10.1, clang 24).  The kernel was
#: compiled without the packed FP32 on CDNA before, by a target attribute of
#: its own, which clang
#: 24 takes to forbid inlining any function of the default features into
#: it: HIP's `threadIdx`, `blockIdx` and `gridDim`, `fma` and every function
#: of `hip.h` became calls -- 448 in the o4 volume, 2554 in the o6 one.
#: gfx125x, whose packed FP32 LLVM gates on the target rather than on
#: `packed-fp32-ops`, had neither.
LANE_HOLDS = ('amd',)

#: The vendors whose lanes form anchors what it reads to the column it reads
#: it for (`lane_anchors`): an address that does not change from column to
#: column -- an element's own rows the mixing product reads, an operator's
#: number -- is otherwise taken out of the column loop by the compiler, and
#: every one of them held across it.  On PVC the per-lane addresses of the
#: element's rows of the o6 volume were 200 registers of 64 bytes, spilled;
#: an anchor of the column -- a zero the compiler cannot see -- keeps them in
#: the loop.  And an anchor of each walk over the rows: the four faces of
#: `localFluxAll` read the same rows of the element, which LLVM read once
#: for all four under one anchor and held -- 16 to 60 kB of spill a thread at
#: o4 and o6 on PVC; none with an anchor a walk.  ptxas forms the addresses
#: where they are read.
LANE_ANCHORS = ('amd', 'intel')


def lane_values(context) -> str:
    """Where the lanes form's operator nonzeros come from on the context's
    target at its element type: `literal`, `memory` or `table`
    (`Options.multi_element_values`, `LANE_VALUES`)."""
    asked = context.get_user_options().multi_element_values
    if asked != 'auto':
        return asked
    return LANE_VALUES.get(getattr(context.target.hw, 'vendor', None),
                           {}).get(context.fp_type, 'memory')


#: The most nonzeros of an operator the lanes form takes as literals where
#: `Options.inline_constants` caps them and is not asked below the target's
#: own (`lane_literal_cap`): past its 4096 on NVIDIA, for SeisSol's
#: premultiplied fluxes at o7 and o8, whose operators hold up to 6996 nonzeros
#: in localFluxAll and up to 12482 in neighboringFlux.  At 8192 the slot form
#: of localFluxAll at o8 ran, against the faster of the two per-element
#: kernels, in 0.72 elastic and 0.87 acoustic of its time in F64 and 0.92 and
#: 0.54 in F32 on GB200 (Horizon 150378, 150379), 0.64 and 0.91 in F64 and 1.12
#: and 0.76 in F32 on GH200 (Vista 1260957, 1260958, 1261136), and that of
#: neighboringFlux[5] at o7, 6090 nonzeros, in 0.95 and 0.66 in F64 and 1.11
#: and 0.69 in F32 on GB200 (Horizon 150915): where it pays is
#: `FORM_CHOICES`' to say.
LANE_LITERAL_CAP = 8192


def lane_literal_cap(context) -> Optional[int]:
    """The most nonzeros of an operator the lanes form takes as literals on
    the context's target, None for all of them (`LANE_LITERALS`):
    `Options.inline_constants`, and at least `LANE_LITERAL_CAP` where it is
    not asked below the target's own."""
    if getattr(context.target.hw, 'vendor', None) in LANE_LITERALS:
        return None
    asked = context.get_user_options().inline_constants
    if asked < context.target.prefs.inline_constants:
        return asked
    return max(asked, LANE_LITERAL_CAP)


def lane_holds(context) -> bool:
    """Whether the lanes form hands each value it writes through the
    target's hold where it is written, on the context's target
    (`LANE_HOLDS`): AMD at F32, where one instruction does two FMAs
    (`Target.packed_fma_width`)."""
    return (getattr(context.target.hw, 'vendor', None) in LANE_HOLDS
            and context.fp_type is Datatype.F32
            and context.target.packed_fma_width(Datatype.F32) >= 2)


def lane_literals(context) -> bool:
    """Whether the lanes form's operator nonzeros are literals of the code
    on the context's target (`lane_values`)."""
    return lane_values(context) == 'literal'


def lane_anchors(context) -> bool:
    """Whether the lanes form anchors its reads to the column and the walk
    (`LANE_ANCHORS`)."""
    return getattr(context.target.hw, 'vendor', None) in LANE_ANCHORS


#: The FMA form `Options.multi_element_fma` `auto` takes, by vendor: the
#: warp form everywhere, until the measurements say otherwise.
FMA_FORMS: Dict[str, str] = {}


def fma_form(context) -> str:
    """The FMA form a section takes on the context's target, `warp`,
    `lanes` or its slot form `slots` (`Options.multi_element_fma`)."""
    asked = context.get_user_options().multi_element_fma
    if asked != 'auto':
        return asked
    return FMA_FORMS.get(getattr(context.target.hw, 'vendor', None), 'warp')


#: The lanes form's column classes: warp `w` of a group takes the output's
#: columns `c0 + w % classes + classes * i`, one after another.
LANE_CLASSES = 3

#: Registers, in 32-bit words, the lanes form's plan lets a lane hold live
#: by its estimate (`Lanes.registers`) on CUDA: the output is cut into more
#: row ranges until each fits.  Short of the 255 a CUDA thread addresses,
#: for the addresses and the compiler's own temporaries; the same share of
#: a lane's registers elsewhere (`lane_registers`).
LANE_REGISTERS = 168

#: The most row ranges the lanes form cuts an output into.
LANE_RANGES = 8

#: The most warps a block of the lanes form has: a block of more caps what
#: a thread may hold below the 255 registers on CUDA (`__launch_bounds__`
#: sizes it by the block), and the cut into ranges is exactly what was to
#: keep it there.  The column classes give way first: they add warps, no
#: room.  Eight waves of 64 are two a SIMD on CDNA, and 256 VGPRs each;
#: eight sub-groups are eight of an Xe core's 32 threads in the large file.
LANE_WARPS = 8

#: The most of a class's columns the lanes form computes in one pass
#: (`Lanes.columns`), by vendor, where the plan's registers allow it: one
#: everywhere so far.  A pass of several reads each number of the operators
#: once for all of them, and each row of the element's operands once.
LANE_COLUMNS: Dict[str, int] = {}


def lane_columns(context) -> int:
    """The most columns a pass of the lanes form takes on the context's
    target (`LANE_COLUMNS`)."""
    return LANE_COLUMNS.get(getattr(context.target.hw, 'vendor', None), 1)


@dataclass(frozen=True)
class Lanes:
    """A section with its group's elements on the lanes of a warp
    (`Options.multi_element_fma` `lanes`): E elements a group, a lane each,
    and `warps` warps that all take the same E elements, each a share of
    the one output, the last step's destination -- the columns of its
    class (`classes`), `columns` of them a pass, one pass after another,
    over its row range (`ranges`).

    What a warp computes for a column is its cone (`cone`): the output's
    rows of its range, and of every tensor upstream the rows those read.
    A mixing step's intermediate is not stored: where a product reads an
    entry of it, the entry is computed from the element's own operands.
    An operator step's intermediate is a column of registers, its needed
    rows, for as long as the product that reads it runs.  Only the
    operators' nonzeros are multiplied by (`operator_nonzeros`): literals
    of the code, the description's numbers, or read from the operator's
    memory at addresses every lane shares (`lane_literals`)."""

    classes: int
    ranges: Tuple[Range, ...]
    #: The plan's estimate of the registers a lane holds live at the
    #: costliest range, in 32-bit words.
    registers: int
    #: The class's columns a pass computes together: they share the
    #: operators' numbers and the element's rows each pass reads.  More
    #: than one only where they divide the class's columns, and every class
    #: has as many (`lanes_plan`).
    columns: int = 1
    #: A chained section's plans, a phase each (`GroupSection.phases`), None
    #: for a phase of copies alone: one warp takes every phase, all of its
    #: columns, so that a lane reads back what it wrote -- the output of the
    #: phase before, whose every column the next phase's columns read.
    phases: Tuple[Optional['Lanes'], ...] = ()
    #: The slot form's lead (`Options.multi_element_fma` `slots`,
    #: `slots_plan`): a warp's elements and their columns over its lanes,
    #: a column a slot -- None in the lanes form, a lane an element.
    mapping: Optional['SlotMapping'] = None
    #: The slot form's mixing, the shuffles a row (`plan_exchange`).
    exchange: Optional['Exchange'] = None
    #: The slot form's warps a block, each its own elements (`slot_warps`).
    units: int = 0
    #: What a lane of a chained section's slot form holds from one pass to
    #: the next (`slot_carry`), or None: each reads the element's memory.
    carry: Optional['Carry'] = None
    #: How many rows of the output the slot form computes at a time
    #: (`slot_part`), 0 for all.
    part: int = 0

    @property
    def warps(self) -> int:
        if self.mapping is not None:
            # The slot form's: a warp is a group of its own elements.
            return self.units
        if self.phases:
            return 1
        return self.classes * len(self.ranges)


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


def blocked_output(section: GroupSection) -> Optional[str]:
    """Why `section` takes neither the lanes forms, nor the high-order
    tile, nor bulk reductions: an output stored in blocks of rows
    (`Tensor.row_blocks`) -- or None.  Its cells are written one at a time,
    each through `multi_element._address`, which addresses the blocks; the
    lanes forms write a tile of a column's rows as one access, a bulk
    reduction adds a span of a column, and the tile writes its D by its own
    epilogue -- each of them across the end of a block."""
    return next((why for why in map(_blocks_refusal, section.outputs)
                 if why is not None), None)


def _blocks_refusal(tensor) -> Optional[str]:
    """`blocked_output`'s reason for one output, or None."""
    if getattr(tensor, 'row_blocks', None) is None:
        return None
    return (f'{tensor.alias} is stored in blocks of rows, written a cell '
            f'at a time')


def copy_refusal(section: GroupSection, cones: 'Cones',
                 fewer: bool = False) -> Optional[str]:
    """Why the lanes forms do not take a scaled copy into an intermediate
    of `section`, or a value one adds onto, or None.  A lane computes a
    value at the output's column it holds (`Cones`): a copy is of the
    output's columns -- where the form takes `fewer`, as the slot form does
    (`_SlotTrip.narrowed`), one into an intermediate may be of the first of
    them -- and of the element's own operand or a value a lane holds whole,
    an operator step's, another copy's, not of a mixing step's, whose
    entries a lane computes a row at a time where a product reads them; nor
    does a step add onto a mixing step's (`Cones.prior`)."""
    for step in section.steps:
        prior = cones.prior(step)
        if prior is not None and prior.kind is Kind.MIXING:
            return (f'{step.dest.alias} adds onto what a mixing product '
                    f'wrote of it, which a lane computes a row at a time')
    for p in section.products:
        if p.kind is not Kind.SCALE:
            continue
        few = (fewer and p.dest.tensor.is_tmp and p.cols[0] == cones.cols[0]
               and p.cols[1] <= cones.cols[1])
        if p.cols != cones.cols and not few:
            return (f'{p.dest.tensor.alias} copies columns {p.cols} of '
                    f'{p.first.tensor.alias}, not the output\'s '
                    f'{cones.cols}')
        source = cones.source(p)
        if source is not None and source.kind is Kind.MIXING:
            return (f'{p.dest.tensor.alias} copies {p.first.tensor.alias}, '
                    f'which a mixing product computes a row at a time')
    return None


def lanes_only(section: GroupSection) -> Optional[str]:
    """Why `section` takes the lanes forms alone -- the lanes form and its
    slot form, which compute every value of a column where it is read
    (`Cones`) and walk the operators' nonzeros -- and neither the warp form
    nor the tilings nor the high-order tile, or None: a scaled copy into an
    intermediate, which those stage in shared memory where no step of
    theirs writes it (the nodal branch's corrector, its jump of a face's
    two traces); an operator stored sparse, which they read as a box (the
    reflection that brings the neighbour's trace into the cell's
    parametrisation of the face, stored by its entries)."""
    for p in section.products:
        if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:
            return (f'{p.dest.tensor.alias} (+)= {p.first.tensor.alias}, a '
                    f'scaled copy into an intermediate, is the lanes forms\' '
                    f'alone')
        if p.kind is Kind.OPERATOR and not p.first.tensor.is_dense():
            return (f'{p.first.tensor.alias}, an operator stored sparse, is '
                    f'the lanes forms\' alone: they walk its nonzeros, the '
                    f'warp form and the tilings read an operator as a box')
    return None


def lanes_plan(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan for `section` (`Lanes`), or None and why not:
    a chained section's a phase at a time (`_chained_plan`), any other's
    whole (`_lanes_plan`) -- not of an output in blocks of rows
    (`blocked_output`)."""
    blocked = blocked_output(section)
    if blocked is not None:
        return None, blocked
    if section.chained:
        return _chained_plan(section, context)
    return _lanes_plan(section, context)


def phase_refusal(section: GroupSection, phase: 'Phase') -> Optional[str]:
    """Why a phase of a chained section does not run alone (`GroupSection.
    phases`), or None: it reads an intermediate another phase computes,
    which no memory holds between them.  The Bernstein basis' derivative
    adds its time integral and its volume up by Horner's rule, the two sums'
    steps one after the other: phased where `_steps` closed them, the
    volume's ran with the time integral's phase, ahead of its own output's
    -- by data flow (`_feeding`) each waits for its own; a guard now."""
    sub = section.phase_section(phase)
    cones = Cones(sub)
    for step in sub.steps:
        for p in step.products:
            tensor = cones.operand(p).tensor
            if tensor.is_tmp and cones.source(p) is None:
                return (f'{tensor.alias}, an intermediate it reads, is '
                        f'computed in another phase')
    return None


def _chained_plan(section: GroupSection,
                  context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of a chained section: every phase's own
    (`_lanes_plan`), each in one warp -- one class of all the output's
    columns, one range of its rows -- so that a column of a phase reads what
    the same lane wrote in the phases before, with no barrier between.  A
    phase that holds no warp's share alone the form does not take yet, nor
    one that reads another's intermediate (`phase_refusal`), nor a section
    with an order nothing stores (`unstored`)."""
    lost = next((s.dest for s in section.steps if unstored(s.dest)), None)
    if lost is not None:
        return None, (f'{lost.alias}, an order of the chain, is stored '
                      f'nowhere, and the lanes form reads the orders before '
                      f'from memory')
    plans: List[Optional[Lanes]] = []
    for phase in section.phases():
        if not phase.main:
            plans.append(None)
            continue
        why = phase_refusal(section, phase)
        if why is not None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plan, why = _lanes_plan(section.phase_section(phase), context,
                                one_warp=True)
        if plan is None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plans.append(plan)
    taken = [p for p in plans if p is not None]
    if not taken:
        return None, 'a chained section of copies alone'
    return Lanes(1, taken[0].ranges, max(p.registers for p in taken), 1,
                 tuple(plans)), ''


def _lanes_plan(section: GroupSection, context,
                one_warp: bool = False) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of a section of one output (`Lanes`), or
    None and why not; where `one_warp`, in one class and one range or none.

    It takes a section with one output, the last step's destination, which
    no other step reads; whose mixing products mix the element's own
    operands and not an intermediate -- which a lane would have to hold
    whole, every column of it -- and whose operators carry numbers, their
    pattern, at most `Options.inline_constants` nonzeros each where those
    are literals (`lane_literals`) and the target caps them
    (`lane_literal_cap`).  An intermediate
    written again is another value each time (`Cones`), and the steps
    into the output -- a merged run's, one a member -- add into one column
    of registers in turn.  A scaled copy into an intermediate is a value a
    lane computes at its column (`copy_refusal`).  The output is cut into
    as few row ranges as
    keep the estimate of a lane's registers within the target's budget
    (`lane_registers`), where their work adds up to the least
    (`Cones.ranges`), and has as many column classes as `LANE_CLASSES`
    allows within `LANE_WARPS` a block."""
    if len(section.outputs) != 1:
        return None, (f'the lanes form writes one output, not '
                      f'{len(section.outputs)}')
    for step in section.steps:
        for p in step.products:
            if p.kind is Kind.MIXING:
                if p.first.tensor.is_tmp:
                    return None, (f'a mixing product of {p.first.tensor.alias}'
                                  f', which a lane would hold whole')
                continue
            if p.kind is Kind.SCALE:
                continue
            tensor = p.first.tensor
            if not tensor.has_values():
                return None, (f'{tensor.alias} carries no numbers, whose '
                              f'nonzeros the lanes form would walk')
    cones = Cones(section)
    copied = copy_refusal(section, cones)
    if copied is not None:
        return None, copied
    most = lane_literal_cap(context)
    for step in section.steps:
        for p in step.products:
            if (p.kind is not Kind.OPERATOR or not lane_literals(context)
                    or most is None):
                continue
            tensor = p.first.tensor
            count = sum(len(v) for v in cones.nonzeros[id(p)].values())
            if count > most:
                return None, (f'{tensor.alias} has {count} nonzeros, more '
                              f'than the {most} literals an operator may '
                              f'take (`inline_constants`)')
    size = 2 if section.dtype is Datatype.F64 else 1
    # A lane reads its operands' rows 16 bytes at a time
    # (`compute.multi_element._LaneTrip.own`).
    tile = max(1, 16 // section.dtype.size())
    lo, hi = cones.rows
    width = cones.cols[1] - cones.cols[0]
    classes = max(1, min(LANE_CLASSES, width))
    budget = lane_registers(context, lane_elements(context))
    if one_warp:
        classes = 1
    # The most columns a pass takes first, each at as few row ranges as
    # hold it; a pass of several only where they divide the class's
    # columns and every class has as many.
    for columns in range(1 if one_warp else lane_columns(context), 0, -1):
        for count in range(1, 2 if one_warp else
                           min(LANE_RANGES, hi - lo) + 1):
            kinds = max(1, min(classes, LANE_WARPS // count))
            trips = -(-width // kinds)
            if columns > 1 and (trips % columns or width % kinds):
                continue
            ranges = cones.ranges(count, budget // size, tile, columns)
            if ranges is not None:
                live = max(cones.live(range(*r), tile, columns)
                           for r in ranges) * size
                return Lanes(kinds, ranges, live, columns), ''
    count = 1 if one_warp else min(LANE_RANGES, hi - lo)
    live = max(cones.live(range(*r), tile) for r in cones.ranges(
        count, None, tile)) * size
    return None, (f'a lane would hold {live} registers at {count} row '
                  f'ranges, more than the {budget} the lanes form takes '
                  f'here')


# -- the slot form ----------------------------------------------------------- #

#: The targets the slot form (`Options.multi_element_fma` `slots`) is written
#: for, whose shuffle takes its source lane a lane (the `shfl` relayout of
#: `pir.engines`, `tensorforge::gather`): CUDA on NVIDIA (`SHFL.IDX`) and
#: HIP on AMD (`ds_bpermute`, over the whole wave on CDNA's 64 lanes and in
#: a wave of 32).  The lead wraps over the target's wave (`slot_width`).
SLOT_TARGETS = (('cuda', 'nvidia'), ('hip', 'amd'))

#: The most output rows the slot form takes by vendor, where
#: `Options.slot_rows` leaves it to the rule (`slot_rows`): on AMD o6's 56,
#: until a measurement says more.  Its code is a column's walk over every
#: nonzero of the operators, each FMA a dword of literal: SeisSol's o6
#: volume in F32 compiles to 24.3 kB for gfx90a, whose instruction cache is
#: 32 kB a pair of CUs, where o8's operators have 4.7 times the nonzeros
#: (8112 against 1708) -- past the cache of every AMD part, and unmeasured.
#: Elsewhere none.
SLOT_ROWS: Dict[str, int] = {'amd': 56}

#: The warps of a block of the slot form, each a group of its own elements:
#: the lanes prototype's four, 128 threads a block -- three blocks an SM
#: capped it at 168 registers
#: (`Options.min_blocks_per_sm`), 11-12 % faster at o6 F32 on GH200.
SLOT_WARPS = 4

#: The same by architecture, by prefix, where another count is the faster one.
#: GB200 takes a warp a block: over 267 kernels the form then takes 0.88, 0.90,
#: 0.90, 0.97, 0.98 and 0.99 of the time of four warps a block at 512, 1024,
#: 2048, 4096, 8192 and more elements (Horizon 157282); two warps lie between
#: them, eight take longer than four (157271).  An SM holds as many warps
#: either way.  A small launch's spread over the SMs one at a time -- 2048
#: elastic elements in blocks of twelve are one block for most of the 152 SMs
#: and two for some of them, whose elements the launch waits for -- and at a
#: large one the warps of a block no longer run in step.  So does GH200: over
#: 164 kernels 0.72, 0.79, 0.87, 0.99 and 1.00 of four warps' time at 512,
#: 1024, 2048, 4096 and more elements, two warps between them (Vista 1270699).
SLOT_WARPS_ARCH: Dict[str, int] = {'sm_100': 1, 'sm_90': 1}

#: Up to how many 32-bit words a lane holds by the plan's estimate
#: (`slot_registers`) a block has `SLOT_WARPS` warps on every architecture.
#: An SM runs 32 blocks at a time (`max_block_per_sm`): of one warp each they
#: take half of its 64 warps, and a body this light, 64 registers at most as
#: ptxas builds it, leaves room for more.  On GB200 the kernels of o2 and the
#: Taylor expansion at o3 took 1.1 to 1.9 times as long in blocks of one warp
#: from 8192 elements on, the heavier ones 0.97 (Horizon 157282); on GH200
#: such bodies 1.1 to 1.2 times as long at 4096 to 16384 elements (Vista
#: 1270699).
SLOT_LIGHT = 32


def slot_warps(context, elements: int, registers: int) -> int:
    """The warps of a block of the slot form on the context's target
    (`SLOT_WARPS_ARCH`, else `SLOT_WARPS`, and that where a lane holds no
    more than `SLOT_LIGHT` words, `registers` the plan's estimate), each of
    `elements` elements: two at least where that is one -- more columns than
    half the warp's lanes -- as a block's group is of several.  One on every
    architecture where whole lines are asked for (`Options.slot_lines` `on`):
    they are of a block that is a warp (`slot_areas`)."""
    model = str(context.target.hw.model)
    asked = (context.target.backend == 'cuda'
             and context.get_user_options().slot_lines == 'on')
    warps = next((count for arch, count in SLOT_WARPS_ARCH.items()
                  if model.startswith(arch)), 1 if asked else SLOT_WARPS)
    if registers <= SLOT_LIGHT:
        warps = SLOT_WARPS
    return max(warps, 2) if elements == 1 else warps


@dataclass(frozen=True)
class SlotMapping:
    """The slot form's lead (`Options.multi_element_fma` `slots`; the
    integration plan's step 5): a warp's `elements` elements and their
    `quantities` columns as one index over (element, quantity) items,
    wrapped over the warp's `width` lanes -- `lane = i mod width`, `slot =
    i div width` -- each slot of a lane a column of its element's operands.

    `items` says where each item is held: `(lane, slot, element,
    quantity)`.  Two families (the lanes prototypes', `split_mapping`,
    `wrapped_mapping`):

    * split, `lanes` lanes an element: an element on consecutive lanes,
      quantity `q` on lane `q mod lanes` of them at slot `q div lanes` --
      the order `(q div lanes, e, q mod lanes)`, the inner two padded to the
      warp.  As many lanes as quantities is one slot a lane, element-outer
      and unpadded: L9 for SeisSol's nine, three elements a warp, 27 of 32
      lanes.  One lane is a lane an element, its columns in its slots.
    * wrapped, `lanes` 0: `i = Qp e + q` (element-outer) or `i = E q + e`
      (element-fastest) over the quantities padded to `Qp`, wrapped -- seven
      elements fill 63 of 64 slots of two a lane.

    Pad or wrap is a family and its numbers (integration plan, part D 5);
    the fill rule takes one slot a lane on NVIDIA (`slots_plan`)."""

    name: str
    width: int
    elements: int
    quantities: int
    slots: int
    lanes: int
    items: Tuple[Tuple[int, int, int, int], ...]

    def item(self, lane: int, slot: int) -> Optional[Tuple[int, int]]:
        """The `(element, quantity)` at `slot` of `lane`, None where the slot
        holds none."""
        for at, s, element, quantity in self.items:
            if at == lane and s == slot:
                return element, quantity
        return None

    def place(self, element: int, quantity: int) -> Tuple[int, int]:
        """The `(lane, slot)` holding the item."""
        for lane, slot, e, q in self.items:
            if e == element and q == quantity:
                return lane, slot
        raise KeyError((element, quantity))

    @property
    def busy(self) -> int:
        """The lanes holding an item."""
        return len({lane for lane, _, _, _ in self.items})

    def one_element(self) -> bool:
        """Whether every lane's slots hold one element's columns: what a lane
        then binds as its element (`Trip.LANE_GROUP`)."""
        seen: Dict[int, int] = {}
        return all(seen.setdefault(lane, e) == e
                   for lane, _, e, _ in self.items)


def slot_width(context) -> int:
    """The lanes the slot form's lead wraps over on the context's target:
    its warp or wave (`lane_elements`) -- 32 on CUDA, 64 on CDNA, 32 on RDNA
    and gfx125x."""
    return lane_elements(context)


def slot_rows(context) -> Optional[int]:
    """The most output rows the slot form takes on the context's target,
    None for no bound (`Options.slot_rows`, `SLOT_ROWS`)."""
    asked = context.get_user_options().slot_rows
    if asked != 'auto':
        return int(asked) or None
    return SLOT_ROWS.get(getattr(context.target.hw, 'vendor', None))


def split_mapping(lanes: int, quantities: int, width: int) -> SlotMapping:
    """An element on `lanes` consecutive lanes, `width // lanes` elements a
    warp (`SlotMapping`, split)."""
    elements = width // lanes
    items = tuple(sorted((lanes * e + q % lanes, q // lanes, e, q)
                         for e in range(elements) for q in range(quantities)))
    return SlotMapping(f'L{lanes}', width, elements, quantities,
                       -(-quantities // lanes), lanes, items)


def wrapped_mapping(elements: int, quantities: int, width: int,
                    order: str = 'element-outer',
                    padded: Optional[int] = None) -> SlotMapping:
    """`elements` elements' items flattened element-outer or element-fastest
    over the quantities padded to `padded`, wrapped (`SlotMapping`,
    wrapped)."""
    padded = padded or quantities
    items = []
    for e in range(elements):
        for q in range(quantities):
            i = (padded * e + q if order == 'element-outer'
                 else elements * q + e)
            items.append((i % width, i // width, e, q))
    count = (elements * padded if order == 'element-outer'
             else elements * quantities)
    tag = 'eo' if order == 'element-outer' else 'ef'
    return SlotMapping(f'E{elements}{tag}', width, elements, quantities,
                       -(-count // width), 0, tuple(sorted(items)))


@dataclass(frozen=True)
class Exchange:
    """The slot form's mixing as a cross-lane exchange, planned at
    generation (`plan_exchange`): the shuffles a row of a mixed operand,
    each moving one register a lane -- lane `l` reads lane `sources[k][l]`
    -- and what each lane receives by it, `received[k][l]`, a quantity of
    its element, or -1 where nothing: the lane reads itself, and its term's
    coefficient is zero (`slot_terms`).  `kinds[k]` the pattern: `xor`
    where every receiving lane reads at one distance in bits, `segment`
    where each reads the same lane of its aligned run of a power of two,
    `lanes` where the sources are a lane's own, a table's (the prototype's
    registers of source lanes).  `bound` is the fewest shuffles a row: the
    most quantities a lane needs from others.  `broadcast`: shuffle k brings
    quantity k to every lane of its element, its own included -- from the
    element's first lane plus k, a lane's term k its column's entry k
    (`plan_exchange`, `BROADCASTS`)."""

    sources: Tuple[Tuple[int, ...], ...]
    received: Tuple[Tuple[int, ...], ...]
    kinds: Tuple[str, ...]
    bound: int
    broadcast: bool = False

    @property
    def count(self) -> int:
        return len(self.sources)

    def full(self, shuffle: int, mapping: SlotMapping) -> bool:
        """Whether every lane that holds an item receives by the shuffle."""
        return all(self.received[shuffle][lane] >= 0
                   for lane, _, _, _ in mapping.items)


def _shuffle_kind(width: int, sources: Sequence[int],
                  received: Sequence[int]) -> str:
    """A shuffle's pattern (`Exchange.kinds`)."""
    lanes = [lane for lane in range(width) if received[lane] >= 0]
    if len({sources[lane] ^ lane for lane in lanes}) == 1:
        return 'xor'
    run = 2
    while run < width:
        if (len({sources[lane] % run for lane in lanes}) == 1
                and all(sources[lane] // run == lane // run
                        for lane in lanes)):
            return 'segment'
        run *= 2
    return 'lanes'


#: Whether `plan_exchange` plans a dense exchange as broadcasts: where every
#: lane needs every other quantity of its element -- a dense small operand,
#: the star as the bench's captures store it, an anisotropic material's --
#: shuffle k brings quantity k to every lane of the element, its own
#: included, from the element's first lane plus k.  One shuffle a row more
#: than the needs take (nine against eight), and in return a lane's
#: coefficient of term k is its column's entry k, at an offset of the
#: column's own that is the same in every lane: an immediate of the load,
#: where the needs' rotation put it at an offset of the lane's and every
#: coefficient read took a 64-bit address add.  The L9 volume compiled for
#: sm_90a with nvcc 13.4, instructions a trip of three elements, needs
#: against broadcasts (the lanes prototype's L9 in brackets): o4 F32 864 /
#: 736 (712), o4 F64 1072 / 960 (936), o6 F32 3296 / 3200 (3176), o6 F64
#: 5184 / 5136 (5112) -- the integer ones at o4 F32 from 182 to 66, ten
#: SHFL more -- and o6 F64's spill from 148 to 104 B; the form is issue
#: bound at two to three warps a scheduler.  Where lanes need fewer --
#: SeisSol's sparse star, two or three of the eight -- the needs take
#: three shuffles against nine, and the needs it is.
BROADCASTS = True


def _tables_apart(needs: Dict[int, Set[int]], count: int,
                  apart: Sequence[Dict[int, Set[int]]]
                  ) -> Dict[int, Dict[int, int]]:
    """By lane, the shuffle of `count` that brings each quantity it needs,
    where the products mix operands of their own (`apart`, each one's needs):
    an operand is shuffled by every one that brings some lane a quantity of
    it, so that those of one operand are to share theirs.  Operand by
    operand, the lanes that have the fewest shuffles left first, each into
    one its operand has already where the lane has that one free."""
    taken: Dict[int, Dict[int, int]] = {lane: {} for lane in needs}
    for mine in apart:
        used: Set[int] = {taken[lane][x] for lane, xs in mine.items()
                          for x in xs if x in taken[lane]}
        for lane in sorted(mine, key=lambda lane: (
                -len(taken[lane]) - len(mine[lane]), lane)):
            for x in sorted(mine[lane]):
                if x in taken[lane]:
                    continue
                free = [k for k in range(count)
                        if k not in taken[lane].values()]
                k = next((k for k in free if k in used), free[0])
                taken[lane][x] = k
                used.add(k)
    return taken


def plan_exchange(mapping: SlotMapping, needs: Dict[int, Set[int]],
                  depth: Optional[int] = None,
                  apart: Sequence[Dict[int, Set[int]]] = ()) -> Exchange:
    """The shuffles that bring every lane the quantities of its element it
    needs from other lanes (`needs`, by lane), one slot a lane: as many as
    the most a lane needs -- a provider hands its one register to whoever
    reads it, so no two readers contend -- each lane taking its needs in
    the order after its own quantity (`(x - q) mod Q`); or, where every
    lane needs every other quantity, broadcasts (`BROADCASTS`) -- every other
    one of the first `depth`, where the operands mixed have no more columns
    than those.  Several
    slots a lane would want a provider's select where its readers take
    different slots of it: not built."""
    if mapping.slots != 1:
        raise ValueError(f'an exchange of {mapping.slots} slots a lane')
    width, quantities = mapping.width, mapping.quantities
    depth = quantities if depth is None else depth
    if BROADCASTS and quantities > 1 and all(
            len(needs.get(lane, ())) == depth - (quantity < depth)
            for lane, _, _, quantity in mapping.items):
        return _broadcasts(mapping, depth)
    count = max((len(n) for n in needs.values()), default=0)
    sources = [list(range(width)) for _ in range(count)]
    received = [[-1] * width for _ in range(count)]
    tables = {lane: {x: k for k, x in enumerate(sorted(
        needs.get(lane, ()), key=lambda x: ((x - quantity) % quantities, x)))}
        for lane, _, _, quantity in mapping.items}

    def shuffles(tables):
        return sum(len({tables[lane][x] for lane, xs in mine.items()
                        for x in xs}) for mine in apart)

    if len(apart) > 1:
        other = _tables_apart(needs, count, apart)
        if shuffles(other) < shuffles(tables):
            tables = other
    for lane, _, element, _ in mapping.items:
        for x, k in tables[lane].items():
            sources[k][lane] = mapping.place(element, x)[0]
            received[k][lane] = x
    kinds = tuple(_shuffle_kind(width, s, r)
                  for s, r in zip(sources, received))
    return Exchange(tuple(tuple(s) for s in sources),
                    tuple(tuple(r) for r in received), kinds, count)


def _broadcasts(mapping: SlotMapping, depth: int) -> Exchange:
    """The exchange as broadcasts (`BROADCASTS`): shuffle k brings quantity k,
    of the first `depth`, to every lane of its element -- the lane holding it
    reads itself."""
    width, quantities = mapping.width, mapping.quantities
    sources = [list(range(width)) for _ in range(depth)]
    received = [[-1] * width for _ in range(depth)]
    for lane, _, element, _ in mapping.items:
        for k in range(depth):
            sources[k][lane] = mapping.place(element, k)[0]
            received[k][lane] = k
    kinds = tuple(_shuffle_kind(width, s, r)
                  for s, r in zip(sources, received))
    return Exchange(tuple(tuple(s) for s in sources),
                    tuple(tuple(r) for r in received), kinds,
                    quantities - 1, broadcast=True)


def _possible(tensor, row: int, col: int) -> bool:
    """Whether cell `(row, col)` of an element's small operand may be
    nonzero: inside its box, and stored where it is stored sparse
    (SeisSol's GPU layout keeps 24 of a star's 81 cells)."""
    lower = [int(x) for x in tensor.bbox.lower()]
    upper = [int(x) for x in tensor.bbox.upper()]
    if not (lower[0] <= row < upper[0] and lower[1] <= col < upper[1]):
        return False
    return tensor.is_dense() or bool(tensor.spp.is_nz((row, col)))


def slot_needs(section: GroupSection, mapping: SlotMapping, first: int,
               operand=None) -> Dict[int, Set[int]]:
    """By lane, the quantities its output column's mixing products read
    from other lanes: each contraction index whose cell of the small
    operand may be nonzero at the lane's column, `first` the output's first
    column -- every one for a dense star, two or three for SeisSol's
    sparse one.  `operand`: of the products alone that mix this tensor."""
    needs: Dict[int, Set[int]] = {}
    for lane, _, _, quantity in mapping.items:
        mine = needs.setdefault(lane, set())
        col = first + quantity
        for step in section.steps:
            for p in step.products:
                if p.kind is not Kind.MIXING or not (
                        p.cols[0] <= col < p.cols[1]):
                    continue
                if operand is not None and p.first.tensor is not operand:
                    continue
                for k in range(*p.depth):
                    if k != col and _possible(p.second.tensor, k, col):
                        mine.add(k - first)
    return needs


def slot_terms(plan: 'Lanes', product: Product, first: int) -> List[int]:
    """The terms a mixing product sums at a lane in the slot form, in its
    order: -1, the lane's own column, where some lane's coefficient for it
    may be nonzero and the exchange is no broadcast; then each shuffle that
    brings some lane a quantity whose coefficient may be (`Exchange`)."""
    mapping, exchange = plan.mapping, plan.exchange
    small = product.second.tensor

    def inside(col):
        return product.cols[0] <= col < product.cols[1]

    terms = []
    # Under broadcasts a lane's own column is one of them: no term of its own.
    if not exchange.broadcast and any(
            inside(first + q) and _possible(small, first + q, first + q)
            for _, _, _, q in mapping.items):
        terms.append(-1)
    for k in range(exchange.count):
        if any(exchange.received[k][lane] >= 0 and inside(first + q)
               and _possible(small, first + exchange.received[k][lane],
                             first + q)
               for lane, _, _, q in mapping.items):
            terms.append(k)
    return terms


def slot_shuffles(section: GroupSection, plan: 'Lanes') -> int:
    """The shuffles a trip of the slot form makes: at each row a mixing
    product reads of its operand one for every other column it takes
    (`slot_terms`), once for all the products that a walk over the rows
    computes together -- a volume's three stars, two fluxes of one projected
    face."""
    cones = Cones(section)
    first, need = cones.cols[0], cones.need(range(*cones.rows))
    shuffles = set()

    def mixes(step, rows, walk):
        for p in step.products:
            mixed = id(walk), id(p.first.tensor)
            brought = [t for t in slot_terms(plan, p, first) if t >= 0]
            shuffles.update((*mixed, k, t) for k in rows for t in brought)

    for step in section.steps:
        rows = need.get(id(step), ())
        if step.kind is Kind.MIXING and not step.dest.is_tmp:
            mixes(step, rows, step)
        for p in step.products:
            source = cones.source(p)
            if (p.kind is not Kind.OPERATOR or source is None
                    or source.kind is not Kind.MIXING):
                continue
            mixes(source, {k for i in rows if p.rows[0] <= i < p.rows[1]
                           for k, _ in cones.nonzeros[id(p)].get(i, ())},
                  step)
    return len(shuffles)


def slot_registers(section: GroupSection, plan: 'Lanes',
                   part: int = 0) -> int:
    """The plan's estimate of what a lane of the slot form holds, in 32-bit
    words: its output column's rows, the mixing products' coefficients, a
    row's shuffled values and own tile, the column it holds of an
    intermediate it mixes (`Cones.mixed_rows`: the corrector's jump of a
    face, 21 rows at o6), a source lane a shuffle, and a few
    temporaries -- not a value it keeps for several products
    (`multi_element._LaneTrip.kept`).  Where it computes the intermediates
    `part` rows at a time (`slot_part`), those rows of them, and the column
    of the element's they are formed from."""
    cones = Cones(section)
    first = cones.cols[0]
    size = 2 if section.dtype is Datatype.F64 else 1
    coefficients = sum(len(slot_terms(plan, p, first))
                       for step in section.steps for p in step.products
                       if p.kind is Kind.MIXING)
    tile = max(1, 16 // section.dtype.size())
    rows = cones.rows[1] - cones.rows[0]
    held = rows + coefficients + plan.exchange.count + tile
    if part:
        lo, hi = cones.rows
        held += max(cones.mixed_rows(cones.need(range(i, min(i + part, hi))))
                    for i in range(lo, hi, part))
        held += sum(map(len, _rows_read(section, cones,
                                        range(lo, hi)).values()))
    else:
        held += cones.mixed_rows()
    return held * size + plan.exchange.count + 8


def slots_plan(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan for `section` (`Lanes` with a `mapping`), or
    None and why not.

    The lanes form's walk, its lanes laid out by the plan's lead: a lane
    holds one column of its element -- the output's, and the same quantity
    of the operands its products mix -- and a mixing product's other
    columns come by shuffles, planned here (`plan_exchange`) from the small
    operands' cells that may be nonzero (`slot_needs`).  One slot a lane on
    the target's warp (`slot_width`): as many lanes an element as the output
    has columns, `width // that` elements a warp (`split_mapping`) --
    SeisSol's L9, 27 of 32 lanes on CUDA, on RDNA and on gfx125x, 63 of 64
    on CDNA -- and `slot_warps` warps a block, each its own elements.  An
    output of more rows than the target's bound is refused (`slot_rows`).

    It takes what the lanes form takes: one output, or a chained section
    a phase at a time (`_chained_slots`); mixing products of the element's
    own operands, whose columns are the output's -- and of an intermediate
    a scaled copy computes, whose column each lane holds for the shuffles
    (`Cones.mixed_rows`): the nodal branch's corrector mixes the jump of a
    face's two traces so.  An operand mixed may have fewer columns than the
    output, the first of its (a trace of the characteristics that enter the
    element): the lanes past them hold none, and the shuffles bring every
    lane the columns there are.  Operators that carry their numbers, as
    literals or read from memory (`lane_values`; not the `table`, read a
    warp's width at a time as a lane's element).  Not an output in blocks of
    rows (`blocked_output`)."""
    blocked = blocked_output(section)
    if blocked is not None:
        return None, blocked
    target = context.target
    vendor = getattr(target.hw, 'vendor', None)
    if (target.backend, vendor) not in SLOT_TARGETS:
        return None, (f'the slot form is written for CUDA on NVIDIA and HIP '
                      f'on AMD, whose shuffles take a source lane a lane, '
                      f'not {target.backend} on {vendor}')
    if lane_values(context) == 'table':
        return None, ('the slot form reads no table of numbers a warp\'s '
                      'width at a time (`multi_element_values`)')
    if section.chained:
        return _chained_slots(section, context)
    return _slots_plan(section, context)


def _chained_slots(section: GroupSection,
                   context) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan of a chained section: every phase's own
    (`_slots_plan`), the phases one after another in each warp -- a lane
    reads back the column of the order before as it wrote it, and the
    other columns from the lanes that wrote them, by the phase's shuffles
    -- the copies alone of a phase each lane its columns of.  One lead for
    every phase: their outputs' columns are one quantity axis.  Not a phase
    that reads another's intermediate (`phase_refusal`)."""
    plans: List[Optional[Lanes]] = []
    for phase in section.phases():
        if not phase.main:
            plans.append(None)
            continue
        why = phase_refusal(section, phase)
        if why is not None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plan, why = _slots_plan(section.phase_section(phase), context, True)
        if plan is None:
            return None, (f'the phase into {phase.main[-1].dest.alias}: '
                          f'{why}')
        plans.append(plan)
    taken = [p for p in plans if p is not None]
    if not taken:
        return None, 'a chained section of copies alone'
    if len({p.mapping for p in taken}) > 1:
        return None, ('phases of other columns, which no one lead lays '
                      'out')
    first = taken[0]
    carry = slot_carry(section, plans, context)
    lost = _lost_orders(section, carry)
    if lost and slot_orders(section, plans, carry, context) is None:
        return None, (f'{lost[0].alias}, an order of the chain, is stored '
                      f'nowhere, and neither the registers a lane may hold '
                      f'across the phases (`Options.slot_carry`) nor the '
                      f'warp\'s shared memory take it (`slot_orders`)')
    registers = (max(p.registers for p in taken) if carry is None
                 else carry.registers)
    warps = 1 if lost else slot_warps(context, first.mapping.elements,
                                      registers)
    return Lanes(1, first.ranges, registers, 1, tuple(plans),
                 first.mapping, first.exchange, warps, carry), ''


#: The registers a lane of the slot form may hold in a pass of a chained
#: section, what it carries from others among them, where
#: `Options.slot_carry` is `auto`: by architecture, by prefix, and by the
#: bytes of an element of the tensors.  On GB200, over 30 of SeisSol's
#: predictors of orders 3 to 8, elastic and acoustic, a launch of 65536
#: elements took 0.80 of the time without in F32, where 130 and 250 registers
#: took 0.84 and 0.82, and 0.82 in F64, where 170 and 400 took 0.85 (Horizon
#: 156369).  On GH200 30 of them took 0.79 in F32 and 0.89 in F64, and 0.81
#: and 0.86 over all batches from 256 to 131072 elements, where 250 registers
#: took 0.82 in F32 and 170 took 0.89 in F64 (Vista 1269748).  Where it writes
#: whole lines (`SLOT_LINES`), 40 chained kernels took 0.99 to 1.01 of the time
#: with 200, 215 and 230 registers in both, and 1.08 to 1.28 without (Vista
#: 1274446).  Elsewhere every pass reads the element's memory: not measured.
SLOT_CARRY = {'sm_100': {4: 170, 8: 250}, 'sm_90': {4: 170, 8: 250}}

#: The registers a pass may come to for the orders nothing stores
#: (`unstored`), where `Options.slot_carry` is `auto` and that is more: those
#: that find no room lie in the warp's shared memory (`slot_orders`).  On
#: GH200 29 of SeisSol's predictors and joined kernels of orders 4 to 8, made
#: without stored orders, took 0.99, 1.02 and 1.03 of the time with 170
#: registers at 256, 4096 and 65536 elements, 1.02, 1.08 and 1.10 with 130,
#: and 1.10, 1.24 and 1.26 where registers hold nothing of another pass
#: (Vista 1274454).
SLOT_UNSTORED = 250

#: How many blocks of one warp an SM is to have shared memory for at least
#: where that holds what nothing else does (`slot_orders`).
SLOT_ORDER_BLOCKS = 4

#: The architectures, by prefix, on which the slot form stores a tile it
#: assigns in part by halves and asks L2 for the sectors of its columns ahead
#: (`slot_halves`, `slot_asks`).  On GH200 the predictors in F32 whose columns
#: are held in registers took 1.03 of the time without at 131072 elements, and
#: 0.78 with their stores by halves (Vista 1269748).
SLOT_HALVES = ('sm_100', 'sm_90')

#: The architectures, by prefix, on which a warp of the slot form writes what
#: a section assigns out of shared memory, whole lines at a time
#: (`slot_lines`), where `Options.slot_lines` is `auto`.  On GH200 107 of
#: SeisSol's kernels took 1.09, 0.94, 0.74, 0.68 and 0.67 of the time without
#: at 256, 1024, 4096, 16384 and 65536 elements in the mean, the elastic
#: derivative of order 6 0.44 in F32 and 0.47 in F64 at the last.  With star
#: matrices stored dense that in F64 took 1.11: the compiler spills more for
#: it (Vista 1274166, 1274446).
SLOT_LINES = ('sm_90',)

#: How many blocks of the slot form an SM is to have shared memory for
#: (`slot_areas`): as many of one warp as its registers hold where a lane
#: takes all it can name.
SLOT_AREA_BLOCKS = 8

#: From how many rows on a lane of the slot form reads a column that need not
#: start on an access by those that cover it (`slot_cover`), where
#: `Options.slot_cover` is `auto`: by architecture, by prefix, and by the
#: bytes of an element of the tensors.  The nodal corrector's traces, the time
#: over that of a number an access at 4096 and 65536 elements on GB200
#: (Horizon 157147), elastic and acoustic: o6 0.84-0.94 and 0.85-0.88 in F32,
#: 0.96-1.01 and 0.95-0.98 in F64; o5 0.95-1.02 and 0.93-0.96 in F32,
#: 0.96-1.02 and 1.00-1.07 in F64; o4 in F32 0.93-0.98 and 1.01-1.06, o3
#: 0.95-1.10 and 1.06-1.13: a column of few rows costs few reads, and what
#: moves it a wait more.  On GH200, the mean from 256 to 131072 elements
#: (Vista 1272037): o6 0.96 to 0.99 in both types, o5 1.04 to 1.06 in F32 and
#: 0.98 to 1.02 in F64, and shorter columns up to 1.19.
SLOT_COVER = {'sm_100': {4: 15, 8: 21}, 'sm_90': {4: 21, 8: 21}}

#: The bytes an L2 cache fills and evicts as one (`slot_asks`).
SECTOR = 32


def _architecture(context) -> str:
    return str(getattr(context.target.hw, 'model', ''))


def slot_budget(context, alone: bool = False) -> int:
    """The registers a lane may hold in a pass with what it carries from
    others (`Options.slot_carry`), in 32-bit words by the plan's estimate; 0
    where it carries nothing.  `alone`: with what nothing stores
    (`unstored`)."""
    asked = context.get_user_options().slot_carry
    if asked == 'auto':
        most = next((most.get(context.fp_type.size(), 0)
                     for arch, most in SLOT_CARRY.items()
                     if _architecture(context).startswith(arch)), 0)
        return max(most, SLOT_UNSTORED) if alone and most else most
    return 0 if asked == 'off' else asked


def slot_halves(context) -> bool:
    """Whether a tile the slot form assigns in part is stored by halves, an
    access each, and what is left of it -- most often a column's padding --
    stays as it is in memory, where else it is read first for one access to
    write the tile whole.  The read is a wait in every phase of a chained
    section, and a store into a line of 128 bytes that a load is under way
    from waits for the load: on GB200 61 ps a lane where the store went out at
    once and 37 where the lane waited first (Horizon 156307).  The sectors
    come by `slot_asks` instead."""
    return _architecture(context).startswith(SLOT_HALVES)


def slot_lines(context) -> bool:
    """Whether a warp of the slot form writes what a section assigns out of
    shared memory (`Options.slot_lines`, `slot_areas`): under CUDA, whose
    shuffles hand the lanes the pointers of the warp's other elements."""
    asked = context.get_user_options().slot_lines
    if context.target.backend != 'cuda':
        return False
    return (_architecture(context).startswith(SLOT_LINES) if asked == 'auto'
            else asked == 'on')


def slot_cover(context) -> int:
    """From how many rows on a lane of the slot form reads a column that need
    not start on an access by those that cover it (`Options.slot_cover`); 0
    where it reads every such column a number at a time.  21 numbers in F32
    are six reads for 21 and 43 selects, one or two a number."""
    asked = context.get_user_options().slot_cover
    if asked == 'auto':
        return next((least.get(context.fp_type.size(), 0)
                     for arch, least in SLOT_COVER.items()
                     if _architecture(context).startswith(arch)), 0)
    return 0 if asked == 'off' else asked


class SlotAsk(NamedTuple):
    """What each lane of the slot form asks L2 for at the head of a trip: the
    sector that holds `row` of its column of `tensor`, `first` the column of
    the lanes of quantity zero."""

    tensor: object
    first: int
    row: int


def _slot_fresh(passes: Sequence['SlotPass']
                ) -> Dict[int, Tuple[int, Set[int]]]:
    """The tensors the `passes` of a trip assign and have not read, by `id`:
    the column of the first lane and the rows assigned."""
    seen: Set[int] = set()
    fresh: Dict[int, Tuple[int, Set[int]]] = {}
    for each in passes:
        seen.update(each.reads, each.adds)
        for t, rows in each.assigns.items():
            if t not in seen:
                fresh[t] = each.first, set()
            if t in fresh:
                fresh[t][1].update(rows)
            seen.add(t)
    return fresh


def slot_asks(section: GroupSection, plans: Sequence[Optional[Lanes]],
              context, align, areas: Sequence['SlotArea'] = ()
              ) -> List[SlotAsk]:
    """The sectors L2 is asked for at the head of a trip of the slot form:
    those that a lane writes in part of the columns the section assigns and
    has not read -- a column's last one where it ends inside a sector, whose
    rest is padding or the next lane's, written at another time, and its
    first one likewise.  `align(tensor)`: the bytes an element of it starts
    on.  None of the tensors the warp writes in whole lines (`areas`).

    L2 fills a sector written in part from memory before it can write it back
    or answer a read of it; asked for ahead of the first store, it is whole by
    then, and nothing waits for it.  Columns of 48 to 224 bytes with their
    last 8 left out, written into memory no cache held, took 0.50 to 0.75 of
    the time on GB200 at 65,536 elements and 0.80 to 0.88 at 4,096 (Horizon
    156307)."""
    if not slot_halves(context):
        return []
    size = section.dtype.size()
    tensors = {id(step.dest): step.dest for step in section.steps}
    columns = next(plan.mapping.lanes for plan in plans if plan is not None)
    whole = {id(area.tensor) for area in areas}
    asks = []
    for t, (first, rows) in _slot_fresh(slot_passes(section, plans)).items():
        tensor = tensors[t]
        if (tensor.is_tmp or unstored(tensor) or not tensor.is_dense()
                or t in whole):
            continue
        lower = [int(x) for x in tensor.bbox.lower()]
        stride = int(tensor.bbox.sizes()[0]) * size
        low = (min(rows) - lower[0]) * size
        high = (max(rows) + 1 - lower[0]) * size
        if stride == high - low and stride <= 16:
            # A tile a column: one store writes the sector for two lanes.
            continue
        starts = [(first + c - lower[1]) * stride for c in range(columns)]
        known = align(tensor) >= SECTOR
        ends = {(s + high) % SECTOR for s in starts}
        if not known or ends != {0}:
            asks.append(SlotAsk(tensor, first, max(rows)))
        if any((s + low) % SECTOR and
               (n == 0 or (s + low) // SECTOR
                != (starts[n - 1] + high - 1) // SECTOR)
               for n, s in enumerate(starts)):
            asks.append(SlotAsk(tensor, first, min(rows)))
    return asks


class SlotArea(NamedTuple):
    """An output a warp of the slot form holds in shared memory until its
    passes are done with it, and writes from there (`slot_areas`): the lanes'
    columns one behind the other, as they lie in the elements' memory.  Or an
    order of a chain that nothing stores, for as long as passes read it
    (`slot_orders`)."""

    tensor: object
    #: The column of the lanes of quantity zero.
    first: int
    #: The rows of a column the pass that assigns it writes: the others are
    #: zero until a pass adds to them.
    rows: FrozenSet[int]
    #: The pass behind which it is written out (`slot_passes`), -1 for none.
    last: int
    #: The rows of a column in memory.
    height: int
    #: The numbers a lane writes in one store.
    width: int
    #: What the warp's shared memory holds ahead of it and what it takes
    #: there, in numbers.
    place: int = 0
    room: int = 0

    @property
    def pitch(self) -> int:
        """The numbers from one lane's column to the next in shared memory:
        those of an odd number of stores where a column is whole stores, so
        that eight lanes' stores of one row fall into the banks of eight, and
        not all of the warp's into those of one."""
        stores, rest = divmod(self.height, self.width)
        return self.height if rest else (stores | 1) * self.width

    @property
    def unit(self) -> int:
        """The most numbers of its column a lane reaches in one access."""
        unit = self.width
        while self.pitch % unit:
            unit //= 2
        return unit

    def stores(self, columns: int) -> int:
        """The stores an element of so many `columns` takes."""
        return self.height * columns // self.width

    def numbers(self, stores: int) -> int:
        """The shared memory, in numbers, that so many stores read."""
        last = stores - 1
        gap = self.pitch - self.height
        return ((last + 1) * self.width
                + (last * self.width // self.height * gap if gap else 0))


def _lost_orders(section: GroupSection, carry: Optional['Carry']) -> list:
    """The orders nothing stores (`unstored`) of which a pass reads rows that
    no register holds (`Carry.lost`)."""
    orders = {id(step.dest): step.dest for step in section.steps
              if unstored(step.dest)}
    return [order for t, order in orders.items()
            if carry is None or t in carry.lost]


def _placed(found: Sequence[Tuple[SlotArea, int, int]],
            taken: Sequence[Tuple[SlotArea, int, int]], most: int
            ) -> List[Tuple[SlotArea, int, int]]:
    """`taken` and what fits of `found` -- each with the first and the last
    pass that needs it -- in a warp's shared memory: the largest first, each
    at the lowest place clear of those a pass holds with it, none past `most`
    numbers."""
    taken = list(taken)
    for area, begin, end in sorted(found, key=lambda each: -each[0].room):
        at = 0
        for other, start, stop in sorted(taken, key=lambda x: x[0].place):
            if start > end or begin > stop:
                continue
            if at + area.room <= other.place:
                break
            at = max(at, other.place + other.room)
        if at + area.room <= most:
            taken.append((area._replace(place=at), begin, end))
    return taken


def slot_orders(section: GroupSection, plans: Sequence[Optional[Lanes]],
                carry: Optional['Carry'], context
                ) -> Optional[List[Tuple[SlotArea, int, int]]]:
    """The orders of a chain that nothing stores and the registers do not
    take (`_lost_orders`) in the warp's shared memory, a lane's column whole,
    each with the pass that computes it and the last that reads a row there
    which it does not find in registers.  None where they have no place: other
    targets than CUDA, a lane's column another in a later pass, and more than
    leaves an SM room for `SLOT_ORDER_BLOCKS` blocks, which are of one warp
    each."""
    lost = _lost_orders(section, carry)
    if not lost:
        return []
    mapping = next(plan.mapping for plan in plans if plan is not None)
    if context.target.backend != 'cuda' or mapping.elements < 2:
        return None
    size = section.dtype.size()
    width = max(1, 16 // size)
    passes = slot_passes(section, plans)
    found = []
    for tensor in lost:
        t = id(tensor)
        uses = [n for n, each in enumerate(passes)
                if t in each.reads or t in each.adds or t in each.assigns]
        first = passes[uses[0]].first
        if any(passes[n].first != first for n in uses):
            return None
        read = [n for n in uses[1:] if {
            *passes[n].reads.get(t, ()), *passes[n].adds.get(t, ())}
            - (set() if carry is None else carry.found(n, tensor))]
        if not read:
            continue
        area = SlotArea(
            tensor, first, frozenset(passes[uses[0]].assigns[t]), -1,
            -(-int(tensor.bbox.sizes()[0]) // width) * width, width)
        # A lane past the elements' reads one column behind theirs.
        found.append((area._replace(room=area.pitch * min(
            mapping.elements * mapping.lanes + 1, mapping.width)),
            uses[0], max(read)))
    placed = _placed(found, (), context.target.hw.local_mem_size_per_sm
                     // SLOT_ORDER_BLOCKS // size)
    return placed if len(placed) == len(found) else None


def slot_areas(section: GroupSection, lanes: Lanes, context, align
               ) -> List[SlotArea]:
    """What a warp of the slot form holds in shared memory: the orders that
    nothing else does (`slot_orders`), and what it writes out of there
    (`slot_lines`): the outputs its trip assigns and has not read, a lane's
    store of a column into its place there, and behind the last pass that
    writes one of them the elements' columns from their first number to their
    last, the next access a lane.  `align(tensor)`: the bytes an element of it
    starts on.

    A lane's own stores lie in a line each.  L2 fills from memory what a
    store leaves out of the 64 bytes around it before it gives them back, and
    each store of sixteen bytes takes a sector of 32 on its way there: on a
    GH200 SeisSol's predictor at o6 in F32 waited for that way in 54 % of the
    cycles, and memory was read three times as much as its operands are.

    The rows no pass writes are the padding, which the assignment owes zeros
    (`SubTensor.owed_zeros`): not where the tensor is assigned as a slice,
    unless that is all of a column.  Not a column of one store, whose lanes'
    lie side by side as it is; not one whose elements start on less than a
    store, or end inside one; only in blocks of one warp, whose shared memory
    is the warp's; and only what leaves an SM room for `SLOT_AREA_BLOCKS`
    blocks, the largest first, each at the lowest place clear of those a pass
    holds with it.  One is held from the first pass that writes it to the
    last that writes it or reads rows of it no register holds (`Carry`)."""
    plans = lanes.phases or (lanes,)
    orders = slot_orders(section, plans, lanes.carry, context)
    if not slot_lines(context) or lanes.warps != 1:
        return [area for area, _, _ in orders]
    size, columns = section.dtype.size(), lanes.mapping.lanes
    warp, elements = lanes.mapping.width, lanes.mapping.elements
    passes = slot_passes(section, plans)
    tensors = {id(step.dest): step.dest for step in section.steps}
    sliced = {id(p.dest.tensor) for step in section.steps
              for p in step.products if getattr(p.dest, 'sliced', False)}
    found = []
    for t, (first, assigned) in _slot_fresh(passes).items():
        tensor = tensors[t]
        if (tensor.is_tmp or unstored(tensor) or not tensor.is_dense()
                or getattr(tensor, 'row_blocks', None) is not None):
            continue
        writes = [n for n, each in enumerate(passes)
                  if t in each.assigns or t in each.adds]
        reads = [n for n, each in enumerate(passes) if t in each.reads]
        if any(passes[n].first != first for n in writes + reads):
            continue
        uses = writes + [n for n in reads if lanes.carry is None
                         or not passes[n].reads[t] <= lanes.carry.found(
                             n, tensor)]
        lower = [int(x) for x in tensor.bbox.lower()]
        height = int(tensor.bbox.sizes()[0])
        box = set(range(lower[0], lower[0] + height))
        if t in sliced and assigned != box:
            continue
        widths = slot_widths(section, context)
        if assigned == box and height in widths:
            continue
        width = next((n for n in widths if not any(
            each % (n * size) for each in (
                align(tensor), (first - lower[1]) * height * size,
                columns * height * size))), 1)
        if width < 2:
            continue
        rows = frozenset(next(each.assigns[t] for each in passes
                              if t in each.assigns))
        area = SlotArea(tensor, first, rows, max(writes), height, width)
        steps = -(-elements * area.stores(columns) // warp)
        # A lane past the elements' reads one column behind theirs.
        found.append((area._replace(room=max(
            area.numbers(steps * warp),
            area.pitch * min(elements * columns + 1, warp))),
            min(writes), max(uses)))
    taken = _placed(found, orders, context.target.hw.local_mem_size_per_sm
                    // SLOT_AREA_BLOCKS // size)
    return [area for area, _, _ in sorted(taken, key=lambda x: x[1:])]


@dataclass(frozen=True)
class Carry:
    """What a lane of a chained section's slot form holds in registers past
    its passes (`slot_carry`): rows of its column of the element's tensors,
    each a cell `(number, row)`, the number the tensor's in `tensors`.  A
    phase's product steps are one pass and each scaled copy after them is
    one (`slot_passes`)."""

    #: By pass, the cells held into the next.
    keep: Tuple[FrozenSet[Tuple[int, int]], ...]
    #: Those of them the pass that reads them next adds to: what is written
    #: of them waits for it, so that memory is given each once.
    late: Tuple[FrozenSet[Tuple[int, int]], ...]
    #: The most a lane holds in a pass by the plan's estimate, in 32-bit
    #: words.
    registers: int
    tensors: tuple = field(compare=False)
    #: The `id`s of the tensors nothing stores (`unstored`) of which some
    #: rows found no room.
    lost: FrozenSet[int] = field(default=frozenset(), compare=False)

    def found(self, at: int, tensor) -> Set[int]:
        """The rows of a lane's column of `tensor` that pass `at` finds in
        registers."""
        return {i for n, i in (self.keep[at - 1] if at else ())
                if self.tensors[n] is tensor}


class SlotPass(NamedTuple):
    """One pass of a chained section in the slot form: the rows it reads,
    adds to and assigns of its lanes' columns, by the tensor's `id`, the
    column its first lane holds, and what a lane holds for the pass alone,
    in 32-bit words by the plan's estimate -- the rows it reads among it
    where it computes its intermediates a few rows at a time (`whole`,
    `slot_part`)."""

    reads: Dict[int, Set[int]]
    adds: Dict[int, Set[int]]
    assigns: Dict[int, Set[int]]
    first: int
    registers: int
    whole: bool = False


def _rows_read(section: GroupSection, cones: Cones, rows
               ) -> Dict[int, Set[int]]:
    """The rows a lane reads of its own column of each of the element's
    tensors, by the tensor's `id`, for the output's `rows`: a mixing
    product's at the rows it mixes, an operator product's at the contraction
    indices of its nonzeros."""
    need = cones.need(rows)
    reads: Dict[int, Set[int]] = {}
    for step in section.steps:
        for p in step.products:
            tensor = cones.operand(p).tensor
            if tensor.is_tmp or cones.source(p) is not None:
                continue
            here = {i for i in need.get(id(step), ())
                    if p.rows[0] <= i < p.rows[1]}
            if p.kind is Kind.OPERATOR:
                nonzeros = cones.nonzeros[id(p)]
                here = {k for i in here for k, _ in nonzeros.get(i, ())}
            elif p.kind is Kind.SCALE:
                low, high = _range(p.first, 0)
                here = {i for i in here if low <= i < high}
            reads.setdefault(id(tensor), set()).update(here)
    return reads


def slot_passes(section: GroupSection, plans: Sequence[Optional[Lanes]]
                ) -> List[SlotPass]:
    """The passes of a chained section in the slot form, in order
    (`multi_element._slots`): of each phase the steps that compute its
    output, then its scaled copies one by one, which find that output in
    registers."""
    size = 2 if section.dtype is Datatype.F64 else 1
    passes = []
    for phase, plan in zip(section.phases(), plans):
        output, held = None, 0
        if phase.main:
            sub = section.phase_section(phase)
            cones = Cones(sub)
            output, first = cones.outputs[0].dest, cones.cols[0]
            rows = [i for i in range(*plan.ranges[0])
                    if cones.rows[0] <= i < cones.rows[1]]
            written = {id(output): set(cones.written(rows))}
            held = len(rows) * size
            assigns = cones.outputs[0].assigns
            passes.append(SlotPass(
                _rows_read(sub, cones, range(*plan.ranges[0])),
                {} if assigns else written, written if assigns else {},
                first, plan.registers, plan.part > 0))
        else:
            last = phase.scales[-1].dest
            first = min(step.cols[0] for step in phase.scales
                        if step.dest is last)
        for n, step in enumerate(phase.scales):
            reads, adds, assigns = {}, {}, {}
            for p in step.products:
                rows = set(range(*_range(p.first, 0)))
                if p.first.tensor is not output:
                    reads.setdefault(id(p.first.tensor), set()).update(rows)
                into = adds if p.add else assigns
                into.setdefault(id(p.dest.tensor), set()).update(rows)
            # The phase's output stays for the last copy of it.
            later = any(p.first.tensor is output
                        for s in phase.scales[n:] for p in s.products)
            passes.append(SlotPass(reads, adds, assigns, first,
                                   8 + (held if later else 0)))
    return passes


def slot_carry(section: GroupSection, plans: Sequence[Optional[Lanes]],
               context) -> Optional[Carry]:
    """What the lanes of a chained section's slot form hold of one pass for a
    later one (`Options.slot_carry`), or None where each reads the element's
    memory: the rows of a column from the pass that reads or writes them to
    the next that reads them, the shortest ways first, as long as no pass
    comes to more than `slot_budget` registers, its own among them.

    What nothing stores (`unstored`) goes before all others: what finds no
    room of it (`Carry.lost`) a pass reads in shared memory (`slot_orders`).

    Adding to rows of a tile reads those of the others the section has
    touched as well: the tile is then written whole.  Not a tensor the
    passes hold columns of from another first one on: a lane's column of it
    is another in each."""
    budget = slot_budget(context)
    if not budget:
        return None
    size = 2 if section.dtype is Datatype.F64 else 1
    width = slot_widths(section, context)[0]
    passes = slot_passes(section, plans)
    tensors: Dict[int, object] = {}
    for step in section.steps:
        for tensor in (*(p.first.tensor for p in step.products),
                       *(p.second.tensor for p in step.products
                         if p.second is not None), step.dest):
            tensors.setdefault(id(tensor), tensor)
    first: Dict[int, Set[int]] = {}
    for each in passes:
        for t in {*each.reads, *each.adds, *each.assigns}:
            first.setdefault(t, set()).add(each.first)
    held = [t for t in tensors if len(first.get(t, ())) == 1]
    number = {t: n for n, t in enumerate(held)}

    def cells(rows: Dict[int, Set[int]]) -> Set[Tuple[int, int]]:
        return {(number[t], i) for t, mine in rows.items() if t in number
                for i in mine}

    def tile(cell):
        lower = int(tensors[held[cell[0]]].bbox.lower()[0])
        return cell[0], (cell[1] - lower) // width

    # The way of each cell from one pass to the next that reads it, together
    # with those of its tensor that go the same.
    ways: Dict[Tuple[int, int, int], Set[Tuple[int, int]]] = {}
    last: Dict[Tuple[int, int], int] = {}
    tiles: List[Set[tuple]] = []
    for z, each in enumerate(passes):
        adds = cells(each.adds)
        tiles.append({tile(cell) for cell in adds})
        mine = cells(each.reads) | adds | {
            cell for cell in last if tile(cell) in tiles[z]}
        for cell in mine:
            if cell in last:
                ways.setdefault((last[cell], z, cell[0]), set()).add(cell)
        last.update((cell, z) for cell in mine | cells(each.assigns))
    load = [each.registers for each in passes]
    keep: List[Set[Tuple[int, int]]] = [set() for _ in passes]
    late: List[Set[Tuple[int, int]]] = [set() for _ in passes]
    lost = {t for t, tensor in tensors.items()
            if unstored(tensor) and t not in number}
    kept_alone = False
    for (a, z, n), way in sorted(ways.items(), key=lambda item: (
            not unstored(tensors[held[item[0][2]]]),
            item[0][1] - item[0][0], len(item[1]), item[0])):
        # A pass that holds the rows it reads by itself has them in its own.
        within = range(a + 1, z if passes[z].whole and all(
            i in passes[z].reads.get(held[n], ()) for _, i in way) else z + 1)
        cost, alone = len(way) * size, unstored(tensors[held[n]])
        # They come first: with one of them held, the rest may come to as
        # much as the pass that holds the most of them.
        kept_alone = kept_alone or alone
        most = (slot_budget(context, True) if alone
                else max(budget, *load) if kept_alone else budget)
        if any(load[p] + cost > most for p in within):
            if alone:
                lost.add(held[n])
            continue
        for p in within:
            load[p] += cost
        for p in range(a, z):
            keep[p] |= way
            late[p] |= {cell for cell in way if tile(cell) in tiles[z]}
    return Carry(tuple(map(frozenset, keep)), tuple(map(frozenset, late)),
                 max(load), tuple(tensors[t] for t in held), frozenset(lost))


def _slots_plan(section: GroupSection, context,
                chained: bool = False) -> Tuple[Optional[Lanes], str]:
    """The slot form's plan of a section of one output (`slots_plan`), or of
    a phase of a `chained` one."""
    if len(section.outputs) != 1:
        return None, (f'the slot form writes one output, not '
                      f'{len(section.outputs)}')
    cones = Cones(section)
    first, last = cones.cols
    quantities = last - first
    width = slot_width(context)
    if quantities > width:
        return None, (f'an element\'s {quantities} columns are more than '
                      f'the {width} lanes of a warp')
    bound = slot_rows(context)
    if bound is not None and cones.rows[1] > bound:
        return None, (f'an output of {cones.rows[1]} rows, more than the '
                      f'{bound} the slot form takes on '
                      f'{getattr(context.target.hw, "vendor", None)} '
                      f'(`slot_rows`): its code past the instruction cache')
    most = lane_literal_cap(context) if lane_literals(context) else None
    copied = copy_refusal(section, cones, fewer=True)
    if copied is not None:
        return None, copied
    for step in section.steps:
        for p in step.products:
            if p.kind is Kind.MIXING:
                mixed = p.first.tensor
                # An intermediate a scaled copy or an operator step computes:
                # each lane holds its column, and the shuffles bring its
                # other columns as they bring a loaded operand's
                # (`Cones.mixed_rows`) -- the corrector's jump, and the
                # element's degrees of freedom on a face.  A mixing step's
                # not: a lane computes that a row at a time.
                source = cones.source(p)
                if mixed.is_tmp:
                    if source is None or source.kind is Kind.MIXING:
                        kind = 'no' if source is None else source.kind.value
                        return None, (
                            f'{mixed.alias}, an intermediate, is mixed: the '
                            f'slot form shuffles the column a lane holds of '
                            f'a scaled copy or an operator step, not of the '
                            f'{kind} step that writes it')
                if p.depth[0] != first or p.depth[1] > last:
                    return None, (f'{mixed.alias} mixes columns {p.depth}, '
                                  f'not the first of the output\'s '
                                  f'{(first, last)}')
                continue
            if p.kind is Kind.SCALE and p.dest.tensor.is_tmp:
                continue
            if p.kind is not Kind.OPERATOR:
                return None, 'the slot form takes no scaled copy'
            operator = p.first.tensor
            if not operator.has_values():
                return None, (f'{operator.alias}: no numbers to walk the '
                              f'nonzeros of')
            if most is not None and sum(len(v) for v in cones.nonzeros[
                    id(p)].values()) > most:
                return None, (f'{operator.alias}: more nonzeros than the '
                              f'{most} literals an operator may take '
                              f'(`inline_constants`)')
    mapping = split_mapping(quantities, quantities, width)
    depth = max((p.depth[1] - first for step in section.steps
                 for p in step.products if p.kind is Kind.MIXING),
                default=quantities)
    mixed = {id(p.first.tensor): p.first.tensor for step in section.steps
             for p in step.products if p.kind is Kind.MIXING}
    exchange = plan_exchange(
        mapping, slot_needs(section, mapping, first), depth,
        [slot_needs(section, mapping, first, t) for t in mixed.values()])
    plan = Lanes(1, (cones.rows,), 0, 1, (), mapping, exchange)
    part = slot_part(section, context, chained)
    registers = slot_registers(section, plan, part)
    return dataclasses.replace(
        plan, registers=registers, part=part,
        units=slot_warps(context, mapping.elements, registers)), ''


def fill(section: GroupSection, context,
         form: Optional[str] = None) -> Tuple[Optional[ElementGroup], str]:
    """The fill rule: the group's size for `section` on the context's
    target, or None and why not.

    Only on the targets the layout is written for (`TARGETS`).  The lanes
    form where it is asked for -- `form`, else the option's (`fma_form`) --
    and the section fits it (`lanes_plan`): a group of a warp's lanes
    (`lane_elements`), an element each.  Its slot form likewise
    (`slots_plan`): a warp's elements, several lanes each, in each of the
    block's warps.  The high-order tile (`tile_plan`) where the options ask
    for it (`Options.matrix_tile` `high`), ahead of the forms below, and
    alone where `form` is `tile` -- `auto`'s table's (`FORM_CHOICES`) or
    the request's under `off` and `auto` (`plan`).
    Otherwise the size is the table's (`table_elements`) where the block
    holds it, halved while it does not -- in shared memory, in threads --
    and `MIN_ELEMENTS` the last size tried.  Each step's lowering is the
    target's (`lower`): the matrix tiling, its inputs in a second stage, A
    in TF32 halves in as many of its buffers as fit (where `HALVES` is
    on), and B in TF32 halves, at the sizes where those fit, in that order
    of preference; where no group of the tiling fits -- its padded stages
    take room the FMA forms do not -- the FMA forms'.  The group carries
    the section lowered."""
    target = context.target
    hw = target.hw
    if (target.backend, getattr(hw, 'vendor', None)) not in TARGETS:
        return None, (f'the multi-element layout is written for CUDA on '
                      f'NVIDIA, HIP on AMD and DPC++ under SPMD on Intel, '
                      f'not {target.backend} on {hw.vendor}')
    options = context.get_user_options()
    # The batch loop's `Trip.ELEMENT_GROUP` takes neither.
    if options.launch_control:
        return None, ('the launch-control work queue hands out elements, '
                      'not groups')
    if int(options.stack_elements) > 1:
        return None, (f'a trip of {options.stack_elements} stacked elements '
                      f'is no element group')
    # What the lanes forms take alone (`lanes_only`): where the form asked
    # for refuses it, its own reason.
    local = lanes_only(section)
    if (form or fma_form(context)) == 'slots':
        slots, why = slots_plan(section, context)
        if slots is not None:
            return ElementGroup(slots.mapping.elements * slots.units,
                                lower(section, context, lanes=True), 0,
                                slots), ''
        if section.chained:
            return None, why
        if local is not None:
            return None, why
    if (form or fma_form(context)) == 'lanes':
        lanes, why = lanes_plan(section, context)
        if lanes is not None:
            return ElementGroup(lane_elements(context),
                                lower(section, context, lanes=True), 0,
                                lanes), ''
        if section.chained:
            return None, why
        if local is not None:
            return None, why
    if section.chained:
        # The warp form stages an element's operands ahead of its steps and
        # writes an output's tiles whole: neither reads back an output, nor
        # leaves the rest of an assigned window as it is.
        return None, ('a chained section is the lanes form\'s alone (its '
                      'phases one after another, `GroupSection.phases`)')
    if local is not None:
        return None, local
    budget = hw.max_local_mem_size_per_block - SHARED_RESERVE
    # The high-order tile ahead of everything where the options ask for it
    # and the section takes it (`tile_plan`); where it does not, the plans
    # below, and `plan` says why in the group (`tile_notes`).  As a form of
    # its own, the tile or why not.
    if form == 'tile' or tile_asked(context) == 'high':
        found, why = tile_plan(section, context, budget)
        if found is not None:
            return found, ''
        if form == 'tile':
            # An F64 section's steps are DMMA's: the refusal's own words
            # rather than their count.
            return None, (tile_refusal(section, context)
                          if section.dtype is not Datatype.F32 else why)
    scaled = scaled_product(section)
    if scaled is not None:
        # The lanes form and its slot form scale a product by its factor
        # (`compute.multi_element._LaneTrip`), and the high-order tile
        # (`_star_numbers`); the warp form and the matrix tilings do not
        # yet.
        return None, (f'{scaled}, a scaled product, is the lanes forms\' '
                      f'and the high-order tile\'s alone so far')
    # The matrix tiling, with B in TF32 halves where that costs no group
    # size -- the halves take twice B's room -- then the FMA forms.  An
    # asynchronous engine's tiling is followed by mma_sync's, for a group
    # it does not take.  Its halves prepared at generation where the
    # options ask (`Options.matrix_ring`) and the operators carry their
    # numbers: resident ones copied once, streamed ones through the
    # prepared ring in place of the converting one.
    asked = ring_asked(context)
    star = star_asked(context)
    output = output_asked(context)
    tilings = [lower(section, context, split=True, prepared=asked,
                     star=star, output=output)]
    if not tiled(tilings[0]):
        tilings = []
    elif split(tilings[0]):
        if asynchronous(tilings[0]):
            # B's halves streamed through a ring ahead of B whole.
            tilings.append(lower(section, context, split=True,
                                 streamed=True, prepared=asked, star=star,
                                 output=output))
            # Where the star step folded, the same tilings without the fold
            # behind them: B's halves before the fold, where only the
            # unfolded ones leave the group room -- B whole is B in TF32
            # on these engines (`multi_element._terms`), which the fold
            # does not take (`fuse_refusal`).
            tilings += [lower(section, context, split=True,
                              streamed=streamed(t), prepared=asked,
                              output=output)
                        for t in list(tilings) if t.star]
        if not asynchronous(tilings[0]) or tf32_operands(context):
            # B whole: mma_sync splits it where it reads it; the
            # asynchronous engines read it in TF32 alone, which only the
            # option lets a plan do (`tf32_refusal`).
            tilings.append(lower(section, context, star=star,
                                 output=output))
    candidates = [(tilings, None)] if tilings else []
    if tilings and asynchronous(tilings[0]):
        held = [lower(section, context, split=True, engine='mma_sync',
                      output=output)]
        if split(held[0]):
            held.append(lower(section, context, engine='mma_sync',
                              output=output))
        candidates.append((held, 'mma_sync'))
    candidates.append(([lower(section, context, matrix=False)], None))
    # Each again with the inputs in one stage, where the options ask for a
    # second: a group the second stage would halve is worth more than it.
    for lowerings, engine in candidates:
        lowerings += [lower(section, context, matrix=tiled(t),
                            split=split(t), engine=engine,
                            streamed=streamed(t), double=False,
                            prepared=prepared(t), star=t.star,
                            output=output)
                      for t in lowerings if t.doubled]
        # Each tiling on mma_sync again with A in TF32 halves (`_halved`)
        # where the layout's switch takes them (`HALVES`), in as many of its
        # buffers as fit first -- the walk reads an A tile for every tile of
        # B it keeps an M group over, so a buffer's halves spare many more
        # splits than B's -- and at each count B's halves first; the second
        # stage, where the options ask for it, before either.  An
        # asynchronous engine's where `Options.matrix_star` asks for them
        # (`_halves_order`: a folded star keeps its place, and a tiling the
        # fold was refused for takes the halves there).
        if tiled(lowerings[0]) and (
                star_asked(context) in ('halves', 'engine')
                if asynchronous(lowerings[0]) else HALVES):
            lowerings[:] = _halves_order(lowerings)
        # Ahead of all of them, the first through a producer's ring, the
        # deepest that fits first: the producer's trips run ahead of the
        # element warps' (`producer_refusal`).
        first = lowerings[0]
        keep = int(getattr(context.get_user_options(), 'element_registers',
                           0) or 0)
        rings = [lower(section, context, matrix=tiled(first),
                       split=split(first), engine=engine,
                       streamed=streamed(first), ring=slots, registers=keep,
                       prepared=prepared(first), star=first.star,
                       output=output)
                 for slots in PRODUCER_SLOTS]
        lowerings[:0] = [r for r in rings if r.ring]
        # Ahead of them, the block in its three roles where the options ask
        # and the section takes them (`roles_refusal`): B streamed through
        # the prepared ring, which the operator role fills.
        if roles_asked(context) != 'off' and asynchronous(first):
            roled = lower(section, context, split=True, streamed=True,
                          prepared=ring_asked(context), star=first.star,
                          roles=roles_asked(context))
            lowerings[:0] = [roled] if roled.roles else []
        # Each with D added by bulk reductions where the options ask
        # (`Options.matrix_output`), then as it was: the staged columns
        # take room the reductions a cell do not, and where they would cost
        # the group its size -- or another of its lowering's choices --
        # the group keeps them, and its comment says why (`output_notes`).
        lowerings[:] = [twin for t in lowerings
                        for twin in _output_twins(t)]
        # No plan that reads an operand of an F32 section in TF32 alone,
        # unless the options let it (`tf32_refusal`).
        lowerings[:] = [t for t in lowerings
                        if tf32_refusal(t, context) is None]
    candidates = [(lowerings, engine) for lowerings, engine in candidates
                  if lowerings]

    def first_fit(lowerings):
        elements = table_elements(lowerings[0])
        while True:
            for lowered in lowerings:
                # The asynchronous engines' own sizes (`engine_elements`).
                taken = engine_elements(lowered, elements)
                if taken is None:
                    continue
                if lowered.registers:
                    # Whole warpgroups of element warps, as `setmaxnreg`
                    # moves a warpgroup's registers.
                    taken -= taken % WARPGROUP_WARPS
                    if not taken:
                        continue
                need = shared_bytes(lowered, taken)
                warps = taken + (0 if not lowered.ring else WARPGROUP_WARPS
                                 if lowered.registers else PRODUCER_WARPS)
                if lowered.roles:
                    warps += OPERATOR_WARPS + MMA_WARPS
                if (need <= budget
                        and 32 * warps <= hw.max_threads_per_block):
                    return ElementGroup(taken, lowered, need)
            if elements <= MIN_ELEMENTS:
                return None
            elements = max(MIN_ELEMENTS, elements // 2)

    for i, (lowerings, engine) in enumerate(candidates):
        group = first_fit(lowerings)
        if group is None:
            continue
        held = (candidates[i + 1] if i + 1 < len(candidates)
                and candidates[i + 1][1] == 'mma_sync' else None)
        if engine is None and held is not None \
                and asynchronous(group.section):
            # The target's asynchronous engine with every operand in both
            # halves, against mma_sync, which splits B where it reads it:
            # the larger group (`prefer_mma_sync`, the cost model's to
            # replace), up to the engine's own lane limit.
            other = first_fit(held[0])
            # The most the engine takes of the section in the lowering the
            # fill rule chose -- its lanes, and whole warpgroups where a
            # producer moves registers (`Options.element_registers`).
            chosen = group.section
            cap = engine_elements(chosen, table_elements(chosen)) or 0
            if chosen.registers:
                cap -= cap % WARPGROUP_WARPS
            if other is not None and prefer_mma_sync(
                    group.elements, other.elements, cap):
                engines = sorted({s.lowering for s in group.section.steps
                                  if s.lowering in ASYNC_LOWERINGS})
                note = (f'{"/".join(engines)} declined: with every operand '
                        f'in both TF32 halves it holds a group of '
                        f'{group.elements}, mma_sync -- B split where it '
                        f'reads it -- {other.elements} (prefer_mma_sync)')
                if not tf32_operands(context):
                    whole = first_fit([lower(section, context, star=star,
                                             output=output)])
                    if whole is not None and whole.elements > \
                            group.elements:
                        note += (f'; B read whole, in TF32 alone, would '
                                 f'hold {whole.elements} '
                                 f'(Options.matrix_tf32_operands)')
                return dataclasses.replace(other, section=dataclasses.replace(
                    other.section, engine_note=note)), ''
        return group, ''
    candidates = [lowerings for lowerings, _ in candidates]
    return None, (f'the operators and a group of {MIN_ELEMENTS} take '
                  f'{shared_bytes(candidates[-1][0], MIN_ELEMENTS)} B of '
                  f'shared memory, more than the {budget} B a block has: the '
                  f'operator needs to be streamed')


#: Where `Options.multi_element` `auto` takes the layout, by vendor: the
#: element types of the sections it takes, in the lanes form, where its plan
#: holds the output in one row range (`auto_takes`).  Measured on PVC (Max
#: 1550, SNG2 563442 and 563448; the lanes form against the per-element
#: kernel, the time an element): at F32 the volume -41 % at o4 and o6 (-46
#: and -35 % with the stars stored sparse, as SeisSol's GPU builds store
#: them), localFlux[0] -4 and -21 %, neighboringFlux[0] -1 and -16 %,
#: localFluxAll -45 % at o4 -- and +281 % at o6, where it spilled before
#: each walk took an anchor of its own; at F64 the o6 volume +44 % and the
#: fluxes +12 to +20 % under the plans before the ranges were cut for the
#: least work.  Elsewhere nothing, until the measurements say otherwise.
AUTO_LANES: Dict[str, Tuple[Datatype, ...]] = {'intel': (Datatype.F32,)}

#: Where `Options.multi_element` `auto` takes the slot form (`slots_plan`),
#: by vendor: the element types of the sections it takes, but where a
#: measurement declines one (`FORM_CHOICES`).  Measured against the
#: per-element kernel (d), the time an element, SeisSol's elastic kernels at
#: o4 and o6 with the stars dense and as SeisSol's GPU builds store them,
#: the best placement and grid: on GH200 (Vista 1161223) the volume
#: 0.43-0.58 of d's, the volume with sparse stars 0.39-0.62, the derivative
#: 0.63-0.89, localFlux 0.72-0.78 at o4, localFluxAll 0.34-0.62; on GB200
#: (Horizon 102368) 0.35-0.54, 0.29-0.51, 0.41-0.78, 0.53-0.67 and
#: 0.39-0.62 -- and slower where `FORM_CHOICES` says.
AUTO_SLOTS: Dict[str, Tuple[Datatype, ...]] = {
    'nvidia': (Datatype.F32, Datatype.F64)}

#: The targets `Options.multi_element` `auto` takes the slot form on, by its
#: measured table (`AUTO_SLOTS`, `FORM_CHOICES`): CUDA on NVIDIA.  The form
#: is written for HIP on AMD as well (`SLOT_TARGETS`), where `auto` keeps the
#: vendor's own rule (`AUTO_LANES`) until it is measured there.
AUTO_SLOT_TARGETS = (('cuda', 'nvidia'),)

#: The architectures the tables of `auto` were measured on, kernel by kernel
#: (`FORM_CHOICES`, `LANES_ONLY_CHOICES`, `DISPATCH_CHOICES`), as prefixes of
#: a target's, and the one whose rows hold on every other target behind the
#: rows that name it (`table_rows`).  An RTX 3080 (sm_86) ran the corrector
#: and the predictor of SeisSol's nodal branch at o4 and o6 in F32 as GH200's
#: rows say, over 1024 to 65536 elements: the corrector in the slot form 1.09
#: to 1.48 times as fast as per element, the predictor so at o4 (0.99 to 1.50
#: times), and at o6 per element 1.05 to 1.9 times as fast.  On an RTX A5000
#: (sm_86) they came within 5 % of the faster form for 173 of 194 kernels in
#: F32, and rows of its own (`FORM_CHOICES`) hold for most of the others.
MEASURED = ('sm_90', 'sm_100')
STAND_IN = 'sm_90'

#: Whether `Options.multi_element` `auto` takes a section that reads an
#: element's tensor and then adds into it (`read_then_added`) as it takes
#: the section of its signature (`slot_signature`).  The nodal branch's
#: fused predictor reads `Q` as the derivative's order 0 and adds the
#: volume's sum of the orders into it at the end: to `FORM_CHOICES` it is
#: the derivative -- its adds are scaled copies, which the signature does
#: not count, 1-3 % of its work at o4 to o8 -- and it takes the derivative's
#: rows, else `auto`'s rule.  With its stars sparse, as SeisSol's GPU
#: builds store them, that is the slot form but at o8 in F32 on GH200 and
#: at o4 in F32 on sm_120, where the derivative ran slower in it.  Measured
#: is the derivative alone; per element the predictor took 22-25 % of the
#: kernel time of SeisSol's runs on the nodal branch.  A job that measures
#: it has to keep `Q`, which every launch adds into, from growing over the
#: launches it times.  Off, `auto` declines such a section: the per-element
#: kernel, and the lanes forms where they are asked for.
AUTO_READ_THEN_ADDED = True

#: The columns of an output a row of `FORM_CHOICES`, `DISPATCH_CHOICES` or
#: `LANES_ONLY_CHOICES` may hold for alone (`output_columns`), the least and
#: the most: an acoustic element's four quantities; an elastic one's nine
#: and more, up to the lanes of a warp; of those a viscoelastic one's 15 and
#: 27 alone, and an elastic one's nine alone.
FEW, MANY, MORE, NINE = (1, 4), (5, 32), (10, 32), (5, 9)

#: The kinds of section only the lanes forms take (`lanes_only`) that
#: `LANES_ONLY_CHOICES` tells apart (`lanes_only_kind`), as SeisSol's nodal
#: branch has them: `mixed`, one that mixes an intermediate a scaled copy
#: computes (`mixes_intermediate`), the corrector; `projected`, one that
#: mixes what an operator step computes, the traces of a coupled face
#: brought to the cell's basis -- no row: in the slot form they took 0.68 to
#: 2.3 times the per-element kernel's time, 1.25 in the mean (Horizon
#: 157595); `added`, one that mixes none and
#: reads an element's tensor and then adds into it (`read_then_added`), the
#: Bernstein basis' predictor, gpu_derivative; `summed`, one of those that
#: stores no order of the chain (`unstored`), the predictor of a cell whose
#: neighbors ask for its time integral alone; `copied`, any other one, that
#: basis' Taylor expansion, its Horner sums copied into intermediates and
#: raised in degree.
LANES_ONLY_KINDS = {
    'mixed': 'mixes an intermediate',
    'projected': 'mixes what an operator step computes',
    'added': 'mixes none and adds into a tensor it has read',
    'summed': 'mixes none, adds into a tensor it has read and stores no order '
              'of the chain',
    'copied': 'mixes no intermediate',
    'applied': 'applies operators alone'}


#: How many rows the output has at most where the slot form reads the small
#: operands of all faces at the head of a trip (`slot_ahead`), by
#: architecture as a prefix of the target's and by the bytes of an element.
SLOT_AHEAD = {'sm_100': {4: 112, 8: 56}, 'sm_90': {4: 56, 8: 56}}


@dataclass(frozen=True)
class LanesOnlyChoice:
    """A kind of section only the lanes forms take (`lanes_only`: a scaled
    copy into an intermediate, an operator stored sparse) that
    `Options.multi_element` `auto` builds in the slot form
    (`lanes_only_choice`): its kind (`LANES_ONLY_KINDS`), the architecture as
    a prefix of the target's (`sm_100` takes `sm_100a`),
    the element types, the least and the most rows of its output, and where
    the row states them the columns (`columns`, `FEW` or `MANY` of
    `output_columns`).  `rounds` and `why`: up to which batch the launcher
    runs the per-element kernel instead, and what that leaves
    (`DispatchChoice`).  `lines`: `FormChoice`."""
    kind: str
    arch: str
    dtypes: Tuple[Datatype, ...]
    rows: Tuple[int, int]
    rounds: int
    why: str
    columns: Optional[Tuple[int, int]] = None
    lines: bool = False

    #: The form, and the table's name in the kernel's comment.
    form: ClassVar[str] = 'slots'
    table: ClassVar[str] = 'LANES_ONLY_CHOICES'


#: Both element types, of a row of a table.
_F32_F64 = (Datatype.F32, Datatype.F64)

#: Where `auto` takes the slot form of a section only the lanes forms take on
#: NVIDIA (`lanes_only_nvidia`): the first row that holds.  Where none does,
#: the per-element kernel (`lanes_only_decline`).  `FORM_CHOICES` names no such
#: section (`form_choice`): its rows measured others, and localFluxAll's at o6
#: in F64 has the corrector's signature.
#:
#: The rows of GB200 (Horizon 157743 to 157745 and 157788): the kernels of a
#: run of the nodal branch in the Bernstein basis, elastic and acoustic, o2 to
#: o8, F32 and F64, and the viscoelastic correctors, the elastic ones made as
#: wide -- they mix nine columns for an output of 15 or, where the memory
#: variables are solved for in one, of 27.  Their tensors stored as
#: TensorForge asks for it, without padding between the columns, and bound as
#: SeisSol binds them: the predictor's elements by an index, the others' by
#: tables of pointers.  Launched one after another by the wall clock, 512 to
#: 262144 elements, each launch on elements no cache holds, each form with the
#: second function it gets (`generators.ceiling`), the slot form in blocks of
#: one warp (`SLOT_WARPS_ARCH`) and with 32 bytes an access where its columns
#: have them (`slot_widths`).  A row's `why` states the time over the faster
#: form's at each batch, the geometric mean over the batches, from the least
#: to the most of the kernels: what the launcher takes with the row, what it
#: would take with other rounds, and the per-element kernel.
#: Per element stay in F64 at o8 the elastic corrector and the viscoelastic one
#: of 15 columns (1.00, the form behind any rounds 1.09 and more), the
#: predictor (1.00-1.01, 1.05 and more) and the Taylor expansion (1.00, 1.11
#: and more).  So does what is no chain and applies operators to columns it
#: does not mix, on every target: SeisSol's toCanonical over 21 rows took 1.2
#: to 1.9 times the per-element kernel's time at 4096 elements and 3.2 to 4.3
#: times at 262144 (157846).
#:
#: The columns' distance decides here.  Padded to 64 bytes the columns of o4
#: and o6 in F32 lie 128 and 256 bytes apart: the lanes of a warp, each at a
#: column of its own, then read the same banks of the L1 cache in turn, and
#: the elastic predictor at o6 took 1.13 times the per-element kernel's time
#: past 65536 elements in the slot form (Horizon 151954).  Without the
#: padding, and so with 32 bytes an access, it took 0.52, and with its
#: columns held in registers 0.34 at 262144 elements.
#:
#: The rows of GH200 are of the same kernels, stored and bound as GB200's,
#: with 16 bytes an access, 256 to 131072 elements (Vista 1273231, 1273343).
#: Per element stay there the elastic corrector and the viscoelastic one of 15
#: columns at o8 (1.00, the form behind a round of that kernel 1.12-1.43).
#: The predictor and the Taylor expansion were measured again once the form
#: wrote whole lines (`slot_lines`), with one launch at a time, two and three
#: at once, weighed .5, .3 and .2: SeisSol hands over the kernels of a step
#: that do not wait for one another at the same time (Vista 1274544).  Those
#: rows say `lines`.  Per element stay the predictor at o8 in F64, the
#: acoustic one at o7 in F64 and at o8 (1.00-1.01, the form behind a round of
#: that kernel 1.02-1.48), the Taylor expansion at o7 in F64 and at o8
#: (1.00-1.04, 1.01-2.07) and, at o8, the predictor that stores none of its
#: orders (1.00-1.07, 1.01-1.46).
#:
#: Any other target takes GH200's rows (`MEASURED`), and as the form writes no
#: whole lines there, none of those: the predictor from o5 on and in F64 from
#: o4 on stays per element (1.00-1.15 on GH200, the lanes storing for
#: themselves, 1.03 on the mean, and 1.00-1.56, 1.23 on the mean), and so does
#: the Taylor expansion (1.00-1.10, 1.02 on the mean, and 1.07-2.21).  The
#: A5000 (sm_86), too, ran the elastic Taylor expansion at o6 slower in the
#: slot form, 1.59 times as long.
#:
#: GB200's rows of the predictor that stores none of its orders are of Vista's
#: nodes of that GPU (1272142), 512 to 262144 elements.
LANES_ONLY_CHOICES: Tuple[LanesOnlyChoice, ...] = (
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (1, 35), 0,
                    'the corrector at o2 to o5 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.04-1.79, that kernel alone 1.39-2.26'),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F64,), (1, 20), 0,
                    'the corrector at o2 to o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.03-1.83, that kernel alone 1.24-2.13'),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (56, 84), 0,
                    'the elastic and the viscoelastic corrector at o6 and o7 '
                    'in F32: the form at every batch leaves 1.00, a round of '
                    'the per-element kernel 1.01-1.16, that kernel alone '
                    '1.55-2.83', MANY),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F64,), (35, 84), 0,
                    'the viscoelastic corrector at o5 to o7 in F64: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.00-1.21, that kernel alone 1.33-2.69', MORE),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (35, 84), 1,
                    'the corrector at o5 to o7 in F64, and the acoustic one '
                    'at o6 and o7: leaves 1.00-1.04, the form alone '
                    '1.00-1.20, the per-element kernel alone 1.24-1.81'),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (120, 120), 1,
                    'the acoustic corrector at o8: leaves 1.00, the form '
                    'alone 1.09-1.17, the per-element kernel alone '
                    '1.42-1.63', FEW),
    LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (120, 120), 1,
                    'the elastic corrector and the viscoelastic one of 15 '
                    'columns at o8 in F32: leaves 1.00, the form alone '
                    '1.02-1.09, the per-element kernel alone 1.10-1.19',
                    (5, 15)),
    LanesOnlyChoice('mixed', 'sm_100', _F32_F64, (120, 120), 0,
                    'the viscoelastic corrector of 27 columns at o8: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.15-1.53, that kernel alone '
                    '1.55-4.75', (27, 27)),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F32,), (1, 35), 0,
                    'the corrector at o2 to o5 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.04-1.90, that kernel alone 1.17-2.20'),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F64,), (1, 20), 0,
                    'the corrector at o2 to o4 in F64: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.06-1.83, that kernel alone 1.25-2.05'),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F32,), (56, 84), 0,
                    'the elastic and the viscoelastic corrector at o6 and o7 '
                    'in F32: the form at every batch leaves 1.00-1.02, a '
                    'round of the per-element kernel 1.00-1.18, that kernel '
                    'alone 1.31-1.95', MANY),
    LanesOnlyChoice('mixed', 'sm_90', (Datatype.F64,), (35, 84), 0,
                    'the viscoelastic corrector at o5 to o7 in F64: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.04-1.33, that kernel alone 1.28-2.55',
                    MORE),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (35, 84), 1,
                    'the corrector at o5 to o7 in F64, and the acoustic one '
                    'at o6 and o7: leaves 1.00-1.03, the form alone '
                    '1.00-1.19, the per-element kernel alone 1.09-1.41'),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (120, 120), 1,
                    'the acoustic corrector at o8: leaves 1.00, the form '
                    'alone 1.11-1.21, the per-element kernel alone '
                    '1.25-1.40', FEW),
    LanesOnlyChoice('mixed', 'sm_90', _F32_F64, (120, 120), 0,
                    'the viscoelastic corrector of 27 columns at o8: the form '
                    'at every batch leaves 1.00, a round of the per-element '
                    'kernel 1.15-1.68, that kernel alone 1.35-4.54',
                    (27, 27)),
    LanesOnlyChoice('added', 'sm_100', _F32_F64, (1, 35), 0,
                    'the predictor at o2 to o5: the form at every batch '
                    'leaves 1.00-1.02, a round of the per-element kernel '
                    '1.03-1.29, that kernel alone 1.05-2.40'),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 0,
                    'the elastic predictor at o6 to o8 in F32: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.06-1.12, that kernel alone 1.64-2.57', MANY),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F32,), (56, 120), 1,
                    'the acoustic predictor at o6 to o8 in F32: leaves '
                    '1.00, the form alone 1.01-1.07, the per-element kernel '
                    'alone 1.42-1.61'),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (56, 84), 0,
                    'the elastic predictor at o6 and o7 in F64: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.10-1.11, that kernel alone 1.76-1.85', MANY),
    LanesOnlyChoice('added', 'sm_100', (Datatype.F64,), (56, 84), 1,
                    'the acoustic predictor at o6 and o7 in F64: leaves '
                    '1.00, the form alone 1.04, the per-element kernel alone '
                    '1.42-1.69'),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 120), 0,
                    'the elastic predictor at o2 to o8 in F32: the form at '
                    'every batch leaves 1.00-1.02, a round of the '
                    'per-element kernel 1.02-1.19, that kernel alone '
                    '1.12-1.69', MANY, lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 84), 0,
                    'the elastic predictor at o2 to o7 in F64: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.05-1.21, that kernel alone 1.13-1.56', MANY,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 84), 1,
                    'the acoustic predictor at o2 to o7 in F32: leaves '
                    '1.00-1.08, 1.04 on the mean, the form alone 1.00-1.20, '
                    'the per-element kernel alone 1.09-1.32', FEW,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 56), 1,
                    'the acoustic predictor at o2 to o6 in F64: leaves '
                    '1.00-1.07, 1.02 on the mean, the form alone 1.09-1.20, '
                    'the per-element kernel alone 1.00-1.24', FEW,
                    lines=True),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 20), 0,
                    'the predictor at o2 to o4 in F32: the form at every '
                    'batch leaves 1.00-1.11, 1.01 on the mean, a round of '
                    'the per-element kernel 1.04-1.62, that kernel alone '
                    '1.12-1.79'),
    LanesOnlyChoice('added', 'sm_90', (Datatype.F64,), (1, 10), 0,
                    'the predictor at o2 and o3 in F64: the form at every '
                    'batch leaves 1.00-1.08, a round of the per-element '
                    'kernel 1.08-1.28, that kernel alone 1.14-1.32'),
    LanesOnlyChoice('summed', 'sm_100', _F32_F64, (1, 35), 0,
                    'the predictor that stores none of its orders, at o3 to '
                    'o5 in F32 and at o4 in F64: the form at every batch '
                    'leaves 1.00, a round of the per-element kernel '
                    '1.04-1.22, that kernel alone 1.43-2.71'),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F32,), (56, 84), 0,
                    'the elastic one at o6 and o7 in F32: the form at every '
                    'batch leaves 1.00, a round of the per-element kernel '
                    '1.05-1.06, that kernel alone 1.74-1.96', MANY),
    LanesOnlyChoice('summed', 'sm_100', (Datatype.F32,), (56, 84), 1,
                    'the acoustic one at o6 and o7 in F32: leaves 1.00, the '
                    'form alone 1.05-1.11, the per-element kernel alone '
                    '1.40-1.83'),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (1, 35), 0,
                    'the predictor that stores none of its orders, at o2 to '
                    'o5: the form at every batch leaves 1.00-1.02, a round '
                    'of the per-element kernel 1.03-1.23, that kernel alone '
                    '1.06-1.99', lines=True),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (56, 84), 0,
                    'the elastic one at o6 and o7: the form at every batch '
                    'leaves 1.00-1.02, a round of the per-element kernel '
                    '1.04-1.15, that kernel alone 1.08-1.67', MANY,
                    lines=True),
    LanesOnlyChoice('summed', 'sm_90', _F32_F64, (56, 84), 1,
                    'the acoustic one at o6 and o7: leaves 1.00-1.03, the '
                    'form alone 1.11-1.19, the per-element kernel alone '
                    '1.01-1.37', FEW, lines=True),
    LanesOnlyChoice('copied', 'sm_100', _F32_F64, (1, 56), 0,
                    'the Taylor expansion at o2 to o6: the form at every '
                    'batch leaves 1.00-1.04, a round of the per-element '
                    'kernel 1.05-1.28, that kernel alone 1.08-1.90'),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F32,), (84, 120), 0,
                    'the elastic Taylor expansion at o7 and o8 in F32: the '
                    'form at every batch leaves 1.00, a round of the '
                    'per-element kernel 1.01-1.05, that kernel alone '
                    '1.18-1.56', MANY),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F32,), (84, 120), 1,
                    'the acoustic Taylor expansion at o7 and o8 in F32: '
                    'leaves 1.00-1.01, the form alone 1.02-1.06, the '
                    'per-element kernel alone 1.08-1.28'),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F64,), (84, 84), 0,
                    'the elastic Taylor expansion at o7 in F64: the form at '
                    'every batch leaves 1.00, a round of the per-element '
                    'kernel 1.04, that kernel alone 1.22', MANY),
    LanesOnlyChoice('copied', 'sm_100', (Datatype.F64,), (84, 84), 1,
                    'the acoustic Taylor expansion at o7 in F64: leaves '
                    '1.00, the form alone 1.06, the per-element kernel alone '
                    '1.17'),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F32,), (1, 84), 0,
                    'the Taylor expansion at o2 to o7 in F32: the form at '
                    'every batch leaves 1.00-1.03, a round of the '
                    'per-element kernel 1.00-1.23, that kernel alone '
                    '1.12-1.44', lines=True),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F64,), (1, 56), 0,
                    'the Taylor expansion at o2 to o6 in F64: the form at '
                    'every batch leaves 1.00-1.06, 1.02 on the mean, a round '
                    'of the per-element kernel 1.00-1.19, that kernel alone '
                    '1.05-1.29', lines=True),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F32,), (1, 20), 0,
                    'the Taylor expansion at o2 to o4 in F32: the form at '
                    'every batch leaves 1.00-1.04, a round of the per-element '
                    'kernel 1.13-1.35, that kernel alone 1.21-1.67'),
    LanesOnlyChoice('copied', 'sm_90', (Datatype.F64,), (1, 10), 0,
                    'the Taylor expansion at o2 and o3 in F64: the form at '
                    'every batch leaves 1.00-1.13, a round of the per-element '
                    'kernel 1.22-1.32, that kernel alone 1.15-1.26'),
)


#: What a row of a table states of a section's `slot_signature`: None for any
#: value of a part of it.
Signature = Tuple[Optional[bool], Optional[int], Optional[int], Optional[int],
                  Optional[bool]]


def _states(stated: Signature, signature: Tuple) -> bool:
    """Whether what a row states of a signature holds for `signature`."""
    return all(want is None or want == have
               for want, have in zip(stated, signature))


@dataclass(frozen=True)
class FormChoice:
    """A kind of section `Options.multi_element` `auto` builds in the form
    measured fastest for it (`form_choice`, `auto_plan`): what the section
    is (`slot_signature`), at which element types and on which targets,
    the form, the measurement, and the form taken where that one refuses
    the section by its own rule.

    `form`: `tile`, the high-order tile (`tile_plan`); `slots`, the lanes
    form's slot form as `auto`'s rule takes it (`auto_takes`); `element`,
    no plan -- the per-element kernel.  `fallback`: the form where `form`
    is the tile and the section does not take it (`tile_refusal`), measured
    in the same job; None for `auto`'s rule.  `work`: the operator work an
    element of the kernel the row measured (`operator_work`), where the row
    holds for sections of about that size alone -- within `WORK_SPAN` of it
    either way; None for every size.  `numbers`: the most nonzeros its
    operators hold together (`operator_numbers`), where the row holds for
    operators that sparse alone; None for any.  The slot form takes every
    nonzero as a multiply-add, the per-element kernel most operators dense.
    `columns`: the least and the most columns of its output
    (`output_columns`) the row holds for, `FEW` or `MANY`; None for any.
    `least`: the least rows of its output, where the signature leaves them
    open.  `lines`: the form was measured writing whole lines, and the row
    holds where it does (`slot_lines`); one without holds either way."""
    #: Chained or not, its mixing products, its operator products, the
    #: rows of its output, and an operand of its mixing stored sparse or
    #: not (`slot_signature`); None for any value of a part.
    signature: Signature
    dtypes: Tuple[Datatype, ...]
    #: The architectures it holds on, as prefixes of the target's (`sm_90`
    #: takes `sm_90a`); None for every one (`table_rows`).
    archs: Optional[Tuple[str, ...]]
    form: str
    why: str
    fallback: Optional[str] = None
    work: Optional[int] = None
    numbers: Optional[int] = None
    columns: Optional[Tuple[int, int]] = None
    least: Optional[int] = None
    lines: bool = False


#: The forms of the table (`FormChoice.form`, `FormChoice.fallback`).
FORMS = ('tile', 'slots', 'element')

#: The architectures the high-order tile has an engine on, by prefix:
#: wgmma's sm_90a and tcgen05's sm_100a (`_async_engine`).
TILE_ARCHS = ('sm_90', 'sm_100')

#: How far a row of `FORM_CHOICES` that states the operator work it measured
#: (`FormChoice.work`) holds from that, either way: a section of its
#: signature whose own work (`operator_work`) lies within the factor takes
#: the row, any other one the rows after it and then `auto`'s rule.  The
#: signature counts products, not their size: SeisSol's DR fluxes, nodalFlux
#: and localFluxNodal, have neighboringFlux's signature, their operator 61
#: and 36 face points or modes deep at o8 where neighboringFlux's is the
#: basis' 120 (7320 and 4320 an element against 14400), and at o6 they mix
#: the 33 and 21 rows of a face where neighboringFlux mixes the element's 56
#: (1848 and 1176 against 3136) -- and they ran fastest in other forms than
#: its rows name, either way (Horizon 133292, Vista 1216364).  1.5 keeps
#: those rows apart: nodalFlux's 1848 at o6 is 1.57 times localFluxNodal's.
WORK_SPAN = 1.5

#: What `auto` takes a kind of section in on NVIDIA (`AUTO_SLOT_TARGETS`): the
#: first row that matches (`form_choice`).  GH200's rows come first, each over
#: the kernels and the launches of one measurement (see there).  Those behind
#: them were measured kernel by kernel against the per-element one (d) and
#: each form against its own job's d, ns an element at 262144; the
#: architecture they name is the one they were measured on, and none where the
#: slot form lost on both.  On any other target GH200's rows hold
#: (`MEASURED`).  The high-order tile on the two architectures it runs on, F32
#: alone (3xTF32).  The per-element kernels of the jobs before Horizon 151954 and
#: Vista 1263411 tested a mask of the elements that SeisSol does not hand
#: over, which slowed them: a ratio of those jobs flatters the form.  The two
#: jobs' ratios are those past 65536 elements.  A row from a new measurement:
#: the section's `slot_signature` (the SeisSol kernel's, as
#: `tests/test_form_choices.py` reads its descriptions -- with the stars stored
#: sparse, as SeisSol's GPU builds store them, another signature; the fluxes
#: premultiplied, as those builds run them, others) or the parts of it the row
#: is about, its element types, None or the architectures, the form, in `why`
#: the times and the jobs that measured them, and the fallback where the form
#: is the tile.
FORM_CHOICES: Tuple[FormChoice, ...] = (
    # GH200: 691 kernels of SeisSol's master and of its nodal branch, elastic,
    # acoustic and viscoelastic, o2 to o8 in F32 and F64, each in both forms
    # from 256 to 131072 elements, the slot form in blocks of one warp, the
    # per-element kernel with the one on eight lanes beside it where it has
    # one (`Options.lanes_dispatch`), the smallest launches on elements the L2
    # cache held (Vista 1273231, 1273343).  436 of them were measured again on
    # elements no cache holds, one launch at a time and several at once, their
    # outputs in whole lines where the form writes them so (`DISPATCH_CHOICES`
    # says how; Vista 1273916, 1273951, 1274544): the rows that say `lines`,
    # and what the others say of the faster form held.  The rows name what
    # stays per element there, `DISPATCH_CHOICES` how many rounds of that
    # kernel the slot form of the others comes behind.  A row's times are those
    # over the faster form's at each launch, the geometric mean of a kernel's
    # launches, from the least to the most of the row's kernels.
    #
    # nodalFlux at o8 (120 x 61 = 7320): its per-element kernel spills there,
    # 255 registers and 376 bytes, and the tile ran 0.749 of its time (Vista
    # 1216364, the nodal study's M1).  localFluxNodal (4320) and the Bernstein
    # basis' nodalFlux (2280) ran slower on the tile, 1.567x and 1.775x.
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'nodalFlux at o8 on GH200, SeisSol\'s DR flux on the nodal '
               'branch: the tile 0.749 of d\'s time, the slot form at 8192 '
               'literals 0.957 (Vista 1216364)',
               'element', work=7320),
    # The fluxes of one face: nodalFlux, neighboringFlux premultiplied and in
    # two factors, the viscoelastic ones in up to three.  The row for
    # neighboringFlux premultiplied at o5, 35 x 35 = 1225, states a work
    # beyond that, so that nodalFlux's, 35 x 25 = 875, lies outside its span.
    FormChoice((False, 1, 2, 56, False), (Datatype.F32,), ('sm_90',), 'slots',
               'the elastic neighboringFlux in two factors at o6 in F32 on '
               'GH200, times over the faster form\'s: the slot form behind '
               'four rounds of the per-element kernel 1.01-1.06, 1.03 on the '
               'mean, that kernel alone 1.00-1.10, 1.04 on the mean (Vista '
               '1273231, 1273343)', columns=NINE),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the acoustic fluxes of one face at o7 in F32 on GH200, '
               'nodalFlux and neighboringFlux premultiplied, times over the '
               'faster form\'s: the slot form behind twelve rounds of the '
               'per-element kernel 1.00-1.03, that kernel alone 1.00-1.28 '
               '(Vista 1273231, 1273343)', columns=FEW),
    FormChoice((False, 1, None, None, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the other fluxes of one face at o6 to o8 in F32 on GH200, '
               'times over the faster form\'s: the per-element kernel '
               '1.00-1.08, 1.01 on the mean, the slot form behind a round of '
               'it 1.00-1.59, 1.21 on the mean (Vista 1273231, 1273343)',
               least=56),
    FormChoice((False, 1, None, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'the fluxes of one face at o4 to o8 in F64 on GH200, times '
               'over the faster form\'s: the per-element kernel 1.00-1.19, '
               '1.01 on the mean, the slot form behind a round of it '
               '1.00-3.87, 1.31 on the mean (Vista 1273231, 1273343)',
               least=20),
    FormChoice((False, 1, 1, 10, False), (Datatype.F64,), ('sm_90',),
               'element',
               'nodalFlux, localFluxNodal and neighboringFlux premultiplied '
               'at o3 in F64 on GH200, elastic and viscoelastic, times over '
               'the faster form\'s: the per-element kernel 1.02-1.07, the '
               'slot form 1.04-1.19 (Vista 1273231, 1273343)', columns=MANY),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the elastic neighboringFlux premultiplied at o5 in F32 on '
               'GH200, times over the faster form\'s: the slot form '
               '1.02-1.08, the per-element kernel 1.04-1.24 (Vista 1273916, '
               '1273951)', work=1500, columns=NINE),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the other fluxes of one face with one operator at o5 in F32 '
               'on GH200, nodalFlux and localFluxNodal, neighboringFlux '
               'acoustic and neighborFluxExt, times over the faster form\'s: '
               'the per-element kernel 1.00-1.03, the slot form 1.05-1.24 '
               '(Vista 1273231, 1273343)'),
    # localFluxAll: the slot form in two factors, but for the elastic one at
    # o7 in F64, which stays per element in either.  Premultiplied at o7 in
    # F32 its operators hold 8316 nonzeros, with the rounding's entries 15769.
    FormChoice((False, 4, None, 84, False), (Datatype.F64,), ('sm_90',),
               'element',
               'the elastic localFluxAll at o7 in F64 on GH200, times over '
               'the faster form\'s: the per-element kernel 1.00, the slot '
               'form behind a round of it 1.10-1.89 (Vista 1273231, 1273343)',
               columns=MANY),
    FormChoice((False, 4, 4, 84, False), (Datatype.F32,), ('sm_90',),
               'slots',
               'the elastic localFluxAll premultiplied at o7 in F32 on '
               'GH200, 8316 nonzeros, times over the faster form\'s: the '
               'slot form behind a round of the per-element kernel 1.00, '
               'that kernel alone 1.05 (Vista 1273231, 1273343)',
               numbers=11000, columns=MANY),
    FormChoice((False, 4, 4, 84, False), (Datatype.F32,), ('sm_90',),
               'element',
               'the elastic localFluxAll premultiplied at o7 in F32 on '
               'GH200, 15769 nonzeros, times over the faster form\'s: the '
               'per-element kernel 1.00, the slot form behind a round of it '
               '1.17 (Vista 1273343)', columns=MANY),
    # The plasticity's conversion to nodal values, one operator product.
    FormChoice((True, 0, 1, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'plConvertToNodal at o6 in F64 on GH200, its output in whole '
               'lines, times over the faster form\'s: the per-element kernel '
               '1.00, the slot form 2.26-2.36, behind a round of that kernel '
               '1.47-1.57 (Vista 1274544)', least=60, lines=True),
    FormChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
               'plConvertToNodal at o3 to o5 on GH200, and at o6 in F32, its '
               'output in whole lines, times over the faster form\'s: the '
               'slot form behind at most a round of the per-element kernel '
               '1.00-1.02, that kernel alone 1.03-1.19 (Vista 1274544)',
               least=14, lines=True),
    FormChoice((True, 0, 1, None, False), (Datatype.F32,), ('sm_90',),
               'element',
               'plConvertToNodal at o4 to o6 in F32 on GH200, times over the '
               'faster form\'s: the per-element kernel 1.00-1.10, 1.02 on the '
               'mean, the slot form 1.05-1.42, behind a round of that kernel '
               '1.04-1.20 (Vista 1273231, 1273343)', least=24),
    FormChoice((True, 0, 1, None, False), (Datatype.F64,), ('sm_90',),
               'element',
               'plConvertToNodal at o3 to o6 in F64 on GH200, times over the '
               'faster form\'s: the per-element kernel 1.00-1.07, 1.01 on the '
               'mean, the slot form 1.12-2.59, behind a round of that kernel '
               '1.09-1.76 (Vista 1273231, 1273343)', least=14),
    # The derivative, an order a phase, its columns held in registers.  Where
    # it writes no whole lines the per-element kernel wins at the high orders
    # past 4096 elements.
    FormChoice((True, None, None, None, None), _F32_F64, ('sm_90',), 'slots',
               'the derivative at o3 to o8 on GH200, its stars sparse or '
               'dense, its output in whole lines, times over the faster '
               'form\'s: the slot form behind at most a round of the '
               'per-element kernel 1.00-1.06, 1.01 on the mean, that kernel '
               'alone 1.09-2.16, 1.51 on the mean (Vista 1274544)',
               lines=True),
    FormChoice((True, 18, 18, 84, False), _F32_F64, ('sm_90',), 'element',
               'the elastic derivative at o7 on GH200, its stars dense, times '
               'over the faster form\'s: the per-element kernel 1.00-1.03, '
               'the slot form 1.09-1.19 (Vista 1273231, 1273343)',
               columns=MANY),
    FormChoice((True, None, None, None, True), (Datatype.F32,), ('sm_90',),
               'element',
               'the elastic derivative at o7 and o8 in F32 on GH200, its '
               'stars sparse, times over the faster form\'s: the per-element '
               'kernel 1.06-1.10, the slot form 1.10-1.14, from 16384 '
               'elements on 1.16-1.27x that kernel\'s time (Vista 1271152, '
               '1273343)', columns=MANY, least=84),
    FormChoice((True, 9, 9, 20, True), _F32_F64, ('sm_90',), 'element',
               'the acoustic derivative at o4 on GH200, times over the faster '
               'form\'s: the per-element kernel 1.04, the slot form 1.10 in '
               'F32 and 1.19 in F64 (Vista 1273343)', columns=FEW),
    # Ampere in F32: 194 kernels of SeisSol's master and of its nodal branch
    # on an RTX A5000, o3 to o8, in both forms from 4096 to 65536 elements,
    # each launch on elements no cache holds.  Asked ahead of GH200's rows
    # there (`table_rows`), these say where the two part; times over the
    # faster form's as above.  With them `auto` leaves 1.013, the per-element
    # kernels alone 1.217.  F64 was not measured.
    FormChoice((True, 0, 1, None, False), (Datatype.F32,), ('sm_86',),
               'element',
               'plConvertToNodal at o3 to o6 in F32 on an RTX A5000, times '
               'over the faster form\'s: the per-element kernel 1.00, the '
               'slot form 1.29-2.01 (local run, 2026-12-26)'),
    FormChoice((True, 6, 6, 10, True), (Datatype.F32,), ('sm_86',),
               'element',
               'the elastic derivative at o3 in F32 on an RTX A5000, times '
               'over the faster form\'s: the per-element kernel 1.00, the '
               'slot form 1.16 (local run, 2026-12-26)', columns=MANY),
    FormChoice((True, 9, 9, 20, True), (Datatype.F32,), ('sm_86',), 'slots',
               'the acoustic derivative at o4 in F32 on an RTX A5000, times '
               'over the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.21 (local run, 2026-12-26)', columns=FEW),
    FormChoice((True, 18, 18, 84, True), (Datatype.F32,), ('sm_86',),
               'slots',
               'the elastic derivative at o7 in F32 on an RTX A5000, its '
               'stars sparse, times over the faster form\'s: the slot form '
               '1.00, the per-element kernel 2.33 (local run, 2026-12-26)',
               columns=MANY),
    FormChoice((False, 1, 1, 35, False), (Datatype.F32,), ('sm_86',),
               'slots',
               'the fluxes of one face with one operator at o5 in F32 on an '
               'RTX A5000, times over the faster form\'s: the slot form '
               '1.00-1.04, 1.01 on the mean, the per-element kernel '
               '1.01-1.16, 1.05 on the mean (local run, 2026-12-26)'),
    # SeisSol's fluxes as its master exports them (December 2026): the slot
    # form against the faster of the two per-element kernels, the operands
    # packed and not, elastic (`MANY` columns, nine) and acoustic (`FEW`,
    # four) at o4 to o8 -- the premultiplied matrices without the rounding's
    # entries, in F64 the sums scaled for short numbers
    # (`Options.short_literals`).  Ahead of the older rows of the same
    # signatures, which hold for what these leave.
    #
    # localFluxAll premultiplied: four faces, a mixing product and an
    # operator product each.  At o6 its operators hold 3836 nonzeros, with
    # the rounding's entries 7063.
    FormChoice((False, 4, 4, 56, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o6 in F32: the slot form 0.72 '
               'of the per-element kernel\'s time on GB200 and 0.67 on GH200, '
               'acoustic 0.34 and 0.38 (Horizon 150377, Vista 1261133); the '
               'tile 0.33 and 0.56 (Horizon 117336, Vista 1189236)',
               'slots', numbers=5000),
    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), TILE_ARCHS, 'slots',
               'localFluxAll premultiplied at o6 in F64: the slot form 0.65 '
               'of the per-element kernel\'s time on GB200 and 0.83-0.87 on '
               'GH200 past 65536 elements (Horizon 152949, Vista 1264881), '
               'acoustic 0.19 and 0.45 (Horizon 150377, Vista 1261133)',
               numbers=5000),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'localFluxAll premultiplied at o8 in F32 on GB200, up to 6996 '
               'nonzeros an operator (`LANE_LITERAL_CAP`): the slot form 0.92 '
               'of the per-element kernel\'s time, acoustic 0.54 (Horizon '
               '150915); the tile 0.22 (Horizon 117336)', 'slots'),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'localFluxAll premultiplied at o8 in F32 on GH200, acoustic: '
               'the slot form 0.76 of the per-element kernel\'s time (Vista '
               '1261136); elastic the tile 0.57 (Vista 1189236)', 'slots',
               columns=FEW),
    # localFluxAll with its matrices in two factors: four faces, a mixing
    # product and two operator products each.  On GB200 the slot form as it
    # mixes the element on each face, not on its own rows
    # (`reassociate.fewest`): times over the faster form's, the geometric
    # mean from 512 to 262144 elements, of the slot form behind the rounds
    # `DISPATCH_CHOICES` gives it and of the per-element kernel alone.
    FormChoice((False, 4, 8, 56, False), (Datatype.F64,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o6 in F64 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.79; acoustic 1.00 and 2.05 (Horizon 157569)'),
    FormChoice((False, 4, 8, 84, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o7 in F32 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.31; acoustic 1.00 and 1.75 (Horizon 157569)'),
    FormChoice((False, 4, 8, 120, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'localFluxAll in two factors at o8 in F32 on GB200, times over '
               'the faster form\'s: the slot form 1.00, the per-element '
               'kernel 1.12; acoustic 1.02 and 1.09 (Horizon 157570)'),
    FormChoice((False, 4, 8, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'localFluxAll in two factors at o8 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.11, that kernel 1.00; acoustic 1.00 and '
               '1.25 (Horizon 157570)', columns=MANY),
    # The fluxes of one face on GB200, measured with the slot form's 32 bytes
    # an access and both forms' second functions (`Options.slot_access`,
    # `ceiling`), every kernel in both forms from 256 to 262144 elements:
    # nodalFlux of the nodal branch (Horizon 155843), and eight of the sixteen
    # relations of neighboringFlux in each factorization (Horizon 155882).
    # What a row says of a kind of kernel is the geometric mean over the
    # batches of its time over the faster form's at each: of the slot form
    # behind the per-element kernel's rounds that `DISPATCH_CHOICES` gives it,
    # and of the per-element kernel alone.  The slot form lost at the operators
    # of the most nonzeros and of the fewest -- it takes every nonzero as a
    # multiply-add, and the per-element kernel packs the sparsest ones --, and
    # at nodalFlux from o6 on in F64 and o7 in F32, dense operators all; the
    # viscoelastic one, 15 columns from nine, from o5 on in F64.
    FormChoice((False, 1, 1, 35, False), (Datatype.F64,), ('sm_100',),
               'element',
               'the viscoelastic nodalFlux at o5 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.14, that kernel 1.00; in F32 1.00 and '
               '1.18 (Horizon 157595)', columns=MORE),
    FormChoice((False, 1, 1, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'the viscoelastic nodalFlux at o7 in F64 on GB200, times over '
               'the faster form\'s: the slot form behind a round of the '
               'per-element kernel 2.39, that kernel 1.00; in F32 1.01 and '
               '1.02 (Horizon 157595)', columns=MORE),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'nodalFlux at o6 in F32 on GB200, times over the faster '
               'form\'s: the slot form 1.01, the per-element kernel 1.08; '
               'acoustic 1.00 and 1.31 (Horizon 155843)', work=1848),
    FormChoice((False, 1, 1, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'nodalFlux at o7 in F64 on GB200, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 2.27, that kernel 1.00; acoustic 1.90 and 1.03 '
               '(Horizon 155843)', work=3528),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_100',),
               'element',
               'nodalFlux at o7 in F32 on GB200, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 1.35, that kernel 1.00; acoustic 1.04 and 1.19 '
               '(Horizon 155843)', work=3528, columns=MANY),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'nodalFlux at o8 on GB200: the tile 0.445 of the per-element '
               'kernel\'s time (Horizon 133292); times over the faster '
               'form\'s: the slot form behind a round of that kernel 1.51, '
               'that kernel 1.00 (Horizon 155843)', 'element', work=7320,
               columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'element',
               'neighboringFlux[0] premultiplied at o6 on GB200, 552 '
               'nonzeros, times over the faster form\'s: the slot form '
               '1.09-1.10, the per-element kernel 1.00; acoustic 1.00-1.01 '
               'and 1.15-1.17 (Horizon 155882)', work=3136, numbers=600,
               columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o6 on GB200, 686 to 1946 '
               'nonzeros, times over the faster form\'s: the slot form '
               '1.00-1.02, the per-element kernel 1.03-1.36 (Horizon '
               '155882)', work=3136, numbers=2000, columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'element',
               'neighboringFlux premultiplied at o6 on GB200, 2214 nonzeros '
               'and more, times over the faster form\'s: the slot form '
               '1.05-1.08, the per-element kernel 1.00 (Horizon 155882)',
               work=3136, columns=MANY),
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o6 on GB200, acoustic, '
               'times over the faster form\'s: the slot form 1.00-1.02, the '
               'per-element kernel 1.12-1.69 (Horizon 155882)', work=3136),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_100',),
               'element',
               'neighboringFlux[0] premultiplied at o7 in F32 on GB200, 1074 '
               'nonzeros, times over the faster form\'s: the slot form 1.05, '
               'the per-element kernel 1.00; acoustic 1.00 and 1.15 (Horizon '
               '155882)', work=7056, numbers=1200, columns=MANY),
    FormChoice((False, 1, 1, 84, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux premultiplied at o7 on GB200, 1344 nonzeros '
               'and more, and in F64 1074, times over the faster form\'s: the '
               'slot form 1.00-1.07, the per-element kernel 1.01-1.70; '
               'acoustic 1.00-1.04 and 1.15-2.09 (Horizon 155882)',
               work=7056),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, '
               'acoustic, 1936 and 2430 nonzeros, times over the faster '
               'form\'s: the slot form 1.00-1.03, the per-element kernel '
               '1.30-2.09, at 12466 of them 1.24 and 1.00 (Horizon 155882); '
               'up to 6996 the slot form 0.35-0.65 of that kernel\'s time '
               '(Horizon 150379, 150915); the tile of [0], elastic, 0.706 '
               'of it (Horizon 117336)', 'slots', work=14400, numbers=7000,
               columns=FEW),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, 1936 and '
               '2430 nonzeros, times over the faster form\'s: the slot form '
               '1.00 and 1.05, the per-element kernel 1.15 and 1.90 (Horizon '
               '155882); the tile of [0] 0.706 of that kernel\'s time '
               '(Horizon 117336)', 'slots', work=14400, numbers=4400),
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 in F32 on GB200, 6996 '
               'nonzeros and more, acoustic 7820 and more, times over the '
               'faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.23-1.36, that kernel 1.00 (Horizon '
               '155882); the tile of [0] 0.706 of its time (Horizon 117336)',
               'element', work=14400),
    # neighboringFlux in two factors, and the viscoelastic fluxes of a face,
    # 15 columns from the element's nine: localFluxExt with two operators and
    # neighborFluxExt with three.  The slot form mixes nine columns of the
    # face, as localFluxAll's above; its times behind the rounds of
    # `DISPATCH_CHOICES`.
    FormChoice((False, 1, 2, 56, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o6 in F64 on GB200, 248 '
               'and 252 nonzeros, times over the faster form\'s: the slot '
               'form behind a round of the per-element kernel 1.12-1.13, that '
               'kernel 1.01-1.02, at 728 of them 1.00 and 1.05; acoustic '
               '1.02-1.04 and 1.13-1.14 (Horizon 157569, 157636)', numbers=500,
               columns=NINE),
    FormChoice((False, 1, 2, 56, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o6 on GB200, times over the '
               'faster form\'s: the slot form 1.00-1.06, the per-element '
               'kernel 1.05-1.30 (Horizon 157569, 157611, 157636); the '
               'viscoelastic localFluxExt 1.03 and 1.04-1.08 (Horizon '
               '157595)'),
    FormChoice((False, 1, 2, 84, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o7 in F64 on GB200, 414 and '
               '420 nonzeros, times over the faster form\'s: the slot form '
               'behind a round of the per-element kernel 1.00 and 1.16, that '
               'kernel 1.05 and 1.00; at 1404 of them 1.01 and 1.05; acoustic '
               '1.00-1.01 and 1.04-1.13 (Horizon 157569, 157636)', numbers=500,
               columns=NINE),
    FormChoice((False, 1, 2, 84, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o7 on GB200, times over the '
               'faster form\'s: the slot form 1.00-1.06, the per-element '
               'kernel 1.00-1.36 (Horizon 157569, 157612, 157636); the '
               'viscoelastic localFluxExt 1.01-1.02 and 1.04-1.13 (Horizon '
               '157595)'),
    FormChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o8 in F64 on GB200, times '
               'over the faster form\'s: the slot form behind a round of the '
               'per-element kernel 1.00 in three of the relations measured '
               'and 1.10-1.29 in five, that kernel 1.04-1.14 and 1.00 '
               '(Horizon 157745, 157788)', columns=NINE),
    FormChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
               'element',
               'neighboringFlux in two factors at o8 in F64 on GB200, '
               'acoustic, 652 to 2514 nonzeros, times over the faster '
               'form\'s: the slot form behind a round of the per-element '
               'kernel 1.11-1.14, that kernel 1.00 (Horizon 157745, 157788)',
               numbers=2600, columns=FEW),
    FormChoice((False, 1, 2, 120, False), (Datatype.F32, Datatype.F64),
               ('sm_100',), 'slots',
               'neighboringFlux in two factors at o8 on GB200, in F32 and '
               'acoustic, times over the faster form\'s: the slot form '
               '1.00-1.13, the per-element kernel 1.00-1.77 (Horizon '
               '157743-157745, 157788); the viscoelastic localFluxExt '
               '1.00-1.02 and 1.07-1.09'),
    # neighboringFlux premultiplied, a face: one mixing product, one operator
    # product.  Each of the sixteen relations of a face to its neighbor's is a
    # kernel of its own, its operator from 104 (`[0]`) to 338 nonzeros at o4,
    # 257 to 1045 at o5, 552 to 2698 at o6, 1074 to 6090 at o7 and 1936 to
    # 12482 at o8.
    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), ('sm_100',),
               'slots',
               'neighboringFlux premultiplied at o8 in F64 on GB200, 1936 and '
               '2430 nonzeros, times over the faster form\'s: the slot form '
               'of [0] 1.00 and of [1] 1.13, the per-element kernel 1.12 and '
               '1.99 (Horizon 155882); [11], 6996 nonzeros, 1.17x that '
               'kernel\'s time (Horizon 151954)', work=14400, numbers=4400),
    # The time derivative, an order a phase, its stars stored dense.  In F64
    # `auto`'s rule, the slot form, as for the volume at o8 -- no faster than
    # d before its sums were scaled for short numbers
    # (`Options.short_literals`), and since then the derivative 0.57 of d's
    # time at o6 on GH200, 0.81 and 0.70 at o8 on GB200 and GH200, the
    # volume at o8 0.76 and 0.63 (Horizon 150321, Vista 1260958).
    FormChoice((True, 21, 21, 120, False), (Datatype.F32,), ('sm_100',),
               'slots',
               'the derivative at o8 in F32 with its stars dense on GB200, '
               'its columns held in registers: the slot form 1.01 of the '
               'faster form\'s time from 256 to 262144 elements, the '
               'per-element kernel 1.24 (Horizon 156517)'),
    FormChoice((True, 21, 21, 120, False), (Datatype.F32,), None, 'element',
               'the derivative at o8 in F32 with its stars dense ran slower '
               'in the slot form than per element: 1.25x on GH200 (Vista '
               '1173095), 1.10x on GB200 (Horizon 108215), and with its '
               'columns held in registers 1.09-1.36x on GH200 past 4096 '
               'elements (Vista 1271265)'),
    # On sm_120, the derivative at o4 with its stars dense and sparse.
    FormChoice((True, 9, 9, 20, False), (Datatype.F32,), ('sm_120',),
               'element',
               'the derivative at o4 in F32 with its stars dense ran slower in '
               'the slot form than per element on sm_120, measured on a '
               'DRAM-bound consumer card (an RTX 5070 Laptop GPU, batch '
               '65536): 1.15x d in one round and 1.29x by the occupancy grid '
               '(the l9d package\'s local run, 2026-11-22), 1.12x under `auto` '
               '(the l9e package\'s, 2026-11-24) -- where it ran 0.57-0.80x of '
               'd\'s time on GH200 and GB200'),
    FormChoice((True, 9, 9, 20, True), (Datatype.F32,), ('sm_120',),
               'element',
               'the derivative at o4 in F32 with its stars sparse ran slower in '
               'the slot form than per element on sm_120, measured on a '
               'DRAM-bound consumer card (an RTX 5070 Laptop GPU, batch '
               '65536): 1.11x d in one round and 1.22x by the occupancy grid '
               '(the l9d package\'s local run, 2026-11-22), 1.01x under `auto`, '
               'within the run\'s noise (the l9e package\'s, 2026-11-24) -- '
               'where it ran 0.41-0.88x of d\'s time on GH200 and GB200'),
    # The volume, its stars dense: the slot form at o6, the tile from o8.
    FormChoice((False, 3, 3, 56, False), (Datatype.F32,), TILE_ARCHS,
               'slots',
               'the volume at o6 with its stars dense: the slot form 0.43 of '
               'd\'s time on GH200 and 0.40 on GB200, the tile 0.79 and 0.42 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 120, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o8 with its stars dense: the tile 0.48 of d\'s '
               'time on GH200 and 0.29 on GB200, the slot form 0.83 and 0.59 '
               '-- waiting on instruction fetch, 183 KB of code past the '
               'instruction cache (Vista 1173095, Horizon 108215)',
               'slots'),
    FormChoice((False, 3, 3, 220, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o10 with its stars dense: the tile 0.29 of d\'s '
               'time on GH200 (Vista 1169572) and 0.14 on GB200 (Horizon '
               '107520); the slot form refuses it, kDivM past its literals',
               'element'),
    FormChoice((False, 3, 3, 364, False), (Datatype.F32,), TILE_ARCHS,
               'tile',
               'the volume at o12 with its stars dense: the tile 0.12 of d\'s '
               'time on GH200 (Vista 1169572) and 0.10 on GB200 (Horizon '
               '107520); the slot form refuses it, kDivM past its literals',
               'element'),
    # The volume, its stars sparse as SeisSol's GPU builds store them.
    FormChoice((False, 3, 3, 20, True), (Datatype.F32,), TILE_ARCHS, 'slots',
               'the volume at o4 with its stars sparse: the slot form 0.50 of '
               'd\'s time on GH200 and 0.32 on GB200, the tile 1.59 and 0.81 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 56, True), (Datatype.F32,), TILE_ARCHS, 'slots',
               'the volume at o6 with its stars sparse: the slot form 0.41 of '
               'd\'s time on GH200 and 0.33 on GB200, the tile 0.81 and 0.43 '
               '(Vista 1173095, Horizon 108215)'),
    FormChoice((False, 3, 3, 120, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o8 with its stars sparse: the tile 0.51 of d\'s '
               'time on GH200 and 0.29 on GB200, the slot form 0.73 and 0.53 '
               '(Vista 1173095, Horizon 108215)',
               'slots'),
    # o10 and o12 with the stars sparse: the tile, the dense twins' plan --
    # where without a row the slot form's refusal left them the per-element
    # kernel.
    FormChoice((False, 3, 3, 220, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o10 with its stars sparse, as SeisSol\'s GPU '
               'builds store them: the tile 0.24 of d\'s time on GH200 and '
               '0.11 on GB200 (Vista 1188269, Horizon 116133), its dense '
               'twin\'s plan, the stars read sparse; the slot form refuses it, '
               'kDivM past its literals',
               'element'),
    FormChoice((False, 3, 3, 364, True), (Datatype.F32,), TILE_ARCHS, 'tile',
               'the volume at o12 with its stars sparse, as SeisSol\'s GPU '
               'builds store them: the tile 0.12 of d\'s time on GH200 and '
               '0.083 on GB200 (Vista 1188269, Horizon 116133), its dense '
               'twin\'s plan, the stars read sparse; the slot form refuses it, '
               'kDivM past its literals',
               'element'),
    # localFluxAll premultiplied, as SeisSol's GPU builds run it: four faces,
    # a mixing product and an operator product each.
    FormChoice((False, 4, 4, 56, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o6, SeisSol\'s own kernel: the '
               'tile 0.33 of d\'s time on GB200 and 0.56 on GH200, the slot '
               'form 1.26x and 1.50x (Horizon 117336, Vista 1189236); on the '
               'twins the tile 0.50 and 0.60, its faces written out, the slot '
               'form 1.29x and 1.54x (Horizon 108215, Vista 1173095)',
               'element'),
    FormChoice((False, 4, 4, 120, False), (Datatype.F32,), ('sm_90',), 'tile',
               'localFluxAll premultiplied at o8 on GH200, SeisSol\'s own '
               'kernel: the tile 0.57 of d\'s time (Vista 1189236), the slot '
               'form 1.12x (Vista 1261134); on the twin the tile 0.57, its '
               'faces written out (Vista 1173095)',
               'element'),
    FormChoice((False, 4, 4, 220, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o10: the tile 0.34 of d\'s time '
               'on GH200 and 0.23 on GB200, its faces written out; the slot '
               'form refuses (Vista 1173095, Horizon 108215)',
               'element'),
    FormChoice((False, 4, 4, 364, False), (Datatype.F32,), TILE_ARCHS, 'tile',
               'localFluxAll premultiplied at o12: the tile 0.14 of d\'s time '
               'on GH200 and 0.066 on GB200, its faces written out; the slot '
               'form refuses (Vista 1173095, Horizon 108215)',
               'element'),
    # SeisSol's DR fluxes on the nodal branch at o6, of neighboringFlux's
    # signature (the nodal study's M2 and M3; Horizon 133292, Vista 1216364):
    # localFluxNodal (56 x 21 = 1176) per element in F32 and F64, nodalFlux
    # (56 x 33 = 1848) in F64 -- in F32 `auto`'s rule, the slot form.
    FormChoice((False, 1, 1, 56, False), (Datatype.F32, Datatype.F64), None,
               'element',
               'localFluxNodal at o6, SeisSol\'s DR flux on the nodal branch: '
               'the slot form 1.053x d\'s time on GB200 and 1.051x on GH200 in '
               'F32, 1.201x and 1.461x in F64 (Horizon 133292, Vista 1216364)',
               work=1176),
    FormChoice((False, 1, 1, 56, False), (Datatype.F64,), None, 'element',
               'nodalFlux at o6 in F64, SeisSol\'s DR flux on the nodal branch: '
               'the slot form 1.227x d\'s time on GB200 and 1.516x on GH200 '
               '(Horizon 133292, Vista 1216364)', work=1848),
    # For every size of its signature: SeisSol's DR fluxes on the nodal
    # branch at o8, a half to a sixth of this row's work, ran fastest on the
    # tile too -- nodalFlux 0.445 of d's time, localFluxNodal[0] and [1]
    # 0.429, the Bernstein basis' nodalFlux 0.865, where the slot form ran
    # 0.838, 0.838, 0.813 and 1.245 (Horizon 133292, the nodal study's M1).
    FormChoice((False, 1, 1, 120, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o8 on GB200, SeisSol\'s own '
               'kernel (the seissol63 set): the tile 0.706 of d\'s time, the '
               'slot form 0.910 (Horizon 117336) -- on the synthetic twin the '
               'tile ran 1.18x (Horizon 108215).  The viscoelastic '
               'neighborFluxExt at o8 has the same signature: the tile '
               'declines it and the slot form refuses it (an intermediate '
               'mixed), so it stays per element through the fallback',
               'slots'),
    FormChoice((False, 1, 1, 220, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o10 on GB200: the tile 0.68 '
               'of d\'s time (Horizon 108215); the slot form refuses',
               'element'),
    FormChoice((False, 1, 1, 364, False), (Datatype.F32,), ('sm_100',),
               'tile',
               'neighboringFlux premultiplied at o12 on GB200: the tile 0.28 '
               'of d\'s time (Horizon 108215); the slot form refuses',
               'element'),
    # SeisSol's own kernels (the seissol63 set, captures-seissol63 55142eb3,
    # 262144 elements; Horizon 117336, Vista 1189236): the fluxes in F64,
    # which `auto`'s rule took in the slot form, slower there.
    FormChoice((False, 4, 4, 56, False), (Datatype.F64,), None, 'element',
               'localFluxAll premultiplied at o6 in F64 ran slower in the slot '
               'form than per element: 1.11x on GB200 and 2.16x on GH200 '
               '(Horizon 117336, Vista 1189236); with its sums scaled for '
               'short numbers and without the rounding\'s entries, elastic on '
               'GH200, 0.94 at 262144 elements and up to 2.1x at small '
               'batches (Vista 1261133)'),
    FormChoice((False, 1, 1, 120, False), (Datatype.F64,), None, 'element',
               'neighboringFlux premultiplied at o8 in F64 ran slower in the '
               'slot form than per element: 1.73x on GB200 and 1.98x on GH200 '
               '(Horizon 117336, Vista 1189236)'),
    # SeisSol's kernels on the nodal branch that `auto`'s rule took in the
    # slot form, slower there on GB200 and GH200 (the nodal study's M3;
    # Horizon 133292, Vista 1216364), each at its own operator work: the
    # plasticity's conversions and the DR's addVelocity.
    FormChoice((False, 0, 1, 56, False), (Datatype.F64,), None, 'element',
               'plConvertToModal at o6 in F64 (56 x 79): the slot form 1.791x '
               'd\'s time on GB200 and 3.061x on GH200, where in F32 it ran '
               '0.789 and 0.825 (Horizon 133292, Vista 1216364)', work=4424),
    FormChoice((True, 0, 1, 79, False), (Datatype.F32,), ('sm_100',), 'slots',
               'plConvertToNodal at o6 in F32 (79 x 56) on GB200, without '
               'padding: the slot form 0.76x the per-element kernel\'s time at '
               '262144 elements, behind two rounds of it (Horizon 157282)',
               work=4424),
    FormChoice((True, 0, 1, 79, False), (Datatype.F32, Datatype.F64), None,
               'element',
               'plConvertToNodal at o6 (79 x 56): the slot form 1.773x d\'s '
               'time in F32 on GH200 (Vista 1216364), 1.73x in F64 on GB200 '
               '(Horizon 150529)', work=4424),
    FormChoice((False, 0, 1, 36, False), (Datatype.F64,), None, 'element',
               'addVelocity at o8 in F64 (36 x 120), SeisSol\'s DR on the nodal '
               'branch: the slot form 1.037x d\'s time on GB200 and 1.993x on '
               'GH200, its build spilling 128 and 136 bytes (Horizon 133292, '
               'Vista 1216364)', work=4320),
)


@dataclass(frozen=True)
class SplitChoice:
    """Where `Options.accuracy` `ffma`'s `auto` takes the high-order tile in
    a split of FFMA's class or better over the tile row's fallback
    (`FORM_CHOICES`, `auto_plan`, `ffma_split`): the section
    (`slot_signature`), its element types, the architectures by prefix,
    the split (`SPLITS`), and the measurement -- the tile in the split and
    the fallback, each against its job's per-element kernel."""
    signature: Tuple[bool, int, int, int, bool]
    dtypes: Tuple[Datatype, ...]
    archs: Tuple[str, ...]
    split: str
    why: str


#: The tile rows (`FORM_CHOICES`) whose tile `accuracy=ffma` would take in a
#: split, over the row's fallback: the first row that matches.  Empty: on
#: NVIDIA no split is of FFMA's class.  The engines truncate every sum
#: toward zero, so a split's error has a sign -- the tz2 model's beta, the
#: error along the result, -2.6e-8 for the least of the tile's plans at o8
#: -- and adds up over a run's time steps where FFMA's rounding to nearest
#: does not: `better`'s tile, 0.4 to 0.8 of FFMA's error a kernel, landed
#: near ffma's distance from F64 over whole SeisSol runs at o8 but 40 times
#: it in the fault's Vr at o6 (Horizon 135230, 135913).  The rows it held
#: (the volume at o8 to o12 on GB200 in 6xbf16/block, at o10 and o12 on
#: GH200 in 6xbf16/2) did not fire on SeisSol's builds besides, whose stars
#: are stored sparse.  A row comes back with a split whose sums do not
#: truncate -- slices on a common exponent, whose K-sums the accumulator
#: holds exactly -- or with whole runs against F64 that put the split at
#: FFMA's distance, at the orders and on the targets it names.
FFMA_SPLITS: Tuple[SplitChoice, ...] = ()

#: The output's rows past which a section counts as long for the slot form's
#: grid (`slot_one_round`): o6's 56 and not o4's 20.
SLOT_AHEAD_ROWS = 32

#: The registers a column of the output takes up to which the slot form reads
#: it ahead of its walk (`slot_read`): of a chained section or one that mixes
#: on four faces, and of any other.
SLOT_HELD = (56, 84)

#: The architectures, by prefix, whose own measurement the slot form's grid
#: follows where it differs from GB200's (`slot_one_round`): GH200's.  Every
#: other target takes GB200's, measured as well, and the newer of the two.
SLOT_GH200_RULES = ('sm_90',)


def _slot_shape(section: GroupSection) -> Tuple[bool, bool]:
    """What the slot form's grid goes by (`slot_one_round`): whether a
    section holds the columns its operator steps compute -- the fluxes'
    faces, the derivative's orders, an operator step's output read by a later
    product -- and whether its output is long (`SLOT_AHEAD_ROWS`)."""
    cones = Cones(section)
    held = any((cones.source(p) is not None
                and cones.source(p).kind is Kind.OPERATOR)
               for step in section.steps for p in step.products)
    return held, cones.rows[1] > SLOT_AHEAD_ROWS


def _gh200_rules(context) -> bool:
    arch = str(getattr(context.target.hw, 'model', ''))
    return any(arch.startswith(a) for a in SLOT_GH200_RULES)


#: Where a lane's accesses of 32 bytes lose to those of 16 (`slot_widths`):
#: SeisSol's flux over an element's own four faces in one section -- a mixing
#: product each --, whose rows read stay in registers over all of them.  By
#: the operator products of a face -- one where its matrices are multiplied
#: ahead, two where they are not --, the element type and the output's
#: columns, the rows of the output from which on.  Over the time with 16 bytes
#: on GB200, in launches of 2048 to 4096, 8192 to 16384 and from 65536
#: elements on (Horizon 157672 to 157674):
SLOT_NARROW = (
    # 1.57, 2.04 and 2.27 at o6, where the compiler spills 2 kB a lane for
    # it, 0.97, 1.07 and 1.17 at o7 and 1.12, 1.02 and 0.97 at o8.
    (1, Datatype.F64, MANY, 56),
    # 1.10, 1.66 and 1.91 at o7, acoustic, and 0.90, 1.00 and 0.97 at o8.
    (1, Datatype.F64, FEW, 84),
    # 1.12, 1.27 and 1.27 at o7; at o8 0.98, 0.98 and 0.97.
    (1, Datatype.F32, MANY, 84),
    # 0.94, 1.01 and 1.06 at o7 and 1.04, 0.99 and 0.99 at o8; acoustic
    # 0.97, 1.16 and 1.43, and 1.01, 0.94 and 0.96.  At o6 0.92, 0.85 and
    # 0.81.
    (2, Datatype.F64, (1, 32), 84))


def _slot_narrow(section: GroupSection) -> bool:
    """Whether `SLOT_NARROW` has a row for the section.  The nodal branch's
    corrector mixes over four faces as well, a trace of each and not the
    element's rows (`lanes_only`): 0.91 of the time with 32 bytes at o6 in
    F64."""
    chained, mixing, operators, rows, _ = slot_signature(section)
    if chained or mixing != 4 or lanes_only(section) is not None:
        return False
    return any(operators == factors * mixing and dtype is section.dtype
               and rows >= least
               and columns[0] <= output_columns(section) <= columns[1]
               for factors, dtype, columns, least in SLOT_NARROW)


def slot_widths(section: GroupSection, context) -> Tuple[int, ...]:
    """How many rows of a column a lane of the slot form takes in one access,
    the widest first (`Options.slot_access`)."""
    size = section.dtype.size()
    asked = context.get_user_options().slot_access
    most = context.target.widest_access if asked == 'auto' else int(asked)
    if asked == 'auto' and most > 16 and _slot_narrow(section):
        most = 16
    return tuple(max(1, n // size) for n in (32, 16) if n <= most)


def slot_part(section: GroupSection, context, chained: bool = False) -> int:
    """How many rows at a time a pass of the slot form computes the
    intermediates it mixes (`Options.slot_part`), 0 for all: where every step
    into the output mixes one, and under `auto` in a phase of a `chained`
    section alone, whose later phases need the registers."""
    asked = context.get_user_options().slot_part
    if asked == 'off' or not all(
            step.kind is Kind.MIXING and all(
                p.first.tensor.is_tmp for p in step.products)
            for step in Cones(section).outputs):
        return 0
    return int(chained) if asked == 'auto' else asked


def slot_ahead(section: GroupSection, context) -> bool:
    """Whether a trip of the slot form reads the small operands of all its
    products at its head, a fence of the schedule behind the reads
    (`_SlotTrip.ahead`): a flux over several faces that mixes the element on
    each, behind the operator that takes it there (`reassociate.fewest`).
    Read where they are used they are a wait for memory a face, one behind
    the other.

    localFluxAll in two factors on GB200, elastic and acoustic, the time over
    that with the reads where they are used (Horizon 157568-157570): with a
    column of the output in up to 112 registers (`SLOT_AHEAD`) -- up to o6,
    and o7 in F32 -- 0.87 to 0.92 in launches of up to 2048 elements and 0.96
    to 1.00 in larger ones, 0.87 to 1.01 a kernel; past that 0.97 to 1.04,
    1.19 at o7 in F64.  On GH200, the mean from 256 to 131072 elements
    (Vista 1272037): 0.75 to 0.80 at o4 in F32 and 0.93 in F64, 0.92 to 0.94
    and 1.01 at o5, 0.94 to 0.98 and 0.95 at o6, where an acoustic element's
    took 1.07 in F32; past that 0.95 to 1.04."""
    most = next((rows.get(section.dtype.size(), 0)
                 for arch, rows in SLOT_AHEAD.items()
                 if _architecture(context).startswith(arch)), 0)
    first, last = Cones(section).rows
    return (not section.chained and last - first <= most
            and mixed_projections(section) > 1)


def slot_read(section: GroupSection, context) -> str:
    """Where the slot form reads the output it adds into
    (`Options.slot_output_read`): as asked, and under `auto` by what the
    output's column held across the walk costs the section.

    Read ahead it comes in while the lane walks, and stays in registers for
    as long: that pays as long as they reach (`SLOT_HELD`), and a flux over
    one face that mixes what its operator took there (`mixed_projections`)
    reads ahead at any length.  Ahead over masked on GB200, 435 kernels of
    SeisSol at orders 2 to 8 in launches of up to 4096 elements and in
    larger ones (Horizon 157672 to 157675, 157692 and 157693):

        registers      20        40        56        84        112       240
        four faces     .90/.95   .94/.95   .97/.99   1.02/1.03 1.06/1.12 1.07/1.07
        chained        the same text                 1.04/1.00           1.08/1.05
        one, mixed     .84/.98   .86/.97   .94/1.03  .98/1.02  .96/.87   .68/.77
        others         .89/.95   .93/.98   .94/.98   .96/.97   1.00/1.02 1.09/1.19

    The rule leaves 1.007 of the better of the two in the mean, 1.063 at the
    worst.  On GH200, over 386 kernels in blocks of one warp, on data the
    cache does not hold (Vista 1271265), it leaves 1.011 in launches of 512
    to 4096 elements and 1.020 in larger ones, the best one of its form
    fitted there 1.011 and 1.013: a flux over one face at o8 in F64, 240
    registers, wants its output masked -- which `auto` builds per element."""
    asked = context.get_user_options().slot_output_read
    if asked != 'auto':
        return asked
    chained, mixing, _, rows, _ = slot_signature(section)
    if not chained and mixing == mixed_projections(section) == 1:
        return 'ahead'
    most = SLOT_HELD[0 if chained or mixing == 4 else 1]
    return 'ahead' if rows * section.dtype.size() <= 4 * most else 'masked'


def slot_one_round(group: Optional['ElementGroup'], context) -> bool:
    """Whether a kernel's grid covers the batch in one round where nobody
    asked (`Options.one_round_grid` `auto`): where it takes the slot form --
    on GH200 (`SLOT_GH200_RULES`) always, elsewhere where its section holds
    columns or its output is long (`_slot_shape`).  The occupancy grid is
    the alternative.

    One round saved on GH200 (Vista 1161223) the derivative 5-14 %, the
    volume 2-6 % at o4 and 4-8 % at o6 read masked, localFlux 7-9 % at o4 in
    F64 -- and cost localFluxAll 4 % at o4 in F64, the sparse-star volume
    3 % at o6 in F32.  On GB200 (Horizon 102368) it saved the volume 2-6 % at
    o6, localFlux and localFluxAll in F32 7-9 % at o4, localFlux in F64 5 %,
    the derivative 5-10 % at o6 in F32 and with the stars sparse -- and cost
    the volume 5 % at o4, the sparse-star volume 2-3 % at o4 and 3 % at o6
    in F32, the derivative 5 % at o6 in F64 with the stars dense,
    localFluxAll 5 % at o4 in F64; the derivative at o4 within 2 % either
    way."""
    if group is None or group.lanes is None or group.lanes.mapping is None:
        return False
    if _gh200_rules(context):
        return True
    held, long = _slot_shape(group.section)
    return held or long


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


def lanes_only_nvidia(section: GroupSection, context) -> bool:
    """Whether `section` is one only the lanes forms take (`lanes_only`) on
    a target of `auto`'s table (`AUTO_SLOT_TARGETS`): no row of
    `FORM_CHOICES` names it (`form_choice`), its own measurements decide
    (`lanes_only_decline`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return False
    return lanes_only(section) is not None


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


def lanes_only_kind(section: GroupSection) -> str:
    """Which of `LANES_ONLY_KINDS` a section only the lanes forms take is."""
    if mixes_intermediate(section):
        return 'projected' if mixed_projections(section) else 'mixed'
    if read_then_added(section) is not None:
        nowhere = any(unstored(step.dest) for step in section.steps)
        return 'summed' if nowhere else 'added'
    return 'copied' if section.chained else 'applied'


def lanes_only_row(kind: str, arch: str, dtype: Datatype, rows: int,
                   columns: int, lines: bool) -> Optional[LanesOnlyChoice]:
    """The first row of `LANES_ONLY_CHOICES` that holds for a section of
    `kind` on `arch` -- GH200's rows where that was not measured
    (`MEASURED`) --, in `dtype`, its output over `rows` rows and `columns`
    columns, written in whole `lines` or not, or None."""
    if not arch.startswith(MEASURED):
        arch = STAND_IN
    return next((row for row in LANES_ONLY_CHOICES
                 if row.kind == kind and arch.startswith(row.arch)
                 and dtype in row.dtypes and (lines or not row.lines)
                 and row.rows[0] <= rows <= row.rows[1]
                 and (row.columns is None
                      or row.columns[0] <= columns <= row.columns[1])), None)


def lanes_only_choice(section: GroupSection,
                      context) -> Optional[LanesOnlyChoice]:
    """The row of `LANES_ONLY_CHOICES` for `section`, one only the lanes
    forms take, on the context's target, or None."""
    return lanes_only_row(lanes_only_kind(section),
                          str(getattr(context.target.hw, 'model', '')),
                          section.dtype, Cones(section).rows[1],
                          output_columns(section), slot_lines(context))


def lanes_only_decline(section: GroupSection, context) -> Optional[str]:
    """Why `Options.multi_element` `auto` takes no slot form of `section`,
    a section only the lanes forms take on NVIDIA (`lanes_only_nvidia`):
    no row of `LANES_ONLY_CHOICES` holds for it.  None where one does, and
    for any other section or target."""
    if (not lanes_only_nvidia(section, context)
            or lanes_only_choice(section, context) is not None):
        return None
    return (f'a section only the lanes forms take that '
            f'{LANES_ONLY_KINDS[lanes_only_kind(section)]}, in '
            f'{section.dtype.name} over {Cones(section).rows[1]} rows and '
            f'{output_columns(section)} columns on '
            f'{getattr(context.target.hw, "model", "")}: `auto` takes its '
            f'slot form where it was measured to win alone '
            f'(`LANES_ONLY_CHOICES`)')


def table_rows(table: Tuple, context) -> List:
    """The rows of `table` (`FORM_CHOICES`, `DISPATCH_CHOICES`) that hold on
    the context's target, in the order they are asked: those that name its
    architecture or none.  On one that was not measured (`MEASURED`) the rows
    that name it, and behind them those that hold on GH200.  Rows measured
    with whole lines hold where the form writes them (`slot_lines`)."""
    arch = str(getattr(context.target.hw, 'model', ''))
    lines = slot_lines(context)
    table = [row for row in table if lines or not row.lines]
    named = [row for row in table
             if row.archs is not None and arch.startswith(row.archs)]
    if arch.startswith(MEASURED):
        return [row for row in table if row.archs is None or row in named]
    return named + [row for row in table
                    if row.archs is None or STAND_IN.startswith(row.archs)]


def form_choice(section: GroupSection, context) -> Optional[FormChoice]:
    """The first row of `FORM_CHOICES` that names the form of `section` on
    the context's target (`table_rows`) -- its signature, its element type,
    where the row states the operator work it measured, the section's own
    within `WORK_SPAN` of that (`operator_work`), where it states the
    columns it holds for, the output's among them (`output_columns`), where
    it states the least rows of the output, no fewer of them, and where it
    states the most nonzeros, no more of them (`operator_numbers`) -- or
    None.  The table is
    NVIDIA's (`AUTO_SLOT_TARGETS`): elsewhere `auto`'s rule is the vendor's own
    (`AUTO_LANES`).  None too for a section only the lanes forms take
    (`lanes_only_nvidia`): the table's rows measured none, its own
    measurements decide (`lanes_only_decline`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return None
    if lanes_only_nvidia(section, context):
        return None
    signature = slot_signature(section)
    work = numbers = None
    for entry in table_rows(FORM_CHOICES, context):
        if (_states(entry.signature, signature)
                and signature[3] >= (entry.least or 0)
                and section.dtype in entry.dtypes):
            if entry.work is not None:
                work = operator_work(section) if work is None else work
                if not (entry.work / WORK_SPAN <= work
                        <= entry.work * WORK_SPAN):
                    continue
            if entry.columns is not None and not (
                    entry.columns[0] <= output_columns(section)
                    <= entry.columns[1]):
                continue
            if entry.numbers is not None:
                numbers = (operator_numbers(section) if numbers is None
                           else numbers)
                if numbers > entry.numbers:
                    continue
            return entry
    return None


def slot_decline(section: GroupSection, context) -> Optional[FormChoice]:
    """The row of `FORM_CHOICES` that keeps `auto` off the slot form of
    `section` on the context's target -- the per-element kernel its form,
    or its fallback behind the tile -- or None."""
    entry = form_choice(section, context)
    if entry is not None and 'element' in (entry.form, entry.fallback):
        return entry
    return None


@dataclass(frozen=True)
class DispatchChoice:
    """A kind of section whose multi-element form `Options.multi_element`
    `auto` takes ran slower than the per-element kernel at small batches
    and faster at large ones: the launcher runs the per-element kernel up to
    `rounds` rounds of it -- as many times the elements, faces for a face
    kernel, of the blocks the device holds of it at once -- and the form
    past them (`Options.form_dispatch`, `dispatch_choice`).  In rounds, not
    in elements: a launch lasts as many turns as its grid takes over the
    batch, so the per-element kernel's time steps there, the form is the
    shorter launch from one of those steps on, and a device with fewer
    multiprocessors reaches the step at fewer elements.  `rounds` 0: the
    form at every batch, and no second kernel.

    `signature` as `FORM_CHOICES` keys a section (`slot_signature`), None
    for any value of a part of it.  Besides, where the row states them: the
    section's columns (`columns`, `FEW` or `MANY` of `output_columns`), the
    most rows of its output (`rows`), and that the form writes whole lines
    (`lines`, `FormChoice`).  Always: its element type, the
    architectures by prefix, and the form `auto` took (`plan_form`).  `why`:
    the kernels measured, and what the row's rounds cost them
    (`DISPATCH_CHOICES`).  A section only the lanes forms take on NVIDIA has
    its rounds from its own table (`LANES_ONLY_CHOICES`)."""
    signature: Signature
    dtypes: Tuple[Datatype, ...]
    archs: Tuple[str, ...]
    form: str
    rounds: int
    why: str
    columns: Optional[Tuple[int, int]] = None
    rows: Optional[int] = None
    lines: bool = False

    #: The table's name in the kernel's comment.
    table: ClassVar[str] = 'DISPATCH_CHOICES'


#: Where `Options.form_dispatch` builds the per-element kernel beside the
#: multi-element form `auto` takes, and up to how many rounds of it the
#: launcher runs it: the first row that matches (`dispatch_choice`); nowhere
#: else.  Measured on GB200 (Horizon 157743 to 157745 and 157788) and on GH200
#: (Vista 1273231, 1273343), under programmatic launch, SeisSol's kernels
#: elastic, acoustic and viscoelastic, F32 and F64 -- its master's volume,
#: derivative and fluxes at o4 to o8, the nodal branch's at o2 to o8 --, handed
#: over as SeisSol hands them over.  The per-element kernel the dispatch builds
#: (`generator.ELEMENT_OPTIONS`) and the form, launches one after another by
#: the wall clock -- an event resolves 2 us on GB200, as long as the shortest
#: launch lasts --, on GB200 from 512 to 262144 elements, each launch on
#: elements no cache holds, on GH200 from 256 to 131072, the smallest launches
#: on elements the L2 cache held.  A round is 1216 elements for the largest
#: kernels on GB200, 1056 on GH200, and ten times as many and more for the
#: smallest.
#:
#: Each `why` says what the row leaves: the dispatch's time over the faster
#: form's at each batch, the geometric mean of a kernel's batches, from the
#: least to the most of the kernels the row covers, and the form's alone, or a
#: round's where the row has none.  Over the 451 kernels measured on GB200 the
#: rows and the forms' (`FORM_CHOICES`, `LANES_ONLY_CHOICES`) leave 1.008 on
#: the mean, the slot form at every batch 1.082, behind one round 1.086, the
#: per-element kernel alone 1.383 and the best rounds of each 1.001.
#:
#: GH200's kernels were measured again on elements no cache holds, with one
#: launch at a time, two and three at once, weighed .5, .3 and .2 -- SeisSol
#: hands over the kernels of a step that do not wait for one another at the
#: same time --, and what the form writes in whole lines (`slot_lines`) so
#: (Vista 1273916, 1273951 and 1274544): over 436 of them the rows leave
#: 1.010, the slot form at every batch 1.174, behind one round 1.129, the
#: per-element kernel alone 1.194 and the best rounds of each 1.005.  Not among
#: them were the elastic neighboringFlux in two factors at o6, the acoustic
#: fluxes of one face at o7 and plConvertToModal without a mask, whose rows
#: state the first measurement's numbers.
#:
#: The crossing came down since a measurement before these (Horizon 151954,
#: Vista 1263411), for a flux of one face from eight rounds to two and less on
#: GB200: with a second function of more blocks (`ceiling`), blocks of one warp
#: (`SLOT_WARPS_ARCH`), the order of the products (`reassociate.fewest`) and on
#: GB200 32 bytes an access (`Options.slot_access`).  On GH200 most fluxes of
#: one face stay per element from o6 on, in F64 from o4 on: since the kernels
#: address their accesses by the lane (`HINTED_ACCESS_IS_ASM`) the per-element
#: one takes 0.92 to 0.95 of the time, and GB200's rows are older than that.
#: Nothing else a section says parts them further: the crossing follows the
#: time of a round of the per-element kernel against the form's first, and an
#: estimate of the two from the work and the memory missed them by more than
#: half.
DISPATCH_CHOICES: Tuple[DispatchChoice, ...] = (
    # -- GB200 (Horizon 157743-157745, 157788)
    # The derivative, an order a phase, and the plasticity's conversion to
    # nodal values, one operator product, their columns held in registers.
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 0,
                   'plConvertToNodal at o3 on GB200: the form at every batch '
                   'leaves 1.00, a round of the per-element kernel 1.07-1.12',
                   rows=14),
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 1,
                   'plConvertToNodal at o4 on GB200: leaves 1.00-1.01, the '
                   'form alone 1.01-1.06', rows=24),
    DispatchChoice((True, 0, 1, None, None), _F32_F64, ('sm_100',), 'slots', 2,
                   'plConvertToNodal at o5 and o6 on GB200: leaves 1.00-1.03, '
                   'the form alone 1.07-1.30'),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the elastic derivative at o4 to o8 on GB200: the form at '
                   'every batch leaves 1.00-1.01, a round of the per-element '
                   'kernel 1.00-1.16', columns=MANY),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the acoustic derivative at o4 and o5 on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.04-1.07', rows=35),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'the acoustic derivative at o6 to o8 on GB200: leaves '
                   '1.00-1.01, the form alone 1.00-1.18'),
    # The volume, elastic; the others take the last row.
    DispatchChoice((False, 3, 3, None, None), (Datatype.F64,), ('sm_100',),
                   'slots', 0,
                   'the elastic volume at o4 and o5 in F64 on GB200: the form '
                   'at every batch leaves 1.00-1.01, a round of the '
                   'per-element kernel 1.00-1.02', columns=MANY, rows=35),
    DispatchChoice((False, 3, 3, None, None), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'the elastic volume at o4 to o6 in F32 on GB200: the form '
                   'at every batch leaves 1.00, a round of the per-element '
                   'kernel 1.03-1.10', columns=MANY, rows=56),
    # localFluxAll, its matrices premultiplied (four operator products) and in
    # two factors (eight).
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'localFluxAll at o4 and o5 on GB200: the form at every '
                   'batch leaves 1.00, a round of the per-element kernel '
                   '1.00-1.12', rows=35),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'localFluxAll in two factors at o6 on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.02-1.05', rows=56),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'localFluxAll in two factors at o7 and o8 on GB200: leaves '
                   '1.00-1.02, the form alone 1.04-1.28'),
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'localFluxAll premultiplied at o6 on GB200: leaves '
                   '1.00-1.04, the form alone 1.00-1.12', rows=56),
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 2,
                   'the acoustic localFluxAll premultiplied at o7 and o8 on '
                   'GB200: leaves 1.00-1.01, the form alone 1.18-1.44',
                   columns=FEW),
    # The fluxes of one face: nodalFlux, and neighboringFlux premultiplied
    # (one operator product) and in two factors.
    DispatchChoice((False, 1, 1, None, False), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'nodalFlux at o2 to o4 in F32 on GB200, and neighboringFlux '
                   'premultiplied at o4: the form at every batch leaves '
                   '1.00-1.07, 1.01 on the mean, a round of the per-element '
                   'kernel 1.00-1.24, 1.08 on the mean', rows=20),
    DispatchChoice((False, 1, 1, None, False), (Datatype.F64,), ('sm_100',),
                   'slots', 0,
                   'nodalFlux at o2 in F64 on GB200: the form at every batch '
                   'leaves 1.00, a round of the per-element kernel 1.16-1.21',
                   rows=4),
    # In factors, the element mixed on the face (`reassociate.fewest`).
    DispatchChoice((False, 1, 3, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the viscoelastic neighborFluxExt on GB200: the form at '
                   'every batch leaves 1.00, a round of the per-element kernel '
                   '1.01-1.20'),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'the viscoelastic localFluxExt on GB200: the form at every '
                   'batch leaves 1.00-1.03, a round of the per-element kernel '
                   '1.00-1.25', columns=MORE),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 0,
                   'neighboringFlux in two factors at o4 and o5 on GB200: the '
                   'form at every batch leaves 1.00-1.02, a round of the '
                   'per-element kernel 1.00-1.18', rows=35),
    DispatchChoice((False, 1, 2, 120, False), (Datatype.F64,), ('sm_100',),
                   'slots', 2,
                   'the acoustic neighboringFlux in two factors at o8 in F64 '
                   'on GB200: leaves 1.00-1.13, 1.03 on the mean, the form '
                   'alone 1.14-1.34'),
    DispatchChoice((False, 1, 2, None, False), (Datatype.F32,), ('sm_100',),
                   'slots', 0,
                   'the elastic neighboringFlux in two factors at o6 to o8 in '
                   'F32 on GB200: the form at every batch leaves 1.00-1.05, a '
                   'round of the per-element kernel 1.00-1.10', columns=MANY),
    DispatchChoice((False, 1, 2, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'neighboringFlux in two factors at o6 to o8 on GB200, in '
                   'F64 and acoustic: leaves 1.00-1.06, the form alone '
                   '1.00-1.10'),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'nodalFlux and neighboringFlux premultiplied up to o5 on '
                   'GB200: leaves 1.00-1.08, 1.02 on the mean, the form alone '
                   '1.00-1.24', rows=35),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_100',),
                   'slots', 2,
                   'nodalFlux and neighboringFlux premultiplied at o6 to o8 '
                   'on GB200: leaves 1.00-1.05, 1.01 on the mean, the form '
                   'alone 1.05-1.51'),
    # Any other kernel.
    DispatchChoice((None, None, None, None, None), _F32_F64, ('sm_100',),
                   'slots', 1,
                   'the acoustic volume at o4 to o8 on GB200, the elastic one '
                   'at o6 to o8 in F64 and at o7 and o8 in F32, and the '
                   'elastic localFluxAll premultiplied at o7 and o8: leaves '
                   '1.00-1.06, the form alone 1.00-1.28'),
    # -- GH200 (Vista 1273231, 1273343)
    # The derivative, an order a phase, and the plasticity's conversion to
    # nodal values, one operator product, their columns held in registers.
    DispatchChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   0, 'plConvertToNodal at o3 on GH200: the form at every '
                      'batch leaves 1.00-1.02, a round of the per-element '
                      'kernel 1.04-1.05', rows=20, lines=True),
    DispatchChoice((True, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   1, 'plConvertToNodal at o4 and o5 on GH200, and at o6 in '
                      'F32: leaves 1.00-1.01, the form alone 1.01-1.29, the '
                      'per-element kernel alone 1.07-1.19', lines=True),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the elastic derivative at o3 to o8 on GH200: the form at '
                   'every batch leaves 1.00-1.06, 1.01 on the mean, a round '
                   'of the per-element kernel 1.04-1.26', columns=MANY),
    DispatchChoice((True, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the acoustic derivative at o4 and o5 on GH200: the form '
                   'at every batch leaves 1.02-1.04, a round of the '
                   'per-element kernel 1.05', rows=35),
    DispatchChoice((False, 3, 3, None, None), (Datatype.F32,), ('sm_90',),
                   'slots', 0,
                   'the elastic volume at o3 to o6 in F32 on GH200: the form '
                   'at every batch leaves 1.00, a round of the per-element '
                   'kernel 1.02-1.17', columns=MANY, rows=56),
    DispatchChoice((False, 3, 3, None, None), _F32_F64, ('sm_90',), 'slots',
                   0, 'the volume at o3 to o5 in F64 on GH200, and the '
                      'acoustic one at o4 and o5: the form at every batch '
                      'leaves 1.00-1.11, 1.02 on the mean, a round of the '
                      'per-element kernel 1.00-1.07', rows=35),
    # localFluxAll, its matrices premultiplied (four operator products) and in
    # two factors (eight).
    DispatchChoice((False, 4, None, None, False), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'localFluxAll at o3 to o5 on GH200: the form at every '
                   'batch leaves 1.00-1.12, 1.01 on the mean, a round of the '
                   'per-element kernel 1.00-1.26, 1.11 on the mean', rows=35),
    DispatchChoice((False, 4, 8, None, False), _F32_F64, ('sm_90',), 'slots',
                   0,
                   'the elastic localFluxAll in two factors at o6 on GH200: '
                   'the form at every batch leaves 1.00, a round of the '
                   'per-element kernel 1.03-1.08, that kernel alone 1.42-1.60',
                   columns=MANY, rows=56),
    DispatchChoice((False, 4, None, 120, False), _F32_F64, ('sm_90',),
                   'slots', 2,
                   'the acoustic localFluxAll at o8 on GH200: leaves 1.01, '
                   'the form alone 1.42-1.62, a round of the per-element '
                   'kernel 1.02-1.03',
                   columns=FEW),
    # The fluxes of one face, where `FORM_CHOICES` leaves them the form.
    DispatchChoice((False, 1, 2, 56, False), (Datatype.F32,), ('sm_90',),
                   'slots', 4,
                   'the elastic neighboringFlux in two factors at o6 in F32 '
                   'on GH200: leaves 1.01-1.06, a round of the per-element '
                   'kernel 1.02-1.13, that kernel alone 1.00-1.10',
                   columns=NINE),
    DispatchChoice((False, 1, 1, 84, False), (Datatype.F32,), ('sm_90',),
                   'slots', 12,
                   'the acoustic fluxes of one face at o7 in F32 on GH200, '
                   'nodalFlux and neighboringFlux premultiplied: leaves '
                   '1.00-1.03, a round of the per-element kernel 1.00-1.07, '
                   'the form alone 1.24-1.43, the per-element kernel alone '
                   '1.00-1.28',
                   columns=FEW),
    DispatchChoice((False, 1, None, None, False), _F32_F64, ('sm_90',),
                   'slots', 0,
                   'the other fluxes of one face at o2 to o5 in F32 on GH200, '
                   'and in F64 at o2 and o3: the form at every batch leaves '
                   '1.00-1.08, 1.02 on the mean, a round of the per-element '
                   'kernel 1.00-1.26, 1.08 on the mean'),
    # plConvertToModal, the plasticity's conversion back, where its launch
    # takes no mask of the elements (Vista 1271265): with one, as SeisSol
    # launches it, it stays per element.
    DispatchChoice((False, 0, 1, None, False), _F32_F64, ('sm_90',), 'slots',
                   0, 'plConvertToModal at o3 and o4 on GH200: the form at '
                      'every batch leaves 1.00, a round of the per-element '
                      'kernel 1.06-1.20',
                   rows=20),
    # Any other kernel.
    DispatchChoice((None, None, None, None, None), _F32_F64, ('sm_90',),
                   'slots', 1,
                   'the volume and localFluxAll at o6 to o8 on GH200, the '
                   'acoustic derivative from o6 on, and plConvertToModal at '
                   'o6: leaves 1.00-1.08, 1.02 on the mean, the form alone '
                   '1.00-1.36'),
)


def output_columns(section: GroupSection) -> int:
    """The columns of the output the section's steps span (`Cones.cols`):
    an element's quantities, nine elastic and four acoustic."""
    first, last = Cones(section).cols
    return last - first


def dispatch_rows(context) -> Tuple[DispatchChoice, ...]:
    """The rows of `DISPATCH_CHOICES` that may hold on the context's target
    (`table_rows`) at its element type: CUDA on NVIDIA
    (`AUTO_SLOT_TARGETS`)."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) not in AUTO_SLOT_TARGETS:
        return ()
    return tuple(entry for entry in table_rows(DISPATCH_CHOICES, context)
                 if context.fp_type in entry.dtypes)


def dispatch_choice(section: GroupSection, context,
                    form: Optional[str] = None):
    """The first row of `DISPATCH_CHOICES` that names `section` on the
    context's target (`dispatch_rows`): its element type, the form `auto`
    took (`plan_form`), what the row states of its signature and its output's
    columns and rows -- or for a section only the lanes forms take the row
    of its own table (`lanes_only_choice`).  None where there is none, and
    where that row gives the form every batch (`rounds` 0).  `form` None
    leaves the form out: what a generator asks before it builds, to know
    whether to keep a copy of the description for the per-element kernel."""
    if lanes_only_nvidia(section, context):
        choice = lanes_only_choice(section, context)
        return (choice if choice is not None and choice.rounds
                and form in (None, choice.form) else None)
    rows = [entry for entry in dispatch_rows(context)
            if section.dtype in entry.dtypes
            and (form is None or entry.form == form)]
    if not rows:
        return None
    signature = slot_signature(section)
    columns = output_columns(section)
    for entry in rows:
        if not _states(entry.signature, signature):
            continue
        if entry.columns is not None and not (
                entry.columns[0] <= columns <= entry.columns[1]):
            continue
        if entry.rows is not None and signature[3] > entry.rows:
            continue
        return entry if entry.rounds else None
    return None


def auto_takes(section: GroupSection,
               context) -> Tuple[Optional[Lanes], str]:
    """The lanes form's plan of `section` where `Options.multi_element`
    `auto` takes it on the context's target, or None and why not.

    On NVIDIA its slot form (`AUTO_SLOTS`), chained sections included,
    unless another form is asked for (`Options.multi_element_fma`) or a
    measurement declines it (`slot_decline`) -- a section only the lanes
    forms take by its own (`lanes_only_decline`).  Elsewhere the lanes form:
    where the target's vendor takes the section's element type
    (`AUTO_LANES`), the lanes form is not declined (`Options.
    multi_element_fma` `warp`), and the plan holds the output in one row
    range -- where it cuts more, each range computes again the rows of a
    value the others need too, which nothing has measured to pay yet."""
    vendor = getattr(context.target.hw, 'vendor', None)
    if (context.target.backend, vendor) in AUTO_SLOT_TARGETS:
        if section.dtype not in AUTO_SLOTS.get(vendor, ()):
            return None, (f'`auto` takes no {section.dtype.name} section on '
                          f'{vendor} (`AUTO_SLOTS`)')
        asked = context.get_user_options().multi_element_fma
        if asked not in ('auto', 'slots'):
            return None, (f'`auto` takes the slot form on {vendor}, and the '
                          f'{asked} form is asked for')
        decline = slot_decline(section, context)
        if decline is not None:
            return None, decline.why
        why = lanes_only_decline(section, context)
        if why is not None:
            return None, why
        return slots_plan(section, context)
    if section.chained:
        return None, ('`auto` takes no chained section: none is measured '
                      'yet')
    if section.dtype not in AUTO_LANES.get(vendor, ()):
        return None, (f'`auto` takes no {section.dtype.name} section on '
                      f'{vendor} (`AUTO_LANES`)')
    if context.get_user_options().multi_element_fma == 'warp':
        return None, ('`auto` takes the lanes form, and the warp form is '
                      'asked for')
    lanes, why = lanes_plan(section, context)
    if lanes is None:
        return None, why
    if len(lanes.ranges) > 1:
        return None, (f'the lanes form cuts the output into '
                      f'{len(lanes.ranges)} row ranges; `auto` takes one')
    return lanes, ''


def accuracy_asked(context) -> str:
    """The least accurate class the options let TensorForge choose
    (`Options.accuracy`, `pir.terms.ACCURACY_CLASSES`): `ffma` unless
    asked."""
    return getattr(context.get_user_options(), 'accuracy', 'ffma')


#: The splits' names in the kernel's words (`auto_plan`).
SPLIT_NAMES = {'3xtf32': '3xTF32', '6xbf16': '6xBF16',
               BF16X6_2: '6xBF16 of two accumulators',
               BF16X6_BLOCK: '6xBF16 of one accumulator a block'}


def split_plan(split: str, restart: int):
    """The plan of the tile's products in `split` (`pir.terms.TermPlan`),
    as `async_plan` takes it from a stage: 3xTF32's, 6xBF16's, 6xBF16's of
    two accumulators with D big drained every `restart` blocks of K, or of
    one accumulator a block (`restart` its own, 1)."""
    from tensorforge.backend.instructions.compute.primitives import nvidia
    if split == BF16X6_2:
        return bf16x6_2_plan(restart)
    if split == BF16X6_BLOCK:
        return BF16X6_BLOCK_PLAN
    return BF16X6_PLAN if split == '6xbf16' else nvidia.TF32_PLAN


def form_accuracy(form: str, section: GroupSection, context) -> str:
    """The class of a form's arithmetic on the context's target before it is
    lowered (`pir.terms.product_accuracy`): the high-order tile's, its split
    on the asynchronous engine (`tile_split`, `split_plan`) -- 3xTF32 but
    where the options or the accuracy class choose another; the FMA forms'
    and the per-element kernel's, FFMA's."""
    from tensorforge.backend.pir import terms
    if form != 'tile':
        return 'ffma'
    split = tile_split(context, section)
    return terms.product_accuracy(split_plan(split, tile_restart(context,
                                                                 split)),
                                  getattr(context.target.hw, 'vendor', None))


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


def auto_plan(section: GroupSection, context,
              declined: Optional[str] = None
              ) -> Tuple[Optional[ElementGroup], str]:
    """`Options.multi_element` `auto`'s group of `section`, or None and why
    not.  The form the first row of `FORM_CHOICES` names (`form_choice`):
    the high-order tile where the section takes it, the row's fallback
    where it does not; the per-element kernel where the row or its fallback
    says so.  `auto`'s rule (`auto_takes`) where no row names the section,
    or the row's form or its fallback is the slot form: the slot form on
    NVIDIA, the lanes form elsewhere.  The tile's row's fallback too where
    its arithmetic is below the class the options ask for
    (`Options.accuracy`, `form_accuracy`) -- its split the class's where
    the options choose none (`accuracy_split`) -- or splits F32 at all
    under `ffma-strict`; `auto`'s rule takes FFMA's class alone.  Under
    `better` the tile in 6xbf16/2 ahead of every form the table names, on
    the architectures it runs on, where its split is of the better class --
    the options choosing none, or one of it.  `declined`: why the tile
    declined the section where the options asked for it already (`plan`),
    so that it is not planned twice.

    A section that reads a tensor and then adds into it (`read_then_added`)
    alike where `AUTO_READ_THEN_ADDED` takes it -- the nodal branch's fused
    predictor by the derivative's rows, of its signature -- and its comment
    says so; None where that is off, under every accuracy class.  A section
    only the lanes forms take on NVIDIA by no row (`lanes_only_nvidia`),
    and in the slot form only where its own measurements say
    (`lanes_only_decline`)."""
    from tensorforge.backend.pir import terms
    added = read_then_added(section)
    if added is not None and not AUTO_READ_THEN_ADDED:
        return None, (f'`auto` takes no section that reads {added.alias} and '
                      f'then adds into it (`AUTO_READ_THEN_ADDED`)')
    asked = accuracy_asked(context)
    choice = form_choice(section, context)
    form = None if choice is None else choice.form
    arch = str(getattr(context.target.hw, 'model', ''))
    if form == 'tile' and not arch.startswith(TILE_ARCHS):
        # GH200's row on a target that has no engine for it (`MEASURED`).
        form = choice.fallback
    if (asked == 'better' and form != 'tile' and declined is None
            and section.dtype is Datatype.F32 and arch.startswith(TILE_ARCHS)
            and form_accuracy('tile', section, context) == 'better'):
        group, _ = fill(section, context, form='tile')
        if group is not None:
            named = ('' if choice is None else
                     f'; FORM_CHOICES names the {FORM_WORDS[form]}: '
                     f'{choice.why}')
            return dataclasses.replace(group, form_note=(
                f'the high-order tile in '
                f'{SPLIT_NAMES[split_of(group.section)]}, accuracy=better'
                f'{named}')), ''
    if form == 'tile':
        split = tile_split(context, section)
        level = form_accuracy('tile', section, context)
        if declined is None and asked == 'ffma-strict':
            declined = (f'its {SPLIT_NAMES[split]} on the asynchronous engine '
                        f'splits F32, and accuracy=ffma-strict takes no split '
                        f'arithmetic')
        elif declined is None and not terms.admits(asked, level, split=True):
            declined = (f'its {SPLIT_NAMES[split]} on the asynchronous engine '
                        f'is {level}, below accuracy={asked}')
        if declined is None:
            group, declined = fill(section, context, form='tile')
            if group is not None:
                by = f'FORM_CHOICES: {choice.why}'
                if split != '3xtf32' and not split_chosen(context):
                    entry = ffma_split(section, context)
                    by = (f'{SPLIT_NAMES[split]}, accuracy={asked}; {by}'
                          + ('' if asked != 'ffma' or entry is None
                             else f'; FFMA_SPLITS: {entry.why}'))
                return dataclasses.replace(group, form_note=(
                    f'the high-order tile ({by})')), ''
        declined = f'the high-order tile declined: {declined}'
        form = choice.fallback
    else:
        declined = ''
    if form == 'element':
        return None, (f'{declined}; the per-element kernel, the row\'s '
                      f'fallback' if declined else choice.why)
    taken, why = auto_takes(section, context)
    if taken is None:
        return None, f'{declined}; {why}' if declined else why
    group, why = fill(section, context, form=(
        'slots' if taken.mapping is not None else 'lanes'))
    if group is not None and declined:
        by = ('the slot form, the row\'s fallback' if choice.fallback
              else '`auto`\'s rule')
        group = dataclasses.replace(group, form_note=(
            f'{declined}; {by} (FORM_CHOICES: {choice.why})'))
    if group is not None and added is not None:
        # The rows and the rule were measured on the section without the
        # adds: SeisSol's derivative for its fused predictor.  A section only
        # the lanes forms take was measured with them, the Bernstein one.
        note = (f'{added.alias} read, then added into: the '
                f'{FORM_WORDS[plan_form(group)]} by the rows and the rule of '
                f'its signature, measured without the adds '
                f'(AUTO_READ_THEN_ADDED)')
        if lanes_only_nvidia(section, context):
            note = (f'{added.alias} read, then added into: the '
                    f'{FORM_WORDS[plan_form(group)]} where it was measured '
                    f'with the adds (LANES_ONLY_CHOICES)')
        group = dataclasses.replace(group, form_note=(
            f'{group.form_note}; {note}' if group.form_note else note))
    return group, why


def plan_form(group: Optional[ElementGroup]) -> str:
    """The form a plan takes a section in: the high-order tile, the slot
    form, the lanes form, a group of the warp form or the tilings, or none
    -- the per-element kernel."""
    if group is None:
        return 'element'
    if group.section.tile is not None:
        return 'tile'
    if group.lanes is not None:
        return 'slots' if group.lanes.mapping is not None else 'lanes'
    return 'group'


def merge_refusal(given: Sequence, merged: Sequence,
                  context) -> Optional[str]:
    """Why merging a list's repeated runs (`Options.merge_variants` `auto`,
    `rolling.roll`) would cost the multi-element plan its form, or None:
    where the layout is asked for (`Options.multi_element` `force` or
    `auto`) or the high-order tile is (`Options.matrix_tile` `high`), the
    plan of the operations `given` and of the `merged` list's do not take
    the same form (`plan_form`) -- SeisSol's premultiplied localFluxAll,
    whose faces the tile takes written out, a merged run's stand-ins
    carrying no numbers for its prepared B.  Where the merged list keeps
    the form -- L9's localFluxAll at o6 in the slot form -- merging decides
    as before."""
    mode = context.get_user_options().multi_element
    if mode not in ('force', 'auto') and tile_asked(context) != 'high':
        return None
    mine = plan_form(plan(given, context))
    if mine == 'element':
        return None
    theirs = plan_form(plan(merged, context))
    if theirs == mine:
        return None
    return (f'the runs kept written out: the plan takes the list in the '
            f'{FORM_WORDS[mine]}, merged in the {FORM_WORDS[theirs]}')


#: How the kernel's comment names a plan's form (`merge_refusal`).
FORM_WORDS = {'tile': 'high-order tile', 'slots': 'slot form',
              'lanes': 'lanes form', 'group': 'warp form or a tiling',
              'element': 'per-element kernel'}


def plan(descrs: Sequence, context,
         masked: bool = False) -> Optional[ElementGroup]:
    """The section's multi-element plan, or None (`planned`)."""
    return planned(descrs, context, masked)[0]


def planned(descrs: Sequence, context,
            masked: bool = False) -> Tuple[Optional[ElementGroup], str]:
    """The section's multi-element plan, or None and why there is none, ''
    where the options ask for none: where
    `Options.multi_element` is `force`, every product classifies and the
    fill rule finds a group; where `auto`, the group `auto_plan` takes the
    section in -- the form `FORM_CHOICES` names, the slot form on NVIDIA,
    the lanes form elsewhere.  The high-order tile where the options ask
    for it (`Options.matrix_tile` `high`) and the section takes it, under
    `off` and `auto` as under `force`: where it does not, `off` builds per
    element and `auto` follows its table.

    `masked`: the launch takes a mask of the elements it computes, which its
    caller has to give (`FlagMode.REQUIRED`).  `auto` builds per element then:
    that kernel passes over an element the mask leaves out, where a group
    computes each of its elements and holds back the store alone.  SeisSol's
    plConvertToModal runs over every cell of a cluster, its mask the few that
    yield in the step: at o6 in F32 on GB200 the slot form takes 1.5 ns a cell
    whatever the mask says, the per-element kernel 2.4 ns with every cell in it
    (Horizon 150529).
    """
    mode = context.get_user_options().multi_element
    asked = tile_asked(context) == 'high'
    if mode not in ('force', 'auto') and not asked:
        return None, ''
    section, why = classify(descrs)
    if section is None:
        return None, why
    if mode != 'force':
        declined = ''
        if asked:
            group, declined = fill(section, context, form='tile')
            if group is not None or mode != 'auto':
                return group, declined
        if masked:
            return None, ('the launch takes a mask of its elements, which the '
                          'per-element kernel passes over')
        group, why = auto_plan(section, context, declined if asked else None)
        if group is not None and asked:
            # Why the tile the options asked for was not taken, for the
            # kernel's comment (`tile_notes`).
            group = dataclasses.replace(group, tile_note=declined)
        return group, why
    group, why = fill(section, context)
    if (group is not None and group.section.tile is None
            and tile_asked(context) == 'high'):
        # Why the high-order tile the options asked for was not taken, for
        # the kernel's comment (`tile_notes`).
        budget = (context.target.hw.max_local_mem_size_per_block
                  - SHARED_RESERVE)
        _, declined = (tile_plan(section, context, budget)
                       if group.lanes is None
                       else (None, 'the lanes form was asked for'))
        group = dataclasses.replace(group, tile_note=declined or
                                    'the plan took another layout')
    return group, why


__all__ = ['ASYNC_LOWERINGS', 'ASYNC_N', 'AUTO_LANES', 'Buffer', 'Cones',
           'DEFAULT_ELEMENTS', 'ELEMENTS', 'ElementGroup', 'FMA_FORMS',
           'GroupSection', 'HALVES', 'Kind', 'LANE_ANCHORS',
           'LANE_CLASSES',
           'LANE_COLUMNS', 'LANE_HOLDS', 'LANE_LITERALS', 'LANE_RANGES',
           'LANE_REGISTERS', 'LANE_VALUES', 'LANE_WARPS', 'LOWERING', 'Lanes',
           'MATRIX', 'MATRIX_LOWERINGS', 'MIN_ELEMENTS', 'POINTER_BYTES',
           'HALF_READERS', 'Product', 'RING_CHUNK', 'RING_SLOTS', 'Role',
           'STAR_ROWS', 'STAR_SLOTS', 'folded', 'fuse', 'fuse_refusal',
           'TILE_PRODUCER_WARPS', 'TileRows', 'rowless', 'tile_asked',
           'groups_asked', 'issue_asked', 'kept_span', 'spans_asked',
           'tile_chunks', 'tile_issue', 'tables_asked', 'tile_tables',
           'slots_asked', 'tile_slots', 'tile_depth', 'handoffs_asked',
           'tile_handoffs', 'wait_asked', 'tile_wait', 'input_issue_asked',
           'tile_input_issue', 'input_ahead_asked', 'tile_input_ahead',
           'TILE_BANDS', 'TILE_TCGEN05',
           'TMEM_BUDGET',
           'tile_dslots', 'tile_groups', 'tile_output', 'TILE_UNROLLED_ROWS',
           'TILE_OUTPUT_KEEP',
           'SCHEDULE_BYTES', 'schedule_asked', 'tile_schedule',
           'tile_tmem',
           'TILE_ACCUMULATORS', 'tile_passes', 'tile_pass_bounds',
           'tile_pass_chunks',
           'tile_lowered', 'tile_notes', 'tile_plan', 'tile_refusal',
           'scaled_product',
           'Carry', 'SlotArea', 'SlotAsk', 'SlotPass', 'slot_areas',
           'slot_asks', 'slot_budget', 'slot_carry', 'slot_cover',
           'slot_halves', 'slot_lines', 'slot_orders', 'slot_passes',
           'tile_warps',
           'TF32_HALVES_BY_WHOLE', 'async_plan', 'async_terms',
           'BF16X6_PLAN', 'SPLITS', 'SPLIT_PARTS', 'SPLIT_BYTES',
           'SPLIT_ROWS', 'PART_UNITS', 'block_rows', 'split_of',
           'split_asked', 'tile_split', 'split_notes', 'table_type',
           'BF16X6_2', 'bf16x6_2_plan', 'SPLIT_RESTART', 'tile_restart',
           'BF16X6_BLOCK', 'BF16X6_BLOCK_PLAN', 'DRAINED_SPLITS',
           'bf16x6_2_fits', 'tile_drain', 'drain_halves',
           'STAR_SUMS_PAST_BF16X6',
           'BF16X6_TWO_PASS_ROWS',
           'precision_notes',
           'prefer_mma_sync',
           'tf32_operands', 'tf32_refusal',
           'output_asked', 'output_geometry', 'output_notes', 'output_of',
           'output_refusal', 'output_volume',
           'star_mixes', 'star_notes', 'star_volume',
           'SHARED_RESERVE',
           'SMALL_EXTENT', 'Stage', 'Step', 'TARGETS', 'TCGEN05_ROWS',
           'TILE_COSTS', 'TILE_LATENCY', 'TILE_REGISTERS', 'TILE_SLOTS',
           'TILE_SPLIT', 'TILE_UNIT', 'Terms', 'TileUnits', 'WARPGROUP_WARPS',
           'async_staging', 'asynchronous', 'auto_takes', 'blocked_output',
           'classify',
           'engine_elements', 'fill', 'fma_form', 'halvable', 'halves',
           'kept_tiles',
           'lane_anchors', 'lane_columns', 'lane_elements', 'lane_holds',
           'lane_grf', 'LANE_LITERAL_CAP', 'lane_literal_cap', 'lane_literals',
           'lane_registers',
           'lane_values', 'lanes_plan', 'lower', 'matrix_enabled',
           'matrix_shape', 'nonzero_terms', 'operator_nonzeros', 'plan',
           'planned',
           'PRODUCER_SLOTS', 'PRODUCER_WARPS', 'bulk_input', 'bulk_rows',
           'chunk_volume', 'prepared', 'prepared_table',
           'producer_refusal', 'register_budgets', 'ring_asked', 'star_asked',
           'ring_chunks', 'ring_notes', 'ring_volume',
           'second_stages', 'shared_bytes', 'SM_REGISTERS', 'split',
           'step_refusal', 'streamed', 'table_elements', 'tile_units',
           'tiled', 'BROADCASTS', 'Exchange', 'SLOT_TARGETS', 'SLOT_WARPS',
           'SlotMapping',
           'plan_exchange', 'slot_needs', 'slot_registers', 'slot_terms',
           'slots_plan', 'split_mapping', 'wrapped_mapping', 'AUTO_SLOTS',
           'SLOT_ROWS', 'slot_rows', 'slot_width', 'AUTO_SLOT_TARGETS',
           'SLOT_AHEAD_ROWS', 'FORM_CHOICES', 'FORMS', 'SLOT_GH200_RULES',
           'FormChoice', 'TILE_ARCHS', 'accuracy_asked', 'auto_plan',
           'FORM_WORDS', 'merge_refusal', 'plan_form',
           'form_accuracy', 'form_choice', 'FFMA_SPLITS', 'SplitChoice',
           'SPLIT_NAMES', 'accuracy_split', 'ffma_split', 'split_chosen',
           'split_plan',
           'slot_decline',
           'mixed_projections', 'SLOT_AHEAD', 'slot_ahead',
           'slot_one_round', 'slot_read', 'slot_signature',
           'WORK_SPAN', 'operator_work', 'read_then_added',
           'AUTO_READ_THEN_ADDED', 'copy_refusal', 'lanes_only',
           'phase_refusal', 'LANES_ONLY_CHOICES', 'LANES_ONLY_KINDS',
           'LanesOnlyChoice', 'lanes_only_kind', 'lanes_only_row',
           'lanes_only_choice', 'lanes_only_nvidia', 'mixes_intermediate',
           'lanes_only_decline', 'DispatchChoice', 'DISPATCH_CHOICES',
           'output_columns', 'dispatch_rows', 'dispatch_choice',
           'FEW', 'MANY', 'MORE', 'NINE']

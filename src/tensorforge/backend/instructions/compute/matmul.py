# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a matrix path is handed, and what it owes back.

Every path that stands in for the generic loop nest -- a matrix core, a
broadcast chain, a packed-VALU arrangement -- reads and writes the same three
operands through the same three accessors, and the nest is what builds them.
The accessors are the whole interface: a path is never given a symbol, a data
view or a slicing offset, only ``A(writer, var, i, k)``, ``B(writer, var, j,
k)`` and ``C(writer, value, i, j)``.

Two properties of that interface are invisible at the call site and cost a
silent wrong answer when a path assumes the other one, so they are stated here
rather than left to each path to rediscover.

**The lead index is in slots.**  ``A`` and ``C`` take ``i`` as a register slot
-- one per ``threads`` elements of the lead dimension -- and wrap it at
:attr:`lead_slots`.  A path may walk the lead dimension in elements, and one
that does divides before it asks.  Handing an element count over unchanged
asks for the same slot ``threads`` times and gets the same value back: no
error anywhere, one product accumulated into everything.  Both counts are
named so that a path has to say which it means.

**Three types, not one.**  `A`, `B` and the accumulator each have their own,
mirroring the `a`, `b` and `d` fragments a catalog entry carries.  They
coincide for everything the front end produces today, which is exactly why
collapsing them into a single field survives: nothing reads the difference
until something needs it, and then it is not there to read.

The type the instruction *multiplies in* is deliberately not among them.  An
emulated path splits an F32 operand into TF32 or BF16 terms and accumulates
their products; which substrate it picks is a choice it makes out of the
catalog against `split_terms`, not something the caller can state.  Putting
it here would let a caller name an arithmetic the hardware does not have.

**Declining is free only through the writer.**  A path returns ``False`` to
mean the generic nest should run instead.  The nest calls it inside
:meth:`Writer.speculative` and discards on a decline, so a path may give up
after it has emitted -- but only what went through the writer comes back.  A
buffer it staged through does: shared memory is placed from the body that
was kept (`pir.allocate`), so a declined path holds none.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from tensorforge.common.basic_types import Datatype


@dataclass(frozen=True)
class AccumulatorChain:
    """This product's place among the products that add into one output
    and keep the sum in the instruction's accumulator layout
    (`compute.dchain`).

    `opens` and `closes` say whether it is the first -- which declares the
    accumulators and reads the output into them -- and the last, which
    writes them back.  `state` is what the members of one build share,
    keyed as the emitter keys it; the first member starts it over.

    `rows` is the chain's window of the lead dimension, counted from the
    start of this product's first slot as the walk counts, and `load` and
    `store` read and write the output at such a row and a column of the
    flattened output: ``load(writer, row, col, predicate=None) -> value``,
    zero where the predicate is false, and ``store(writer, value, row,
    col)``.  Both indices are values, the lane's row and column in the
    accumulator layout; which lane holds which is the emitter's to say.

    `phase` is `'all'` for a member of a chain in straight-line code, which
    `opens` and `closes` describe; a chain that spans the trips of a merged
    run (`dchain.DChain.loop`) is emitted in three parts, around the loop and
    in it: `'open'` declares the accumulators and reads the output, `'body'`
    issues into the accumulators the loop carries in `state`, and `'close'`
    writes them back -- each, and nothing else, by the one member."""
    opens: bool
    closes: bool
    state: Dict
    rows: Tuple[int, int]
    load: Callable
    store: Callable
    phase: str = 'all'


@dataclass(frozen=True)
class MatmulOperands:
    """``C[i,j] += A[i,k] * B[k,j]`` as the accessors and extents of one call.

    Held together rather than passed as a positional tail, because the two
    lead counts differ by a factor of :attr:`threads` and are both plain
    ``int``: as arguments they are interchangeable to the type checker, to the
    reader, and to the caller.
    """

    #: ``A(writer, var, i, k) -> value | bool``.  ``var=None`` asks for the
    #: value itself rather than for a name to fill in, which is what an
    #: operand of a vendor intrinsic has to be: a value whose definition the
    #: IR cannot see has no def-use edge back to the read that produced it.
    A: Callable
    #: ``B(writer, var, j, k)``, same convention.
    B: Callable
    #: ``C(writer, value, i, j)``, writing one accumulator into the result.
    C: Callable
    #: ``sparse(k, j) -> int | None``, or ``None`` where every entry is
    #: stored.  Where it is not ``None``, ``B`` reads through the linear index
    #: instead of the coordinate one, so the two travel together:
    #: ``B(writer, var, None, slot * threads)`` is one slot of the flat run,
    #: and ``sparse(k, j)`` the place ``slot * threads + lane`` of the element
    #: at step ``k``, counted from the window's start as ``A`` counts it, and
    #: column ``j`` -- ``None`` for an element that is not stored.
    sparse: Optional[Callable]

    #: Register slots the lead dimension occupies per lane, and the unit the
    #: accessors index it in.
    lead_slots: int
    #: Elements the lead dimension spans.  ``lead_slots * threads`` rounded up
    #: from it -- a path that walks elements divides by :attr:`threads` before
    #: it reaches an accessor.
    lead_elements: int
    #: Extent of the remaining output indices, flattened.
    n: int
    #: Extent of the contraction, flattened.
    k: int
    #: Where the contraction starts.  ``k + kx`` is the depth a path walks.
    kx: int

    #: Lanes the lead dimension is spread over.
    threads: int

    #: Type `A` is read as.
    a: Datatype
    #: Type `B` is read as.
    b: Datatype
    #: Type the sum is kept in, and the one legality is asked about:
    #: `MatrixOp.available_for` matches an instruction by `d.dtype`, and the
    #: catalog offers a BF16 entry for an F32 accumulator precisely because
    #: the two are different questions.
    accumulator: Datatype

    #: Scalars `A` occupies per logical element, and therefore how many parts
    #: its accessor has: `A(writer, var, i, k, part)` for `part` in
    #: `range(a_parts)`.
    #:
    #: One for every operand a frontend describes.  More where the generator
    #: decided to keep `A` *prepared* in memory --- two for a TF32 split, three
    #: for a BF16 one --- so that the parts a matrix instruction would compute
    #: are read instead.
    #:
    #: A count and not a field per part: an `A_lo` would name "the second of
    #: two", and a three-part scheme would need an `A_lo2` beside it, and a
    #: four-part one another.  What the parts *mean* is the instruction mode's
    #: business --- the TF32 branch takes two and multiplies three products of
    #: them --- and what they are *numbered* is this.
    a_parts: int = 1

    #: Whether `A` is the same for every multiplication -- batch-constant --
    #: so that a warp shared by several reads its fragments once for all of
    #: them rather than once per multiplication.
    a_uniform: bool = False

    #: Where this product stands among the readers of one operator copy's
    #: table -- the copies of one operator over one window
    #: (`operator_copies`, a copy's `copy_reader`): 0 for the first reader,
    #: and for every operand that is no such copy.  A path whose reads of the
    #: table would be the same addresses for two readers tells them apart by
    #: it (`intel_spmd._Product._anchor`).
    a_reader: int = 0

    #: Whether `A` is held in registers for the section anyway -- a chain's
    #: intermediate, or an operand loaded into a register image -- so that a
    #: path keeping all of it live costs nothing beyond what is already there.
    a_resident: bool = False

    #: ``A_wave(writer, i, k, mults) -> value``, or ``None``: `A(i, k + p)` in
    #: the lanes of the `p`-th of `mults` multiplications sharing a wave.  One
    #: read of a wave's worth of distinct elements where `a_uniform` makes the
    #: rows of every multiplication the same -- which a matrix instruction can
    #: then hand from one multiplication's lanes to the others' (`blgp`).
    A_wave: Optional[Callable] = None

    #: Whether the multiplications sharing a wave take the same trips through
    #: the batch loop (`multilinear.convergence_scope`) -- so that a path may
    #: read what a neighbor's lanes hold, as `A_wave` hands it on.
    lockstep: bool = False

    #: Whether `A` is read from shared memory, where a read costs about what
    #: a cross-lane move does -- both are LDS instructions on AMD.
    a_shared: bool = False

    #: Adjacent lead elements one lane holds per slot: `Options`' lead width.
    #: `A` and `C` then take and give vectors of this length, and `B`'s
    #: contraction axis is spread over the lanes the same way -- lane `t` of
    #: a block holds `width * t + c`.  One for every path not told otherwise;
    #: a path that cannot take more declines.
    lead_width: int = 1

    #: Where the window starts, in elements from the first slot the
    #: accessors read.  A window that starts inside a slot -- SeisSol's
    #: `kDivM` products write from row one -- has its first row this far into
    #: the slot and its last :attr:`lead_elements` after that, so a path that
    #: walks elements from the slot's start walks ``lead_first +
    #: lead_elements`` of them.  :attr:`lead_elements` alone stops that many
    #: rows short of the window's end, which a tile boundary hides until the
    #: window ends in a tile of its own.
    lead_first: int = 0

    #: Where this product adds into an output together with others and the
    #: sum stays in the instruction's accumulator layout from the first to
    #: the last (`AccumulatorChain`), or ``None``.  A path that is handed one
    #: writes neither `C` nor anything else for its result: the chain's last
    #: member writes the output.
    chain: Optional[AccumulatorChain] = None

    #: ``mult_stride() -> int``: shared memory one multiplication owns, in
    #: elements -- the distance from its copy of a staging tile to its
    #: neighbor's.  Asked only where a warp holds several multiplications and
    #: reads their tiles, and asking is what tells the generator the body
    #: depends on it: the arena is laid out after the body, so a body that
    #: asked is built again once the answer is known.
    mult_stride: Optional[Callable[[], int]] = None

    #: ``A_slot(writer, slot, parts) -> value | tuple``, or ``None`` where `A`
    #: is stored in the order the frontend described it.
    #:
    #: The other half of what "prepared" can mean.  `a_parts` says an element
    #: takes more room than it did; this says the elements are not where they
    #: were --- the operand sits in the order the instruction reads it, so a
    #: fragment is a contiguous run of lanes in memory and there is no shared
    #: staging tile between the two.
    #:
    #: A second accessor rather than a flag on `A`, because it indexes a
    #: different thing: `A` takes a row and a column, and a pre-ordered
    #: operand has neither left --- its slots are the reading order, and a
    #: coordinate would have to be mapped back through the very permutation
    #: that was applied to avoid computing it.
    A_slot: Optional[Callable] = None

    #: ``A_block2d(writer, row, rows, shift=None) -> value``, or ``None``
    #: where `A` is not stored as a 2D surface (`Tensor.storage_surface`):
    #: rows `row` to `row + rows` of it, `shift` more at run time, one 2D
    #: block read of the sub-group, which hands lane `l` column `l` of them,
    #: the rows in order (`block_reads.load_block2d`).
    #:
    #: In place of `A_slot`, not beside it: a surface has its parts planar a
    #: group of slots at a time, so a slot is no address there, and the rows
    #: a block reads are all a reader names.
    A_block2d: Optional[Callable] = None

    #: ``B_frag(writer, j, k, kblock, nblock) -> value``: the `B` fragment
    #: whose base is `(k, j)` and whose lane distribution is `kblock` columns
    #: of the contraction by `nblock` of the output.
    #:
    #: The same freedom `A_slot` has, arrived at from the other side. `A` could
    #: skip its staging tile because a batch-constant operand may be permuted
    #: once on the host; `B` is per-element and may not, and does not need to
    #: be --- its fragment coordinate is two lane distributions, so the address
    #: is computable per lane and a tile would only compensate for an accessor
    #: that can express one distribution and not two.
    B_frag: Optional[Callable] = None

    #: ``B_direct(kblock, nblock) -> bool``: whether :attr:`B_frag` can address
    #: every fragment of this operation.  Asked before anything is emitted,
    #: because a path that staged some fragments and read the rest would need
    #: the tile it was removing.
    B_direct: Optional[Callable] = None
    #: ``B_shard(writer, j, k, rows, columns, mults) -> value``, or ``None``
    #: where `B` is not in shared memory: `B` at step ``k + rows`` of the
    #: contraction and column ``j + columns`` -- `rows`, `columns` and `mults`
    #: values of the lane -- in the copy of the multiplication `mults` places
    #: on in the block from the lane's own, read where an earlier operation
    #: stored it.  Every multiplication owns its copy at the same place of its
    #: own arena, `mult_stride` elements after its predecessor's, so another
    #: multiplication's element is a shift away; reading it is only defined
    #: where they run in step (`lockstep`) and behind a rendezvous of the
    #: wave, which the caller places.
    B_shard: Optional[Callable] = None
    #: ``A_lanes(writer, k, rows, steps) -> value``, or ``None``: `A` at row
    #: `rows` of the walk -- counted from the first slot's start, as
    #: `A_zero` counts -- and at step ``k + steps``, `rows` and `steps`
    #: values of the lane, where `A` lies in memory in its own order along
    #: one contraction axis (`A_wave`'s condition): one address and a shift
    #: (`Symbol.load`), with no lane's own row in it and so no lane's
    #: guard.  The caller keeps both inside the operand.  What a fragment
    #: reads that holds in every lane quarter the same rows of a tile,
    #: where the lanes' own rows differ between the quarters (the stacked
    #: tiles at more than sixteen lanes, `primitives.amd.stacked`).
    A_lanes: Optional[Callable] = None
    #: ``A_zero(e_lo, e_hi, k_lo, k_hi) -> bool``, or ``None``: whether `A` is
    #: known to be zero over lead elements ``[e_lo, e_hi)`` -- counted from
    #: the first slot the accessors read, in elements, not slots -- and
    #: contraction steps ``[k_lo, k_hi)``.  Known where the operand is a
    #: batch-constant tensor the description gives numbers for
    #: (`Options.skip_known_zeros`); a path asks it per tile and leaves out
    #: the instruction of a tile that is all zero.  `False` means unknown as
    #: well as nonzero, so a path that never asks leaves every tile in.
    A_zero: Optional[Callable] = None

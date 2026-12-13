# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import contextlib

from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import GenerationError, InternalError
from tensorforge.common.operation import Operation
from .. import ranking
from ..bitlayout import Bit, BitLayout, Place, packed
from ..routes import lead_route as routes_lead_route
from ..strategy import Strategy, whole
from tensorforge.backend.pir import terms
from tensorforge.backend.pir.core import (BOOL, INDEX, MemSpace, Uniformity,
                                          XorSwizzle, ScalarType)
from tensorforge.backend.writer import Writer

#: The two halves an FP32 value splits into for `mma.sync ... .tf32`.
#:
#: `Datatype.TF32`, not `U32`, although `splitFloatTF32` takes `uint32_t &`
#: -- `tensorforge::tf32` is a typedef on CUDA and has to be (the halves go
#: into PTX under `"r"`, which binds a register and not a class type).  The
#: type is what the *generator* knows: a value of it is a converted operand of
#: a matrix instruction, not an integer that happens to be four bytes wide.
#:
#: The same member serves the Intel path, where the C++ type is
#: `esimd::tfloat32` and the distinction is enforced by the compiler.
TF32_HALF = ScalarType(Datatype.TF32)


def _as_tf32(writer: Writer, value):
    """A stored half as the instruction's operand type, without arithmetic.

    A TF32 value *is* a float whose low thirteen mantissa bits are zero, so a
    half that was prepared on the host is already the right number; what the
    `asm` needs is the `r` operand class, which is a reinterpretation and not
    a conversion.  `__float_as_uint` is how CUDA spells that, and it costs no
    instruction.

    This is the whole difference between reading a prepared operand and
    computing one: `tfconvert` below emits two `cvt.rna.tf32.f32` per value,
    and on a part without a native converter each of those is a software
    sequence.
    """
    return writer.rawexpr('__float_as_uint({0})', value, type_=TF32_HALF,
                          hint='u', pure=True, movable=True)


def tfconvert(writer: Writer, variables):
    """Split each operand into the two TF32 halves the MMA multiplies."""
    # A pure operation with two results, not a call writing through
    # references.  The reference-out spelling is the vendor's signature and
    # belongs in the emitter; here the split is what it is, and CSE can
    # hash-cons it.  In the corpus 15% of the splits are of a value already
    # split -- no store and no reload in between, just a second `kk` block
    # asking for the same fragment.
    out = []
    for variable in variables:
        out.append(writer.split_op('tensorforge::splitFloatTF32',
                                   (TF32_HALF, TF32_HALF), variable,
                                   hints=('u', 'l')))
    return out


#: A 32-bit word of two BF16 terms (`bf16x3`): what a column of tensor
#: memory and four bytes of a core matrix's row hold of a 6xBF16 operand,
#: the lower step of K in the low half.
BF16_WORD = ScalarType(Datatype.U32)


def bf16x3(writer: Writer, variables):
    """Split each pair of `variables` -- an even count, consecutive steps
    of K -- into the three BF16 terms 6xBF16 multiplies, each to nearest
    even and the remainder carried in F32: `(hi, mid, lo)` a pair, each a
    32-bit word of the pair's terms, the first value's in the low half
    (`tensorforge::splitFloatBF16x3`, `forms.BF16_PACKED`).  Pure, as
    `tfconvert`'s split is: CSE hash-conses it."""
    if len(variables) % 2:
        raise InternalError(f'{len(variables)} values to split two to a '
                            f'word')
    return [writer.split_op('tensorforge::splitFloatBF16x3',
                            (BF16_WORD, BF16_WORD, BF16_WORD), first, second,
                            hints=('bh', 'bm', 'bl'))
            for first, second in zip(variables[0::2], variables[1::2])]

class MMAMode:
    DIRECT = 0
    TF32 = 1
    BF16 = 2
    I8 = 3

#: An F32 operand as `mma.sync ... .tf32` and the asynchronous engines
#: multiply it: its two TF32 halves (`splitFloatTF32`).
TF32_FORM = terms.Form(Datatype.TF32, 2)

#: 3xTF32 (`terms.TermPlan`): the products of the halves of A and B in the
#: order they are issued, 0 the upper half and 1 the lower -- the upper by
#: the upper, the upper by B's lower, A's lower by the upper, the largest
#: contribution first (`split.products`' `order='largest'`).  The fourth,
#: the lower by the lower, is not issued.  One accumulator; where a step
#: has too few chains each product takes one of its own (`MMAInstr.
#: plan_for`, `CHAINS_MIN`).
TF32_PLAN = terms.plan('3xtf32', TF32_FORM, TF32_FORM, order='largest')

#: The products of `TF32_PLAN`, `(A's half, B's half)`: what an atom
#: issues a step (`MMAInstr.products`, `term`) and the paths that name the
#: products by pair read (`element_group.tf32_refusal`).
TF32_TERMS = TF32_PLAN.products

#: The matrix engine, and the elements of A, B, C and D, an instruction of
#: each mode is (`engines.MATRIX_ENGINES`).
_ENGINES = {MMAMode.TF32: ('mma_sync', (Datatype.TF32, Datatype.TF32,
                                        Datatype.F32, Datatype.F32)),
            MMAMode.DIRECT: ('dmma', (Datatype.F64,) * 4),
            MMAMode.I8: ('mma_sync', (Datatype.I8, Datatype.I8,
                                      Datatype.I32, Datatype.I32))}

class MMAInstr:
    def __init__(self, m, n, k, b, d, name, mode, sm):
        self.n = n
        self.m = m
        self.k = k
        self.b = b
        self.d = d
        self.name = name
        self.mode = mode
        #: Compute capability the instruction first appears at, times ten.
        #: Unchecked, like the comment each row carries: nothing here reads
        #: the PTX ISA.  It is a field so that a selection can refuse an entry
        #: the target does not have, which a comment cannot do.
        self.sm = sm
        #: The matrix engine the instruction is, and the elements of A, B, C
        #: and D (`IRBuilder.matrix_mac`).  `name` is what they spell
        #: (`engines.mma_sync_name`).
        self.engine, self.types = _ENGINES[mode]
        self._layouts = None

    def headers(self):
        return []

    def layouts(self):
        """The fragment layouts of A, B and D as the op states them: A and D
        as PTX lays them out (`a_fragment_bits`, `d_fragment_bits`), B as
        None -- which lane holds which element of B is only implicit here
        (`_bfrag`)."""
        if self._layouts is None:
            self._layouts = (a_fragment_bits(self), None,
                             d_fragment_bits(self))
        return self._layouts

    def asmcall(self, writer, D, A, B, C, uses=(), term=None, plan=None):
        """The `mma.sync` itself: one matrix op (`IRBuilder.matrix_mac`),
        written as inline PTX (`engines._lower_mma_sync`).

        `D` and `C` are the same accumulator at every call site: the
        instruction reads it and writes it back, in place, which is the only
        form there is -- listed as an output and again as an input, the
        accumulator would be two operands the compiler need not give one
        register.  `term` is which halves of A and B a 3xTF32 product
        multiplies (`TF32_TERMS`), None for a product in full; `plan` the
        emulated product it is a term of (`terms.TermPlan`).
        """
        if not (D is C or list(D) == list(C)):
            raise InternalError('mma.sync accumulates in place: D has to be C')
        writer.matrix_mac(self.engine, (self.m, self.n, self.k), self.types,
                          A, B, C, layouts=self.layouts(), term=term,
                          plan=plan)

    def epilogue(self):
        pass

    @property
    def plan(self):
        """The emulated product one accumulator takes a step
        (`terms.TermPlan`): `TF32_PLAN` in TF32, None for a product in
        full."""
        return TF32_PLAN if self.mode == MMAMode.TF32 else None

    def plan_for(self, chains: int):
        """`plan` where a step issues `chains` independent accumulator
        chains: below `CHAINS_MIN` each product takes an accumulator of its
        own (`TermPlan.each`), summed behind the products, so that the next
        does not wait for it; None for a product in full."""
        if self.plan is None:
            return None
        return self.plan.each() if chains < CHAINS_MIN else self.plan

    @property
    def terms(self):
        """How many products one accumulator takes per step (`products`)."""
        return len(self.plan.products) if self.plan is not None else 1

    def products(self, writer, A, B, a_split=None, b_split=None):
        """The products one accumulator takes, as `(A, B)` operand lists in
        the order `generate` issues them.

        Separate from issuing them so that a caller with several accumulators
        can interleave: 3xTF32 puts three products into one accumulator, and
        issued back to back each waits for the one before it.

        `a_split` is the A halves where they were read rather than computed.
        Same shape `tfconvert` returns -- a `(upper, lower)` per fragment -- so
        the products are unchanged and only their source differs.  Given, the
        conversion of A does not happen at all; that is the point of storing
        the operand prepared, and it is the whole of what this parameter does.
        """
        if self.mode == MMAMode.TF32:
            Atf32 = a_split if a_split is not None else tfconvert(writer, A)
            Btf32 = b_split if b_split is not None else tfconvert(writer, B)
            half = lambda xs, h: [x[h] for x in xs]
            return [(half(Atf32, i), half(Btf32, j)) for i, j in TF32_TERMS]
        return [(A, B)]

    def term(self, index):
        """The halves product `index` of `products` multiplies, or None for
        a product in full (`TF32_TERMS`, `TF32_PLAN`'s products)."""
        return TF32_TERMS[index] if self.mode == MMAMode.TF32 else None

    def generate(self, writer, context, A, B, C, uses=(), a_split=None):
        """Every product of one accumulator, issued in order (`products`)."""
        with writer.Scope():
            for i, (a, b) in enumerate(self.products(writer, A, B, a_split)):
                self.asmcall(writer, C, a, b, C, uses, term=self.term(i),
                             plan=self.plan)

INSTRS = [
    MMAInstr(16,8,4,1,Datatype.F32,'mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32', MMAMode.TF32, 80), # SM_80
    MMAInstr(16,8,8,1,Datatype.F32,'mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32', MMAMode.TF32, 80), # SM_80
    MMAInstr(8,8,4,1,Datatype.F64,'mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64', MMAMode.DIRECT, 80), # SM_80
    MMAInstr(16,8,4,1,Datatype.F64,'mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64', MMAMode.DIRECT, 90), # SM_90
    MMAInstr(16,8,8,1,Datatype.F64,'mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64', MMAMode.DIRECT, 90), # SM_90
    MMAInstr(16,8,16,1,Datatype.F64,'mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64', MMAMode.DIRECT, 90), # SM_90
    MMAInstr(8,8,16,1,Datatype.F64,'mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32', MMAMode.I8, 75), # SM_75
    MMAInstr(16,8,16,1,Datatype.F64,'mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32', MMAMode.I8, 80), # SM_80
    MMAInstr(16,8,32,1,Datatype.F64,'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32', MMAMode.I8, 80), # SM_80
]

#: The compute capability to select against when the caller has no target.
#:
#: `matmul` takes an `sm`, derived from the context by `sm_of`; this is the
#: floor for a caller that genuinely has no target to name.
#:
#: 75 rather than 80 because that is where `mma.sync` first exists at all, and
#: because being the *floor* it should exclude rather than include.  Every F32
#: entry here is sm_80, so a caller with no context selects nothing for F32
#: and falls through to the generic nest -- which is the safe direction.  At
#: 80 it would instead emit sm_80 PTX for a target that may not run it.
BASELINE_SM = 75


def sm_of(ctx) -> int:
    """The target's compute capability times ten, or the floor.

    `hw_descr().model` is the arch string the context was built with
    (`'sm_120'`).  Anything that does not parse as one -- a non-NVIDIA model
    reaching here, or a name shape this does not know -- yields the floor
    rather than a guess, so an unrecognized target declines instructions
    instead of being credited with them.
    """
    try:
        model = str(ctx.target.hw.model)
    except AttributeError:
        return BASELINE_SM
    if not model.startswith('sm_'):
        return BASELINE_SM
    digits = ''.join(c for c in model[3:] if c.isdigit())
    return int(digits) if digits else BASELINE_SM

#: Modes the emitter actually emits.  `generate` converts and issues three
#: products for TF32 and issues once for DIRECT.  An I8 entry would be issued
#: like DIRECT, with the `double` operands its `Datatype.F64` row implies,
#: where the instruction takes `s8` packed in 32-bit registers and
#: accumulates in `s32`.
EMITTED_MODES = (MMAMode.TF32, MMAMode.DIRECT)


def accumulator_slots(atom):
    """`(slot, offset)` for every accumulator register one lane holds.

    The D fragment's shape, and the only place it is written down.  Every row
    in `INSTRS` has `n == 8` and holds D as `m / 8` row groups of two adjacent
    columns: lane `t` owns rows `t / 4 + 8 * g` and columns `2 * (t % 4) + e`.
    Since `(t / 4) * n + 2 * (t % 4)` is `2 * t` for `n == 8`, the lane's whole
    contribution to the address is `2 * t`, which the caller adds; what is left
    is the constant offset per slot, and `slot` is `2 * g + e` because that is
    the order the PTX operand list is in.

    A function of its own rather than inline in the epilogue, where it would
    be three constants -- `nregs * 2`, `mregs` and a literal 64 -- that happen
    to describe `m16n8k8` and nothing else in the table: `m8n8k4.f64` has
    `mregs == 1`, so such a loop would drop `e == 1` and write the other slot
    64 elements past the end of a 64-element tile, silently returning NaN.
    Inline, the emitter would be the only statement of the layout, with
    nothing to check it against; `tests/test_nvidia_gate.py` checks this one
    against the read-back that follows it.

    Read off `d_fragment_bits` rather than written as a closed form.  The
    offsets and the bits are the same map twice over, and the closed form is
    the half of it a chained product cannot use: it says where a slot lands in
    memory and not which lane holds which cell, which is the question asked
    when the fragment is handed to another instruction instead of written out.
    """
    bits = d_fragment_bits(atom)
    cells = {}
    for row in range(atom.m):
        for col in range(atom.n):
            at = bits.locate(row, col)
            if at.lane == 0:
                cells[at.slot] = row * atom.n + col
    return tuple((slot, cells[slot]) for slot in sorted(cells))


def d_fragment_bits(atom, threads: int = 32) -> BitLayout:
    """The PTX D layout of one tile, in the vocabulary a value is read in.

    The accumulator's side of the same statement `a_fragment_bits` makes about
    the operand, and it exists for the sharper reason: an accumulator can be
    handed to the next instruction instead of written out, and whether that is
    legal is a question about the two distributions.  Answered by comparing
    them, once both are said in the same words; otherwise it could only be
    asserted, and an assertion about a register layout is the kind that
    computes a different matrix exactly rather than approximately.

    Both axes factor, as they do for A and for the same reason -- every term
    of the map is a shift.  Every row in `INSTRS` has `n == 8` and holds D as
    `m / 8` row groups of two adjacent columns: lane `t` owns rows
    ``t / 4 + 8 * g`` and columns ``2 * (t % 4) + e``, with the operand list
    in slot order ``2 * g + e``.  So the row's low three bits are the lane's
    2..4 and its higher bits are `g`, whose place value in the slot index is
    2; the column's low bit is `e`, whose place value is 1, and its higher
    two are the lane's 0..1.

    The `e` bit sitting *below* the lane bits on the column axis is the whole
    difference from A, where the two lane bits are lowest.  That is why the
    gap between them is a rotation and not a transpose, and why no value
    leaves its quad of four consecutive lanes: nothing at lane weight 4 or
    above moves at all.
    """
    mregs = atom.m // 8
    rows = tuple([Bit(Place.LANE, 1 << (2 + b)) for b in range(3)]
                 + [Bit(Place.SLOT, 2 << b)
                    for b in range((mregs - 1).bit_length())])
    cols = tuple([Bit(Place.SLOT, 1)]
                 + [Bit(Place.LANE, 1 << b) for b in range(2)])
    return BitLayout((rows, cols))


def d_lane_cells(atom):
    """`slot -> (row, column)` of lane 0's accumulator registers.

    The rest of the D layout is a shift: lane `l` holds the cell `l / 4`
    rows and `2 (l % 4)` columns past lane 0's.  That is what a chain reads
    and writes its output by (`matmul`, `_chain_cell`), and it is checked
    here against `d_fragment_bits` for every lane and register rather than
    assumed -- a chain that read the output in another layout than the
    instruction writes would add every product to the wrong cells.
    """
    bits = d_fragment_bits(atom)
    cells = {}
    for row in range(atom.m):
        for col in range(atom.n):
            at = bits.locate(row, col)
            cells[at.slot, at.lane] = (row, col)
    first = {slot: cell for (slot, lane), cell in cells.items() if lane == 0}
    for (slot, lane), (row, col) in cells.items():
        row0, col0 = first[slot]
        if (row, col) != (row0 + lane // 4, col0 + 2 * (lane % 4)):
            raise GenerationError(
                f'the D layout of {atom.name} puts register {slot} of lane '
                f'{lane} at {(row, col)}, which is not a shift of lane 0\'s '
                f'{(row0, col0)}')
    return dict(sorted(first.items()))


def tile_starts(extent, threads, atom):
    """Where the emitter's nest puts tile origins along one axis.

    Two nested loops and not one, and the difference is not cosmetic: the
    outer walks waves and the inner walks the atom inside a wave, but the
    inner is bounded by what is left of the *wave*, not of the extent.  So
    `range(0, extent, atom)` is a different list whenever the wave remainder
    is not a multiple of the atom, and anything deriving the tiling from a
    ceiling disagrees with the code it is describing.

    Stated here because two readers need the same answer -- the emitter, which
    walks the tiles, and `fragment_order`, which says what is in them -- and a
    layout the two derive separately is a layout they can come to disagree
    about without either being wrong on its own.
    """
    return tuple(outer + inner
                 for outer in range(0, extent, threads)
                 for inner in range(0, min(threads, extent - outer), atom))


def a_fragment_bits(atom, threads: int = 32) -> BitLayout:
    """The PTX A layout of one tile, in the vocabulary a value is read in.

    The counterpart to AMD's `FRAGMENT_BITS`, and it exists for the same
    reason: a distribution stated as arithmetic can be executed and compared
    to nothing, while one stated as bits can be held against what an operand
    actually holds.  Without it the packed-operand refusal here would have to
    be a literal -- there would be no second side to ask about.

    Both axes factor exactly, which is not an accident of these entries but
    of the map: lane `t` holds row ``t / ktile + iii * mtile`` and column
    ``t % ktile + kf * ktile``, and every one of those terms is a shift.  The
    row's low three bits are the lane's bits 2..4, its higher bits are `iii`,
    which is the operand list's low digit; the column's low two bits are the
    lane's 0..1 and its higher bits are `kf`, the high digit, whose place
    value in `f` is `mregs`.  A tile therefore spreads `atom.m * atom.k`
    elements over exactly `aregs * threads` slots, one each.

    The hardware fact itself is `fragment_order`'s to document, and it is
    verified there three ways on real silicon.  This states it once, and
    `fragment_order` reads it back rather than spelling the same arithmetic a
    second time -- two statements of one map can disagree, and the one that
    decides where the host packer writes and the one that decides where the
    kernel reads are exactly the pair that must not.
    """
    mtile, ktile = 8, 4
    mregs, kregs = atom.m // mtile, atom.k // ktile
    rows = tuple([Bit(Place.LANE, 1 << (2 + b)) for b in range(3)]
                 + [Bit(Place.SLOT, 1 << b)
                    for b in range((mregs - 1).bit_length())])
    cols = tuple([Bit(Place.LANE, 1 << b) for b in range(2)]
                 + [Bit(Place.SLOT, mregs << b)
                    for b in range((kregs - 1).bit_length())])
    return BitLayout((rows, cols))


def wgmma_d_fragment_bits(n: int) -> BitLayout:
    """The PTX layout of wgmma's FP32 accumulator, m64nN, over the 128 lanes
    of the warpgroup (PTX ISA, "wgmma ... Register Fragments", the figure
    of D for `.f32`): lane `l` of warp `w` holds, in register `i`, row
    ``16 w + l / 4 + 8 ((i % 4) / 2)`` and column ``8 (i / 4) + 2 (l % 4) +
    i % 2``.  So a row's low three bits are the lane's 2..4, its next the
    slot's weight 2, its top two the warp's -- the warpgroup lane's 5 and 6;
    a column's low bit is the slot's weight 1, its next two the lane's 0..1,
    and the rest the slot's from weight 4 on, one n8 tile each four.

    `d_fragment_bits` of `mma.sync`'s m16n8 for each warp, the warps along
    M and the n8 tiles along the slots."""
    rows = (tuple(Bit(Place.LANE, 1 << (2 + b)) for b in range(3))
            + (Bit(Place.SLOT, 2),)
            + tuple(Bit(Place.LANE, 1 << (5 + b)) for b in range(2)))
    cols = ((Bit(Place.SLOT, 1),)
            + tuple(Bit(Place.LANE, 1 << b) for b in range(2))
            + tuple(Bit(Place.SLOT, 4 << b)
                    for b in range((n // 8 - 1).bit_length())))
    return BitLayout((rows, cols))


def wgmma_a_fragment_bits() -> BitLayout:
    """The PTX layout of wgmma's TF32 A in registers, m64k8, over the 128
    lanes of the warpgroup: lane `l` of warp `w` holds, in register `i`, row
    ``16 w + l / 4 + 8 (i % 2)`` and column ``l % 4 + 4 (i / 2)`` -- each
    warp's sixteen rows as `mma.sync`'s m16n8k8 A (`a_fragment_bits`)."""
    rows = (tuple(Bit(Place.LANE, 1 << (2 + b)) for b in range(3))
            + (Bit(Place.SLOT, 1),)
            + tuple(Bit(Place.LANE, 1 << (5 + b)) for b in range(2)))
    cols = (tuple(Bit(Place.LANE, 1 << b) for b in range(2))
            + (Bit(Place.SLOT, 2),))
    return BitLayout((rows, cols))


def chained_a_bits(d_atom, a_atom) -> BitLayout:
    """The A fragments of `a_atom` over the columns of a D tile of `d_atom`
    -- the next product of a chain, its K the D's `n` columns: in k-blocks
    of `a_atom.k`, each block's registers behind the last block's
    (`a_fragment_bits`).  What D is held to where it is handed on as A
    (`d_to_a`)."""
    if d_atom.m != a_atom.m or d_atom.n % a_atom.k:
        raise InternalError(f'the D of {d_atom.name} is no A of '
                            f'{a_atom.name}: {d_atom.m} x {d_atom.n} over '
                            f'k-blocks of {a_atom.k}')
    rows, cols = a_fragment_bits(a_atom).axes
    regs = (a_atom.m // 8) * (a_atom.k // 4)
    blocks = d_atom.n // a_atom.k
    cols = cols + tuple(Bit(Place.SLOT, regs << b)
                        for b in range((blocks - 1).bit_length()))
    return BitLayout((rows, cols))


def d_to_a(d_atom, a_atom):
    """How the accumulators of `d_atom` are the A fragments of the next
    product of `a_atom`, with no instruction: `(relabel, order, layouts)`
    -- the relabel of the indices (row, column) of D that A reads them
    under, so that B's K rows are relabeled to match; A's registers as D's
    in `order`; and the layouts a relabel op states (`IRBuilder.relabel`)
    -- or None where no relabel does it (`engines.relabeling`).

    mma.sync's D of m16n8 is the A of m16n8k8 over TF32 and of two
    m16n8k4 over FP64 so, `(c0, c2, c1, c3)`, and m8n8's that of two
    m8n8k4, `(c0, c1)`: in each, column `2t + b` of D is column `t + 4b`
    of A (`d-to-a-is-a-column-relabel`, verified on sm_120)."""
    from tensorforge.backend.pir import engines
    source = d_fragment_bits(d_atom)
    target = chained_a_bits(d_atom, a_atom)
    found = engines.relabeling(source, target)
    if found is None:
        return None
    relabel, order = found
    return relabel, order, (source, target, relabel)


def _fragment_cells(atom, threads: int = 32, bits=None):
    """`a_fragment_bits` inverted: which cell of a tile each slot and lane
    holds.

    A bijection, and checked to be one.  A tile has `atom.m * atom.k` cells
    and `aregs * threads` places for them, and those are equal by
    construction -- so a table that sends two cells to one place has lost a
    third, and an operand packed from it would be missing an element that the
    kernel then reads as whatever was there before.

    `bits` is a parameter so the refusal can be exercised: with the real
    table it never fires, and a guard that cannot be made to fire is a guard
    nobody has read.
    """
    bits = a_fragment_bits(atom, threads) if bits is None else bits
    cells = {}
    for row in range(atom.m):
        for col in range(atom.k):
            at = bits.locate(row, col)
            if (at.slot, at.lane) in cells:
                raise GenerationError(
                    f'the A layout of {atom.name} sends two cells to slot '
                    f'{at.slot} lane {at.lane}, so a tile does not fit its '
                    f'own fragments')
            cells[(at.slot, at.lane)] = (row, col)
    return cells


def a_chunk(atom, ctx) -> int:
    """Fragments a lane reads of a prepared A tile in one access: all of them
    (`aregs`), or the 16 bytes' worth `Options.mma_chunked_order` asks for.

    One statement for the order and its reader (`fragment_order`, `matmul`),
    since a layout written one way and read the other is a permutation."""
    aregs = (atom.m * atom.k) // WAVE
    if (ctx is None or not ctx.get_user_options().mma_chunked_order
            or atom.mode != MMAMode.DIRECT):
        return aregs
    return max(1, min(aregs, 16 // atom.d.size()))


def fragment_order(shape, atom, threads=32, chunk=None, window=None):
    """Which bounding-box cell each slot of a pre-ordered A holds.

    The operand's storage in the order a lane reads it: tile by tile, and
    within a tile lane by lane, each lane's `aregs` fragments adjacent in the
    order the instruction's operand list takes them.  So a lane reads a tile's
    fragments with one access into the register group the instruction wants,
    a warp reads the tile as one contiguous run, and there is no shared round
    trip at all.  Staged, the same fragments come out of `Ashm[lane + threads
    * f]`; stored, lane `lane`'s fragment `f` is slot `aregs * lane + f` of
    its tile.  With the parts planar (`Tensor.storage_planar`) each part is
    such an image of its own.

    Lane by lane rather than fragment by fragment: with the 32 lanes
    contiguous per fragment, a lane would read its fragments one scalar each,
    and with the parts adjacent those would come in as hi/lo pairs that ptxas
    has to regroup into the instruction's register quads -- about 1230 moves
    per element of `local_flux`, measured on sm_100.

    The tile's own map is the PTX A layout, and it is the one thing here that
    is the hardware's rather than this module's: lane `t` holds rows
    `t / ktile + iii * mtile` and columns `t % ktile + kf * ktile`, with
    `f == iii + kf * mregs` the operand-list order.  Verified against the
    instruction on hardware three ways -- the `wmma` loader, a raw `mma.sync`
    against a host reference, and an impulse response -- and against this
    module's own store/load pair, which computes the same function.

    A slot naming `-1` is padding: the tiling covers `len(tile_starts) * atom`
    along each axis, which is at least the extent and usually more, and a slot
    past the end belongs to no cell.  It reads zero, as a padding register
    does.

    Returned as `Tensor.storage_order` wants it -- F-order cell per slot -- so
    the host packer and the kernel take the layout from one statement.

    `chunk` fragments a lane reads at once (`a_chunk`): with fewer than all
    of them, a tile is that many fragments of every lane, the lanes adjacent,
    then the next that many -- lane `lane`'s fragment `f` is slot `chunk *
    (threads * (f // chunk) + lane) + f % chunk` of its tile.  A wide read of
    `aregs` slots a lane is then `aregs / chunk` reads of `chunk`, each of
    them a warp's 512 adjacent bytes.

    `window`, `((r0, rows), (c0, depth))`, is the part of the operand the
    operation reads: the tiles are laid over it from its corner, as many
    along the contraction as the reader counts over its depth, and a cell
    past it or past the operand is padding.  The reader names tiles from the
    window's start (`matmul`), so an order laid over the whole operand reads
    a window from column 1 a column back and one of 33 steps with the tile
    stride of 56.  None is the whole operand.
    """
    total_rows, total_cols = int(shape[0]), int(shape[1])
    if window is None:
        window = ((0, total_rows), (0, total_cols))
    (r0, rows), (c0, cols) = ((int(a), int(b)) for a, b in window)
    mtile, ktile = 8, 4
    mregs, kregs = atom.m // mtile, atom.k // ktile
    aregs = mregs * kregs
    chunk = aregs if chunk is None else chunk
    if aregs % chunk:
        raise InternalError(f'{aregs} fragments a lane do not come in chunks '
                            f'of {chunk}')
    if threads > WAVE:
        return _wide_fragment_order(total_rows, total_cols, r0, rows, c0, cols,
                                    atom, threads, chunk, aregs)
    cell = _fragment_cells(atom, threads)
    mstarts = tile_starts(rows, threads, atom.m)
    kstarts = tile_starts(cols, threads, atom.k)
    # The emitter names a tile by `start // atom` (`mt`, `kt` at the fragment
    # read), so the two agree only while that is the position in the list.
    # It is, for every entry in `INSTRS` -- each `m` and `k` divides the wave,
    # so a start is a multiple of the atom and the starts run from zero
    # without gaps -- and an entry that broke it would silently shift every
    # tile, so it is checked rather than assumed.
    for starts, step in ((mstarts, atom.m), (kstarts, atom.k)):
        if tuple(st // step for st in starts) != tuple(range(len(starts))):
            raise GenerationError(
                f'the nest tiles {starts} do not enumerate by start // '
                f'{step}, so `fragment_order` and the emitter would name '
                f'tiles differently')
    ktiles = len(kstarts)
    order = []
    for mt, m0 in enumerate(mstarts):
        for kt, k0 in enumerate(kstarts):
            assert len(order) == (mt * ktiles + kt) * aregs * threads
            for c in range(0, aregs, chunk):
                for lane in range(threads):
                    for f in range(c, c + chunk):
                        dm, dk = cell[(f, lane)]
                        row, col = m0 + dm, k0 + dk
                        inside = (row < rows and col < cols
                                  and r0 + row < total_rows
                                  and c0 + col < total_cols)
                        order.append((r0 + row) + total_rows * (c0 + col)
                                     if inside else -1)
    return tuple(order)


def _wide_fragment_order(total_rows, total_cols, r0, rows, c0, cols, atom,
                         threads, chunk, aregs):
    """`fragment_order` for a multiplication over several warps.

    Its rows lie a block of 32 to a warp: slot `s` of lane `32 w + t` is row
    `s * threads + 32 w + t`, so the block of warp `w` in slot `s` starts at
    `s * threads + 32 w`.  The warps run the same instructions on their own
    blocks, and one step's fragments are read over all lanes at once: tile
    `p` of a block, step `kt`, then chunk by chunk the lanes of every warp --
    warp `w`'s 32 holding its own block's tile -- each lane's fragments
    adjacent.  So a lane's read is slot `tbase + chunk * lane`, with `lane`
    the multiplication's, as `A_slot` names it, and the emitter's tile is
    `(s * tiles + p) * ktiles + kt` (`matmul`).  Rows past the window, and
    the blocks of a last slot no warp fills, are padding."""
    warps = threads // WAVE
    cell = _fragment_cells(atom, WAVE)
    tiles = WAVE // atom.m
    slots = -(-rows // threads)
    kstarts = tile_starts(cols, WAVE, atom.k)
    order = []
    for slot in range(slots):
        for p in range(tiles):
            for k0 in kstarts:
                for c in range(0, aregs, chunk):
                    for w in range(warps):
                        for lane in range(WAVE):
                            for f in range(c, c + chunk):
                                dm, dk = cell[(f, lane)]
                                row = slot * threads + WAVE * w + p * atom.m + dm
                                col = k0 + dk
                                inside = (row < rows and col < cols
                                          and r0 + row < total_rows
                                          and c0 + col < total_cols)
                                order.append((r0 + row) + total_rows * (c0 + col)
                                             if inside else -1)
    return tuple(order)


def order_before_packing(shape, ctx):
    """True: an operand `mma.sync` reads is stored in its fragment order, the
    window of it an operation reads included (`MatrixPaths.order_before_packing`).

    There is nothing to weigh the order against here.  A packing is a layout
    for the nest, and the matrix path reads `A` by coordinate either way; what
    an operand without an order costs this path is the staging tile, every
    element copying the operator from global memory through shared memory
    into the fragments, three accesses per value.  SeisSol's operators are
    read over windows -- `kDivM` from row one, a row short of its box -- so
    until a caller passed `prepare_operands` itself, none of them had an
    order.  Measured on GH200 (sm_90, batch 262144), staged against ordered:
    `localFluxAll` o6 16.6 -> 11.9 ns per element in single, `volume` 8.1 ->
    6.6, viscoelastic `fluxLocalAll` 29.0 -> 21.5 and `volumeExt` 10.5 ->
    8.8; in double the viscoelastic flux 40.5 -> 37.2, the rest within 1 %.
    """
    return True


def reads_shared(shape, ctx):
    """False: the matrix path stages its second operand itself, into tiles
    of its own (`MatrixPaths.reads_shared`)."""
    return False


class ChainTile:
    """What a chain keeps its sum in here (`chain_tile`): the instruction's
    tile and the warp its tiles are walked in."""

    def __init__(self, atom):
        self.m, self.n, self.d, self.mode = atom.m, atom.n, atom.d, atom.mode
        self.block = WAVE


def chain_tile(shape, extents, ctx):
    """The tile a chain of products keeps its sum in (`MatrixPaths.
    chain_tile`): the instruction `matmul` selects, over one multiplication a
    warp and one row a lane, where it is one `matmul` emits -- or why not.
    An accumulation that may be added atomically is not chained: its store
    is not the one a chain replaces."""
    if ctx.get_user_options().atomic_accumulation:
        return 'an accumulation may be added atomically'
    if shape.threads != WAVE or packed(shape.lead_layout):
        return 'not one multiplication per warp, one row per lane'
    lead, columns, depth, start = extents
    atom = instr_for(shape.accumulator, columns=columns, lead=lead,
                     depth=depth + start, sm=sm_of(ctx))
    if atom is None or atom.mode not in EMITTED_MODES:
        return 'no instruction'
    return ChainTile(atom)


def prepared_order(shape, dtype, ctx, columns=0, lead=0, depth=0,
                   threads=32, corner=(0, 0), rows=None, head=0):
    """The order this target would read a two-dimensional A operand in.

    `None` where there is none to state: no entry serves the accumulator, the
    operand is not a matrix, or the wave is not the one the layout is written
    for.  A caller asks before it decides to prepare an operand, so a refusal
    has to be an answer rather than an exception.
    """
    if len(shape) != 2:
        return None
    if threads > WAVE:
        if threads % WAVE or threads // WAVE not in WIDE_WARPS:
            return None
    elif WAVE % threads:
        return None
    # The same `sm` the emission will select with: an order laid out against
    # one table and read by an entry from another is a permutation nothing
    # shares.
    atom = instr_for(dtype, columns=columns, lead=lead, depth=depth,
                     sm=sm_of(ctx))
    if atom is None:
        return None
    # Over the wave and not over one multiplication: the fragment is the
    # warp's, and a narrower multiplication reads it with its neighbors'
    # lanes (`matmul`, `shift`).
    # Over the window the operation reads (`fragment_order`), as the reader
    # counts it: `lead` rows -- whole slots of them where the operation does
    # not read the whole box from its corner (`rows`) -- and `depth` steps,
    # from `corner`.  Without them, the whole operand.
    r0, c0 = (int(x) for x in corner)
    window = None
    if lead and depth:
        if (r0 < 0 or c0 < 0 or r0 >= int(shape[0])
                or c0 + depth > int(shape[1])):
            return None
        window = ((r0, int(rows) if rows else int(lead)), (c0, int(depth)))
    # Over all lanes where a multiplication spans several warps: the warps'
    # tiles of one step side by side (`fragment_order`).
    order = fragment_order(shape, atom, max(WAVE, threads),
                           chunk=a_chunk(atom, ctx), window=window)
    if atom.mode == MMAMode.TF32 and presplit(ctx):
        # Stored as its two TF32 halves, planar: the three products read the
        # halves as they lie (`_as_tf32`) instead of splitting every fragment
        # after it is loaded.  `_offer_order` keeps the parts only where
        # every reader is a matrix product -- any other reader would take the
        # upper half for the value.
        return SplitOrder(order, parts=2)
    return order


class SplitOrder(tuple):
    """A fragment order (`fragment_order`) and the scalars an element of it
    takes: two, the TF32 halves `MMAMode.TF32` multiplies, stored planar.
    `MultilinearInstruction._offer_order` sets both from here, as from AMD's
    `QuadOrder`."""

    def __new__(cls, order, parts=1):
        self = super().__new__(cls, order)
        self.parts = int(parts)
        return self


def widths(threads, accumulator, ctx):
    """None offered (`MatrixPaths.widths`): `Options.matrix_columns` is read
    by CDNA's lane-batched tiles alone, and the entry here is the count's
    (`instr_for`)."""
    return ()


def _bfrag(writer, ops, nbase, kbase, ktile, ntile, N, depth, atom,
           threads):
    """One `B` fragment read where it lies, with the column range guarded,
    and the rows past the operand's depth.

    The guard is the whole difference between this and the staged read, and it
    is easy to leave out: staged, the columns past the end of the operand are
    a *compile-time* range --- `for jj in range(min(atom.n, N - j))` reads and
    the rest declare a zero --- because the column a lane holds is a Python
    loop variable.  Read directly, the column is `n + t / ktile`, so which
    lanes have a column at all is a question about the hardware, and asking it
    at emission time gives every lane the answer for lane zero.

    What that costs if it is skipped is not a wrong column but an out-of-range
    read: the lanes above the end address past the operand, and on the corpus
    case that read returns NaN rather than anything harmless.  The columns
    themselves are independent --- column `c` of the product comes from column
    `c` of `B` --- so the values the guarded-off lanes would hold are never
    read; it is the access that has to not happen.

    The same holds for the rows.  An atom deeper than what is left of the
    contraction -- sm_90's FP64 steps sixteen at a time, 35 deep in the order-6
    volume -- reads rows `depth` and on, which the staged read gives zeros
    (`breg`).  Read where they lie, they are the next column's, or past the
    operand altogether in its last column: the column carried on the
    fragments (`TAIL_MAX`, `ntile == 1`, every lane in the one column) read
    five rows of shared memory nothing had written, or that a transfer was
    still landing in.  `A`'s padding makes every such product zero, unless
    what was read was not a number.

    `depth` is where the operand's rows end, in `kbase`'s units.
    """
    rows = min(ktile, depth - kbase)
    if rows <= 0:
        # No row of the fragment is the operand's: the staged read's zero.
        return writer.declare(ScalarType(atom.d), hint='bs')
    # Every lane holds the one column where the fragment is a column wide.
    live = threads if ntile == 1 else min(ntile, N - nbase) * ktile
    if live >= threads and rows >= ktile:
        return ops.B_frag(writer, nbase, kbase, ktile, ntile)
    tid = writer.thread_id('x')
    cond = None
    if live < threads:
        cond = writer.op('lt', BOOL, tid, live, hint='g')
    if rows < ktile:
        deep = writer.op('lt', BOOL, _index(writer, mod=ktile), rows, hint='g')
        cond = deep if cond is None else writer.op('and', BOOL, cond, deep,
                                                   hint='g')
    # Declared outside the guard: a value defined inside one is not visible to
    # the instruction that follows, and a slot nothing writes reads zero.
    # Lane by lane, as every value the guard assigns it (`_PER_LANE`).
    value = writer.declare(ScalarType(atom.d), hint='bs', uniform=_PER_LANE)
    with writer.if_(cond):
        writer.assign(value, ops.B_frag(writer, nbase, kbase, ktile, ntile))
    return value


def instrs_for(dtype, sm=None):
    """Every entry the emitter could issue for this accumulator, widest first.

    Widest because a tie in the ranking keeps this order, and a tie is what a
    caller that does not state its shape gets.  Listing them in the order the
    table happens to hold would make such a caller take the narrowest.
    """
    sm = BASELINE_SM if sm is None else sm
    return tuple(sorted((op for op in INSTRS
                         if op.d is dtype and op.mode in EMITTED_MODES
                         and op.sm <= sm),
                        key=lambda op: (-op.m * op.n * op.k, op.name)))


def instr_for(dtype, columns=0, lead=0, depth=0, sm=None):
    """The entry that serves this shape with the fewest issues, or `None`.

    One function, asked by `matmul` issuing and by `prepared_order` laying
    an operand out for it.  An order laid out for one entry and an issue of
    another is a permutation nothing shares, and two dicts indexing the same
    list by hand is how the two come to differ.
    """
    def extent(op):
        # The warp holds `m` of the leading dimension and the accumulator `n`
        # of the output; the contraction is `k`.  A different mapping to the
        # same three numbers than AMD's, which is why the conversion is here.
        return (ranking.Extent(columns=op.n, lanes=op.m, depth=op.k,
                               name=op.name), 1)

    found = ranking.rank(instrs_for(dtype, sm), extent, columns, lead, depth)
    return found[0] if found else None


#: Whether the path is deployed, as opposed to whether it *can* emit for a
#: given shape -- that second question is `supports()`.  Two different facts,
#: so two names: `supports()` is a property of the shape, `ENABLED` is a
#: decision about the generator, and only the second is something to flip.
#:
#: Off where nothing asks: `Options.tensor_cores` turns the path on, and on
#: NVIDIA the lanes rule builds it as a twin of the default where it measured
#: faster and keeps it where the count ranks it ahead (`tuning.MATRIX_TWIN`,
#: `Preferences.tune_matrix_path`).
ENABLED = False


#: Contraction steps below which the matrix path is declined.
#:
#: A stand-in for a cost model, and it says so.  The widest F32 entry here
#: contracts 8 steps at a time, so a contraction of 9 issues two tiles to do
#: the work of one and a bit: 44% of what it issues is padding.  Sixteen is
#: twice that tile depth, which bounds the waste at one padded tail tile and
#: at most half the issued work -- a rule of thumb, not a measurement, and the
#: measurement is what should replace it.
#:
#: It exists because SeisSol's local flux contains both kinds in one kernel:
#: `56x56 . 56x9` contracts 56 steps and is what the path was built for, while
#: `56x9 . 9x9` contracts 9 and reaches it only incidentally.  Until the second
#: has been priced, it stays on the generic nest.
MIN_DEPTH = 16


#: Columns past the last whole tile that are carried on the fragments of that
#: tile rather than padded into a tile of their own (`matmul`).  A padded tile
#: costs its three HMMAs whatever it holds, and one column of it -- the ninth
#: of `local_flux` -- holds an eighth of that; carried, it costs a lane four
#: FFMA per step and a shared-memory reduction at the end.  Two at most.
TAIL_MAX = 2

#: The modes whose A fragments are the operand's values, row `g + 8 * i` and
#: column `t + 4 * j` of the tile -- TF32 before its split, and FP64, whose
#: `m16n8k*` fragments have the same pattern -- so that a remainder can be
#: multiplied on them directly.
TAIL_MODES = (MMAMode.TF32, MMAMode.DIRECT)

#: Independent accumulator chains a step needs before one accumulator per
#: tile is enough.  An HMMA waits for the one that produced its accumulator
#: -- about 20 cycles on sm_100, against one issued every 8 -- so a chain
#: issues at full rate only with two others between its members.  `matmul`
#: issues term by term across a step's chains, which puts `chains` HMMAs
#: between them; below this count each of a tile's products gets an
#: accumulator of its own, summed before the epilogue, and the distance is
#: `chains * terms`.  Measured on GB200 at one warp per scheduler: two
#: chains back to back 10.1 cycles per HMMA, eight apart 8.17.  Two, not
#: three, because the kernels this reaches run at two warps per scheduler or
#: more, where two chains cost 8.26 even back to back -- and a separate
#: accumulator costs registers the occupancy is counted in (`mmaosm`: 168 of
#: the 170 three blocks allow).
CHAINS_MIN = 2

#: Whether `matmul` splits `B` into its TF32 halves once, where the element's
#: values are loaded, and stages the two halves -- rather than splitting each
#: fragment after reading it back.  The count is the same either way (one
#: `F2FP` per fragment and step, the tiles share it through `cse`); what moves
#: is the latency: split after the read, the conversion sits between the
#: `LDS` and the HMMA that waits for it, and on GB200 (package 4) `F2FP`
#: behind `LDS` was half of the `short_scoreboard` stalls of `mmaosm`.
#:
#: Off: the lower halves take a second tile, and a second tile is a second
#: store and a second read for every value.  Measured on `local_flux` (b56,
#: sm_120), split once against split per fragment: `STS` 1200 against 723,
#: `LDS` 1328 against 880, `F2FP` 144 against 224, and 14 % slower
#: (`m16os`; `m16osm` and `m8osm` alike) -- while the stalls it removes were
#: 3.7 % of GB200's samples (`m16os`, package 4), of which the HMMA would
#: still wait for the `LDS` itself.  Worth having only with both halves in
#: one tile, one 8-byte access each -- which the XOR-8 swizzle cannot serve
#: conflict-free, since rows two apart then share their banks.
BSPLIT_STAGED = False


#: The uniformity of a register `matmul` declares and then writes lane by
#: lane -- an accumulator `mma.sync` writes through its `"+f"` operand, a
#: register an epilogue read assigns under a lane guard.  A declaration is
#: taken to be the same everywhere unless it says otherwise
#: (`IRBuilder.declare`), and the zero it starts as is; what is written into
#: it afterwards is not, and a pass that believes the declaration takes a
#: load of another lane's store of it for one of its own.  `pir.forward` did
#: exactly that with the epilogue tile of `m8n8k4`: each lane stores two
#: accumulators and reads eight cells its neighbors stored, and every read
#: came back as one of the lane's own two -- SeisSol's FP64 volume on sm_80
#: and sm_86 wrong in every column the instruction computed.
_PER_LANE = Uniformity.LANE


def _as_float(writer: Writer, value):
    """A TF32 half as the float it is, to be stored in a float tile; the
    inverse of `_as_tf32`, and as free."""
    return writer.rawexpr('__uint_as_float({0})', value,
                          type_=ScalarType(Datatype.F32), hint='f', pure=True,
                          movable=True)


#: How many steps ahead `matmul` loads a pre-ordered operand's fragments
#: (0: at the step that uses them), so that the instructions stop waiting on
#: them (GB200, package 3: `mmaos` long scoreboard, 54 % of its HMMA stalls,
#: the loads a median 13 instructions ahead).  Not what the registers follow:
#: on sm_100a `mmao` has 190 with one step and 190 without -- and 141 without
#: the remainder on the fragments (`TAIL_MAX`), which is where they go.
#:
#: Counted over the whole contraction, not per block of rows: the fragments
#: do not depend on the block, the column tile or `B`, so the first steps of
#: the next block load during the last of this one.  Per block, every block
#: would start cold, and one step would not be enough either: counted that
#: way (GB200, package 4, `mmaos` b56), HMMA waiting for these loads is 27 %
#: of all samples (b120: 33 %), 6 % of them at a block start and 17 % one
#: step behind the load.
#:
#: One step, because the second is paid in occupancy.  Counted in the SASS
#: of `mmaos` b56 (sm_120; ptxas decides the same way for sm_100): per block,
#: 198 of 336 HMMAs within 32 instructions of their load, 150 registers;
#: across blocks 116, 151 registers; two steps 13, but 190 registers -- two
#: blocks of 128 per SM instead of three, and capped to three (`168`) it
#: spills 96 bytes.  Which of latency and occupancy wins is GB200's to say.
PREFETCH = 1

#: The wave the fragment layouts are written over.  A multiplication spread
#: over fewer lanes shares it with its neighbors, and `matmul` runs one
#: round of the product per multiplication.
WAVE = 32

#: Warps a multiplication may span on the matrix path: its rows are spread
#: over them a block of 32 at a time, and each warp runs the instructions for
#: the blocks it holds (`matmul`, `wide`).
WIDE_WARPS = (2, 4)

#: One pass over the shared-memory banks: 32 of four bytes.
BANK_ROW_BYTES = 128

#: The matrix path where it is offered, the nest otherwise
#: (`strategy.MatrixPaths.ORDER`).
ORDER = (Strategy.MATRIX, Strategy.GENERIC)

#: An order `prepared_order` states is this operation's fragment order, so an
#: operand with other readers is not offered one.
ORDERS_EVERY_READER = False

#: `matmul` keeps a chain's sum in the D layout from its first product to
#: its last (`MatmulOperands.chain`, `compute.dchain`).
D_CHAINS = True

#: A product on its own is a chain of one: its output read and written in
#: the D layout, where its epilogue would hand the fragments through a tile
#: to the lanes that own the rows (`MatrixPaths.D_CHAIN_SINGLES`).
D_CHAIN_SINGLES = True

#: A chain stays inside one list of the stream: the emitter has no part of
#: it to run around a merged run's loop (`MatrixPaths.D_CHAIN_LOOPS`).
D_CHAIN_LOOPS = False

#: Where a chain's output enters its sum: `'start'`, read by the first
#: member into the accumulators, so that every product adds onto it;
#: `'end'`, read by the last and added to the sum before it is written
#: back.  One read and one write of the output either way, and the same
#: numbers: on SeisSol's order-6 volume both come out at 1.5e-6 normwise
#: against the vector build in single precision and 1.1e-15 in double,
#: where the products added one by one come out at 7.3e-7 and 5.4e-16 --
#: the sum of all three stays in the tensor cores' accumulation, which is
#: not rounded to nearest.  What differs is the read's latency: at the
#: start the products hide it, at the end nothing does.  Measured on GH200
#: (batch 262144): 5.01 against 9.01 ns per element in single, 12.15
#: against 17.31 in double.
CHAIN_OLD_VALUE = 'start'


def convergence(strategy, shape, n, ctx):
    """How far the threads have to run in step for `strategy` over `shape`.

    `mma.sync` is `.aligned`: every lane of the warp issues it together, so
    a multiplication narrower than the warp needs its neighbors in the warp
    to take the same trips through the batch loop.  Asked of the target and
    not of the plan, because "matrix" is not one instruction: another
    target's matrix path may have no such demand at all.
    """
    if strategy is Strategy.MATRIX and shape.threads < WAVE:
        return Uniformity.MULTGROUP
    return None


def supports(threads, dtype, sparse, depth=0, min_depth=MIN_DEPTH) -> bool:
    """Whether `matmul` can emit for this shape, asked *before* it is called.

    A question and not an `assert` inside the emitter: with the path on, an
    assertion would abort generation for a case the generic path handles
    perfectly well, so the preconditions have to be a question the caller can
    ask, not a crash the caller cannot avoid.

    * ``threads`` divides the wave, or is two or four of it (`WIDE_WARPS`).
      The instruction is the warp's; a multiplication narrower than it shares
      the warp with its neighbors, and `matmul` runs one round of fragments
      per multiplication, wiring each one's `B` in and its `D` out through its
      own shared region.  A wider one spreads its rows over its warps, each
      running the instructions for its own (`matmul`, `wide`).
    * ``not sparse``.  `matmul` declines these by returning `False` as well;
      asked here, a sparse operand never reaches a plan that names a matrix
      arrangement it would only decline.
    * ``depth >= min_depth``.  A shallow contraction reaches this path and then
      spends most of its issues on padding; see `MIN_DEPTH`, which a build
      overrides with `Options.mma_min_depth`.  `depth == 0` is "the caller
      does not know", which is not the same as "shallow" and is admitted.
    """
    narrow = threads <= WAVE and WAVE % threads == 0
    wide = threads % WAVE == 0 and threads // WAVE in WIDE_WARPS
    return ((narrow or wide)
            and dtype in (Datatype.F32, Datatype.F64)
            and not sparse and (depth == 0 or depth >= min_depth))


def lead_route(shape):
    """`routes.lead_route` with this target's rungs, and it has none.

    Not a placeholder.  A rung is an instruction that moves bits between the
    lane index and the register index, and the ones this module issues do not
    do that: `mma.sync` reads a fragment it was given, and the staging around
    it moves elements through shared memory rather than between lanes.  So
    the honest answer is the two rungs that are true everywhere -- no gap, or
    the trip -- and handing in nothing is how that is said.
    """
    return routes_lead_route(shape)


def takes(route) -> bool:
    """Whether this emitter writes this route.

    Only the empty one.  The fragments here are staged, but by `matmul`
    itself and from the operand's own storage; nothing in this module takes a
    `Transfer` plan and emits it, which is the same gap AMD has and a
    different emitter away from closing.
    """
    return route == 0


def enabled(ctx) -> bool:
    """`Options.tensor_cores` where it is set, `ENABLED` where it is not --
    or where there is no context to ask, as for a shape asked on its own."""
    asked = None if ctx is None else ctx.get_user_options().tensor_cores
    return ENABLED if asked is None else bool(asked)


def prefetch(ctx) -> int:
    """`Options.mma_prefetch` where it is set, `PREFETCH` where it is not."""
    asked = None if ctx is None else ctx.get_user_options().mma_prefetch
    return PREFETCH if asked is None else int(asked)


def presplit(ctx) -> bool:
    """`Options.mma_presplit`: a prepared TF32 operand stored as its halves."""
    return bool(ctx is not None and ctx.get_user_options().mma_presplit)


def min_depth(ctx) -> int:
    """`Options.mma_min_depth` where it is set, `MIN_DEPTH` where it is not."""
    asked = None if ctx is None else ctx.get_user_options().mma_min_depth
    return MIN_DEPTH if asked is None else int(asked)


def strategies(shape, ctx):
    """What this target can emit for this shape.

    One arrangement, and it is off: `ENABLED` is the deployment switch and
    `supports` the shape gate.  Asking both here rather than at the call site
    is what keeps a shape this cannot serve falling through to the nest
    instead of reaching an assertion inside the emitter.

    A packed lead operand is declined by the route it would need, the same
    way AMD declines it and through the same function.  What differs is the
    rungs, and this target hands in none: there is no instruction here that
    permutes a register index against a lane index, so an operand that does
    not already arrive at the fragment's distribution reaches it through
    memory or not at all.  `takes` then says no, because the emitter writes
    the staged fragments it stages itself and not a relayout it was handed.

    That is a refusal with a price attached rather than a literal.  It also
    means this lifts the way AMD's will: by an emitter learning a route, not
    by a condition being edited.

    A multiplication narrower than the warp whose `A` is its own -- not the
    batch's -- is declined as well.  The warp then runs one round per
    multiplication, each reading the fragments its multiplication staged,
    and that case computes wrong numbers: SeisSol's viscoelastic derivative
    at 16 lanes, `dQane(0) x E` (A per element, a contraction over two
    indices), comes out up to 4.6 % off on sm_90 and sm_120, while every
    product with a batch-constant `A` agrees to rounding.  Until the cause is
    found the nest computes it.
    """
    if not takes(lead_route(shape)):
        return frozenset()
    if shape.threads != WAVE and not shape.a_uniform:
        # Wider, too: its warps read `A` in the order the operand is stored in
        # (`fragment_order` over all of its lanes), and only a batch-constant
        # operand has one.
        return frozenset()
    if (enabled(ctx)
            and supports(shape.threads, shape.accumulator, shape.sparse,
                         shape.depth, min_depth(ctx))
            and instrs_for(shape.accumulator, sm_of(ctx))):
        return frozenset({Strategy.MATRIX})
    return frozenset()


def plan(strategy, shape, n, ctx):
    """One arrangement over the whole output: nothing here splits a tail.

    A partial tile is padded by `threadrange` instead, which the staged
    fragments make cheap -- the spare lanes read zeroes out of the same tile
    the real ones do.
    """
    return whole(strategy, n)


def _index(writer, *, sub=0, mod=None, div=None, scale=1, add=0, lane=None):
    """A lane-derived index, built as operations rather than spelled out.

    Every address this file computes has the same shape --- the thread index,
    an optional shift, an optional wrap, a stride and an offset --- and text
    is where an address stops being analysable: `cse` cannot merge two
    identical `rawexpr` nodes (they are not pure), the bank census would have
    to parse the generated source to answer a question the IR can answer
    directly, and a pass that wants to reason about the access pattern would
    have nothing to reason over.

    Order is `((tid - sub) % mod / div) * scale + add`, the order every call
    site reads.  `lane` replaces `tid` where the index is the warp's rather
    than the multiplication's (`_warp_group`).
    """
    v = writer.thread_id('x') if lane is None else lane
    if sub:
        v = writer.op('sub', INDEX, v, sub, hint='a')
    if mod is not None:
        v = writer.op('rem', INDEX, v, mod, hint='a')
    if div is not None:
        v = writer.op('div', INDEX, v, div, hint='a')
    if scale != 1:
        v = writer.op('mul', INDEX, v, scale, hint='a')
    if add:
        v = writer.op('add', INDEX, v, add, hint='a')
    return v


def _warp_group(writer, ops, threads, mults):
    """The warp lane, this multiplication's place in the warp, and how far
    another multiplication's copy of a tile is.

    At one multiplication per warp the lane is `threadIdx.x` and there is no
    other copy, so this answers `None` and no distance -- and that path emits
    no warp arithmetic at all.  Narrower, the multiplications of a warp are
    consecutive in `y`: the lane is `threadIdx.x + threads * (threadIdx.y %
    mults)`, and multiplication `p`'s tile is `p - threadIdx.y % mults`
    regions from this one's, since every multiplication owns the same layout
    of shared memory, `mult_stride` elements after its predecessor's.

    The distance is handed to the access as its `shift`, which the builder
    adds after the tile's swizzle: the permutation stays one of the tile's
    own index, the same for the multiplication that writes the tile and for
    the neighbor that reads it.
    """
    if mults == 1:
        return None, None, (lambda p: None)
    stride = ops.mult_stride() if ops.mult_stride is not None else None
    if stride is None:
        raise InternalError(
            'the MMA path shares a warp between multiplications and addresses '
            'the shared memory of its neighbors, but was not told how much '
            'each multiplication owns')
    mine = writer.op('rem', INDEX, writer.thread_id('y'), mults, hint='m')
    lane = writer.op('add', INDEX, writer.thread_id('x'),
                     writer.op('mul', INDEX, mine, threads, hint='m'),
                     hint='wl')
    back = writer.op('mul', INDEX, mine, -stride, hint='r')

    def region(p):
        return writer.op('add', INDEX, back, p * stride, hint='r') if p else back
    return lane, mine, region


def _lanes_of(start, size, threads):
    """`(slot, first lane, lanes, sub)` for rows `start .. start + size` of a
    lead distribution over `threads` lanes.

    Row `r` sits in lane `r % threads` at slot `r // threads`, so a run of
    rows is one slot where it stays below a multiple of the lane count and
    several where it crosses one.  A lane of the run holds row `lane - sub`
    counted from `start`.
    """
    for s in range(start // threads, (start + size - 1) // threads + 1):
        lo = max(start - s * threads, 0)
        hi = min(start + size - s * threads, threads)
        yield s, lo, hi - lo, start - s * threads


def _rows_where(writer, start, lo, hi):
    """Row `start + l / 4` of lane `l`, the row group of a D register, and
    which lanes hold a row of `[lo, hi)`: `(row, predicate)`, the predicate
    None where all eight rows are inside, and None for both where none is."""
    if start + 8 <= lo or start >= hi:
        return None
    row = _index(writer, div=4, add=start)
    cond = None
    if start < lo:
        cond = writer.op('ge', BOOL, row, lo, hint='g')
    if start + 8 > hi:
        upper = writer.op('lt', BOOL, row, hi, hint='g')
        cond = upper if cond is None else writer.op('and', BOOL, cond, upper,
                                                    hint='g')
    return row, cond


def _columns_where(writer, start, end):
    """Column `start + 2 (l % 4)` of lane `l`, and which lanes hold one
    below `end` (`_rows_where`)."""
    if start >= end:
        return None
    col = _index(writer, mod=4, scale=2, add=start)
    cond = (None if start + 6 < end
            else writer.op('lt', BOOL, col, end, hint='g'))
    return col, cond


def _both(writer, a, b):
    if a is None or b is None:
        return b if a is None else a
    return writer.op('and', BOOL, a, b, hint='g')


def _guarded(writer, cond):
    return writer.if_(cond) if cond is not None else contextlib.nullcontext()


def _quad_lead(writer):
    """The first lane of each quad, which holds a row of the D layout with
    the three after it: where a column carried on the fragments
    (`TAIL_MAX`) is read and written once per row."""
    return writer.op('eq', BOOL, _index(writer, mod=4), 0, hint='g')


def _open_chain(writer, chain, atom, jstops, tail_of, N, wave):
    """The chain's accumulators, declared where every member can reach them
    (`MatmulOperands.chain`), and the output's old value read into them
    where it enters the sum at the start (`CHAIN_OLD_VALUE`).

    One set per tile of the chain's window -- the union of its members' --
    and per register of the D layout, each lane reading the cell the layout
    gives it (`d_lane_cells`): no lane reads a row the window does not hold
    or a column past the output.  Where a block has too few tiles for its
    products to issue back to back, the products get accumulators of their
    own, as `matmul` gives them (`CHAINS_MIN`); the old value goes into the
    first.  A column carried on the fragments (`TAIL_MAX`) is a lane's
    partial sum over the quad: the quad's first lane starts it with the old
    value, the others at zero.
    """
    lo, hi = chain.rows
    cells = d_lane_cells(atom)
    fp = ScalarType(atom.d)
    start = CHAIN_OLD_VALUE == 'start'
    accs, tails, naccs_of = {}, {}, {}
    for j in jstops:
        for i in range(0, hi, wave):
            tiles = list(range(0, min(wave, hi - i), atom.m))
            plan = atom.plan_for(len(tiles))
            naccs = plan.count if plan is not None else 1
            naccs_of[j, i] = naccs
            for ii in tiles:
                for slot, (row0, col0) in cells.items():
                    for a in range(naccs):
                        accs[j, i, ii, a, slot] = writer.declare(
                            fp, hint='c', uniform=_PER_LANE)
                    rows = _rows_where(writer, i + ii + row0, lo, hi)
                    cols = _columns_where(writer, j + col0, N)
                    if rows is None or cols is None or not start:
                        continue
                    writer.assign(accs[j, i, ii, 0, slot],
                                  chain.load(writer, rows[0], cols[0],
                                             _both(writer, rows[1], cols[1])))
                for ci in range(tail_of(j)):
                    for iii in range(atom.m // 8):
                        tails[j, i, ii, ci, iii] = writer.declare(
                            fp, hint='t', uniform=_PER_LANE)
                        rows = _rows_where(writer, i + ii + 8 * iii, lo, hi)
                        if rows is None or not start:
                            continue
                        writer.assign(tails[j, i, ii, ci, iii],
                                      chain.load(writer, rows[0],
                                                 j + atom.n + ci,
                                                 _both(writer, rows[1],
                                                       _quad_lead(writer))))
    chain.state.clear()
    chain.state.update(accs=accs, tails=tails, naccs=naccs_of)


def _chain_accumulators(chain, atom, j, i, cregs, wave):
    """A member's accumulators for block `i` of column tile `j`: the
    chain's, in the shape `matmul` indexes them -- `[a][p][slot][tile]`, of
    one multiplication."""
    state = chain.state
    naccs = state['naccs'][j, i]
    return naccs, [[[[state['accs'].get((j, i, ii, a, slot))
                      for ii in range(0, wave, atom.m)]
                     for slot in range(cregs)]]
                   for a in range(naccs)]


def _close_chain(writer, ctx, chain, atom, jstops, tail_of, N, wave):
    """The chain's sums written where `_open_chain` read the old values --
    or, where the old value enters at the end (`CHAIN_OLD_VALUE`), read
    there, added and written back.

    A column carried on the fragments is folded over the quad first, in
    every lane of it and outside any guard -- the exchange reads all four --
    and written by the quad's first lane."""
    lo, hi = chain.rows
    cells = d_lane_cells(atom)
    fp = ScalarType(atom.d)
    state = chain.state
    end = CHAIN_OLD_VALUE != 'start'

    def plus_old(value, row, col, cond):
        if not end:
            return value
        return writer.op('add', fp, chain.load(writer, row, col, cond), value,
                         hint='c')
    fold = ctx.target.lexic.reduction('{0}', Operation.ADD, atom.d, 4,
                                      subblock=1)
    for j in jstops:
        for i in range(0, hi, wave):
            naccs = state['naccs'][j, i]
            for ii in range(0, min(wave, hi - i), atom.m):
                for slot, (row0, col0) in cells.items():
                    rows = _rows_where(writer, i + ii + row0, lo, hi)
                    cols = _columns_where(writer, j + col0, N)
                    if rows is None or cols is None:
                        continue
                    part = [state['accs'][j, i, ii, a, slot]
                            for a in range(naccs)]
                    value = part[0]
                    if naccs > 1:
                        # The corrections first, as `matmul` sums them
                        # (`TermPlan.close`).
                        value = atom.plan.each().close(
                            lambda x, y: writer.op('add', fp, x, y,
                                                   hint='c'), part)
                    cond = _both(writer, rows[1], cols[1])
                    value = plus_old(value, rows[0], cols[0], cond)
                    with _guarded(writer, cond):
                        chain.store(writer, value, rows[0], cols[0])
                for ci in range(tail_of(j)):
                    for iii in range(atom.m // 8):
                        rows = _rows_where(writer, i + ii + 8 * iii, lo, hi)
                        if rows is None:
                            continue
                        total = writer.rawexpr(
                            fold, state['tails'][j, i, ii, ci, iii], type_=fp,
                            hint='red', pure=True, movable=False,
                            crosslane=True)
                        cond = _both(writer, rows[1], _quad_lead(writer))
                        total = plus_old(total, rows[0], j + atom.n + ci, cond)
                        with _guarded(writer, cond):
                            chain.store(writer, total, rows[0],
                                        j + atom.n + ci)


def _stacked(writer, ops, ctx, span, atom, M, N, K, kx, threads, mults,
             lane, mine, sync, shift, nslots, ktiles, aregs, cregs, aparts,
             threadrange, stagger, room):
    """`matmul` for a warp shared by several multiplications of one `A`, the
    multiplications stacked along N (`Options.mma_stack_mults`).

    Unstacked, the warp runs a round of instructions per multiplication, each
    over the multiplication's own columns: SeisSol's nine a tile of eight and
    a ninth carried on the fragments (`TAIL_MAX`).  Stacked, column `c` of
    multiplication `p` is column `p * width + c` of one wide `B`, and a tile of
    eight takes whichever columns fall into it -- the ninth of the first and
    the first seven of the second, at sixteen lanes.  `ceil(width * mults / 8)`
    instructions a step and row tile, and no carried column.

    The staging is the unstacked path's, every multiplication's `B` in its own
    region; what changes is who reads it.  A lane's fragment column is
    `lane / 4` of its tile, so the region it reads is the lane's own, and so is
    the region a `D` slot goes back to: `(p - mine) * stride + p * pad`, with
    `p` a value of the lane rather than a round.  Columns past the last
    multiplication's read a real column (clamped) into rows nobody stores.
    """
    C, A, B = ops.C, ops.A, ops.B
    wave = WAVE
    ntile, ktile = 8, 4
    kregs = atom.k // ktile
    width = N - span.start
    total = mults * width
    ntiles = -(-total // atom.n)
    stride = ops.mult_stride()
    bpad, cpad = stagger(atom.k), stagger(8 // mults)
    Bt = writer.alloc(atom.d, (atom.k * width + room,), MemSpace.SHARED,
                      hint='btile', swizzle=XorSwizzle(atom.k))
    crow = width
    csize = -(-(atom.m * crow) // 32) * 32
    Ct = writer.alloc(atom.d, (csize + room,), MemSpace.SHARED, hint='ctile',
                      swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size()))
    back = writer.op('mul', INDEX, mine, stride, hint='r')

    def own(pad):
        return writer.op('mul', INDEX, mine, pad, hint='r') if pad else None

    def toward(p, pad):
        """The shift to multiplication `p`'s copy of a tile, `p` a value."""
        return writer.op('sub', INDEX,
                         writer.op('mul', INDEX, p, stride + pad, hint='r'),
                         back, hint='r')

    steps = [(k, kk) for k in range(0, K, wave)
             for kk in range(0, min(wave, K - k), atom.k)]
    Bv = {}
    for k in range(0, K + kx, threads):
        for jj in range(width):
            Bv[k // threads, jj] = B(writer, None, span.start + jj, k // threads)
    chunk = a_chunk(atom, ctx)

    for i in range(0, M, wave):
        with writer.AnonymousScope():
            tiles = list(range(0, min(wave, M - i), atom.m))
            plan = atom.plan_for(len(tiles) * ntiles)
            naccs = plan.count if plan is not None else 1
            accs = [[[[writer.declare(ScalarType(atom.d), hint='c',
                                      uniform=_PER_LANE)
                       for _ in range(wave // atom.m)]
                      for _ in range(cregs)]
                     for _ in range(ntiles)]
                    for _ in range(naccs)]
            Cvals = accs[0]
            for k, kk in steps:
                trueK = kk + kx
                # Every multiplication stages its own rows of `B`, all its
                # columns, in its own region.
                writer.barrier('wave', **sync)
                writer.mark('defines', Bt)
                for s_, lo, cnt, sub in _lanes_of(k + trueK, atom.k, threads):
                    with threadrange(lo, cnt):
                        for jj in range(width):
                            got = Bv.get((s_, jj))
                            if got is None:
                                got = writer.declare(ScalarType(atom.d), hint='bs')
                            writer.store(Bt, got,
                                         _index(writer, sub=sub, mod=atom.k,
                                                add=jj * atom.k),
                                         shift=own(bpad))
                writer.barrier('wave', **sync)
                # A lane's fragments of stacked tile `jt`: column `lane / 4`
                # of the tile, multiplication `n / width`'s column `n % width`.
                bfr = {}
                for jt in range(ntiles):
                    n = _index(writer, div=ktile, add=jt * atom.n, lane=lane)
                    if (jt + 1) * atom.n > total:
                        n = writer.op('min', INDEX, n, total - 1, hint='a')
                    p = writer.op('div', INDEX, n, width, hint='a')
                    c = writer.op('rem', INDEX, n, width, hint='a')
                    base = writer.op('add', INDEX,
                                     writer.op('mul', INDEX, c, atom.k, hint='a'),
                                     _index(writer, mod=ktile, lane=lane), hint='a')
                    sh = toward(p, bpad)
                    bfr[jt] = [writer.load(Bt, base if not kkk else
                                           writer.op('add', INDEX, base,
                                                     kkk * ktile, hint='a'),
                                           hint='b', shift=sh)
                               for kkk in range(kregs)]
                # `A`, as the order stored it, once for every multiplication.
                afr = {}
                for ii in tiles:
                    mt = (i + ii) // atom.m
                    kt = (k + kk) // atom.k
                    tbase = (mt * ktiles + kt) * (aregs * wave)
                    chunks = []
                    for cc in range(0, aregs, chunk):
                        got = ops.A_slot(writer, tbase + cc * wave, parts=aparts,
                                         width=chunk, **shift)
                        chunks.append(got if aparts > 1 else (got,))
                    afr[ii] = [[(chunks[f // chunk][pt] if chunk == 1 else
                                 writer.extract(chunks[f // chunk][pt], f % chunk,
                                                hint='a'))
                                for f in range(aregs)]
                               for pt in range(aparts)]
                live = [ii for ii in tiles
                        if ops.A_zero is None
                        or not ops.A_zero(i + ii, i + ii + atom.m,
                                          k + kk, k + kk + atom.k)]
                prods = {}
                for ii in live:
                    parts_ = afr[ii]
                    split = ([tuple(_as_tf32(writer, parts_[pt][f])
                                    for pt in range(aparts))
                              for f in range(aregs)] if aparts > 1 else None)
                    for jt in range(ntiles):
                        prods[ii, jt] = atom.products(writer, parts_[0][:aregs],
                                                      bfr[jt], a_split=split)
                for term in range(len(prods[live[0], 0]) if live else 0):
                    partial = plan.partial(term) if plan is not None else 0
                    for ii in live:
                        for jt in range(ntiles):
                            a_op, b_op = prods[ii, jt][term]
                            acc = [accs[partial][jt][cc][ii // atom.m]
                                   for cc in range(cregs)]
                            atom.asmcall(writer, acc, a_op, b_op, acc,
                                         term=atom.term(term), plan=plan)

            for ii in (tiles if naccs > 1 else ()):
                for jt in range(ntiles):
                    for cc in range(cregs):
                        part = [accs[a][jt][cc][ii // atom.m] for a in range(naccs)]
                        Cvals[jt][cc][ii // atom.m] = plan.close(
                            lambda x, y: writer.op('add', ScalarType(atom.d),
                                                   x, y, hint='c'), part)

            Cout = {(q, jj): writer.declare(ScalarType(atom.d), hint='c',
                                            uniform=_PER_LANE)
                    for q in range(mults) for jj in range(width)}
            writer.barrier('wave', **sync)
            for ii in range(0, wave, atom.m):
                with writer.AnonymousScope():
                    writer.mark('defines', Ct)
                    # A `D` slot is cell `2 * lane + off` of its row-major
                    # tile (`accumulator_slots`); its column is the stacked
                    # one, and the row goes back to that column's
                    # multiplication.
                    for jt in range(ntiles):
                        for slot, off in accumulator_slots(atom):
                            cell = _index(writer, scale=2, add=off, lane=lane)
                            row = writer.op('div', INDEX, cell, atom.n, hint='a')
                            n = writer.op('add', INDEX,
                                          writer.op('rem', INDEX, cell, atom.n,
                                                    hint='a'),
                                          jt * atom.n, hint='a')
                            p = writer.op('div', INDEX, n, width, hint='a')
                            c = writer.op('rem', INDEX, n, width, hint='a')
                            to = writer.op('add', INDEX,
                                           writer.op('mul', INDEX, row, crow,
                                                     hint='a'), c, hint='a')
                            cond = (writer.op('lt', BOOL, n, total, hint='g')
                                    if (jt + 1) * atom.n > total else None)
                            with _guarded(writer, cond):
                                writer.store(Ct, Cvals[jt][slot][ii // atom.m],
                                             to, shift=toward(p, cpad))
                    writer.barrier('wave', **sync)
                    for q, lo, cnt, sub in _lanes_of(ii, atom.m, threads):
                        with threadrange(lo, cnt):
                            for jj in range(width):
                                idx = _index(writer, sub=sub, mod=atom.m,
                                             scale=crow, add=jj)
                                writer.assign(Cout[q, jj],
                                              writer.load(Ct, idx, hint='data',
                                                          shift=own(cpad)))
                    writer.barrier('wave', **sync)

            for q in range(mults):
                if i // threads + q >= nslots:
                    continue
                for jj in range(width):
                    C(writer, Cout[q, jj], i // threads + q, span.start + jj)
    return True


def matmul(writer, ops, ctx, span):
    C, A, B = ops.C, ops.A, ops.B
    # Elements, and the loop below walks them a wave at a time.  The
    # accessors take slots, so `i // threads` is what reaches them.  Counted
    # from the first slot's start, where the accessors count, and so to the
    # window's end (`MatmulOperands.lead_first`).
    M = ops.lead_first + ops.lead_elements
    N, K, kx = span.stop, ops.k, ops.kx
    threads, dtype, sparse = ops.threads, ops.accumulator, ops.sparse
    # The warp the fragments are spread over, and how many multiplications
    # share it.  One is the warp-per-multiplication path.  More, and the warp
    # runs one round of MMAs per multiplication: each one stages its own `A`
    # and `B` in its own shared region, round `p` reads its fragments out of
    # multiplication `p`'s, and `D` goes back through that region to the
    # lanes that own the rows.  The staging stores and the epilogue reads are
    # the multiplication's (`threadIdx.x`); the fragment reads and the `D`
    # stores are the warp's (`lane`).
    wave = WAVE
    # Wider than the warp: the multiplication's rows lie a block of 32 to a
    # warp, and every warp runs the instructions for its own blocks.  `A` comes
    # in the order it is stored in, over all lanes (`_wide_fragment_order`);
    # `B` is the multiplication's, staged once for all of its warps behind a
    # barrier of the multiplication; `D` goes back through a tile of each warp.
    wide = threads > wave
    mults = 1 if wide else wave // threads
    # The lanes a block of rows spans in the order `A` is stored in.
    span_lanes = threads if wide else wave
    # Lead slots per lane.  A wave of rows spans `mults` of them, and one past
    # the operand's last holds no rows at all.
    nslots = -(-M // threads)

    def lanerange(start, size):
        """`threadrange` by the lane in the warp, for a multiplication whose
        warps take their own rows back (`wide`)."""
        cond = None
        if start > 0:
            cond = writer.op('ge', BOOL, lane, start, hint='g')
        if start + size < wave:
            upper = writer.op('lt', BOOL, lane, start + size, hint='g')
            cond = upper if cond is None else writer.op('and', BOOL, cond,
                                                        upper, hint='g')
        return writer.if_(cond) if cond is not None else writer.AnonymousScope()

    def threadrange(start, size):
        """The lanes that take part in one staging step.

        A structured `if_` rather than `writer.If`, which takes a string and
        emits a raw block.  Both spell the same guard and emit identical C++
        -- what differs is that here the condition is a value, so a pass
        walking the body can tell which lanes reach an access inside.  Without
        that, `pir/banks.py` would count all 32 into every bank and read 72
        conflict-free accesses in `rectangular` as 2-way.
        """
        cond = None
        tid = writer.thread_id('x')
        if start > 0:
            cond = writer.op('ge', BOOL, tid, start, hint='g')
        if start + size < threads:
            upper = writer.op('lt', BOOL, tid, start + size, hint='g')
            cond = upper if cond is None else writer.op('and', BOOL, cond,
                                                        upper, hint='g')
        return writer.if_(cond) if cond is not None else writer.AnonymousScope()

    if sparse:
        return False

    # for now.
    # TODO for later: split matrix into tiles
    # if too small for matrix tile (or with zero padded), use FMA instead
    atom = instr_for(dtype, columns=ops.n, lead=ops.lead_elements,
                     depth=ops.k + ops.kx, sm=sm_of(ctx))

    # Staged fragments, by slot.  Dicts because the B index is a pair and the
    # extents are loop-derived; what matters is that these hold values, not
    # C++ identifiers built out of a `varalloc` name.
    Areg = {}
    AregParts = None            # per part, allocated once the atom is known
    Breg = {}

    # `supports()` is the gate; this is the guard for a direct caller.
    assert ((threads <= wave and wave % threads == 0)
            or (threads % wave == 0 and threads // wave in WIDE_WARPS))
    if wide and (ops.A_slot is None or ops.chain is not None
                 or ops.lead_width != 1):
        # Declined, and the nest computes it: the warps name their tiles in
        # the stored order and nowhere else.
        return False
    # A chain's sum stays in the accumulators from its first product to its
    # last (`MatmulOperands.chain`): one multiplication per warp, whose
    # lanes are the D layout's, one row per lane.
    chain = ops.chain
    if chain is not None and (mults != 1 or ops.lead_width != 1):
        raise InternalError(
            f'a chain of products over {threads} lanes at lead width '
            f'{ops.lead_width}: the D layout is a warp\'s, one row per lane')
    if wide:
        tid = writer.thread_id('x')
        lane = writer.op('rem', INDEX, tid, wave, hint='wl')
        warp = writer.op('div', INDEX, tid, wave, hint='w')
        mine, region = None, (lambda p: None)
    else:
        lane, mine, region = _warp_group(writer, ops, threads, mults)
    # A barrier here meets the warp.  Where the warp holds several
    # multiplications all of them have to arrive, and the count is what says
    # so to `barrier` -- as `convergence_scope` says it to the loop around.
    # Where the multiplication holds several warps, it meets all of them: they
    # share the `B` tile, and the epilogue's tiles lie over it.
    sync = {} if mults == 1 else {'threads': threads}
    shift = {} if mults == 1 else {'shift': mine}

    def bar():
        if wide:
            writer.barrier('mult', threads=threads)
        else:
            writer.barrier('wave', **sync)

    ntile = 8
    mtile = 8
    ktile = 4

    nregs = atom.n // ntile
    mregs = atom.m // mtile
    kregs = atom.k // ktile

    aregs = (atom.m * atom.k) // wave
    # How many k tiles a pre-ordered operand was laid out in.  Read from
    # `tile_starts` and not from a ceiling, so the emitter names a tile the
    # same way `fragment_order` did -- the two are one layout, and the only
    # way for them to disagree is to derive it twice.
    ktiles = len(tile_starts(K, wave, atom.k))
    bregs = (atom.n * atom.k) // wave
    cregs = (atom.m * atom.n) // wave

    # Fragment slots of `B`, filled by the loads and read by the MMA.
    # Generously sized: the index is `kkk + jj * kregs`, so the bound is a
    # product of loop extents rather than the register count.
    # One list per round: round `p` multiplies multiplication `p`'s `B`.
    Bfrag = [[None] * (bregs * nregs * kregs * 8) for _ in range(mults)]
    BfragLo = [[None] * (bregs * nregs * kregs * 8) for _ in range(mults)]
    # One staging chain per part.  `a_parts == 1` is the ordinary operand and
    # every list below is one long -- so the prepared case is the general one
    # and the ordinary case is its `n = 1`, rather than the two being
    # branches.
    aparts = ops.a_parts
    # Whether `A` is stored in the order this reads it.  Where it is, the
    # staging tile below is not an optimization that was skipped -- it is a
    # transform that already happened, once, on the host, for a batch that
    # shares the operand.
    aordered = ops.A_slot is not None
    # Whether `B` can be read where it lies instead of redistributed.  Asked
    # once and for the whole span: the tile is either needed or it is not, and
    # a path that staged half the fragments would still pay for it.
    # Only on a warp of its own: a neighbor's `B` lies behind a pointer this
    # lane does not hold, so it comes through the neighbor's tile.
    bdirect = (mults == 1 and not wide
               and ops.B_frag is not None and ops.B_direct is not None
               and ops.B_direct(ktile, ntile) and atom.n == ntile)
    AregParts = [Areg] + [{} for _ in range(1, aparts)]
    # A warp of its own reads the epilogue tile at the index the lane gives;
    # a shared one reads its own rows, one run per slot they span.
    alone = mults == 1
    # The staging stores and the epilogue reads happen in every
    # multiplication of the warp at once, each in its own region and at the
    # same offsets -- so the regions' distance decides their banks, and where
    # it is a multiple of 32 all of them land on the same ones.  So a tile is
    # staggered by `stagger(...)` elements per multiplication, making the
    # distance the one its access pattern needs: `B` is staged in runs of
    # eight (eight banks apart), and the epilogue reads swizzled rows of eight,
    # whose banks repeat every eight (`8 / mults` apart, modulo eight).  `A` is
    # not: it is staged four consecutive elements per lane, which ptxas merges
    # into one 16-byte store, and a 16-byte access is served eight lanes at a
    # time -- one multiplication at eight lanes, half of one at sixteen -- so
    # its regions never meet in a bank, and a stagger that is not a multiple
    # of four only breaks the merge (measured: twice the stores, 3-way).  The
    # fragment reads and the `D` stores see one region per instruction, and a
    # shift common to all lanes does not change their banks.  Measured on
    # `local_flux` at eight lanes, unstaggered: `B` stores 3-way, epilogue
    # reads 4-way.
    #
    # The distance is the multiplication's arena, which is laid out after the
    # body (`pir.allocate`), so a tile keeps room for any stagger and a body
    # built before the distance was known has the same buffers as the one
    # built after (`Generator._place_section`).
    staggered = not alone and mults <= 8

    def stagger(target):
        if not staggered:
            return 0
        return (target - ops.mult_stride()) % 32
    apad, bpad, cpad = 0, stagger(atom.k), stagger(8 // mults)
    room = (mults - 1) * 31 if staggered else 0

    def at(p, pad):
        """The shift to multiplication `p`'s copy of a tile staggered by
        `pad`, or to this lane's own where `p` is `None`."""
        if alone:
            return None
        if p is None:
            return writer.op('mul', INDEX, mine, pad, hint='r') if pad else None
        r = region(p)
        return writer.op('add', INDEX, r, p * pad, hint='r') if pad and p else r

    # The multiplications of a warp stacked along N (`Options.mma_stack_mults`):
    # where `A` is the same for all of them, one instruction serves the
    # columns of several.  Taken here, before the tiles below are allocated,
    # since it lays its own out.
    if (mults > 1 and chain is None and ops.a_uniform and aordered
            and ops.lead_width == 1
            and atom.mode in (MMAMode.DIRECT, MMAMode.TF32)
            and ctx is not None and ctx.get_user_options().mma_stack_mults):
        return _stacked(writer, ops, ctx, span, atom, M, N, K, kx, threads,
                        mults, lane, mine, sync, shift, nslots, ktiles,
                        aregs, cregs, aparts, threadrange, stagger, room)

    # `B` split once, as its values are loaded, where it is staged at all.
    bsplit = BSPLIT_STAGED and not bdirect and atom.mode == MMAMode.TF32
    BregHi, BregLo = {}, {}

    # The columns past the last whole tile.  Padded into a tile of their own
    # they cost as much as a whole one -- three HMMAs a step for the ninth
    # column of `local_flux` -- so a narrow remainder is carried by the last
    # whole tile instead: every lane multiplies the A fragments it holds anyway
    # by the remainder's B, and the four lanes sharing a row sum their partials
    # in the epilogue, through the tile `D` goes through (`TAIL_MAX`).
    width = N - span.start
    ntail = width % atom.n
    tailed = (0 < ntail <= TAIL_MAX and width > atom.n
              and atom.mode in TAIL_MODES)
    jstops = list(range(span.start, N - ntail if tailed else N, atom.n))
    tailbase = cregs * wave
    tailcol = atom.m * ktile

    # The staging tiles, in the multiplication's arena.  Each one is written
    # whole in bursts -- `B` once a step, `A` once a tile of rows, `C` once a
    # block of the epilogue -- and read only inside the burst that wrote it,
    # so a burst says so in front of its first store (`mark defines`) and
    # the allocator puts the tiles over each other, and over any buffer of
    # the multiplication, wherever the two are never occupied together: `C`
    # over `A` and `B`, for one, which are dead once the steps are done.
    #
    # Every burst starts behind a barrier of the warp, and the last one ends
    # in one.  That is what makes such an overlap safe here: a neighbor's
    # lanes read this multiplication's tiles and store into its epilogue
    # tile, and a barrier of one multiplication does not meet them.
    #
    # `aparts` scalars per slot, adjacent, so a fragment's parts are one
    # access rather than one each -- see the note below the B tile.
    Ashm = writer.alloc(atom.d, (aparts * aregs * wave,), MemSpace.SHARED,
                        hint='atile')
    # The B tile is written a row at a time and read a column at a time, which
    # no linear stride can serve without bank conflicts: 32 lanes read 32
    # distinct elements spread over 60, and 240 bytes do not fit in 128 of
    # bank width.  Padding moves the collision, transposing moves it to the
    # store; permuting each row costs nothing and clears both.  Measured over
    # the emitted addresses: 1-way, against 2-way unpermuted.
    #
    # Staged once for every step of a product, before its rows, where the
    # caller asks (`Options.mma_stage_b_once`): a step's tile `bstep` elements
    # after the one before.  Otherwise once per step and block of rows, each
    # between two barriers of the warp.
    once = (not bdirect and chain is None and ctx is not None
            and bool(ctx.get_user_options().mma_stage_b_once))
    bstep = bregs * wave + tailed * ntail * atom.k
    nsteps = sum(len(range(0, min(wave, K - k), atom.k))
                 for k in range(0, K, wave)) if once else 1
    Bshm = writer.alloc(atom.d, (bstep * nsteps + room,),
                        MemSpace.SHARED, hint='btile',
                        swizzle=XorSwizzle(atom.k))
    # The lower TF32 halves, where `B` is staged split (`BSPLIT_STAGED`): the
    # same layout, so one address reads both.
    BshmLo = (writer.alloc(atom.d, (bstep * nsteps + room,), MemSpace.SHARED,
                           hint='btilelo', swizzle=XorSwizzle(atom.k))
              if bsplit else None)
    # One tile with the parts *adjacent*, not one tile per part.
    #
    # A tile per part would keep the fragment read's arithmetic -- slot times
    # the wave -- unchanged, and that is the wrong thing to optimize: it saves
    # one allocation and pays one access per fragment per part.  Measured, two
    # parts in tiles of their own cost +896 LDS and +904 global loads against
    # the single-part kernel, and the kernel is bound by exactly that traffic.
    #
    # Adjacent, the two halves of one fragment are one 8-byte access, and the
    # same holds in global memory, where `DataView._elem_parts` already
    # interleaves them.  The address gains a factor and an addend; ptxas
    # merges the neighboring scalar accesses, as it already does for the four
    # consecutive stores below.
    #
    # The epilogue tile is written lane-strided across the whole warp and
    # read row-strided by `atom.n`, so it collides both ways: 4-way on the
    # read, 2-way on the write.  The width is the wave, not the row -- and it
    # has to be chosen per tile rather than fixed, because no single value
    # serves every access here.  Measured over the four patterns this path
    # emits:
    #
    #             none   xor8  xor16  xor32
    #   B load     2-w    1-w    2-w    2-w
    #   C load     4-w    2-w    1-w    1-w
    #   C store    2-w    2-w    2-w    1-w
    #
    # `tools/bank_conflicts.py` is what keeps those honest.
    #
    # Those are four-byte elements, whose row of 32 fills the banks once.  An
    # eight-byte element fills them in sixteen, and a row of the wave then
    # spans two: the XOR over 32 sends rows two apart to the same bank, and
    # FP64's store and read were both 2-way (`ctile` was 72 of the 124
    # conflicting accesses of `localFluxAll` o6 on sm_90).  So the width is
    # the elements of one pass over the banks, which for FP32 is the wave.
    #
    # A chain has none: its sum stays where the instruction leaves it.
    #
    # One tile a warp where the multiplication spans several: each takes its
    # own rows back, `cstep` elements after the warp before it.
    cstep = -(-(tailbase + tailed * ntail * tailcol) // 32) * 32
    Cshm = (None if chain is not None else
            writer.alloc(atom.d, ((cstep * (threads // wave) if wide else
                                   tailbase + tailed * ntail * tailcol) + room,),
                         MemSpace.SHARED, hint='ctile',
                         swizzle=XorSwizzle(BANK_ROW_BYTES // atom.d.size())))
    cwarp = (writer.op('mul', INDEX, warp, cstep, hint='r') if wide and Cshm
             is not None else None)

    def cshift(p):
        """The shift to round `p`'s epilogue tile, or the warp's own."""
        return cwarp if wide else at(p, cpad)

    # Every step of the contraction, per block of rows.
    steps = [(k, kk) for k in range(0, K, wave)
             for kk in range(0, min(wave, K - k), atom.k)]

    def quads(i, k, kk):
        """Every tile's A fragments for one step, as the order stored them:
        `aregs` consecutive slots from `tbase + aregs * lane`, one wide access
        per part -- the register group the instruction takes, loaded in place
        (`fragment_order`).  The operand is batch-constant, so a warp shared
        by several multiplications reads it once for all of them, over all of
        its lanes (`shift`)."""
        out = {}
        chunk = a_chunk(atom, ctx)
        for ii in (range(0, wave, atom.m) if wide else
                   range(0, min(wave, M - i), atom.m)):
            # The block's tile, as the order counts tiles: over the lanes of a
            # block of rows (`span_lanes`), the warps' tiles side by side.
            mt = (i // span_lanes) * (wave // atom.m) + ii // atom.m
            kt = (k + kk) // atom.k
            tbase = (mt * ktiles + kt) * (aregs * span_lanes)
            # One access per chunk of `chunk` fragments (`a_chunk`): the whole
            # tile at once where the order is lane by lane per tile.
            chunks = []
            for c in range(0, aregs, chunk):
                got = ops.A_slot(writer, tbase + c * span_lanes, parts=aparts,
                                 width=chunk, **shift)
                chunks.append(got if aparts > 1 else (got,))
            out[ii] = {None: [[(chunks[f // chunk][pt] if chunk == 1 else
                                writer.extract(chunks[f // chunk][pt],
                                               f % chunk, hint='a'))
                               for f in range(aregs)]
                              for pt in range(aparts)]}
        return out

    # `PREFETCH` steps ahead where the fragments come straight from memory:
    # nothing else stands between such a load and its instruction -- stored
    # split, the operand needs no split in between either.  One
    # sequence over every column tile and block of rows, so a block does not
    # start cold; the loads of the next one are issued in this one, and the
    # scopes around both become plain statements to keep them visible there
    # (the names are the IR's and do not collide without them).
    ahead = prefetch(ctx) if aordered else 0
    sequence = [(i, k, kk) for _ in jstops for i in range(0, M, span_lanes)
                for k, kk in steps]
    fetched, issued = {}, 0
    at_step = 0
    # Within one block of rows only, where the caller asked for that
    # (`Options.mma_prefetch_across`): the loads stop at the block's last
    # step, and the next block starts cold.
    across = ctx is None or ctx.get_user_options().mma_prefetch_across

    def fetch(upto):
        nonlocal issued
        if not across:
            upto = min(upto, (at_step // len(steps) + 1) * len(steps) - 1)
        while issued <= min(upto, len(sequence) - 1):
            fetched[issued] = quads(*sequence[issued])
            issued += 1

    def scope():
        return contextlib.nullcontext() if ahead else writer.AnonymousScope()

    def tail_of(j):
        return ntail if tailed and j == jstops[-1] else 0

    if chain is not None and chain.opens:
        _open_chain(writer, chain, atom, jstops, tail_of, N, wave)

    for j in jstops:
        # The last whole tile carries the narrow remainder, if there is one.
        tail = ntail if tailed and j == jstops[-1] else 0
        ncols = atom.n + tail
        with scope():
            for k in range(0, K + kx, threads):
                # `var is None` asks the accessor for the value rather than a
                # name to write into.  The padding slots are a `declare`:
                # nothing loads them, and the MMA reads a zero.
                # Over several warps, the lanes past the contraction's rows
                # read nothing: a slot of 64 or 128 rows reaches far past a
                # `B` of 33 staged in shared memory -- out of the arena, and
                # what is there, a NaN times `A`'s padding zero, is a NaN.
                past = wide and k + threads > K + kx
                for jj in range(0, min(ncols, N - j)):
                    if past:
                        held = writer.declare(ScalarType(atom.d), hint='bs')
                        within = writer.op('lt', BOOL, writer.thread_id('x'),
                                           K + kx - k, hint='g')
                        with writer.if_(within):
                            writer.assign(held, B(writer, None, j + jj,
                                                  k // threads))
                        Breg[k // threads, jj] = held
                    else:
                        Breg[k // threads, jj] = B(writer, None, j + jj,
                                                   k // threads)
                for jj in range(min(ncols, N - j), ncols):
                    Breg[k // threads, jj] = writer.declare(ScalarType(atom.d),
                                                            hint='bs')
                if bsplit:
                    for jj in range(ncols):
                        h, l = tfconvert(writer, [Breg[k // threads, jj]])[0]
                        BregHi[k // threads, jj] = _as_float(writer, h)
                        BregLo[k // threads, jj] = _as_float(writer, l)
            if once:
                # Every step's tile at once, for every block of rows: two
                # barriers a product rather than two a step and block.
                bar()
                writer.mark('defines', *[t for t in (Bshm, BshmLo)
                                         if t is not None])
                for s0, (k0, kk0) in enumerate(steps):
                    for s_, lo, cnt, sub in _lanes_of(k0 + kk0 + kx, atom.k,
                                                      threads):
                        with threadrange(lo, cnt):
                            for jj in range(0, ncols):
                                to = _index(writer, sub=sub, mod=atom.k,
                                            add=jj * atom.k + s0 * bstep)
                                src = BregHi if bsplit else Breg
                                got = src.get((s_, jj))
                                if got is None:
                                    got = writer.declare(ScalarType(atom.d),
                                                         hint='bs')
                                writer.store(Bshm, got, to, shift=at(None, bpad))
                                if bsplit:
                                    low = BregLo.get((s_, jj))
                                    if low is None:
                                        low = writer.declare(ScalarType(atom.d),
                                                             hint='bs')
                                    writer.store(BshmLo, low, to,
                                                 shift=at(None, bpad))
                bar()
            for i in range(0, M, span_lanes):
                with scope():
                    # One value per accumulator slot rather than a `[cregs][n]`
                    # array named by `varalloc`: such an array is a C++
                    # identifier the IR knows nothing about, so `mma.sync`'s
                    # read-write operand could not be a value and the asm
                    # would have to stay raw text.  Each slot has a definition
                    # point and a use chain.  One set per round: round `p`
                    # accumulates multiplication `p`'s rows.
                    # A warp of a wide multiplication runs every tile of its
                    # block: the warps run one body, and the order holds
                    # zeros for the rows a block does not have.
                    tiles = list(range(0, wave, atom.m) if wide else
                                 range(0, min(wave, M - i), atom.m))
                    # Where the step has too few chains for its HMMAs to
                    # issue back to back, every product gets an accumulator
                    # of its own (`CHAINS_MIN`).  `Cvals` is the first.
                    if chain is not None:
                        naccs, accs = _chain_accumulators(chain, atom, j, i,
                                                          cregs, wave)
                        plan = (atom.plan.each() if naccs > 1
                                else atom.plan)
                    else:
                        plan = atom.plan_for(len(tiles) * mults)
                        naccs = plan.count if plan is not None else 1
                        accs = [[[[writer.declare(ScalarType(atom.d), hint='c',
                                                  uniform=_PER_LANE)
                                   for _ in range(wave // atom.m)]
                                  for _ in range(cregs)]
                                 for _ in range(mults)]
                                for _ in range(naccs)]
                    Cvals = accs[0]
                    # The remainder's partial sums, `(round, tile, column, row
                    # group) -> value`: a lane's share of rows `g` and `g + 8`,
                    # over the `k` it holds.  Values and not declared registers,
                    # because the steps below share one scope.
                    Tvals = {}
                    for s, (k, kk) in enumerate(steps):
                        trueK = kk + kx
                        # Where every step was staged before the rows, step
                        # `s`'s tile is `s * bstep` in.
                        boff = s * bstep if once else 0
                        if not bdirect and not once:
                            # Read once per lane at one
                            # distribution and handed to the lanes
                            # that want it at another.  Where the
                            # fragment's own address is
                            # expressible, none of this happens.
                            # Every multiplication stages its own
                            # rows in its own region, one run per
                            # slot the step spans -- the remainder's
                            # columns with them.
                            bar()
                            writer.mark('defines', *[t for t in (Bshm, BshmLo)
                                                     if t is not None])

                            def breg(regs, s_, jj):
                                """`B`'s slot `s_`, or zero past the
                                operand's depth.  The slots are read up to
                                the step's last depth, which a deep atom
                                (sm_90's F64, sixteen) takes past the last
                                slot `B` filled -- a KeyError, where `A`'s
                                padding makes every such product zero."""
                                got = regs.get((s_, jj))
                                return (got if got is not None else
                                        writer.declare(ScalarType(atom.d),
                                                       hint='bs'))

                            for s_, lo, cnt, sub in _lanes_of(k + trueK, atom.k,
                                                              threads):
                                with threadrange(lo, cnt):
                                    for jj in range(0, ncols):
                                        to = _index(writer, sub=sub, mod=atom.k,
                                                    add=jj * atom.k)
                                        writer.store(Bshm,
                                                     breg(BregHi if bsplit
                                                          else Breg, s_, jj),
                                                     to, shift=at(None, bpad))
                                        if bsplit:
                                            writer.store(BshmLo,
                                                         breg(BregLo, s_, jj), to,
                                                         shift=at(None, bpad))
                            bar()

                        for jj in range(0, nregs):
                            for kkk in range(0, kregs):
                                # The loaded value *is* the
                                # fragment.  Copying it into a
                                # `varalloc` name and handing the
                                # name to the MMA would be pure
                                # indirection: a declaration and an
                                # assignment per fragment, and a
                                # C++ identifier where the IR has a
                                # value all along.
                                # The fragment layout: the lane's
                                # column within the tile, plus its
                                # row scaled by the tile width.
                                # Two lane terms, so `_index` does
                                # not fit and the sum is written
                                # out -- still operations, and the
                                # two `thread_id` reads are one
                                # value after `cse`.
                                if bdirect:
                                    Bfrag[0][kkk + jj * kregs] = _bfrag(
                                        writer, ops,
                                        j + jj * ntile,
                                        k + trueK + kkk * ktile,
                                        ktile, ntile, N, K + kx, atom,
                                        threads)
                                    continue
                                col = _index(writer, mod=ktile, lane=lane)
                                row = _index(writer, div=ktile,
                                             add=jj * ntile,
                                             scale=atom.k, lane=lane)
                                addr = writer.op('add', INDEX, col, row, hint='a')
                                if kkk * ktile + boff:
                                    addr = writer.op('add', INDEX, addr,
                                                     kkk * ktile + boff, hint='a')
                                # Round `p` reads multiplication
                                # `p`'s tile.
                                for p in range(mults):
                                    Bfrag[p][kkk + jj * kregs] = writer.load(
                                        Bshm, addr, hint='b', shift=at(p, bpad))
                                    if bsplit:
                                        BfragLo[p][kkk + jj * kregs] = writer.load(
                                            BshmLo, addr, hint='b', shift=at(p, bpad))

                        # The remainder's B, at the `k` a lane's A fragments
                        # hold -- `t % ktile` plus the fragment's `ktile` step
                        # -- and one column for every lane.  Read where it lies
                        # where `B` is (`nblock` of one: no lane term in the
                        # column), from the staged tile otherwise.
                        btail = {}
                        for p in range(mults):
                            for kf in range(kregs):
                                for ci in range(tail):
                                    if bdirect:
                                        btail[p, kf, ci] = _bfrag(
                                            writer, ops, j + atom.n + ci,
                                            k + trueK + kf * ktile, ktile, 1,
                                            N, K + kx, atom, threads)
                                        continue
                                    at_ = _index(writer, mod=ktile, lane=lane,
                                                 add=kf * ktile + (atom.n + ci) * atom.k
                                                 + boff)
                                    btail[p, kf, ci] = writer.load(
                                        Bshm, at_, hint='b', shift=at(p, bpad))
                                    if bsplit:
                                        # `hi + lo` is the value exactly: `lo`
                                        # is `b - hi`, which a float holds.
                                        btail[p, kf, ci] = writer.op(
                                            'add', ScalarType(atom.d), btail[p, kf, ci],
                                            writer.load(BshmLo, at_, hint='b',
                                                        shift=at(p, bpad)), hint='b')

                        # Parts innermost, so one element's parts
                        # are read next to each other.  They are
                        # adjacent in memory -- the part index is
                        # the innermost stride -- but a compiler
                        # merges neighboring accesses only where
                        # they are also neighbors in the
                        # instruction stream, and reading all of
                        # part 0 and then all of part 1 leaves them
                        # far apart.  Measured: separated, the two
                        # parts cost 1809 global loads; adjacent,
                        # ptxas folds them back into the 905 the
                        # single-part kernel issues.
                        if aordered:
                            fetch(at_step + ahead)
                            frags_by_ii = fetched.pop(at_step)
                            at_step += 1
                        else:
                            # Read once per lane and redistributed
                            # through the tile below.  A
                            # pre-ordered operand skips both: it
                            # was redistributed before the kernel
                            # ran, so a lane reads its own
                            # fragments and nothing else's.  A
                            # wave of rows spans `mults` slots of
                            # a lane, and one past the operand's
                            # last has no rows and holds zero.
                            for q in range(mults):
                                slot = i // threads + q
                                live = (min(atom.k, K - k - kk)
                                        if slot < nslots else 0)
                                for kkk in range(0, live):
                                    got = A(writer, None, slot,
                                            k + kk + kkk, parts=aparts)
                                    got = ((got,) if aparts == 1 else got) or (None,) * aparts
                                    for pt in range(aparts):
                                        # A structural zero of a sparse `A`
                                        # is no read at all (`Symbol.load`),
                                        # and the tile still needs its zero
                                        # -- in every part, as a padding slot
                                        # below.  Handed on as it came, it
                                        # would be a store of nothing:
                                        # SeisSol's damage `derivative` and
                                        # `damageCellIntegral` would not
                                        # generate under tensor cores.
                                        AregParts[pt][q, kkk] = (
                                            got[pt] if got[pt] is not None
                                            else writer.declare(
                                                ScalarType(atom.d), hint='as'))
                                for kkk in range(live, atom.k):
                                    for pt in range(aparts):
                                        # A padding slot reads zero in
                                        # every part, and for a split
                                        # that is the right answer: it
                                        # says the part before it was
                                        # exact, which for a slot
                                        # nothing multiplies is true.
                                        AregParts[pt][q, kkk] = writer.declare(
                                            ScalarType(atom.d), hint='as')

                            # Every tile's fragments before any product, so
                            # that the products can be issued across tiles.
                            frags_by_ii = {}
                            for ii in tiles:
                                bar()
                                writer.mark('defines', Ashm)
                                for q, lo, cnt, sub in _lanes_of(ii, atom.m, threads):
                                    with threadrange(lo, cnt):
                                        # for kkk in range(0, atom.k):
                                        #     writer(f'{shmptr}[{aoffs} + (threadIdx.x - {ii}) % {atom.m} + {kkk * atom.m}] = {Areg}_{kkk};')
                                        for kkk in range(0, atom.k, ktile):
                                            # `ktile` consecutive
                                            # elements, written one at a
                                            # time rather than packed.
                                            #
                                            # A `pack` into
                                            # `ScalarType(atom.d, 4)`
                                            # and one wide store would
                                            # cover them: `CudaLexic`
                                            # renders the packed value
                                            # as `tensorforge::VectorT<T,
                                            # 4>`, which `cuda.h`
                                            # defines as a struct that
                                            # device code takes as a
                                            # value.  The store would
                                            # need the address aligned
                                            # to the full width, as the
                                            # natural `VectorT` is.
                                            base = _index(
                                                writer, sub=sub, mod=atom.m,
                                                scale=ktile, add=kkk * atom.m)
                                            for n in range(ktile):
                                                addr = base if n == 0 else writer.op(
                                                    'add', INDEX, base, n, hint='a')
                                                first = (addr if aparts == 1
                                                         else writer.op('mul', INDEX, addr,
                                                                        aparts, hint='a'))
                                                for pt in range(aparts):
                                                    to = (first if pt == 0
                                                          else writer.op('add', INDEX,
                                                                         first, pt,
                                                                         hint='a'))
                                                    writer.store(Ashm,
                                                                 AregParts[pt][q, kkk + n],
                                                                 to, shift=at(None, apad))
                                bar()

                                # Where `A` is the same for every
                                # multiplication every lane reads
                                # multiplication 0's copy, once
                                # for all rounds -- one region for
                                # the whole warp, so the banks are
                                # the tile's alone.  Otherwise
                                # round `p` reads `p`'s.
                                srcs = ([None] if alone else [0] if ops.a_uniform
                                        else list(range(mults)))
                                frags = {}
                                for src in srcs:
                                    got_parts = [[None] * aregs for _ in range(aparts)]
                                    for kf in range(0, kregs):
                                        for iii in range(0, mregs):
                                            #writer(f'{atom.d.ctype()} {Areg2}_{iii + kk * mregs} = {shmptr}[{aoffs} + (threadIdx.x / {ktile}) + (threadIdx.x % {ktile} + {kk * ktile}) * {atom.m} + {iii * mtile}];')
                                            faddr = _index(writer, add=(iii + kf * mregs) * wave,
                                                           lane=lane)
                                            if aparts > 1:
                                                faddr = writer.op('mul', INDEX, faddr,
                                                                  aparts, hint='a')
                                            far = None if src is None else at(src, apad)
                                            got_parts[0][iii + kf * mregs] = writer.load(
                                                Ashm, faddr, hint='a', shift=far)
                                            for pt in range(1, aparts):
                                                got_parts[pt][iii + kf * mregs] = writer.load(
                                                    Ashm, writer.op('add', INDEX, faddr, pt,
                                                                    hint='a'), hint='a',
                                                    shift=far)
                                    frags[src] = got_parts
                                frags_by_ii[ii] = frags

                        # Where A was stored prepared the
                        # parts are handed over as they
                        # were read, one tuple per
                        # fragment.  What a mode does with
                        # them is its own: the TF32 branch
                        # takes two and issues three
                        # products, a BF16 one would take
                        # three.  The reinterpretation to
                        # the operand type is
                        # arithmetic-free.
                        # Tiles whose rows of `A` are zero over this step's
                        # contraction indices, where the operand's numbers are
                        # known (`MatmulOperands.A_zero`): no product is issued
                        # for them.  Their fragments are still read -- a lane's
                        # load serves every tile of its slot -- so what goes is
                        # the instruction, and with it the remainder's FMAs.
                        # Over several warps a tile is the same instruction
                        # for all of them, each on its own block's rows: it
                        # goes where it is zero in every one.
                        live = [ii for ii in tiles
                                if ops.A_zero is None
                                or not all(ops.A_zero(i + w * wave + ii,
                                                      i + w * wave + ii + atom.m,
                                                      k + kk, k + kk + atom.k)
                                           for w in range(threads // wave
                                                          if wide else 1))]
                        prods = {}
                        for ii in live:
                            frags = frags_by_ii[ii]
                            splits = {src: ([tuple(_as_tf32(writer, got_parts[pt][f])
                                                   for pt in range(aparts))
                                             for f in range(aregs)]
                                            if aparts > 1 else None)
                                      for src, got_parts in frags.items()}
                            for p in range(mults):
                                src = p if p in frags else next(iter(frags))
                                bhalves = ([(_as_tf32(writer, Bfrag[p][f]),
                                             _as_tf32(writer, BfragLo[p][f]))
                                            for f in range(bregs)] if bsplit else None)
                                prods[ii, p] = atom.products(
                                    writer, frags[src][0][:aregs], Bfrag[p][:bregs],
                                    a_split=splits[src], b_split=bhalves)
                        # Term by term across every accumulator of the step,
                        # not accumulator by accumulator: 3xTF32 puts its
                        # three products into one accumulator, and issued
                        # back to back each waits for the one before.
                        # Measured on GB200 (HMMA latency ~20 cycles, one
                        # issued per 8): two accumulators between them cost
                        # 25 % at one warp per scheduler, eight cost nothing
                        # -- and a shared warp has `2 * mults`.
                        for term in range(len(prods[live[0], 0]) if live else 0):
                            partial = (plan.partial(term) if plan is not None
                                       else 0)
                            for ii in live:
                                for p in range(mults):
                                    a_op, b_op = prods[ii, p][term]
                                    acc = [accs[partial][p][c][ii // atom.m]
                                           for c in range(cregs)]
                                    atom.asmcall(writer, acc, a_op, b_op, acc,
                                                 term=atom.term(term),
                                                 plan=plan)

                        # The remainder on the fragments already in hand: a
                        # lane's A fragment `iii + kf * mregs` is row `g + 8
                        # * iii`, column `t + ktile * kf` of the tile, so it
                        # meets the remainder's B at that column.  In full
                        # precision -- the parts added back where A is stored
                        # split.
                        if tail:
                            fp = ScalarType(atom.d)
                            full = {}
                            for ii in live:
                                frags = frags_by_ii[ii]
                                for p in range(mults):
                                    src = p if p in frags else next(iter(frags))
                                    if (ii, src) not in full:
                                        parts_ = frags[src]
                                        full[ii, src] = [
                                            parts_[0][f] if aparts == 1 else
                                            writer.op('add', fp, parts_[0][f],
                                                      parts_[1][f], hint='af')
                                            for f in range(aregs)]
                                    af = full[ii, src]
                                    for ci in range(tail):
                                        for iii in range(mregs):
                                            acc = Tvals.get((p, ii, ci, iii))
                                            for kf in range(kregs):
                                                a_ = af[iii + kf * mregs]
                                                b_ = btail[p, kf, ci]
                                                acc = (writer.op('mul', fp, a_, b_, hint='t')
                                                       if acc is None else
                                                       writer.op('fma', fp, a_, b_, acc,
                                                                 hint='t'))
                                            Tvals[p, ii, ci, iii] = acc

                    if chain is not None:
                        # The carried column's partials go into the chain's,
                        # and the sum stays where it is: the last member
                        # writes it (`_close_chain`).
                        for (p, ii, ci, iii), partial in Tvals.items():
                            writer.accumulate(
                                chain.state['tails'][j, i, ii, ci, iii],
                                partial)
                        continue

                    # A tile left out at every step has no remainder partials;
                    # the epilogue reads them per tile that exists, and zero is
                    # what they sum to.
                    for ii in tiles:
                        for p in range(mults):
                            for ci in range(tail):
                                for iii in range(mregs):
                                    if (p, ii, ci, iii) not in Tvals:
                                        Tvals[p, ii, ci, iii] = writer.const(
                                            0.0, ScalarType(atom.d))

                    # The separate accumulators, summed: the corrections first,
                    # which are small against the product they correct.
                    for ii in (tiles if naccs > 1 else ()):
                        for p in range(mults):
                            for c in range(cregs):
                                part = [accs[a][p][c][ii // atom.m]
                                        for a in range(naccs)]
                                Cvals[p][c][ii // atom.m] = plan.close(
                                    lambda x, y: writer.op(
                                        'add', ScalarType(atom.d), x, y,
                                        hint='c'), part)

                    # The epilogue's staging registers.  Assigned inside a
                    # thread guard and read outside it, so they are declared
                    # here and written through `assign` rather than being the
                    # result of the load: a value defined inside the guard
                    # would not be visible to the store that follows.
                    Cout = {(q, jj): writer.declare(ScalarType(atom.d), hint='c',
                                                    uniform=_PER_LANE)
                            for q in range(mults) for jj in range(ncols)}

                    # The first block of the epilogue stores where the steps
                    # read their tiles, wherever the allocator put `C` over
                    # them; every later block is behind the one before it.
                    bar()
                    for ii in range(0, wave, atom.m):
                        with writer.AnonymousScope():
                            writer.mark('defines', Cshm)
                            # The lane's own term is `2 * t`; the rest is the
                            # instruction's fragment shape, which
                            # `accumulator_slots` states and a test checks.
                            # Round `p`'s `D` goes to multiplication `p`'s
                            # region, so each one reads its rows back out of
                            # its own.  The remainder's partials go after it,
                            # a lane's at row `g + 8 * iii`, position `t`.
                            has_tail = tail and (0, ii, 0, 0) in Tvals
                            for p in range(mults):
                                for slot, off in accumulator_slots(atom):
                                    writer.store(Cshm, Cvals[p][slot][ii // atom.m],
                                                 _index(writer, scale=2, add=off, lane=lane),
                                                 shift=cshift(p))
                                for ci in range(tail if has_tail else 0):
                                    for iii in range(mregs):
                                        writer.store(Cshm, Tvals[p, ii, ci, iii],
                                                     _index(writer, lane=lane,
                                                            add=tailbase + ci * tailcol
                                                            + iii * mtile * ktile),
                                                     shift=cshift(p))

                            bar()
                            # A wide multiplication's warps take their rows
                            # back by the lane in the warp, out of their own
                            # tile; the block's slot is the multiplication's.
                            for q, lo, cnt, sub in _lanes_of(
                                    ii, atom.m, wave if wide else threads):
                                with (lanerange(lo, cnt) if wide else
                                      threadrange(lo, cnt)):
                                    for jj in range(0, atom.n):
                                        idx = (_index(writer, mod=atom.m, scale=atom.n,
                                                      add=jj, lane=lane if wide else None)
                                               if alone else
                                               _index(writer, sub=sub, mod=atom.m,
                                                      scale=atom.n, add=jj))
                                        _c = writer.load(Cshm, idx, hint='data',
                                                         shift=cshift(None))
                                        writer.assign(Cout[q, jj], _c)
                                    # A row's remainder: the four partials of
                                    # the lanes that shared it, summed.
                                    for ci in range(tail if has_tail else 0):
                                        total = None
                                        for tq in range(ktile):
                                            idx = _index(writer, sub=sub, mod=atom.m,
                                                         scale=ktile,
                                                         add=tailbase + ci * tailcol + tq,
                                                         lane=lane if wide else None)
                                            v = writer.load(Cshm, idx, hint='data',
                                                            shift=cshift(None))
                                            total = v if total is None else writer.op(
                                                'add', ScalarType(atom.d), total, v, hint='t')
                                        writer.assign(Cout[q, atom.n + ci], total)
                            bar()

                    for q in range(mults):
                        if i // threads + q >= nslots:
                            continue
                        for jj in range(0, min(ncols, N - j)):
                            C(writer, Cout[q, jj], i // threads + q, j + jj)

    if chain is not None and chain.closes:
        _close_chain(writer, ctx, chain, atom, jstops, tail_of, N, wave)
    return True

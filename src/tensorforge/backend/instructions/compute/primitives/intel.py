# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Intel XMX (DPAS) for the multilinear kernel.

What is *derived* here and what is *assumed* are kept apart on purpose,
because the two fail differently.

Derived, from the arithmetic in `sycl/ext/intel/esimd/xmx/dpas.hpp`::

    OpsPerChannel = clamp(32 / max(A_bits, B_bits), 1, 8)
    M = RepeatCount
    K = SystolicDepth * OpsPerChannel
    N = ExecutionSize                      (16 for tf32; the header asserts it)
    |A| = M * K   elements of A's type
    |B| = K * N   elements of B's type
    |C| = M * N

Those are sizes, and a wrong size is a compile error -- the header's own
`static_assert`s catch it.  `tests/intel/test_intel_gate.py` recomputes them
from the same formulas, so this table cannot drift from the header without
saying so.

The fragment layout *is* derived too, and from the vISA specification rather
than the SYCL header -- `documentation/visa/instructions/DPAS.md` in
intel-graphics-compiler.  The answer is simple::

    Dst, Src0 (C) and Src2 (A) are row-major in the GRF's 1-D space.
    Src1 (B) is laid out over a 2-D view: GRF row = k, DW column = n.

For TF32 that degenerates.  `OPS_PER_CHAN = 1`, so
`SRC1_OPERANDS_PER_CHAN = 32 / (1 * 32) = 1`, the GRF-row index `m` in the
pseudo-code equals the depth `d`, and B's "special" layout becomes
`B[k * N + n]` -- ordinary row-major.  The packing that makes Src1 unusual is
for sub-dword types, where several `k` share one DW; a 32-bit element leaves
nothing to pack.  With `Src2 advanced 8 * OPS_PER_CHAN per repeat` and
`Dst/Src0 advanced one GRF per repeat`, all three come out as::

    A[m * K + k]      B[k * N + n]      C[m * N + n]

FP64 is deliberately absent.  XMX has no FP64 at all, and emulating it from
TF32 costs more than PVC's vector units already deliver: ~419 TF of TF32
against ~52 TF of native FP64, where 53 mantissa bits need about fifteen
products.  Emulation is for FP32, where three products against 52 TF is a
gain.
"""

from tensorforge.backend.pir.core import (
    LaneAxis, RegisterLayout, SCALAR_LAYOUT, ScalarType, join_layout)
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.plan import split, terms
from .. import broadcast, ranking, rowpack
from . import intel_spmd
from ..bitlayout import packed
from ..routes import lead_route
from ..strategy import Strategy, whole

#: Fixed by the hardware; the header asserts it.
SYSTOLIC_DEPTH = 8

#: `tf32` is ExecutionSize 16 only.  `bf16` and `fp16` also allow 8, which is
#: a different instruction and not this table's business yet.
EXECUTION_SIZE = 16


class DpasAtom:
    """One DPAS shape: what it multiplies and how big its operands are.

    `repeat` is the only free parameter -- 1, 2, 4 or 8, per the header's
    `verify_repeat_count` -- and it trades register pressure for issue count.
    """

    def __init__(self, name, elem_bits, acc, repeat=8,
                 depth=SYSTOLIC_DEPTH, exec_size=EXECUTION_SIZE):
        self.name = name
        self.elem_bits = elem_bits
        self.acc = acc
        self.repeat = repeat
        self.depth = depth
        self.exec_size = exec_size

    @property
    def ops_per_channel(self) -> int:
        return max(min(32 // self.elem_bits, 8), 1)

    @property
    def m(self) -> int:
        return self.repeat

    @property
    def k(self) -> int:
        return self.depth * self.ops_per_channel

    @property
    def n(self) -> int:
        return self.exec_size

    @property
    def a_elems(self) -> int:
        return self.m * self.k

    @property
    def b_elems(self) -> int:
        return self.k * self.n

    @property
    def c_elems(self) -> int:
        return self.m * self.n

    def with_repeat(self, repeat) -> 'DpasAtom':
        return DpasAtom(self.name, self.elem_bits, self.acc, repeat,
                        self.depth, self.exec_size)

    def __repr__(self):
        return (f'DpasAtom({self.name}, {self.m}x{self.n}x{self.k}, '
                f'repeat={self.repeat})')


#: Only what PVC's XMX has and this generator has a use for.
#:
#: `int8` and the MX formats (`bf8`, `hf8`, `e2m1`, and `bdpas` with its E8M0
#: scales) exist in the hardware and in the header.  They are absent because
#: nothing here produces them, not because they do not work -- adding one is a
#: row, not a mechanism.
ATOMS = {
    'tf32': DpasAtom('tf32', 32, Datatype.F32),
    'bf16': DpasAtom('bf16', 16, Datatype.F32),
    'fp16': DpasAtom('fp16', 16, Datatype.F32),
}

#: Terms the FP32 path splits an operand into.
#:
#: Two, and `split.terms(MANTISSA[TF32], F32)` is three: 11 bits at a time
#: against FP32's 24 needs three terms to cover it exactly, and two carry 22.
#: The reduction is deliberate and it is what `splitFloatTF32` is built for --
#: it returns a `(hi, lo)` pair, so the count and the routine's arity are one
#: fact -- but it is a reduction, and `split.covered` is what it costs.
TF32_SPLIT_TERMS = 2

#: The number of TF32 products it takes to recover an FP32 multiply.
#:
#: Derived rather than stated: the pair covers about 22 bits and the cross
#: terms `hi*lo` and `lo*hi` make up the difference, while `lo*lo` sits below
#: the accumulator's rounding and is dropped.  The same three products
#: `nvidia.py` issues for `mma.sync ... .tf32` (`nvidia.TF32_TERMS`), in
#: another order: smallest first here, as `split.products` lists them, and
#: the upper halves first there, which states its own.
TF32_TERMS = len(split.products(TF32_SPLIT_TERMS))

#: 3xTF32 as this path issues it (`terms.TermPlan`): the products of
#: `split.products`, smallest first, a tie broken by B's half -- the pairs
#: iterated as `(B's half, A's half)`, `(A's, B's)` named -- into the
#: accumulator.
TF32_PLAN = terms.plan('3xtf32/b', terms.Form(Datatype.TF32, TF32_SPLIT_TERMS),
                       terms.Form(Datatype.TF32, TF32_SPLIT_TERMS),
                       major='b')

#: Whether the path is deployed, as opposed to whether it *can* emit for a
#: given shape -- that second question is `supports()`.  Two different facts,
#: so two names, and only this one is a decision about the generator.
#:
#: Parked pending a run on real hardware.
#:
#: Everything short of that is settled.  The fragment layout is derived from
#: the vISA pseudo-code and checked by placing a matrix through the offsets,
#: running the transcription and comparing against `C + A @ B`; the operand
#: mapping (Src1 is this generator's A, Src2 its B) is checked the same way;
#: and 29 of the 31 emitted kernels are well-formed with 11 of them carrying
#: real `dpas` calls.
#:
#: What is left is what no front end can answer: whether three TF32 products
#: through a systolic array give the FP32 result the generic path gives, on a
#: machine.  That is a run, not an argument.
#:
#: The default only.  `Options.tensor_cores` asks for the path per build (see
#: `enabled`), the same option that drives `primitives.nvidia`.
ENABLED = False


def enabled(ctx) -> bool:
    """`Options.tensor_cores` where it is set, `ENABLED` where it is not --
    or where there is no context to ask, as for a shape asked on its own.

    The same reading as `nvidia.enabled`, and for the same reason: a search
    over configurations builds with the path and without it in one process,
    and a module constant would change it for every build at once.
    """
    asked = None if ctx is None else ctx.get_user_options().tensor_cores
    return ENABLED if asked is None else bool(asked)


def moves_refused(ctx) -> bool:
    """Whether this build moves its transfers ahead
    (`Options.enable_move_loads`) under the explicit vector, where DPAS is
    then not taken (`strategies`, `prepared_order`).

    With the transfers moved, SeisSol's elastic volume at order 6 in single
    precision came out wrong on the CPU emulator (tfemu) against NumPy: nine
    of its 576 outputs, the ninth quantity's rows 10 to 15, up to 18 % off.
    Right with the moves off; right with only the wrap across the back edge
    (`Options.enable_wrap_loads`) left on; and each of its three products
    alone, and any two of them, right with the moves on.  Until that
    interaction is found, DPAS under the explicit vector needs
    `enable_move_loads=0`.  Nothing changes where the path is off, which is
    the default."""
    if ctx is None or not _simd_mode(ctx):
        return False
    return bool(ctx.get_user_options().enable_move_loads)


# --------------------------------------------------------------------------- #
# Where an element sits in a fragment
# --------------------------------------------------------------------------- #
#
# Read off the pseudo-code in `documentation/visa/instructions/DPAS.md`, not
# guessed.  The loop is::
#
#     k = 0
#     for r in 0 .. RC-1:
#         temp = Src0.R[r]
#         for d in 0 .. SD-1:
#             m = d / SRC1_OPERANDS_PER_CHAN          # which GRF of Src1
#             n = (d % SRC1_OPERANDS_PER_CHAN) * OPS_PER_CHAN
#             for i in 0 .. Exec_size-1:
#                 temp.F[i] += dot(Src1.R[m].DW[i].n, Src2.k)
#             k += OPS_PER_CHAN
#         dst.R[r] = temp
#
#     Dst, Src0 advance one GRF per repeat; Src2 advances 8*OPS_PER_CHAN;
#     Src1 stays put.
#
# `R[j]` is the j-th GRF and `DW[i]` its i-th dword, so in the flat 1-D view a
# GRF is `Exec_size` elements wide for a 32-bit type.  Substituting gives the
# three functions below.


def src1_operands_per_chan(atom: DpasAtom) -> int:
    return 32 // (atom.ops_per_channel * atom.elem_bits)


def a_offset(atom: DpasAtom, m: int, k: int) -> int:
    """Src2: `Src2.k` within repeat `m`, which advances `8 * OPS_PER_CHAN`.

    Row-major over (M, K) -- the spec says so in words too ("Dst, Src0, Src2
    are laid out in row-major in this 1-D memory space").
    """
    return m * atom.k + k


def b_offset(atom: DpasAtom, k: int, n: int) -> int:
    """Src1: `Src1.R[m].DW[n_chan]`, at element `n_elem` inside that dword.

    The layout the spec calls "neither row-major nor column major".  With
    `m = d / SRC1_OPERANDS_PER_CHAN` selecting the GRF, the channel `i`
    selecting the dword within it, and `n = (d % ...) * OPS_PER_CHAN` the
    element inside the dword, a flat index is::

        m * (Exec_size * elems_per_dword) + i * elems_per_dword + n

    For a 32-bit element `SRC1_OPERANDS_PER_CHAN` is 1 and one dword holds one
    element, so this collapses to `k * N + n` -- plain row-major.  The packing
    is what makes Src1 unusual, and a 32-bit type leaves nothing to pack.
    """
    per_chan = src1_operands_per_chan(atom)
    elems_per_dword = 32 // atom.elem_bits
    grf = k // (per_chan * atom.ops_per_channel)
    within = (k % (per_chan * atom.ops_per_channel))
    return (grf * atom.n * elems_per_dword + n * elems_per_dword + within)


def c_offset(atom: DpasAtom, m: int, n: int) -> int:
    """Dst/Src0: one GRF per repeat, channel `i` within it."""
    return m * atom.n + n


def reference(atom: DpasAtom, c, b, a):
    """The instruction, in Python, transcribed from the pseudo-code.

    Not for generating anything -- it is the check that the three offset
    functions above are the same layout the hardware uses.  Comparing it
    against an ordinary `C + A @ B` is what turns "this is what I read in the
    spec" into "and reading it that way reproduces a matrix product".
    """
    out = list(c)
    per_chan = src1_operands_per_chan(atom)
    for r in range(atom.m):
        k = 0
        for d in range(atom.depth):
            grf = d // per_chan
            n_el = (d % per_chan) * atom.ops_per_channel
            for i in range(atom.n):
                acc = 0.0
                for o in range(atom.ops_per_channel):
                    elems_per_dword = 32 // atom.elem_bits
                    bi = (grf * atom.n * elems_per_dword
                          + i * elems_per_dword + n_el + o)
                    acc += b[bi] * a[r * atom.k + k + o]
                out[r * atom.n + i] += acc
            k += atom.ops_per_channel
    return out


def supports(threads, dtype, sparse) -> bool:
    """Whether `matmul` can emit for this shape, asked *before* it is called.

    * ``threads == 16``.  `ExecutionSize` is 16 for every type in this table,
      and the ESIMD lowering makes the vector width the thread count -- so a
      wave of any other width is a different instruction, not a narrower use
      of this one.
    * ``dtype is F32``.  FP64 has no DPAS at all (see the module docstring),
      and the lower precisions are not what SeisSol asks for.

    A sparse operand is still servable by the target; which arrangement can
    take it is `strategies`' question, and neither can -- the sparse path
    loads by linear index, which is not a fragment and not a lane either.
    """
    return threads == EXECUTION_SIZE and dtype == Datatype.F32


#: Repeat counts the header's `verify_repeat_count` admits, widest first.
#:
#: Widest first because a tie in the ranking below means the count could not
#: tell two of them apart, and the order a module states is then the answer.
#: With no shape and no budget every candidate ties, so this is what decides.
REPEATS = (8, 4, 2, 1)


def fragment_bytes(atom, terms=TF32_SPLIT_TERMS, slots=1) -> int:
    """Register file one issue group's fragments hold, in bytes.

    One accumulator per lead slot and each operand once per split term, which
    is what `dpas_matmul` declares inside a `j0` tile: the slots keep their
    accumulators across the contraction, the operand fragments live for one
    block of it.  `repeat` scales the accumulators and Src2 and leaves Src1
    alone, so this is the register half of the trade the repeat count makes
    -- the issue half is `ranking.issues`.

    A lower bound on what the body holds, not the body's own figure: the
    surrounding loop nest has registers of its own, and
    `_check_register_budget` is what weighs the whole of it.
    """
    elems = slots * atom.c_elems + terms * (atom.a_elems + atom.b_elems)
    return elems * Datatype.F32.size()


def atoms_for(dtype, budget=None, slots=1):
    """Every repeat count this type could be emitted at, widest first.

    `repeat` is the only free parameter here, and it trades register pressure
    for issue count: eight columns of output per issue against one, and eight
    times the accumulators and Src2 to hold them.  A budget in bytes drops the
    candidates whose fragments alone would not fit.
    """
    if dtype != Datatype.F32:
        return ()
    base = ATOMS['tf32']
    out = [base.with_repeat(repeat) for repeat in REPEATS]
    if budget is not None:
        out = [atom for atom in out
               if fragment_bytes(atom, slots=slots) <= budget]
    return tuple(out)


def atom_for(dtype, columns=0, lead=0, depth=0, budget=None):
    """The repeat count that serves this shape with the fewest issues.

    Ranking by issues alone always returns the widest, because nothing else
    in the count changes with `repeat` -- so without a budget this is the
    constant `REPEATS[0]` with a ranking around it, and saying that is the
    point: the selection only becomes one once the register side bounds it.
    That is what `budget` is for and why it is a parameter rather than a
    constant here.
    """
    def key(atom):
        # `m` takes the output columns, `n` the lanes and so the leading
        # dimension, `k` the contraction -- a third mapping to the same three
        # numbers, and the reason the conversion sits in each vendor module.
        return (ranking.Extent(columns=atom.m, lanes=atom.n, depth=atom.k,
                               name=f'{atom.name}x{atom.repeat}'), 1)

    # A lead longer than the wave is several slots, each holding an
    # accumulator for the whole contraction (`dpas_matmul`).
    slots = max(1, -(-int(lead) // EXECUTION_SIZE)) if lead else 1
    found = ranking.rank(atoms_for(dtype, budget, slots), key, columns, lead,
                         depth)
    return found[0] if found else None


def register_budget(ctx):
    """Bytes of register file one work-item gets, or `None` where unstated."""
    if ctx is None:
        return None
    return getattr(ctx.target.hw, 'max_reg_per_thread', None)


def simd(lexic, elem, count) -> str:
    return lexic.get_simd(elem, count)


#: Whether the register-only FMA path is deployed.
#:
#: Separate from `ENABLED`, because they wait on different things.  DPAS waits
#: on a machine: nothing here can check a systolic arrangement.  This path uses
#: only what a front end sees -- an element read and an FMA -- so what it waits
#: on is the arithmetic, and that is checkable without hardware.
#:
#: Two things it rests on, and naming them is worth more than the flag:
#:
#: * this path takes `M`, not `Mx`.  `unwindI` maps its argument with
#:   `i % M`, so iterating to the element count would ask for the same index
#:   `threads` times and get the same value back -- and then the same product
#:   would be accumulated into everything.  Not an error anywhere, just
#:   wrong.
#: * `float * simd<float, N>` needs the free operator ESIMD defines in
#:   `detail/operators.hpp`; the member overloads cover only a scalar on the
#:   right, so a test shim needs the free one too.
#:
#: What clears it: 31 of 31 emitted kernels are well-formed, no accumulator
#: receives a product twice, and on a 16x16 GEMM each of the 16 accumulators
#: sweeps the full contraction over one distinct B vector.  That is
#: structure, not numerics -- the numbers still want a run.
BROADCAST_ENABLED = True


def _fragment(writer, dtype, count, hint):
    """A DPAS fragment: `count` elements, held whole by one work-item.

    `SCALAR_LAYOUT` and not a lane axis, and the distinction is the point.  A
    fragment is not "one element per lane" -- its element order is the
    hardware's (see `a_offset` and friends), and the work-item owns all of it.
    The width therefore lives on `ScalarType.length`, the slot axis, which the
    ESIMD emitter also spells as a `simd`.
    """
    return writer.declare(ScalarType(dtype, count), hint=hint, init='{}',
                          layout=SCALAR_LAYOUT)


def _run(writer, frag, start, size, hint, each=False):
    """A contiguous run of a fragment, as a value of the *run's* type.

    `ScalarType(base, size)` and not the parent's: a view is 16 wide even when
    it looks into 128, and typing it by the fragment makes the accumulator
    read-out claim to store 128 elements where it stores one output column.

    With `each`, the run holds one number for every lane, in their order: a
    value on the lanes, like the load of a lead dimension.
    """
    # A run is a slot vector the work-item holds whole, whatever it was cut
    # out of.  Left to the join, a run of a lane-distributed operand -- B's
    # 16-lane load -- would inherit that distribution and be declared
    # `simd<float, 16 * size>` around a `size`-wide `select`.
    type_, layout = ScalarType(frag.type.base, size), SCALAR_LAYOUT
    if each:
        type_ = ScalarType(frag.type.base)
        layout = RegisterLayout((LaneAxis(size),))
    return writer.rawexpr(f'{{0}}.template select<{size}, 1>({start})', frag,
                          type_=type_, hint=hint, pure=True, layout=layout,
                          attrs=() if each else (('alike', True),))


#: Which of this generator's operands is which of the instruction's.
#:
#: `C(i,j) = sum_k A(i,k) * B(j,k)` onto `D(m,n) = sum_k Ad(m,k) * Bd(k,n)`.
#: DPAS's `N` is the execution size, which under this lowering is the wave --
#: and the wave is where the *lead* dimension lives.  So `n` is `i`, `m` is
#: `j`, and the two operands cross over:
#:
#:     Src1 (the instruction's B) is this generator's A, indexed (k, i)
#:     Src2 (the instruction's A) is this generator's B, indexed (j, k)
#:
#: Which is not a guess either -- `test_intel_gate.py` runs the transcribed
#: instruction with the operands placed this way and checks it against
#: `sum_k A(i,k) * B(j,k)`.
#:
#: The reformat falls out of it.  `b_offset(k, n) = k*N + n`, so the sixteen
#: lanes an operand load already returns land in sixteen *consecutive* slots;
#: `a_offset(m, k) = m*K + k` does the same for eight.  Every transfer between
#: a lane vector and a fragment is a contiguous run, which is why this is a
#: handful of `select`s rather than a loop over elements.


def dpas_matmul(writer, C, A, B, M, N, K, kx, threads, dtype, ctx,
                a_zero=None, parts=1):
    """`C += A x B` through XMX, with FP32 emulated over three TF32 products.

    Three products, not four: `lo*lo` falls below the accumulator's rounding.
    The same arrangement as `nvidia.py`'s `mma.sync ... .tf32`, and it has to
    be -- the error analysis belongs to the split, not to either instruction.

    Every lead slot, each with its own accumulator and Src1.  The execution
    size is one slot of sixteen rows, and an operation whose lead is longer --
    54 rows in an order-6 `volume` -- is `M` of them.  They share Src2, the
    same output columns and depths for all of them, so that is split once per
    block.

    `parts == 2` where `A` is stored as its two TF32 halves
    (`prepared_order`): Src1 is then read half by half rather than split.

    A slot whose sixteen rows of `A` are known to be zero over a block's
    depths (`MatmulOperands.A_zero`, `Options.skip_known_zeros`) takes no
    Src1, no split and no product; a block where every slot is zero takes no
    Src2 either.  Asked only where the contraction starts at depth zero: past
    `K` the accessor wraps around it, and a block there is not the columns
    its depths name.
    """
    atom = atom_for(dtype, columns=N, lead=M * threads, depth=K + kx,
                    budget=register_budget(ctx))
    if atom is None or threads != atom.n:
        return False
    depth = K + kx

    for j0 in range(0, N, atom.m):
        rows = min(atom.m, N - j0)
        accs = [_fragment(writer, dtype, atom.c_elems, 'dacc')
                for _ in range(M)]
        for k0 in range(0, depth, atom.k):
            zero = [a_zero is not None and kx == 0
                    and a_zero(i * threads, (i + 1) * threads, k0, k0 + atom.k)
                    for i in range(M)]
            if all(zero):
                continue
            ahi = _fragment(writer, Datatype.TF32, atom.a_elems, 'ahi')
            alo = _fragment(writer, Datatype.TF32, atom.a_elems, 'alo')
            # Src2 <- this generator's B: one run per repeat row.
            # `B(j, k0 // threads)` is the lane vector holding depths
            # `k0 .. k0 + threads - 1`, so this block's depths start at lane
            # `k0 % threads` of it.  Taking lane 0 would read k = 0..7 again
            # for every second block of a 16-lane vector.  And only the depths
            # that exist: past them the load holds the next row, or memory
            # past the operand, and the fragment's zeros have to stay zeros --
            # `0 * inf` is not zero.
            width = min(atom.k, depth - k0)
            for m in range(rows):
                v = B(writer, None, j0 + m, k0 // threads)
                if v is None or v is False:
                    return False
                off = a_offset(atom, m, 0)
                writer.call_stmt(f'tensorforge::splitFloatTF32<{width}>',
                                 _run(writer, ahi, off, width, 'ah'),
                                 _run(writer, alo, off, width, 'al'),
                                 _run(writer, v, k0 % threads, width, 'bk'),
                                 writes=(ahi, alo))

            for i, acc in enumerate(accs):
                if zero[i]:
                    continue
                bhi = _fragment(writer, Datatype.TF32, atom.b_elems, 'bhi')
                blo = _fragment(writer, Datatype.TF32, atom.b_elems, 'blo')

                # Src1 <- this generator's A: one lane vector per contraction
                # step, out of slot `i`.  Every read before any conversion: a
                # call ends a run (`EsimdEmitter._plan_runs`), and the steps of
                # a slot-major operand are one run -- a fragment in two block
                # messages rather than eight.
                # `k0` counts `B`'s steps, from its block's start; `A` counts
                # from the first step the contraction walks, `kx` later.  A
                # step before the window has no `A`, and its slot stays the
                # zero the fragment was declared as.
                steps = [k for k in range(min(atom.k, depth - k0))
                         if k0 + k >= kx]
                if parts == 1:
                    vs = [A(writer, None, i, k0 + k - kx) for k in steps]
                    if any(v is None or v is False for v in vs):
                        return False
                    for k, v in zip(steps, vs):
                        off = b_offset(atom, k, 0)
                        writer.call_stmt(
                            f'tensorforge::splitFloatTF32<{atom.n}>',
                            _run(writer, bhi, off, atom.n, 'bh'),
                            _run(writer, blo, off, atom.n, 'bl'),
                            v, writes=(bhi, blo), alike=True)
                else:
                    # Stored split: each half is a plane of its own, so the
                    # halves are read one plane after the other and each is
                    # a run as well.
                    for part, frag, hint in ((0, bhi, 'bh'), (1, blo, 'bl')):
                        vs = [A(writer, None, i, k0 + k - kx, part=part)
                              for k in steps]
                        if any(v is None or v is False for v in vs):
                            return False
                        for k, v in zip(steps, vs):
                            writer.call_stmt(
                                f'tensorforge::castTF32<{atom.n}>',
                                _run(writer, frag, b_offset(atom, k, 0),
                                     atom.n, hint),
                                v, writes=(frag,), alike=True)

                bterms, aterms = (bhi, blo), (ahi, alo)
                for q, p in TF32_PLAN.products:
                    bf, af = bterms[p], aterms[q]
                    # The matrix op of engine `dpas_esimd`, D written into
                    # the assignment to the accumulator: `af` is A, M by K
                    # -- XMX's Src2 -- and `bf` B, K by N, its Src1.
                    writer.assign(acc, writer.matrix_mac(
                        'dpas_esimd', (atom.m, atom.n, atom.k),
                        (Datatype.TF32, Datatype.TF32, dtype, dtype),
                        (af,), (bf,), (acc,), result=acc.type, hint='dp',
                        layout=join_layout((acc, bf, af)), materialize=False,
                        term=(q, p), modifiers=(('depth', atom.depth),),
                        plan=TF32_PLAN))

        # Read-out is a run too: `c_offset(m, n) = m*N + n`, so one output
        # column is `acc.select<N, 1>(m * N)` -- already the shape the store
        # wants.  `n` is the lead, so each lane has its number in it; a run
        # that is the same on every lane is not what a store of the lanes'
        # elements takes (`IRBuilder.lane_spread`).
        for i, acc in enumerate(accs):
            for m in range(rows):
                C(writer, _run(writer, acc, c_offset(atom, m, 0), atom.n,
                               'cr', each=True),
                  i, j0 + m)
    return True


def _simd_mode(ctx) -> bool:
    """Whether `ctx` lowers with the lane in the type (ESIMD).

    `abstract_instruction._explicit_simd`'s question, asked of the target the
    same way; restated rather than imported, since that package imports this
    one.
    """
    try:
        return bool(ctx.target.explicit_simd)
    except AttributeError:
        return False


def slot_major_order(shape, threads, depth):
    """`Tensor.storage_order` for an operand read slot by slot.

    Row `r = s*threads + l` of column `k` at `(s*depth + k)*threads + l`: for
    each slot, every column's lane vector, one after the other.  So the lane
    vectors one slot reads over consecutive columns are one contiguous run,
    and `depth` -- the columns, rounded up to the reader's block -- is how
    many of them a slot holds.  Rows past the end of the last slot and
    columns past the last are padding (`-1`, stored as zero).

    At sixteen lanes and a depth in blocks of eight, columns `k0 .. k0 + 7` of
    a slot are a DPAS Src1 fragment exactly as it lies: `b_offset(k, n) =
    k*N + n`.
    """
    rows, cols = (int(x) for x in shape)
    slots = -(-rows // threads)
    order = []
    for s in range(slots):
        for k in range(depth):
            for lane in range(threads):
                r = s * threads + lane
                order.append(r + rows * k if r < rows and k < cols else -1)
    return tuple(order)


class SlotMajorOrder(tuple):
    """A slot-major storage order, and what it takes to address it.

    The order alone says which cell each slot holds, which is all the host
    needs.  The kernel needs the geometry -- `slot_major`, the `(threads,
    depth)` of `Tensor.slot_major` -- and, where the matrix path reads the
    TF32 halves rather than splitting the operand itself, how many scalars
    an element takes (`parts`).  `MultilinearInstruction._offer_order` sets
    both from here.
    """

    def __new__(cls, order, threads, depth, parts=1):
        self = super().__new__(cls, order)
        self.slot_major = (int(threads), int(depth))
        self.parts = int(parts)
        return self


#: Whether an order stated here serves every multiplication that reads the
#: operand, and not only the one it was asked for (`multilinear._offer_order`).
#: A slot-major order is the tensor's: `Symbol.load` rewrites each read of it,
#: so any reader over the same lanes in whole slots reads it right -- which is
#: what lets the derivative's reads of one operator, one per order, share it.
ORDERS_EVERY_READER = True

#: No chain of products keeps its sum in the accumulators under the explicit
#: vector (`MatrixPaths.D_CHAINS`); the SPMD lowering's DPAS does, which is
#: `d_chains`' answer per build -- but no chain of one
#: (`MatrixPaths.D_CHAIN_SINGLES`).
D_CHAINS = False
D_CHAIN_SINGLES = False


def d_chains(ctx) -> bool:
    """Whether this build keeps chains of products in the accumulators
    (`multilinear._keeps_chains`): the SPMD lowering's DPAS does
    (`intel_spmd`, its accumulator the register image), the explicit
    vector's does not."""
    return ctx is not None and not _simd_mode(ctx) and intel_spmd.usable(ctx)


#: The lanes a member of a chain is spread over: DPAS's sub-group.
D_CHAIN_WAVE = intel_spmd.SUB_GROUP

#: No chain ends in an output the kernel reads again (`dchain._read_after`).
#: Without the chain that read takes the last product's register image,
#: which is the DPAS accumulator's layout anyway; with it the read goes to
#: memory.  SeisSol's time derivative reads every order's sum for the next:
#: chained, 26.3 against 19.9 ns an element at order 6 and 166.4 against
#: 125.6 at order 8 (Max 1550, single precision, batch 262144).
D_CHAIN_READ_AFTER = False

#: The instructions a chain's members issue (`d_chain_atom`, `chain_tile`).
EMITTED_MODES = (intel_spmd.CHAIN_MODE,)


def d_chain_atom(ctx, dtype, columns=0, lead=0, depth=0):
    """The accumulator shape a chain's members share (`chain_tile`)."""
    return intel_spmd.chain_atom(ctx, dtype, columns=columns, lead=lead,
                                 depth=depth)

#: DPAS first where it is offered, then the register-only chain, which beats
#: staging operands through shared memory here.  Whether DPAS beats the chain
#: in turn is a measurement rather than a preference -- the order says what to
#: try first, not what is known (`strategy.MatrixPaths.ORDER`).
ORDER = (Strategy.MATRIX, Strategy.BROADCAST, Strategy.GENERIC)


def convergence(strategy, shape, n, ctx):
    """None.  Under the explicit vector the multiplication is one
    work-item's vector, with no neighbors to wait for.  Under SPMD, DPAS is
    offered only where the multiplication is the sub-group of 16
    (`intel_spmd.offered`): the lanes that issue it together are its own,
    and no other multiplication shares the instruction.  The broadcast
    chain asks nothing of its own."""
    return None


def order_before_packing(shape, ctx):
    """False under the explicit vector: the packing goes first there
    (`MatrixPaths.order_before_packing`).  True where the SPMD lowering's
    DPAS reads the operator (`intel_spmd`), which reads it in its tiles,
    split, or by coordinate and splits every tile in every element: a
    packing is a layout for the nest.  Asked only of a product the plan puts
    on the matrix path."""
    return not _simd_mode(ctx) and intel_spmd.offered(shape, ctx)


def reads_shared(shape, ctx):
    """False: every path here reads its second operand out of the image the
    operation stages (`MatrixPaths.reads_shared`)."""
    return False


class ChainTile:
    """What a chain keeps its sum in under the SPMD lowering's DPAS
    (`chain_tile`): the accumulator tile and the sub-group its tiles are
    walked in."""

    def __init__(self, atom):
        self.m, self.n, self.d, self.mode = atom.m, atom.n, atom.d, atom.mode
        self.block = D_CHAIN_WAVE


def chain_tile(shape, extents, ctx):
    """The tile a chain of products keeps its sum in (`MatrixPaths.
    chain_tile`): DPAS's accumulator under the SPMD lowering, which is the
    register image, over one multiplication a sub-group and one row a lane --
    or why not.  None under the explicit vector (`d_chains`).  An
    accumulation that may be added atomically is not chained: its store is
    not the one a chain replaces."""
    if not d_chains(ctx):
        return 'the target keeps no chains in this build'
    if ctx.get_user_options().atomic_accumulation:
        return 'an accumulation may be added atomically'
    if shape.threads != D_CHAIN_WAVE or packed(shape.lead_layout):
        return 'not one multiplication per sub-group, one row per lane'
    lead, columns, depth, start = extents
    atom = d_chain_atom(ctx, shape.accumulator, columns=columns, lead=lead,
                        depth=depth + start)
    if atom is None or atom.mode not in EMITTED_MODES:
        return 'no instruction'
    return ChainTile(atom)


def prepared_order(shape, dtype, ctx, columns=0, lead=0, depth=0,
                   threads=EXECUTION_SIZE, corner=(0, 0), rows=None,
                   head=0):
    """The order this target reads a two-dimensional A operand in, or `None`
    (`multilinear._offer_order`).

    Slot-major (`slot_major_order`).  Both arrangements here read `A` a lane
    vector at a time, slot by slot: the broadcast chain every depth of a slot
    in turn, DPAS eight of them per Src1 fragment.  Stored column-major those
    are a row stride apart, one block message each; stored slot-major they
    are adjacent, and the ESIMD emitter reads adjacent vectors as one message
    of up to 256 bytes (`EsimdEmitter._plan_runs`) -- four depths at sixteen
    lanes, a whole fragment in two.

    Under DPAS the depths are rounded up to whole blocks of eight, so a
    fragment never runs into the next slot, and the operand is offered as the
    two TF32 halves the three products multiply (`parts`), planar, so that
    each half of a fragment is one run too.  Split once on the host instead
    of in every multiplication of every element: `castTF32` in place of
    `splitFloatTF32`.  Whether the halves are taken is the caller's to say --
    only the matrix path reads them.

    `None` where neither arrangement reads it: not sixteen lanes, not F32,
    not a matrix.  Under the SPMD lowering the order is DPAS's tiles, where
    that path is asked for (`intel_spmd.prepared_order`), and none otherwise.
    """
    if len(shape) != 2 or ctx is None:
        return None
    if not _simd_mode(ctx):
        return intel_spmd.prepared_order(shape, dtype, ctx, columns=columns,
                                         lead=lead, depth=depth,
                                         threads=threads, corner=corner,
                                         rows=rows, head=head)
    if not supports(threads, dtype, False):
        return None
    rows, cols = (int(x) for x in shape)
    # The question `strategies` answers for MATRIX, which `ORDER` takes first
    # wherever it is offered.
    dpas = (enabled(ctx) and not moves_refused(ctx)
            and atom_for(dtype, columns=columns, lead=lead, depth=depth,
                         budget=register_budget(ctx)) is not None)
    block = ATOMS['tf32'].k if dpas else 1
    padded = -(-cols // block) * block
    return SlotMajorOrder(slot_major_order((rows, cols), threads, padded),
                          threads, padded,
                          parts=TF32_SPLIT_TERMS if dpas else 1)


def surface_order(order, ctx):
    """An operator copy's tiles as a 2D surface (`MatrixPaths.surface_order`):
    the SPMD lowering's DPAS reads one so where asked
    (`intel_spmd.surface_order`, `Options.sycl_dpas_block2d`); the explicit
    vector reads none."""
    if ctx is None or _simd_mode(ctx):
        return None
    return intel_spmd.surface_order(order, ctx)


def widths(threads, accumulator, ctx):
    """None offered (`MatrixPaths.widths`): `Options.matrix_columns` is read
    by CDNA's lane-batched tiles alone, and the atom here is the count's
    (`atom_for`)."""
    return ()


def strategies(shape, ctx):
    """What this target can emit for this shape.

    Two arrangements, and they are not variations of each other.  DPAS is a
    systolic product with staged fragments; the broadcast chain is an FMA
    chain over the lanes.  Which wins is a measurement, not a preference, and
    neither flag is on by accident.

    The broadcast chain is offered only under the explicitly vectorized
    lowering, and that is its whole argument: a lane broadcast is `v[k]` out
    of this work-item's own registers there, and a real cross-lane
    instruction in SPMD.  Offering it on an Intel target lowered as SPMD would
    trade a shared buffer for a `group_broadcast` per product, which is the
    trade the DPP chain makes deliberately and this one does not.

    Not the same question as `placement.broadcast_without_staging`, which asks
    whether a mis-oriented operand may be read where it lies and is dropped
    under the same lowering this one requires.  One is about reaching an
    operand, the other about what to build the products out of.

    A packed lead operand is declined by the route it would need.  This
    target hands in no rungs either: DPAS reads its fragments at offsets
    derived from the vISA pseudocode, and the broadcast chain reads `v[k]`
    out of the work-item's own registers -- neither moves bits between a lane
    index and a register index, which is what a rung is.  So the answer is
    the trip, and `takes` is `route == 0` because nothing here writes one.

    `dpas_matmul`, too, only under the explicitly vectorized lowering: it
    emits `esimd::xmx::dpas` over `simd` fragments, which an SPMD kernel
    cannot call -- and not while the build moves its transfers ahead
    (`moves_refused`).  The SPMD lowering reaches the instruction another way, the
    OpenCL builtin over a sub-group of sixteen, whose fragments are spread
    over the work-items as the lowering spreads its rows (`intel_spmd`,
    `Options.sycl_dpas`); that path answers for SPMD alone, and only where
    it is asked for.  Neither for a packed `B`.  The broadcast chain asks `B(j, k0 // threads)`
    -- the lane vector of depths `k0..` of column `j` -- and a packed operand
    answers by storage slot, the same slots for every column: a wrong product,
    and under ESIMD not even that, since the read has no distribution to
    declare.  The nest reads a packed operand by its pattern.
    """
    if lead_route(shape) != 0:
        return frozenset()
    if not shape.explicit_simd:
        # The SPMD lowering's own DPAS, where it is asked for: the fragments
        # spread over a sub-group of sixteen rather than held by one
        # work-item (`intel_spmd`).
        return (frozenset({Strategy.MATRIX})
                if intel_spmd.offered(shape, ctx) else frozenset())
    if not supports(shape.threads, shape.accumulator, shape.sparse):
        return frozenset()
    offered = set()
    if (enabled(ctx) and shape.explicit_simd and not shape.sparse
            and not moves_refused(ctx)):
        offered.add(Strategy.MATRIX)
    if BROADCAST_ENABLED and shape.explicit_simd and not shape.sparse:
        offered.add(Strategy.BROADCAST)
    return frozenset(offered)


def row_caps(shape, n, ctx):
    """What the matrix path does with a product's `n` columns past its
    last whole tile (`MatrixPaths.row_caps`, `Options.row_packing`): the
    SPMD lowering's DPAS carries or pads them (`intel_spmd.row_caps`);
    the explicit vector's pads them, its second `j0` block a tile of
    eight rows of which the remainder fills one (`dpas_matmul`)."""
    if not _simd_mode(ctx):
        return intel_spmd.row_caps(n)
    height = ATOMS['tf32'].repeat
    return rowpack.RowCaps(height, frozenset({rowpack.Packing.PAD}),
                           rowpack.Packing.PAD)


def plan(strategy, shape, n, ctx):
    """One arrangement over the whole output.

    Both paths here pad a partial tile rather than leave it: DPAS reads a
    fragment whose spare rows are zero, and the broadcast chain simply has
    fewer accumulators.  Neither gets cheaper by handing the remainder to the
    other.

    The SPMD lowering's DPAS carries its tail on FMAs, and leaves a product
    of too few columns to the nest (`intel_spmd.plan`).
    """
    if not shape.explicit_simd:
        return intel_spmd.plan(strategy, shape, n, ctx)
    return whole(strategy, n)


def matmul(writer, ops, ctx, span):
    """Emit the arrangement the caller chose, or decline.

    DPAS is what is specific to this target; the broadcast chain is the shared
    one in `compute/broadcast.py`, offered here because an explicit vector is
    where its replication is free rather than because it is an Intel idea.

    Either may decline after it has emitted, when an operand it needs turns
    out to have no value: whether the shape is servable is not fully knowable
    before the loads are attempted.  The caller emits this inside
    `Writer.speculative` and discards on `False`, which is what makes a
    partial attempt cost nothing.
    """
    C, A, B = ops.C, ops.A, ops.B
    M, N, K, kx = ops.lead_slots, ops.n, ops.k, ops.kx
    threads, dtype = ops.threads, ops.accumulator

    if ctx is not None and not _simd_mode(ctx):
        # Only DPAS is offered under SPMD (`strategies`).
        return intel_spmd.matmul(writer, ops, ctx, span)
    if span.strategy is Strategy.BROADCAST:
        if ops.a_parts != 1:
            raise InternalError(
                'an operand stored as its TF32 halves reached the broadcast '
                'chain, which multiplies the floats they were split from')
        return broadcast.matmul(writer, ops, ctx, span)
    if span.start != 0 or span.stop != N:
        # DPAS does not take a range; `plan` never asks for one, and a direct
        # caller that does should hear so rather than get the whole output.
        return False
    if span.strategy is Strategy.MATRIX:
        # Only the padded remainder here (`row_caps`): anything else asked
        # stops generation with what this path has.
        rowpack.plan_rows(N, row_caps(None, N, ctx), ctx)
        if Datatype.F32 not in (ops.a, ops.b) or ops.a != ops.b:
            # `splitFloatTF32` takes an F32 apart; handed anything else it
            # would produce two halves of a number it never had.  The atom is
            # chosen by the accumulator, so nothing upstream has checked what
            # the operands arrive as.
            taken = False
        else:
            taken = dpas_matmul(writer, C, A, B, M, N, K, kx, threads, dtype,
                                ctx, parts=ops.a_parts, a_zero=ops.A_zero)
        if not taken and ops.a_parts != 1:
            # Declining hands the operation to the nest, which reads one
            # scalar per element -- of an operand stored as two, the upper
            # half, and the result off by about a thousandth.
            raise InternalError(
                'an operand stored as its TF32 halves for DPAS, and DPAS '
                'declined the operation; nothing else reads the halves')
        return taken
    return False

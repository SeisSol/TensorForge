# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""Pseudo-IR: lowering to the existing ``backend.writer.Writer``.

This is the *only* file in ``pir`` that knows C++ exists.  Everything
vendor-specific goes through the context's lexic, so a second backend is a
handful of overrides here rather than a fork of the builders.

Declaration placement: the IR is SSA, C++ is not.  Values that a region yields
out are declared in the *parent* scope and assigned at the ``yield``; every
other value is declared at its definition.  That keeps the IR pure while the
generated code still looks like something a human would write.
"""

from __future__ import annotations

import contextlib
import re
from typing import (Any, Dict, FrozenSet, List, Optional, Sequence, Set,
                    Tuple)

from tensorforge.common.basic_types import Datatype
from tensorforge.common.matrix.tensor import Tensor

from tensorforge.common.operation import Operation
from . import block_reads, engines
from .core import (RELAXED, BufferType, Effect, IRError, MemSpace, Op, Operand,
                   Participants, Qual, ScalarType, Stmt, TokenType, Uniformity,
                   Value, base_elem, def_use, retires, walk_stmts)
from .passes import unread
from .values import PIN, _reads_lanes

_ATOM = __import__('re').compile(r'^(?:[A-Za-z_][A-Za-z0-9_.:]*|\d[\w.]*)$')


# A predicate becomes a select only where suppressing the statement is not the
# point.  Reads -- synchronous or asynchronous -- may be evaluated under a
# ternary; anything that writes, is atomic, synchronizes or is opaque has to
# keep a real branch, or the effect would happen when it must not.  A test on
# the *shape* of the statement (does it have a target?) would silently fold a
# value-returning atomic into a ternary.
_MUST_BRANCH = int(Effect.WRITE | Effect.ATOMIC | Effect.BARRIER
                   | Effect.UNKNOWN)


def _folds_predicate(s: Stmt) -> bool:
    if int(s.effect) & _MUST_BRANCH or s.regions:
        return False
    return bool(s.target) or s.op in Op.DECLARING


def _through_buffer(s: Stmt) -> bool:
    """Is `s` an access through the buffer engine (`pir.buffers`)?  Its
    predicate is part of its offset -- past the resource, where an access
    reads zero and writes nothing -- so a store under one needs no branch,
    and a load no select."""
    return s.attr('engine') == 'buffer'


def _split_line_comment(line: str) -> Tuple[str, str]:
    """`(code, comment)` of one written line: the comment from its first `//`
    outside a string or character literal, or empty."""
    quote = None
    i = 0
    while i < len(line):
        c = line[i]
        if quote is not None:
            if c == '\\':
                i += 1
            elif c == quote:
                quote = None
        elif c in '"\'':
            quote = c
        elif line.startswith('//', i):
            return line[:i], line[i:]
        i += 1
    return line, ''


def _unwrap(expr: str) -> str:
    """Drop one redundant paren level: `Writer.If` adds its own."""
    if not (expr.startswith('(') and expr.endswith(')')):
        return expr
    depth = 0
    for i, c in enumerate(expr):
        depth += (c == '(') - (c == ')')
        if depth == 0 and i < len(expr) - 1:
            return expr                 # e.g. "(a) && (b)" -- not a wrapper
    return expr[1:-1]


def _atomic(expr: str) -> bool:
    """An identifier or literal needs no parentheses when inlined."""
    return bool(_ATOM.match(expr))


#: How many expressions are written one inside the other at most, each with
#: brackets of its own: clang reads 256 pairs (`-fbracket-depth`).
MOST_LEVELS = 64


# generic pure ops -> infix C++ operators
_INFIX = {
    'add': '+', 'sub': '-', 'mul': '*', 'div': '/',
    'rem': '%', 'bitand': '&', 'bitor': '|', 'bitxor': '^', 'shl': '<<', 'shr': '>>',
    'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'eq': '==', 'ne': '!=',
    'and': '&&', 'or': '||',
}

# Ops with no infix form, spelled by the lexic for the value's type as the
# elementwise path spells the same operation: `std::fmin` for a
# floating-point value, the library's integer `min` for an integer.  The
# generic `f'{op}({args})'` would be an unqualified `min(a, b)`, resolved
# against whichever overloads the headers of a translation unit declare.
_LEXIC_BINOP = {'min': Operation.MIN, 'max': Operation.MAX}

# The same, for the one-operand ops: the lexic is asked with an empty
# second operand, which is how `Lexic.get_operation` spells a unary one.
_LEXIC_UNOP = {'popcount': Operation.POPCOUNT}


#: The operations `BuildMetrics.record_work` counts, where the result is a
#: floating point value: the arithmetic a lane geometry changes the amount of.
#: Index arithmetic is deliberately out -- it is addressing, it scales with the
#: geometry for its own reasons, and counting it would drown the term it is
#: being weighed against.
_WORK_OPS = frozenset({'add', 'sub', 'mul', 'div', 'fma', 'neg'})


#: What one of those operations is worth in flops, per lane of the value.
#: The same reading `analysis.cost` takes, so the two figures are comparable:
#: an `fma` is the two it fuses, a division is a sequence whose length is the
#: target's business and is counted as a transcendental there rather than as
#: arithmetic here, and a negation folds into whatever reads it.
_WORK_FLOPS = {'add': 1, 'sub': 1, 'mul': 1, 'fma': 2, 'div': 0, 'neg': 0}


#: The floating-point members of `Datatype`, which is what makes an operation
#: arithmetic here rather than addressing.
_WORK_TYPES = frozenset({Datatype.F16, Datatype.BF16, Datatype.F32,
                         Datatype.F64, Datatype.F128})


def _counts_as_work(op: str, value) -> bool:
    if op not in _WORK_OPS:
        return False
    return getattr(getattr(value, 'type', None), 'base', None) in _WORK_TYPES


#: Statements that put nothing into the instruction stream: a constant is an
#: immediate of whatever reads it, a declaration or an extraction names a
#: register, a yield is the variable the loop already shares.
_NO_CODE = frozenset({Op.CONST, Op.YIELD, Op.DECLARE, Op.ALLOC, Op.EXTRACT,
                      Op.SPLIT, Op.PACK, Op.MARK})

#: A rolled loop's own instructions per copy of its body: the counter, the
#: test and the branch.
_LOOP_OVERHEAD = 3

#: The memory spaces a load or store occupies a pipe for, by the name
#: `analysis.pipeline` counts them under.  A register access is a name.
_MIX_SPACES = {MemSpace.GLOBAL: 'global', MemSpace.PARAM: 'global',
               MemSpace.CONSTANT: 'constant', MemSpace.SHARED: 'shared',
               MemSpace.SCRATCH: 'local'}

#: The names in a piece of text.
_NAMES = re.compile(r'\b[A-Za-z_]\w*')

#: Calls that go to the transcendental unit (MUFU, `v_exp`, ...), as a whole
#: name: `sin` is not `single`.
_SFU_CALL = re.compile(r'(?:^|[^a-z0-9])_*(exp2?|log2?|sqrt|rsqrt|rcp|sin|cos'
                       r'|tan|pow|erf|cbrt|tanh|sinh|cosh)f?(?:$|[^a-z0-9])',
                       re.IGNORECASE)

#: An FMA whose operand comes from another lane through a DPP modifier: one
#: VALU instruction, the move is free.  So it is arithmetic, not a move.
_FMA_CALL = re.compile(r'(fmac?dpp|fmadpp|fma_dpp)', re.IGNORECASE)

#: Calls that move a value between lanes (`__shfl_sync`, a DPP move,
#: `readlane`, a sub-group broadcast, a register transpose, a swap or gather
#: of the runtime's).
_CROSSLANE_CALL = re.compile(r'(shfl|dpp|readlane|readfirstlane|permute'
                             r'|swizzle|broadcast|select_from_group'
                             r'|group_broadcast|transpose|swap\s*<'
                             r'|gather\s*<)', re.IGNORECASE)

#: A move between lanes of different 16-lane rows: a broadcast or swap over a
#: block wider than a row, and anything addressed by lane index.  DPP reaches
#: only within a row, so on CDNA these are `ds_swizzle` and `ds_bpermute`,
#: instructions of the LDS pipe and not the VALU's (`analysis.pipeline`).
_WIDE_BLOCK = re.compile(r'\b(?:broadcast|swap)\s*<\s*(\d+)')
_WIDE_CALL = re.compile(r'\bgather\s*<|bpermute|ds_permute|swizzle',
                        re.IGNORECASE)


def _crosslane_category(text: str) -> str:
    """`xlane.wide` for a move that crosses the rows of a wave, `xlane`
    otherwise -- a reduction's ladder included, which is row-local but for
    its last steps."""
    m = _WIDE_BLOCK.search(text)
    if (m and int(m.group(1)) > 16) or _WIDE_CALL.search(text):
        return 'xlane.wide'
    return 'xlane'


#: `tensorforge::split_broadcast<B, S>` (`SyclLexic.broadcast`).
_SPLIT_BROADCAST = re.compile(r'split_broadcast<\s*(\d+)\s*,\s*(\d+)\s*>')


def _split_issues(s) -> int:
    """Instructions a split broadcast issues: one broadcast for each of the
    `S / B` blocks of the sub-group and a select fewer (`tensorforge_device/
    sycl_spmd.h`) -- three at two blocks, where counted as one the lanes rule
    saw eight lanes a multiplication on PVC as cheaper than they ran."""
    m = _SPLIT_BROADCAST.search(getattr(s, 'text', None) or '')
    if m is None:
        return 1
    blocks = int(m.group(2)) // max(1, int(m.group(1)))
    return max(1, 2 * blocks - 1)


#: Calls that constrain the compiler and lay nothing down, or a move at most
#: (`pin` hands a value through an `asm volatile`).
_NO_CODE_CALL = re.compile(r'(^|::)(pin|keep|opaque)$')

#: Raw text that stores into memory: an atomic, or an assignment to a global
#: window (`glb_m1[...] = ...`) or a shared one.
_ATOMIC_TEXT = re.compile(r'atomic|fetch_add|atomicAdd', re.IGNORECASE)
_GLOBAL_STORE_TEXT = re.compile(r'^\s*glb_\w+\s*\[[^\]]*\]\s*=[^=]')
_SHARED_STORE_TEXT = re.compile(r'^\s*s\d+\s*\[[^\]]*\]\s*=[^=]')


def _text_category(text: str, fallback: str) -> str:
    """The category of a raw expression or statement, read off its text --
    the one thing the IR cannot see into.  The math library's calls go to the
    transcendental unit, a reduction or broadcast moves values between lanes,
    and an atomic or an assignment to a window is a store."""
    if _ATOMIC_TEXT.search(text) or _GLOBAL_STORE_TEXT.match(text):
        return 'global.store'
    if _SHARED_STORE_TEXT.match(text):
        return 'shared.store'
    if 'reduction<' in text:
        return 'xlane'
    if _CROSSLANE_CALL.search(text):
        return _crosslane_category(text)
    if _SFU_CALL.search(text) or re.match(r'^\(\s*1\s*/', text):
        return 'sfu'
    if re.search(r'\bfabsf?\b|\babs\b|\bfmaf?\b|\bfminf?\b|\bfmaxf?\b', text):
        return 'fp'
    if re.search(r'(^|::)swap\b', text):
        return 'int'
    return fallback


def _value_bytes(type_) -> int:
    """Bytes a value of `type_` occupies: element size times vector width."""
    base = getattr(type_, 'base', None)
    try:
        size = base.size()
    except (AttributeError, TypeError):
        return 0
    return size * (getattr(type_, 'length', None) or 1)


_PLACEHOLDER = re.compile(r'\{(\d+)\}')


def _spelled(s: Stmt) -> List[Tuple[Any, int]]:
    """`(operand, times)`: how often `s` writes each of its operands out.

    Once per operand, but for text with placeholders (`IRBuilder.rawexpr`,
    a raw statement with `fmt`), which spells `args[i]` wherever `{i}`
    stands: a merged run's select chain names its counter once per member.
    """
    if s.text and (s.op is Op.RAWEXPR or s.attr('fmt')):
        times: Dict[int, int] = {}
        for m in _PLACEHOLDER.finditer(s.text.replace('{{', '').replace('}}', '')):
            times[int(m.group(1))] = times.get(int(m.group(1)), 0) + 1
        out = [(a, times.get(i, 1)) for i, a in enumerate(s.args)
               if isinstance(a, Value)]
        if s.predicate is not None and isinstance(s.predicate, Value):
            out.append((s.predicate, 1))
        return out
    return [(v, 1) for v in s.operands()]


#: What C evaluates in part: `c ? a : b`, `a && b`, `a || b`.
_IN_PART = re.compile(r'\?|&&|\|\|')


def _passes_by(s: Stmt, v: Value) -> bool:
    """Whether a lane may be through with `s` and not have evaluated what is
    written for its operand `v`: an arm of a select, the second side of an
    `and` or an `or`, whatever a predicate guards, and what a loop asks again
    of the lanes that are still in it."""
    if s.predicate is not None:
        return v is not s.predicate
    if s.regions:
        return s.op != Op.IF
    if s.op in ('select', 'and', 'or'):
        return any(v is a for a in s.args[1:])
    return bool(s.text and _IN_PART.search(s.text))


def _code_copies(unroll, trips: Optional[int]) -> int:
    """How many copies of a `for` body the compiler lays down.

    `#pragma unroll` over a count it knows unrolls the loop whole; `#pragma
    unroll N` lays down N (and a remainder, not counted); anything else stays a
    loop, one copy.  `trips` is None where the bounds are not constants -- the
    batch loop -- and then even the bare pragma leaves a loop.
    """
    if unroll is True:
        return trips or 1
    if isinstance(unroll, int) and not isinstance(unroll, bool) and unroll > 1:
        return min(unroll, trips) if trips else unroll
    return 1


#: The fence `Emitter._pin_load` writes in front of every so many loads: one
#: of the schedule, which the target writes as the statement its compiler
#: moves no load across (`engines.FenceKind`).
_PIN_FENCE = engines.fence_stmt(engines.FenceKind.SCHEDULE)


class Emitter:
    def __init__(self, writer, context: Any = None, metrics: Any = None):
        self.writer = writer
        self.context = context
        #: Where the figures of what is written go: the build's
        #: `BuildMetrics`, or None where nothing counts them.
        self.metrics = metrics
        #: How many times the statement being written runs per element: the
        #: product of the trip counts of the loops around it that have
        #: constant bounds (`_emit_for`).
        self._work_scale = 1
        #: The share of the lanes that run what is being emitted: one
        #: outside a lane guard, and the guard's own share inside one
        #: (`Symbol._guard` states it).  Scales the flop count and nothing
        #: else -- a statement under a guard still occupies the instruction
        #: stream and still issues, it just does its arithmetic on fewer
        #: lanes, and that is the only figure of the three that changes.
        self._lane_scale = 1.0
        #: How many copies of the statement being written the compiler lays
        #: down: the product of the unroll factors of the loops around it
        #: (`_code_copies`).  Not `_work_scale`: a loop rolled by `k_roll` runs
        #: its count and is written once.
        self._code_scale = 1
        #: The same, had every merged run been written out: a `rolled` loop
        #: lays its body down once per trip and has no counter of its own.
        #: What the merge decision weighs (`Generator._auto_merge`), read off
        #: the build that merged everything it could.
        self._written_scale = 1
        self._names: Dict[int, str] = {}
        self._consts: Dict[int, str] = {}
        self._async_lex = None
        self._async_note = ''
        #: The cursors of the body's bulk copies, which a full drain waits on
        #: as well (`_decide_async`).
        self._bulk_cursors: Tuple[str, ...] = ()
        #: The counter the body's copies are waited for on where TF writes
        #: those waits itself (`engines.TransferEngine.waited_on`), which a
        #: full drain then writes too; None elsewhere.
        self._copy_counter: Optional[str] = None
        #: The engine the body's copies go through, where it is one
        #: (`Target.one_wait_counter`).
        self._copy_engine: Optional[str] = None
        #: Whether the body issues tensor copies (`_decide_async`), whose
        #: counter a full drain waits on as well.
        self._tensor_copies = False
        #: Whether the body adds boxes into tensors (`tma_reduce`), whose
        #: bulk groups a full drain waits on as well.
        self._reductions = False
        #: The vectors the block reads of the body define (`block_reads`),
        #: by value id: the name each is spelled by.
        self._blocks: Dict[int, str] = {}
        self._prefetch_lex = None
        self._prefetch_note = ''
        self._inline: set = set()
        #: The accesses whose address is spelled as a pointer and an index,
        #: by their id, with the addends of either (`_plan_addresses`).
        self._addresses: Dict[int, Tuple[Tuple[Operand, ...],
                                         Tuple[Operand, ...]]] = {}
        #: The statements of the body that are not written: declarations of
        #: names nothing in it reads (`passes.unread`), by their id.
        self._unread: FrozenSet[int] = frozenset()
        self._pending: Dict[int, str] = {}   # load.async token id -> C++ name
        #: Every how many loads from memory a fence keeps the compiler to the
        #: body's order (`pin_loads`), 0 where nothing is pinned; the loads
        #: since the last fence; and whether the statement being written runs
        #: on every lane of its warp, which a full-mask fence needs.
        self._pin_every = 0
        self._pin_count = 0
        #: Whether every value is named where the body produces it, none
        #: written into its reader (`Options.inline_pir_values`).
        self._names_all = False
        #: Whether loads from shared memory count toward a fence
        #: (`Options.pin_shared`).
        self._pin_shared = True
        self._converged = True
        #: The operations that have read each buffer since the last statement
        #: the compiler takes no value across, by the buffer (`_keep_reread`).
        self._readers: Dict[Any, frozenset] = {}
        #: How the fused DPP blocks wait (`Options.amd_dpp_waits`), whether
        #: they wait behind themselves, and how many operands a run may take
        #: on past 32 products (`_decide_dpp_waits`).
        self._dpp_waits = 'always'
        self._dpp_after = True
        self._dpp_operands = 0
        #: The wait states a block owes the matrix instruction that wrote a
        #: value (`amd.dpp_block.matrix_results`).
        self._dpp_results: Dict = {}

    def _record_work(self, op: Optional[str] = None, value=None,
                     work: bool = True) -> None:
        # Times the trip counts of the loops around it: a loop the compiler
        # unrolls, or one rolled by `k_roll`, is written once and runs its
        # count.  Counted once, rolling a reduction by ten would make a kernel
        # look like a tenth of the arithmetic, and a search ranking by the
        # count would roll everything it could.  A loop without constant
        # bounds -- the batch loop -- counts once, so the figure stays per
        # element.
        #
        # `op` and `value` say what the operation is worth; a caller that
        # passes neither -- the matrix instruction, whose tile the emitter is
        # not told -- leaves the flop figure inexact rather than short.  But
        # for Intel's DPAS, which is not recorded at all (its engines say so,
        # `MatrixEngine.work`): a build that issues it counts short and still
        # calls the figure exact.  `work=False` adds the flops alone (see the
        # DPP multiply-add).
        record = getattr(self.metrics, 'record_work', None)
        if record is None:
            return
        flops = None
        if op is not None:
            width = getattr(getattr(value, 'type', None), 'length', None)
            flops = (_WORK_FLOPS.get(op, 0) * (width or 1)
                     * self._work_scale * self._lane_scale)
        record(self._work_scale if work else 0, flops)
        # The statement in the code, beside what it is worth over its runs.
        written = getattr(self.metrics, 'record_written_work', None)
        if flops and written is not None:
            written(self._written_scale)

    def _record_code(self, op, s: Optional[Stmt] = None) -> None:
        """What a statement puts into the instruction stream
        (`BuildMetrics.record_code`), once per copy of it (`_code_scale`).
        One unit a statement, two for a branch; a loop's counter, test and
        branch are counted where the loop is (`_emit_for`).  Units, not
        instructions: `analysis.icache` converts, with a factor fitted against
        the compilers (`tools/calibrate_icache.py`)."""
        if op in _NO_CODE or op == Op.FOR:
            return
        spec = engines.spec_of(op)
        if spec is not None:
            # An engine op's own count, which a relayout's strategy says
            # (`engines.units_of`).
            units = engines.units_of(s) if s is not None else spec.units
            if units:
                self._record_code_units(units)
            return
        self._record_code_units(2 if op == Op.IF
                                else _LOOP_OVERHEAD if op == Op.WHILE else 1)

    def _record_code_units(self, units: int, written: bool = True) -> None:
        record = getattr(self.metrics, 'record_code', None)
        if record is not None:
            record(units * self._code_scale)
        record = getattr(self.metrics, 'record_written_code', None)
        if record is not None and written:
            record(units * self._written_scale)

    def _issues(self, s: Stmt) -> int:
        """Instructions a matrix statement issues where that is not one: an
        FP64 `mma.sync` (`dmma`) from sm_100 on, which ptxas lowers to
        `DMMA.8x8x4` whatever its shape -- `m16n8k16` is eight of them (CUDA
        13, 2026-09-11).  Counted as one, the FP64 matrix path would look
        eight times shorter there than it is, in the issue mix the lanes
        rule ranks by and in the code the instruction cache holds.  Read off
        the op's engine and shape (`MATRIX_MAC`)."""
        if s.op != Op.MATRIX_MAC or s.attr('engine') != 'dmma':
            return 1
        hw = getattr(getattr(self.context, 'target', None), 'hw', None)
        if (hw is None or getattr(hw, 'family', None) != 'nvidia'
                or (hw.sm_level() or 0) < 100):
            return 1
        m, n, k = s.attr('shape')
        return max(1, (m * n * k) // (8 * 8 * 4))

    def _record_mix(self, s: Stmt) -> None:
        """What a statement occupies, and what it moves (`analysis.pipeline`).

        Beside `_record_code`, and counted the same way: per statement, times
        the trip counts around it for what is issued (`_work_scale`) and times
        the copies laid down for the code (`_code_scale`).  A register access
        is a name and occupies nothing; everything else is one instruction of
        its category, whatever its width -- a packed FMA or a 16-byte load is
        one issue, which is the point of both.
        """
        mix = getattr(self.metrics, 'record_mix', None)
        if mix is None:
            return
        category, moved = self._mix_category(s)
        if category is None:
            return
        times = (self._issues(s) if category == 'matrix'
                 else _split_issues(s) if category == 'xlane' else 1)
        mix(category, self._work_scale * times, self._code_scale * times)
        hot = getattr(self.metrics, 'record_hot', None)
        if hot is not None:
            hot(self._work_scale, self._code_scale)
        record = getattr(self.metrics, 'record_bytes', None)
        if record is not None:
            for key, nbytes in moved:
                record(key, nbytes * self._work_scale)

    def _mix_category(self, s: Stmt):
        """`(category, [(space.direction, bytes per lane)])` of a statement,
        or `(None, [])` where it puts nothing into the stream."""
        op = s.op
        if op in _NO_CODE or op in (Op.FOR, Op.YIELD):
            return None, []
        space = s.accesses[0].space if s.accesses else None
        if op in (Op.LOAD, Op.STORE):
            level = _MIX_SPACES.get(space)
            if level is None:
                return None, []
            value = s.target[0] if op == Op.LOAD else s.args[1]
            nbytes = _value_bytes(getattr(value, 'type', None))
            if op == Op.LOAD:
                key = f'{level}.read'
                # Read by every lane at one address: one broadcast per warp,
                # not a word per lane -- counted per lane it would make a
                # shared operand's bandwidth bind `gpu_volume` above its
                # measured time.  And a batch-invariant operand comes out of a
                # cache, not out of what each element streams in.
                if getattr(value, 'uniformity', None) not in (None,
                                                              Uniformity.LANE):
                    key += '.bcast'
                elif (level == 'global' and isinstance(getattr(
                        s.args[0], 'obj', None), Tensor)
                      and s.args[0].obj.of_the_batch()):
                    key += '.const'
                return f'{level}.load', [(key, nbytes)]
            return f'{level}.store', [(f'{level}.write', nbytes)]
        if op == Op.LOAD_ASYNC:
            types = s.attr('types', ())
            return 'global.load', [('global.read',
                                    _value_bytes(types[0] if types else None))]
        if op == Op.COPY_ASYNC:
            nbytes = s.attr('elems', 1) * self.elem_size(s.copy_dst)
            return 'async.copy', [('global.read', nbytes),
                                  ('shared.write', nbytes)]
        if op == Op.PREFETCH:
            return 'global.prefetch', []
        if op == Op.CALL and s.attr('block2d_store'):
            # A 2D block write (`block_reads.store_block2d`): the lane's
            # column of the block, as a store's element.
            return 'global.store', [('global.write',
                                     _value_bytes(getattr(s.args[3], 'type',
                                                          None)))]
        if op in Op.ARITH or op == Op.ACCUM:
            value = s.target[0] if s.target else (s.args[1] if len(s.args) > 1
                                                  else None)
            base = getattr(getattr(value, 'type', None), 'base', None)
            if base == Datatype.F64:
                return 'fp64', []
            return ('fp' if base in _WORK_TYPES else 'int'), []
        if op == Op.CALL:
            if s.attr('assign'):
                return None, []
            callee = s.attr('callee') or ''
            if callee.startswith(('thread_idx_', 'raw_thread_idx_',
                                  'extern_')):
                return None, []
            if _NO_CODE_CALL.search(callee):
                return None, []
            if _FMA_CALL.search(callee):
                wide = any(getattr(getattr(a, 'type', None), 'base', None)
                           == Datatype.F64 for a in s.args)
                return ('fp64' if wide else 'fp'), []
            if _SFU_CALL.search(callee):
                return 'sfu', []
            if _CROSSLANE_CALL.search(callee):
                return _crosslane_category(callee), []
            return _text_category(callee, 'other'), []
        if op == Op.MATH:
            # Read off the target's spelling, as a raw expression's is: which
            # library function an operation becomes decides whether it goes to
            # the transcendental unit.  Over placeholders for the values, so an
            # operand inlined into the call is counted where it is computed
            # and not a second time here.
            places = iter(range(len(s.args)))
            shape = ['{%d}' % next(places) if isinstance(a, Value)
                     else self.operand(a, s.target[0].type) for a in s.args]
            return _text_category(self._math(s, shape), 'other'), []
        if op == Op.RAWEXPR:
            if s.attr('crosslane'):
                return _crosslane_category(s.text or ''), []
            # a pointer binding computes an address once
            if s.attr('decl') is not None:
                return 'int', []
            return _text_category(s.text or '', 'other'), []
        if op == Op.RAWSTMT:
            text = (s.text or '').lstrip()
            if s.attr('bare_newline') or not text or text.startswith('//'):
                return None, []
            return _text_category(text, 'other'), []
        if op == Op.RAWBLOCK:
            return 'branch', []
        if op in (Op.RESOURCE, Op.TENSOR_DESC, Op.MATRIX_DESC):
            # A buffer resource is an address computed once, as a pointer
            # binding's is, and so are a tensor descriptor's words and a
            # matrix descriptor's.
            return 'int', []
        if engines.spec_of(op) is not None:
            return engines.pipe_of(s), []
        if op in (Op.WAIT, Op.COMMIT_ASYNC):
            return 'sync', []
        if op in (Op.IF, Op.WHILE, Op.EXIT):
            return 'branch', []
        return 'other', []

    # -- naming ------------------------------------------------------------ #

    def name(self, v: Value) -> str:
        return self._names.setdefault(v.id, str(v))

    def bind(self, v: Value, text: str) -> None:
        self._names[v.id] = text

    def operand(self, x: Operand, type_=None) -> str:
        """A value's name, or an immediate spelled for `type_`.

        `str(x)` is fine for the index arithmetic that supplies most
        immediates, and wrong for a float one: Python prints an infinity as
        `inf`, which is not C++.  A loop that carries an operator's neutral
        element -- `MaxOperator`'s is `-math.inf` -- as its initial value
        hands one here, so a typed immediate is spelled through
        `Datatype.literal`, as `Op.CONST` spells its value.
        """
        if isinstance(x, Value):
            if x.id in self._consts:
                return self._consts[x.id]
            return self.name(x)
        if isinstance(x, bool):
            return 'true' if x else 'false'
        if isinstance(x, (int, float)) and isinstance(type_, ScalarType):
            return type_.base.literal(x)
        if x is None:
            # `str(None)` is `None`, which is a perfectly good C++ identifier
            # and a perfectly bad one to emit.  It arrives when a producer
            # answers with nothing and the consumer uses the answer anyway --
            # `Symbol.load` answering None for a structured load under
            # an explicit vector, say, with the value flowing into an arithmetic op,
            # which would come out as `sycl::fmax(float(acc), float(None))`.
            # Loud here, because the alternative is a compiler error pointing
            # at the arithmetic rather than at the load that had no value.
            raise IRError(
                'a None operand reached the emitter; some producer returned '
                'no value and its consumer used the result anyway')
        return str(x)

    # -- types ------------------------------------------------------------- #

    def ctype(self, t, value: Optional[Value] = None) -> str:
        """The C++ spelling of a value's type.

        ``value`` is the value being declared, when there is one.  This
        emitter does not need it -- in SPMD the lane is in the *address*, so a
        value's type says nothing about how it is spread across the wave.  An
        explicitly vectorized emitter needs exactly that, and it needs it at
        every declaration; passing the value here rather than threading a
        second parameter through six call sites is what keeps the two
        emitters one class apart instead of one file apart.
        """
        if isinstance(t, TokenType):
            raise IRError('a completion token has no C++ representation; it '
                          'must not escape into generated code')
        if isinstance(t, ScalarType):
            if t.length is None:
                return t.base.ctype()
            lex = self._lexic()
            if lex is not None:
                return lex.get_fptype(t.base.ctype(), t.length)
            return f'{t.base.ctype()}{t.length}'
        if isinstance(t, BufferType) and t.space is MemSpace.TMEM:
            # Tensor memory is reached by its address alone, 32 bits of lane
            # and column (`Op.TMEM_ALLOC`); CUDA's on sm_100a.
            lex = self._lexic()
            spelled = None if lex is None else lex.tmem_address_type()
            if spelled is None:
                raise IRError('tensor memory on a target without it '
                              '(`Target.tcgen05`)')
            return spelled
        if isinstance(t, BufferType):
            # A buffer *declaration* renders its element type and puts the
            # extent in the declarator -- `float r0[36]`, which `Op.ALLOC`
            # spells itself.  A buffer in a *value* position is a pointer to
            # that element type, and there are such positions: a rolling
            # pointer carried across a loop's back edge is an `iter_args`
            # entry, and the loop declares it from its type alone.
            #
            # Rendering the element type there would produce `float v4 = p0;`
            # for a carried pointer, which is a narrowing conversion the
            # compiler rejects rather than a wrong answer -- but only because
            # the element type happens to be arithmetic.
            # The backend's spelling, not one assembled here.  A pointer's
            # address space is part of its type wherever the target has spaces
            # in its type system, and dropping it would produce a declaration
            # that converts the space away -- silently, and only where a pass
            # declares a copy of a pointer rather than the site that bound it.
            lex = self._lexic()
            if lex is not None:
                quals = () if value is None else value.quals
                return lex.pointer_type(
                    t.elem.ctype(), t.space,
                    readonly=getattr(t, 'readonly', False),
                    restrict=Qual.RESTRICT in quals)
            const = 'const ' if getattr(t, 'readonly', False) else ''
            return f'{const}{t.elem.ctype()}*'
        if isinstance(t, engines.ResourceType):
            lex = self._lexic()
            spelled = None if lex is None else lex.buffer_resource_type()
            if spelled is None:
                raise IRError('a buffer resource on a target without buffer '
                              'instructions (`Target.buffer_resources`)')
            return spelled
        if isinstance(t, engines.TensorDescType):
            lex = self._lexic()
            spelled = None if lex is None else lex.tensor_descriptor_type()
            if spelled is None:
                raise IRError('a tensor descriptor on a target without the '
                              'tensor data mover (`Target.tensor_copies`)')
            return spelled
        if isinstance(t, engines.MatrixDescType):
            lex = self._lexic()
            spelled = None if lex is None else lex.matrix_descriptor_type()
            if spelled is None:
                raise IRError('a matrix descriptor on a target without '
                              'shared-memory matrix operands')
            return spelled
        raise IRError(f'cannot render type {t!r}')

    # -- lexic ------------------------------------------------------------- #

    def _target(self):
        """Accepts either a ``Context`` or a ``Target`` as ``context``."""
        if self.context is None:
            return None
        if hasattr(self.context, 'target'):
            return self.context.target
        if hasattr(self.context, 'lexic'):
            return self.context
        return None

    def _lexic(self):
        target = self._target()
        return None if target is None else target.lexic

    def _hw(self):
        target = self._target()
        return None if target is None else target.hw

    def _split_predicated_load(self) -> bool:
        """Whether a predicated load is read unconditionally and selected after.

        A context without options is one of the emitter's own tests, and those
        read the plain form; the option's own default is what decides for a
        real build.
        """
        opts = getattr(self.context, 'get_user_options', None)
        if opts is None:
            return False
        try:
            if not opts().split_predicated_load:
                return False
        except AttributeError:
            return False
        # Under an explicit vector the predicate is a mask over the work-item's
        # own lanes, not a comparison against a thread index: it selects
        # *elements* of one value and there is no second lane to read from, so
        # neither the fault nor the remedy applies -- and an address clamped by
        # a mask is not an address at all.
        return not getattr(self._target(), 'explicit_simd', False)

    @staticmethod
    def _in_registers(s: Stmt) -> bool:
        """Whether every access of `s` is to the work-item's own registers."""
        return bool(s.accesses) and all(
            a.space is MemSpace.REGISTER for a in s.accesses)

    def _infix(self, op: str, v: Value, args: Sequence[str]) -> str:
        """`a op b`.  A hook: the explicit-vector emitter spells a comparison
        by the type its result is declared as."""
        return f'{args[0]} {_INFIX[op]} {args[1]}'

    def _lexic_binop(self, op: str, v: Value, args: Sequence[str]) -> str:
        """`min`/`max` as the lexic spells them, by result dtype.

        Falls back to the bare call when there is no lexic -- the IR-level
        tests build bodies without a context, and an emitter that raised there
        would make them require one for an op that is not what they test.
        """
        lex = self._lexic()
        if lex is None:
            return f'{op}({", ".join(args)})'
        base = getattr(v.type, 'base', None)
        return lex.get_operation(_LEXIC_BINOP[op], base, args[0], args[1])

    def _lexic_unop(self, op: str, v: Value, args: Sequence[str]) -> str:
        """A one-operand op the lexic names, by result dtype.

        `_lexic_binop`'s sibling, and its fallback for the same reason.
        """
        lex = self._lexic()
        if lex is None:
            return f'{op}({args[0]})'
        base = getattr(v.type, 'base', None)
        return lex.get_operation(_LEXIC_UNOP[op], base, args[0], '')

    def _math(self, s: Stmt, args: Sequence[str]) -> str:
        """An `Op.MATH` over operands spelled `args`, as the lexic writes its
        operation for the result's type.

        The operation's name as a call where there is no lexic, for the
        reason `_lexic_binop` gives.
        """
        fn = s.attr('fn')
        lex = self._lexic()
        if lex is None:
            return f'{fn.name.lower()}({", ".join(args)})'
        # A unary operation is asked for with an empty second operand.
        return lex.get_operation(fn, s.target[0].type.base, *args,
                                 *[''] * (2 - len(args)))

    def _fma(self, v: Value, args: Sequence[str],
             fused: bool = False) -> str:
        """`a * b + c`, unless the lexic spells a vector one itself, or the
        op asks for the one operation it is (`fused`, `Lexic.fused_fma`).

        The infix form is exact for scalars, and for GNU vectors, which
        contract it.  CUDA's vector structs contract it too, through their
        componentwise operators -- but into scalar FMAs, and the paired FMA of
        sm_100 is only reached through a call the lexic names.
        """
        lex = self._lexic()
        if fused and lex is not None:
            spelled = lex.fused_fma(*args)
            if spelled is not None:
                return spelled
        if lex is not None and getattr(v.type, 'length', None) is not None:
            spelled = lex.vector_fma(*args)
            if spelled is not None:
                return spelled
        return f'{args[0]} * {args[1]} + {args[2]}'

    def _sync(self, participants=None, threads=None, wave=None) -> str:
        """The instruction for what a barrier of ``participants`` covers: the
        combined form on its object (`engines.sync_object`), as the registry
        writes it -- one line, or None where the rendezvous is spelled as
        nothing.  Kept for the callers that ask about a barrier they have not
        built."""
        who = (participants if isinstance(participants, Participants)
               else Participants.BLOCK)
        if wave is None:
            hw = self._hw()
            wave = getattr(hw, 'vec_unit_length', None) or 1
        stmt = engines.barrier(engines.sync_object(who, wave, threads))
        lines = engines.lower(stmt, self._target()).lines
        return lines[0] if lines else None

    def _thread_idx(self, axis: str, raw: bool = False) -> str:
        """The target's spelling of this axis.

        `raw` takes the hardware one where the lexic keeps it apart: the
        lane mapping replaces `thread_idx_x` with a derived expression
        wherever a multiplication spans waves, and a block-wide index wants
        the thread, not the lane.  Falls back to the logical spelling,
        which is the same thing on every target that does not derive one.
        """
        lex = self._lexic()
        if lex is not None:
            for name in ((f'raw_thread_idx_{axis}',) if raw else ()) + (
                    f'thread_idx_{axis}',):
                attr = getattr(lex, name, None)
                if attr is not None:
                    return str(attr)
        return f'threadIdx.{axis}'

    # -- addressing -------------------------------------------------------- #

    def address(self, base: Operand, indices: Sequence[Operand]) -> str:
        idx = [self.operand(i) for i in indices]
        if not idx:
            return '0'
        shape: Optional[Tuple[int, ...]] = None
        if isinstance(base, Value) and isinstance(base.type, BufferType):
            shape = base.type.shape
        else:
            view = getattr(base, 'data_view', None)
            if view is not None:
                shape = tuple(view.shape)
        if shape is None or len(shape) != len(idx):
            return ' + '.join(idx)
        # leading dimension first, matching DataView.get_address
        addr = idx[-1]
        for i in reversed(range(len(idx) - 1)):
            addr = f'{idx[i]} + {shape[i]} * ({addr})'
        return addr

    def elem_size(self, base: Operand) -> int:
        if isinstance(base, Value) and isinstance(base.type, BufferType):
            return base.type.elem.size()
        dt = getattr(base, 'datatype', None)
        return dt.size() if dt is not None else 4

    def elem_type(self, base: Operand):
        """The `Datatype` a buffer holds, or None where the base does not say.

        The same two places `elem_size` reads, returning the type rather than
        its width, because the lexic asks which overload exists for it and a
        size does not answer that.
        """
        if isinstance(base, Value) and isinstance(base.type, BufferType):
            return base.type.elem
        return getattr(base, 'datatype', None)

    def access_type(self, t, base: Operand):
        """The (datatype, width) an access to `base` carries a value of.

        The value's own type where it has one -- a vector-typed value reads
        several elements through one cast, and the width is what decides
        whether a target can hint at that access.  Where it has none (a stored
        literal is not a `Value`), the buffer's element type stands in, which
        is what the access is spelled through anyway.
        """
        if isinstance(t, ScalarType):
            return t.base, (t.length or 1)
        return self.elem_type(base), 1

    def _bind_objects(self, body: Tuple[Stmt, ...]) -> None:
        """Name every object the body sets up (`SYNC_INIT`) as its setup
        says (`extern`), ahead of the statements that name it: the copies
        through a bulk cursor and the waits on it come behind the setup, but
        a full drain waits on every cursor of the body (`_decide_async`)."""
        for s in walk_stmts(body):
            if s.op == Op.SYNC_INIT and s.target and s.attr('extern'):
                self.bind(s.target[0], s.attr('extern'))

    def _decide_async(self, body: Tuple[Stmt, ...]) -> None:
        """One decision per kernel body, not per copy.

        The wait counters are a single hardware resource: if even one copy has
        to take the synchronous fallback, the counting no longer describes what
        is in flight, so the whole body goes synchronous.  Mixed mode would be
        silently wrong rather than merely slow.
        """
        self._async_lex = None
        self._copy_counter = None
        self._copy_engine = None
        copies = [s for s in walk_stmts(body) if s.op == Op.COPY_ASYNC]
        # A bulk copy is none of these: it is the tensor memory accelerator's,
        # whose size is the window's, and it completes on its own barrier,
        # which every full drain waits on as well.
        self._bulk_cursors = tuple(sorted({self.name(c.attr('object'))
                                           for c in copies
                                           if c.counter == 'bulk'}))
        # A box through a tensor map is one of them, and has no fallback:
        # the map is the launcher's, encoded for the copy, so a target
        # without the accelerator or a copy it cannot write is refused.
        for c in copies:
            if c.attr('engine') not in ('tma', 'tma_reduce'):
                continue
            target = self._target()
            if target is None or not target.tensor_maps():
                raise IRError('a copy through a tensor map on a target '
                              'without the tensor memory accelerator '
                              '(`Target.tensor_maps`)')
            why = engines.tma_refusal(c)
            if why is not None:
                raise IRError(f'a copy through a tensor map cannot be '
                              f'issued: {why}')
        # A reduction of a box is one thread's, counted in its own bulk
        # groups, which nothing else counts.
        self._reductions = any(c.attr('engine') in engines.REDUCE_ENGINES
                               for c in copies)
        copies = [c for c in copies if c.counter != 'bulk'
                  and c.attr('engine') not in engines.REDUCE_ENGINES]
        # Nor is a tensor copy: one instruction a wave over a whole tile,
        # counted on a counter nothing else counts -- and refused where it
        # cannot be issued rather than lowered as loads and stores, which a
        # lane of its first wave would each make over the whole tile.
        self._tensor_copies = any(c.attr('engine') == 'tdm' for c in copies)
        if self._tensor_copies:
            why = self._tdm_refusal(body)
            if why is not None:
                raise IRError(f'a tensor copy cannot be issued: {why}')
            copies = [c for c in copies if c.attr('engine') != 'tdm']
        if not copies:
            return

        target = self._target()
        if target is None:
            self._async_note = 'no hardware description available'
            return
        hw = target.hw
        if not target.async_copy_path():
            self._async_note = f'{getattr(hw, "model", "?")} has no async copy path'
            return

        sizes = target.copy_async_sizes()
        for c in copies:
            nbytes = self._copy_bytes(c)
            if nbytes not in sizes:
                self._async_note = (f'{nbytes} B per thread is not one of '
                                    f'{sizes} on {hw.model}')
                return
        if any(c.attr('engine') == 'lds_dma' for c in copies):
            why = self._lds_dma_refusal(body, hw)
            if why is not None:
                self._async_note = f'the LDS-DMA cannot write it: {why}'
                return
        self._async_lex = target.lexic
        counters = {engines.waited_on(c.attr('engine')) for c in copies}
        if len(counters) == 1:
            self._copy_counter = next(iter(counters))
        kinds = {c.attr('engine') for c in copies}
        if len(kinds) == 1:
            self._copy_engine = next(iter(kinds))

    def _lds_dma_refusal(self, body: Tuple[Stmt, ...], hw: Any
                         ) -> Optional[str]:
        """Why one of the body's LDS-DMA copies cannot be one, or None
        (`engines.lds_dma_refusal`): asked of each with the conditions of
        the regions it stands in -- an `if`'s, negated in its else arm; a
        loop's own where its bounds are not shared, and of a raw block,
        none that could be read."""
        defs = {v.id: s for s in walk_stmts(body) for v in s.target}
        wave = int(getattr(hw, 'vec_unit_length', 64) or 64)

        def shared(v) -> bool:
            return (not isinstance(v, Value)
                    or v.uniformity >= Uniformity.MULT)

        def visit(stmts, guards) -> Optional[str]:
            for s in stmts:
                if s.op == Op.COPY_ASYNC and s.attr('engine') == 'lds_dma':
                    why = engines.lds_dma_refusal(s, defs, guards, wave)
                    if why is not None:
                        return why
                for k, r in enumerate(s.regions):
                    if s.op == Op.IF:
                        cond = s.args[0]
                        inner = guards + ((cond,) if k == 0
                                          else (('not', cond),))
                    elif s.op == Op.FOR:
                        inner = guards + (() if all(
                            shared(b) for b in s.loop_bounds) else (None,))
                    else:
                        inner = guards + (None,)
                    why = visit(r.body, inner)
                    if why is not None:
                        return why
            return None

        return visit(body, ())

    def _tdm_refusal(self, body: Tuple[Stmt, ...]) -> Optional[str]:
        """Why one of the body's tensor copies cannot be issued, or None
        (`engines.tdm_refusal`): asked of each with the least uniform of the
        conditions and loop bounds around it -- an `if`'s condition, a
        loop's bounds, and the lane's for any other region, whose head
        cannot be read.

        And the copies are all for the same lanes (`team`, `threads`): a
        wave counts the copies it issues, and the count of a wait is the
        copies behind the one it waits for (`asyncmem._pinned`) -- the
        block's first wave issues a multiplication's copies and the block's,
        the first wave of another multiplication only its own, for which a
        count of both is too many."""
        target = self._target()
        if target is None or not target.tensor_copies():
            model = getattr(getattr(target, 'hw', None), 'model', None)
            return f'{model or "this target"} has no tensor data mover'
        teams = sorted({(str(s.attr('team')), s.attr('threads'))
                        for s in walk_stmts(body)
                        if s.op == Op.COPY_ASYNC
                        and s.attr('engine') == 'tdm'}, key=str)
        if len(teams) > 1:
            return ('its tensor copies are for the lanes of '
                    + ' and of '.join(f'{team!r} ({threads})'
                                      for team, threads in teams)
                    + ', which different waves issue and count')
        defs = {v.id: s for s in walk_stmts(body) for v in s.target}
        wave = int(target.hw.vec_unit_length)

        def level_of(v) -> Uniformity:
            return v.uniformity if isinstance(v, Value) else Uniformity.GRID

        def visit(stmts, level) -> Optional[str]:
            for s in stmts:
                if s.op == Op.COPY_ASYNC and s.attr('engine') == 'tdm':
                    why = engines.tdm_refusal(s, defs, level, wave)
                    if why is not None:
                        return why
                if not s.regions:
                    continue
                if s.op == Op.IF:
                    inner = min(level, level_of(s.args[0]))
                elif s.op == Op.FOR:
                    inner = min([level] + [level_of(b) for b in s.loop_bounds])
                else:
                    inner = Uniformity.LANE
                for r in s.regions:
                    why = visit(r.body, inner)
                    if why is not None:
                        return why
            return None

        return visit(body, Uniformity.GRID)

    def _ring_slot(self, s: Stmt) -> str:
        """The full barrier of the ring's slot a copy completes on
        (`IRBuilder.copy_bulk`, `copy_tma`): the slot is the copy's last
        operand, and the full barriers come first in the ring."""
        return (f'&{self.name(s.attr("object"))}'
                f'[{self.operand(s.copy_ring_slot)}]')

    def _copy_bytes(self, s: Stmt) -> int:
        """Bytes a lane's copy moves: the statement's `width`, which the
        builder recorded from the elements and their type -- or, for a copy
        built without one, its elements at the size of what it writes."""
        width = s.attr('width')
        if width is not None:
            return width
        return s.attr('elems', 1) * self.elem_size(s.copy_dst)

    def _decide_prefetch(self, body: Tuple[Stmt, ...]) -> None:
        """One decision per body, and a lighter one than the copies above.

        A hint a target cannot spell is dropped, and dropping it is safe by
        construction: the body computes the same thing, more slowly.  What
        would not be safe is dropping it *quietly*, because "this part has no
        data prefetch" and "nothing asked for one" then read identically in
        the output, and only one of them is worth acting on.

        The question goes to the target rather than to a table keyed on the
        vendor.  A SYCL target's answer is about the library it compiles
        against and not about the part it runs on, and HIP compiles for NVIDIA
        as well -- a vendor string answers neither.
        """
        self._prefetch_lex = None
        if not any(s.op == Op.PREFETCH for s in walk_stmts(body)):
            return

        target = self._target()
        if target is None:
            self._prefetch_note = 'no hardware description available'
            return
        if not target.prefetch():
            self._prefetch_note = (f'{getattr(target.hw, "model", "?")} has no '
                                   f'data prefetch')
            return
        self._prefetch_lex = target.lexic

    def zero(self, t, value: Optional[Value] = None) -> str:
        """What a predicated statement produces where the predicate is false.

        A vector-typed one needs a vector.  `pred ? vec : 0.0f` does not
        compile: `VectorStruct` is an aggregate and a scalar does not convert
        to one, so the ternary has no common type, and a wide load under a
        lane guard (`k_width` 2) would not build.  Value-initialized rather
        than filled, because the guard is the statement's own and the elements
        it covers are the ones the false branch stands for: all of them.
        """
        if isinstance(t, ScalarType) and t.is_vector:
            return f'{self.ctype(t, value)}{{}}'
        return t.base.literal(0)

    def declare(self, v: Value, expr: str, s: Stmt, name: str = None,
                split: bool = False) -> None:
        """Emit `Ty name = expr;`, folding a predicate into a select.

        A predicated statement that produces a value must *not* be wrapped in a
        guard block --- the declaration would be scoped inside it and the value
        would be unusable afterwards.  Lowering to a select also keeps the
        statement hoistable, which a guard region never is.

        `split` puts the work in a statement of its own and selects over its
        result, which computes the same thing and reads differently to a
        compiler that carries the predicate backwards --- see
        `split_predicated_load`, the only caller that asks for it.  A
        statement that pins what it selects from (`pinned`) hands that
        through an asm in between (`values.pin_crosslane_sources`).

        An access through the buffer engine has its predicate in `expr`
        already (`_buffer_access`).
        """
        if (s.predicate is not None and _folds_predicate(s)
                and not _through_buffer(s)):
            other = s.attr('other')
            other = (self.operand(other) if other is not None
                     else self.zero(v.type, v))
            if split:
                raw = f'{name or self.name(v)}_pre'
                self.writer(f'{self.ctype(v.type, v)} {raw} = {expr};')
                if s.attr('pinned'):
                    self.writer(PIN.format(raw))
                expr = f'{self.operand(s.predicate)} ? ({raw}) : ({other})'
                self.writer(f'{self.ctype(v.type, v)} {name or self.name(v)} = {expr};')
                self.bind(v, name or self.name(v))
                return
            expr = f'{self.operand(s.predicate)} ? ({expr}) : ({other})'
        if name is None and v.id in self._inline:
            self.bind(v, _atomic(expr) and expr or f'({expr})')
            return
        self.writer(f'{self.ctype(v.type, v)} {name or self.name(v)} = {expr};')

    def _emit_function(self, s: Stmt) -> None:
        """A function that somebody writes: the call, and what is read of the
        object it gives back."""
        values = iter(s.args)
        args = []
        for rows in s.attr('rows'):
            some = [next(values) for _ in range(rows or 1)]
            text = ', '.join(self.operand(x) for x in some)
            args.append(text if not rows else
                        f'tensorforge::Numbers<{self.ctype(some[0].type)}, '
                        f'{rows}>{{{{{text}}}}}')
        call = f'{s.attr("callee")}({", ".join(args)})'
        reads = s.attr('reads')
        if any(reads):
            result = f'{self.name(s.target[0])}_of'
            self.writer(f'const auto {result} = {call};')
            call = result
        for v, read in zip(s.target, reads):
            self.declare(v, f'{call}{read}', s)

    def splat(self, v: Value, literal: str, value) -> str:
        """The constant `v` holds, `literal` in every element.

        A number where `v` is one.  A vector of them is spelled whole: no
        number converts to a `VectorT`, a GNU vector, or to a `sycl::vec`
        where a vector is taken -- an argument, an assignment -- so a bare one
        would not compile there.  Zero is the value-initialized vector, as
        `zero` spells it.
        """
        t = v.type
        if not (isinstance(t, ScalarType) and t.is_vector):
            return literal
        if value == 0:
            return f'{self.ctype(t, v)}{{}}'
        return f'{self.ctype(t, v)}{{{", ".join([literal] * t.length)}}}'

    def window_expr(self, arena: str, offset) -> str:
        """A window `offset` elements into the shared arena.

        The backend's spelling, for the same reason the *type* of the window
        is: on a target where a shared address is an offset rather than a
        pointer, `&arena[off]` takes the address of what `operator[]`
        returned, and the declaration on the left of it names a type that
        expression does not produce.
        """
        lex = self._lexic()
        if lex is None:
            return f'&{arena}[{offset}]'
        return lex.shared_window_expr(arena, offset)

    def base_name(self, base: Operand) -> str:
        if isinstance(base, Value):
            return self.name(base)
        if base is None:
            raise IRError('an access to no buffer: what built it has no '
                          'binding of the operand it names')
        return getattr(base, 'name', str(base))

    def _splits(self, s: Stmt) -> bool:
        """Whether a load clamps its address and stands ahead of the select
        its predicate is, where the target asks for it: the read then happens
        in every lane, at an address the predicate keeps in bounds, and the
        predicate decides only the value.  `split_predicated_load` says why.
        What is pinned ahead of the select has to stand ahead of it."""
        return (s.predicate is not None and _folds_predicate(s)
                and (self._split_predicated_load()
                     or bool(s.attr('pinned'))))

    def _plan_addresses(self, body: Tuple[Stmt, ...]
                        ) -> Dict[int, Tuple[Tuple[Operand, ...],
                                             Tuple[Operand, ...]]]:
        """The accesses of `body` that spell `base[lane + column]` as `(base +
        lane)[column]`, by their `id`: the addends of the index its lanes
        differ in, and those they agree on.

        They are the ones the compiler sees as an inline asm, the address an
        operand (`Lexic.HINTED_ACCESS_IS_ASM`).  An index is `lane + rows *
        column`, the column a number once its loop is unrolled.  Beside a
        pointer that changes with the element, nvcc lifts that sum out of the
        loop over the elements, one for every column, and adds the pointer to
        each inside it: a pair of registers a column of every operand, held as
        long as the kernel runs, and two instructions an access.  A plain
        access it takes apart again, an asm's operand it does not.  With the
        lane added to the pointer there is one sum an operand, and ptxas puts
        the column into the instruction (`LDG [R+0x100]`): SeisSol's Taylor
        expansion at o6 in F32 takes 106 registers for 222.
        """
        lex = self._lexic()
        if lex is None or not lex.HINTED_ACCESS_IS_ASM:
            return {}
        defs, _ = def_use(body)

        def addends(x: Operand) -> Tuple[Operand, ...]:
            s = defs.get(x.id) if isinstance(x, Value) else None
            if s is None or s.op != 'add' or s.predicate is not None:
                return (x,)
            return tuple(part for y in s.args for part in addends(y))

        out = {}
        for s in walk_stmts(body):
            if s.op == Op.LOAD:
                value, index = s.target[0], s.args[1:]
                hinted = s.attr('nontemporal') and not self._splits(s)
            elif s.op == Op.STORE:
                value, index = s.args[1], s.args[2:]
                hinted = (s.accesses and not s.effect & Effect.ATOMIC
                          and s.accesses[0].space is MemSpace.GLOBAL)
            else:
                continue
            if (not hinted or len(index) != 1 or not self._cache_policy(
                    s, *self.access_type(getattr(value, 'type', None),
                                         s.args[0]))):
                continue
            lanes, others = [], []
            for x in addends(index[0]):
                (lanes if isinstance(x, Value)
                 and x.uniformity <= Uniformity.LANE else others).append(x)
            if lanes and others:
                out[id(s)] = tuple(lanes), tuple(others)
        return out

    def _placed(self, s: Stmt, addr: str) -> Tuple[Optional[str], str]:
        """The pointer the access `s` counts from in the place of its base,
        and the index behind it (`_plan_addresses`): None and `addr` where it
        is spelled as it stands."""
        parts = self._addresses.get(id(s))
        if parts is None:
            return None, addr
        lanes, others = (' + '.join(self.operand(x) for x in part)
                         for part in parts)
        return f'({self.base_name(s.args[0])} + {lanes})', others

    def elem_access(self, base: Operand, addr: str, t,
                    relaxed: bool = False, volatile: bool = False,
                    pointer: Optional[str] = None) -> str:
        """``base[addr]``, reinterpreted when the value is wider than one element.

        A buffer is typed by its element, so a vector-typed access reads or
        writes several of them at once and has to be spelled through a pointer
        of the wider type.  Putting that cast *here* is what lets a vectorized
        access stay an ``Op.LOAD``/``Op.STORE`` with the buffer as an operand;
        formatted into a raw string, the access would leave the structured
        path, and every pass would lose its view of which buffer the access
        touches.

        The cast is only defined when ``addr`` is aligned to the wider type.
        Nothing here checks that; the legality belongs with whoever chooses
        the width, not with the spelling.

        ``volatile``: an access the compiler has to make where it stands, as
        often as it stands there -- a register spilled to shared memory
        (`budget.spill_shared`), whose load back a compiler would otherwise
        take from the store or from the load before, and keep the register
        the spill was for.

        ``pointer``: what `addr` counts from in the place of `base`
        (`_placed`).
        """
        access = f'{pointer or self.base_name(base)}[{addr}]'
        if isinstance(t, ScalarType) and t.length is not None:
            cv = 'volatile ' if volatile else ''
            return f'*({cv}{self._vector_ctype(t, relaxed)}*)&{access}'
        if volatile:
            return f'*(volatile {self.ctype(t)}*)&{access}'
        return access

    def _buffer_access(self, s: Stmt, addr: str, t,
                       value: Optional[str] = None) -> str:
        """`s` through the buffer engine (`pir.buffers`): a load of a value
        of type `t` at element `addr`, or where `value` is given the store of
        it -- through the resource `s` names, with its predicate as the
        access's guard and the cache policy it asks for.  The element is the
        buffer's, which the resource says and a stored number of another
        type converts to as an assignment converts it; the count is the
        value's.  An atomic store adds to what memory holds, and takes no
        cache policy, as it takes none in global memory."""
        lex = self._lexic()
        resource = s.attr('resource')
        datatype = resource.type.elem
        length = getattr(t, 'length', None) or 1
        atomic = bool(s.effect & Effect.ATOMIC)
        nontemporal = (not atomic
                       and bool(self._cache_policy(s, datatype, length)))
        keep = None if s.predicate is None else self.operand(s.predicate)
        text = None
        if lex is not None and value is None:
            text = lex.buffer_load(self.operand(resource), addr,
                                   datatype=datatype, length=length,
                                   keep=keep, nontemporal=nontemporal)
        elif lex is not None:
            text = lex.buffer_store(self.operand(resource), addr, value,
                                    datatype=datatype, length=length,
                                    keep=keep, nontemporal=nontemporal,
                                    atomic=atomic)
        if text is None:
            raise IRError(f'a {s.op} through the buffer engine on a target '
                          f'without buffer instructions '
                          f'(`Target.buffer_resources`)')
        return text

    def initializer(self, v: Value, name: str, expr: str) -> str:
        """The declaration that starts a loop-carried value at `expr`.

        Its own method because the two lowerings spell it differently, and the
        difference is not cosmetic: see `EsimdEmitter.initializer`.
        """
        return f'{self.ctype(v.type, v)} {name} = {expr};'

    def _vector_ctype(self, t, relaxed: bool) -> str:
        lex = self._lexic()
        if lex is None:
            return self.ctype(t)
        try:
            return lex.get_fptype(t.base.ctype(), t.length, relaxed=relaxed)
        except TypeError:
            # A lexic without the flag spells one type for both.
            return lex.get_fptype(t.base.ctype(), t.length)

    # -- driver ------------------------------------------------------------ #

    def _plan_inlining(self, body: Tuple[Stmt, ...]) -> set:
        """Values that should become expressions rather than declarations.

        A pure single-use value is written straight into its consumer, so a
        structured construct emits as compactly as the equivalent raw string.
        Without this every structured op would leave a named temporary behind,
        and the generated source would grow instead of staying comparable to
        the raw form.

        The use has to sit *directly* in the same region: pushing a
        computation into a nested loop would change how often it runs.  And
        what reads other lanes is not written where a lane may pass it by
        (`_passes_by`): a shuffle is an instruction of the whole warp, which
        the lanes that take the other arm of a `?:` do not run.  Nor one that
        has as many expressions inside it as a compiler reads
        (`MOST_LEVELS`): a sum of hundreds of numbers gets a name here and
        there.
        """
        _, uses = def_use(body)
        inline: set = set()
        if self._names_all:
            return inline

        def scan(stmts: Tuple[Stmt, ...]) -> None:
            # A value its one consumer spells twice would be computed twice,
            # inlined: it is named instead.
            here: Dict[int, int] = {}
            for s in stmts:
                for v, times in _spelled(s):
                    here[v.id] = here.get(v.id, 0) + times

            pending: set = set()
            # Those of them whose text reads other lanes.
            moved: set = set()
            # How many expressions their text has, one inside the other.
            levels: Dict[int, int] = {}
            for s in stmts:
                moves, level = _reads_lanes(s), 1
                for v in s.operands():
                    if v.id in pending:
                        pending.discard(v.id)
                        if v.id in moved and _passes_by(s, v):
                            continue
                        if levels[v.id] >= MOST_LEVELS:
                            continue
                        if s.op == Op.FUNCTION:
                            # What somebody's function is given has the type
                            # of the value: a comparison is a `bool`.
                            continue
                        inline.add(v.id)
                        level = max(level, levels[v.id] + 1)
                        moves = moves or v.id in moved
                if s.has_side_effects or s.regions:
                    # Everything still pending has to materialize here.  The
                    # arithmetic is pure, so moving it past a wait or a store
                    # would not change the result -- but it would undo a
                    # deliberately interleaved schedule, which is the whole
                    # point of having placed the statement where it is.
                    pending.clear()
                # Nor a cross-lane read: its one consumer may be a write the
                # emitter guards (`if (pred)`), and inside that the lanes it
                # reads do not run it -- a sub-group collective in divergent
                # code, which SYCL leaves undefined.
                if (s.pure and not s.regions and not s.has_side_effects
                        and s.effect == Effect.NONE and len(s.target) == 1
                        and s.op not in (Op.CONST, Op.PACK, Op.INSERT)
                        and not s.attr('escapes')
                        and not s.attr('no_inline')
                        and not s.attr('crosslane')):
                    t = s.target[0]
                    if len(uses.get(t.id, ())) == 1 and here.get(t.id, 0) == 1:
                        pending.add(t.id)
                        levels[t.id] = level
                        if moves:
                            moved.add(t.id)
                for r in s.regions:
                    scan(r.body)

        scan(body)
        return inline

    def run(self, body: Tuple[Stmt, ...], whole: bool = False
            ) -> FrozenSet[str]:
        self._pin_every = int(getattr(self.context, 'pin_loads', 0) or 0)
        self._pin_count = 0
        options = getattr(self.context, 'get_user_options', None)
        # A build written again with the tuner's choice
        # (`Generator.emitted_with_pin`) states its own.
        forced = getattr(self.context, 'forced_pin_shared', None)
        self._pin_shared = (bool(forced) if forced is not None
                            else bool(getattr(options(), 'pin_shared', True)
                                      if options else True))
        inlines = (getattr(options(), 'inline_pir_values', True)
                   if options else True)
        # The text has to be the body's order where that order is meant to
        # reach the device compiler: an inlined chain writes its loads first
        # and its arithmetic as one expression at the last use.
        self._names_all = bool(
            self._pin_every or not inlines
            or (inlines == 'auto'
                and getattr(self.context, 'names_values', False)))
        self._converged = True
        self._readers = {}
        self._decide_dpp_waits(body)
        lanes = self._spmd_run_lanes()
        if lanes is not None:
            body = block_reads.block_reads(body, windows=False, runs=False,
                                           spmd_lanes=lanes)
        self._inline = self._plan_inlining(body)
        self._addresses = self._plan_addresses(body)
        outside: FrozenSet[str] = frozenset()
        if whole:
            self._unread, outside = unread(body, self._addresses)
        self._bind_objects(body)
        self._decide_async(body)
        if self._async_lex is None and self._async_note:
            self.writer.Comment(f'async copies lowered synchronously: '
                                f'{self._async_note}')
        self._decide_prefetch(body)
        if self._prefetch_lex is None and self._prefetch_note:
            self.writer.Comment(f'prefetch hints dropped: '
                                f'{self._prefetch_note}')
        self._emit_body(body, ())
        return outside

    def _emit_body(self, body: Tuple[Stmt, ...],
                   yield_to: Tuple[Optional[str], ...]) -> None:
        # A region may not run, and a fence inside then keeps nothing apart
        # on the way past it (`_keep_reread`): what was read ahead of the
        # region counts as read behind it, whatever is in it.
        before = self._readers
        self._readers = dict(before)
        self._emit_stmts(body, yield_to)
        for base, readers in before.items():
            self._readers[base] = (self._readers.get(base, frozenset())
                                   | readers)

    def _emit_stmts(self, body: Tuple[Stmt, ...],
                    yield_to: Tuple[Optional[str], ...]) -> None:
        self._record_slack(body)
        blocks = self._dpp_blocks()
        at = 0
        while at < len(body):
            s = body[at]
            if blocks is not None:
                end = blocks.runs(body, at, self._dpp_waits,
                                  self._dpp_operands)
                if end > at:
                    self._emit_dpp_block(body[at:end], blocks)
                    at = end
                    continue
            if (s.predicate is not None and s.op != Op.YIELD
                    and not _folds_predicate(s) and not _through_buffer(s)):
                with self.writer.If(self.operand(s.predicate)):
                    with self._diverging(s.predicate):
                        self._emit_stmt(s, yield_to)
            else:
                self._emit_stmt(s, yield_to)
            at += 1

    def _cache_policy(self, s: Stmt, dt, width: int):
        """The cache hint `s` is spelled with: the policy the builder gave
        it (`cache`), or where it built without a target the request
        (`nontemporal`) as this target spells it for the access's type and
        width (`engines.cache_policy`) -- False for none."""
        cache = s.attr('cache', engines.UNRESOLVED)
        if cache is engines.UNRESOLVED:
            cache = engines.cache_policy(s.attr('nontemporal'),
                                         self._target(), dt, width)
            if cache is engines.UNRESOLVED:
                cache = None
        return cache or False

    @contextlib.contextmanager
    def _diverging(self, cond):
        """The statements under `cond`: run on every lane of their warp only
        where `cond` agrees across the warp, and where what is around it
        does.  A multiplication's own value agrees across the warp where the
        multiplication spans whole warps, which is where anything is pinned
        (`abstract_instruction._pin_every`)."""
        outer = self._converged
        uniform = getattr(cond, 'uniformity', Uniformity.LANE)
        self._converged = outer and uniform >= Uniformity.MULT
        try:
            yield
        finally:
            self._converged = outer

    def _pin_load(self, s: Stmt) -> None:
        """A fence in front of every `_pin_every`-th load from memory
        (`pin_loads`, `Lexic.pin_fence`): on CUDA where the warp is
        converged, on AMD -- a scheduling barrier -- everywhere.

        `__syncwarp()` is no instruction in converged code -- ptxas writes a
        `NOP` -- and yet one ptxas moves no memory access across, which no
        other spelling achieves: an empty `asm volatile` with a memory clobber
        holds the compiler in front of ptxas only, and ptxas reorders the PTX
        as it likes.  So the fences keep ptxas to the body's order, in which
        `pir.pressure` counts: every load at most this many loads ahead of
        where the body reads it.  Under a lane guard, or a condition that
        does not agree across the warp, a full-mask `__syncwarp` would wait
        for lanes that never come, and the fence is left out there.
        """
        if not self._pin_every:
            return
        base = s.args[0] if s.args else None
        space = getattr(getattr(base, 'type', None), 'space', None)
        if space == MemSpace.REGISTER:
            return
        if not self._pin_shared and (
                space == MemSpace.SHARED
                or getattr(getattr(base, 'stype', None), 'name', None)
                in ('SharedMem', 'Register')):
            # Fenced, a shared load cannot be reused or moved across the
            # fence: the order-8 derivative read shared memory 2.3x as often,
            # and ptxas laid down twice the code (`Options.pin_shared`).
            return
        self._pin_count += 1
        if self._pin_count < self._pin_every:
            return
        self._pin_count = 0
        fence = engines.lower(_PIN_FENCE, self._target())
        if self._converged or not fence.converged:
            for text in fence.lines:
                self.writer(text)
            if fence.converged:
                # A rendezvous, which other lanes' stores may stand behind:
                # no compiler takes a value across it.
                self._readers = {}

    def _keep_reread(self, s: Stmt) -> None:
        """A fence for the compiler ahead of a load that reads a buffer an
        operation before this one has read, where the body was built to read
        it again (`abstract_instruction._reread_if_over_budget`).

        Two loads of one address with no write between them are one to nvcc,
        and the value is held from the first to the last: what the body was
        built a second time to get rid of.  The compiler in front of ptxas
        merges them within a basic block.  A guard on each load hides it,
        since every one is a block of its own then; operators read without a
        guard (`Options.pack_reads`) stand in one, however many products read
        them.  Three products of sam(oa)^2 over one staged operand of 225
        doubles, 16 lanes a multiplication, sm_100a: 255 registers and 3.7 kB
        of spill, and 188 and none with the fence -- 2.00 ns an element
        against 8.94 on a GB200.

        ptxas merges them over the whole body, across blocks and across any
        statement but a rendezvous.  So where all lanes of the multiplication
        are here the fence is one (`Lexic.reread_fence`): SeisSol's
        viscoelastic derivatives at orders 4 to 6, written in their own order
        (`abstract_instruction._names_values`), ran 1.3 to 4.0 times as long
        as with a `__syncwarp()` every 32 loads on a GB200, and with one
        ahead of these loads alone 0.82 to 0.95 times, order 6 in double
        1.21.

        By the buffer and not by the address, which a loop's trips or an index
        formed anew spell differently: where two operations read apart, the
        fence is one too many and costs no instruction.
        """
        if not s.attr('reread'):
            return
        operation = s.attr('operation')
        base = (s.accesses[0].base if s.accesses else None) or s.args[0]
        if self._readers.get(base, frozenset()) - {operation}:
            lanes = (getattr(self.context, 'mult_lanes', None)
                     if self._converged else None)
            fence = self._lexic().reread_fence(lanes, self._hw())
            if fence:
                self.writer(fence)
                self._readers = {}
        self._readers[base] = (self._readers.get(base, frozenset())
                               | {operation})

    def _dpp_blocks(self):
        """`amd.dpp_block` where this target writes runs of fused DPP FMAs as
        one block, else None."""
        hw = self._hw()
        model = getattr(hw, 'model', None)
        if not isinstance(model, str) or not model.startswith('gfx'):
            return None
        from tensorforge.backend.instructions.compute.primitives.amd import (
            dpp_block)
        return dpp_block if dpp_block.blocks_for(model) else None

    def _decide_dpp_waits(self, body: Tuple[Stmt, ...] = ()) -> None:
        """How this body's fused DPP blocks wait (`amd.dpp_block`):
        `Options.amd_dpp_waits` and `amd_dpp_block_operands`, and under
        `needed` whether a block waits behind itself, which is a question about
        the whole kernel -- an MFMA of another section may come to stand behind
        a block of this one.  The generator hands over the kernel's bodies
        while it writes them (`Generator._generate_kernel`); a body written
        without them waits behind every block, as does a context without
        options."""
        self._dpp_waits, self._dpp_after, self._dpp_operands = 'always', True, 0
        blocks = self._dpp_blocks()
        options = getattr(self.context, 'get_user_options', None)
        if blocks is None or options is None:
            return
        self._dpp_waits = getattr(options(), 'amd_dpp_waits', 'always')
        self._dpp_operands = int(getattr(options(), 'amd_dpp_block_operands',
                                         0) or 0)
        bodies = getattr(self.context, 'kernel_bodies', None)
        self._dpp_results = blocks.matrix_results(
            (body, *(bodies or ())), getattr(self._hw(), 'model', None))
        if self._dpp_waits == 'needed' and bodies is not None:
            self._dpp_after = blocks.waits_behind(bodies)

    def _emit_dpp_block(self, run: Tuple[Stmt, ...], blocks) -> None:
        """A run of fused DPP FMAs as one block (`amd.dpp_block`), counted as
        the calls it is made of -- and each wait in front of a product, one
        unit.  The wait behind is not counted, as it was not when it came in:
        under `always` the figures stay what they were."""
        for s in run:
            self._record_code(s.op, s)
            self._record_mix(s)
            # Their flops too, as each call counts them on its own (`_FMA_CALL`
            # in `_emit_stmt`): written as a block, the arithmetic is the same.
            # Left out, a kernel made of blocks counted none of it -- SeisSol's
            # F64 kernels on CDNA at a two-hundredth of their arithmetic, or
            # with nothing counted, on the dense figure (paper-1106).
            acc = s.target[0] if s.target else (s.args[0] if s.args else None)
            self._record_work('fma', acc, work=False)
        self._record_code_units(blocks.waits_in(run))
        self.writer(blocks.render(
            run, self.operand, after=self._dpp_after,
            front=blocks.waits_in_front(run, self._dpp_results)))

    def _record_slack(self, body: Tuple[Stmt, ...]) -> None:
        """How far each load stands from the statement that reads it.

        The distance a scheduler buys: a load read by the next statement
        stalls on its whole latency, one read twenty statements later on
        almost none.  Counted in statements of this body, which is the scope
        the order is fixed in -- a reader in a nested region is a different
        question and is left out rather than guessed at.

        Loads only.  Everything else has a latency the compiler can hide by
        register renaming; a memory access has one the program has to hide.
        """
        record = getattr(self.metrics, 'record_slack', None)
        if record is None:
            return
        # One pass for where each value is first read, one for the loads that
        # produced them.  Scanning forward per load instead would be quadratic
        # in the body, and SeisSol's damage step emits bodies of thousands.
        first_read: Dict[int, int] = {}
        loaded: Dict[int, int] = {}
        index = -1
        for s in body:
            if self._slack_skips(s):
                continue
            index += 1
            for value in s.args:
                key = getattr(value, 'id', None)
                if key is not None and key not in first_read:
                    first_read[key] = index
            if self._slack_loads(s) and s.target:
                loaded.setdefault(s.target[0].id, index)
        for key, index in loaded.items():
            reader = first_read.get(key)
            if reader is not None and reader > index:
                record(reader - index)

    def _slack_skips(self, s: Stmt) -> bool:
        """A statement `_record_slack` does not count as standing anywhere:
        the read of a window or a run, which is no statement of the body the
        distances are counted in -- the reads it serves are.  A 2D block is
        one, read where it was built."""
        return block_reads.is_block(s) and not block_reads.is_block2d(s)

    def _slack_loads(self, s: Stmt) -> bool:
        """A statement whose value `_record_slack` counts as loaded: a load,
        and a read a window or a run serves."""
        return s.op in (Op.LOAD, Op.LOAD_ASYNC) or block_reads.is_part(s)

    def _spmd_run_lanes(self) -> Optional[int]:
        """The lanes of the multiplication whose runs are read by sub-group
        block reads, or None where they are not
        (`block_reads.spmd_run_lanes`; `mult_lanes`, which the body's builder
        sets)."""
        options = getattr(self.context, 'get_user_options', None)
        return block_reads.spmd_run_lanes(
            self._target(), options() if options is not None else None,
            getattr(self.context, 'mult_lanes', None))

    def _emit_block(self, s: Stmt) -> None:
        """A run under SPMD (`block_reads.plan_spmd_runs`): one sub-group
        block read from the run's first element, every work-item's vector the
        elements of the reads it serves, in order."""
        vec, buf = s.target[0], s.args[0]
        name = s.attr('extern')
        self._blocks[vec.id] = name
        self.bind(vec, name)
        lex = self._lexic()
        ptr = f'&{self.base_name(buf)}[{self.address(buf, s.args[1:])}]'
        spelled = (lex.sub_group_run(vec.type.base.ctype(), vec.type.length,
                                     ptr) if lex is not None else None)
        if spelled is None:
            raise IRError(f'{name}: a sub-group block read, which this '
                          f'target does not spell')
        self.writer(f'{spelled[0]} {name} = {spelled[1]};')

    def _emit_block2d(self, s: Stmt) -> None:
        """A 2D block read under SPMD (`block_reads.load_block2d`): the
        sub-group's block read, every work-item its column of the block, or
        its row where it transposes -- which is the lanes' share as it is.

        Only where the kernel states a sub-group of 16 that is the
        multiplication (`mult_lanes`), as a run is read
        (`_spmd_run_lanes`): the message hands the block to 16 work-items
        of a full sub-group, the lanes of the value.  Never under a
        predicate: the message reads the block whole.  And a lane's share
        is one `sycl::vec`, which holds at most 16 elements
        (`block_reads.BLOCK2D_SPMD_MAX`): 32 rows are the explicit
        vector's."""
        v, base = s.target[0], s.args[0]
        lanes = block_reads.BLOCK2D_LANES
        target = self._target()
        if (target is None or target.explicit_simd
                or target.pinned_sub_groups is None
                or getattr(self.context, 'mult_lanes', None) != lanes
                or target.sub_group_width(lanes) != lanes):
            raise IRError(f'{v}: a 2D block read where no sub-group of '
                          f'{lanes} is stated as the multiplication')
        if s.predicate is not None:
            raise IRError(f'{v}: a 2D block read under a predicate, which '
                          f'one message for the sub-group has none of')
        _, _, count = block_reads.block2d_geometry(s)
        if count > block_reads.BLOCK2D_SPMD_MAX:
            raise IRError(f'{v}: a share of {count} elements a lane under '
                          f'SPMD, where it is one sycl::vec of at most '
                          f'{block_reads.BLOCK2D_SPMD_MAX}')
        rows, cols = s.attr('shape')
        surface_width, surface_height = s.attr('surface')
        lex = self._lexic()
        if s.attr('element'):
            # One element's own storage (`block_reads.load_block2d`): the
            # helper finds the surface's base from the element's pointer.
            read = (getattr(lex, 'element_block2d', None) if lex is not None
                    else None)
            spelled = (read(v.type.base.ctype(), rows, self.base_name(base),
                            s.attr('pitch'), surface_height,
                            self.operand(s.args[1]), self.operand(s.args[2]))
                       if read is not None else None)
        else:
            read = (getattr(lex, 'sub_group_block2d', None)
                    if lex is not None else None)
            spelled = (read(v.type.base.ctype(), rows, cols,
                            bool(s.attr('transpose')), self.base_name(base),
                            surface_width, surface_height, s.attr('pitch'),
                            self.operand(s.args[1]), self.operand(s.args[2]))
                       if read is not None else None)
        if spelled is None:
            raise IRError(f'{v}: a 2D block read, which this target does '
                          f'not spell')
        self.writer(f'{spelled[0]} {self.name(v)} = {spelled[1]};')

    def _emit_block2d_store(self, s: Stmt) -> None:
        """A 2D block write under SPMD (`block_reads.store_block2d`): the
        sub-group's block write, every work-item its column of the block.
        On the terms of the read (`_emit_block2d`): a sub-group of 16 that
        is the multiplication, no predicate -- the message writes the block
        whole -- and the share one `sycl::vec` or a number."""
        base, x, y, value = s.args
        lanes = block_reads.BLOCK2D_LANES
        target = self._target()
        stated = (None if target is None or target.explicit_simd
                  or target.pinned_sub_groups is None
                  else target.sub_group_width(lanes))
        if stated != lanes or lanes != getattr(self.context, 'mult_lanes',
                                               None):
            raise IRError(f'{value}: a 2D block write where no sub-group of '
                          f'{lanes} is stated as the multiplication')
        if s.predicate is not None:
            raise IRError(f'{value}: a 2D block write under a predicate, '
                          f'which one message for the sub-group has none of')
        rows, cols = s.attr('shape')
        surface_width, surface_height = s.attr('surface')
        lex = self._lexic()
        if not isinstance(value, Value):
            raise IRError(f'{value}: a 2D block write of no value')
        elem = value.type.base.ctype()
        if s.attr('element'):
            write = (getattr(lex, 'element_block2d_store', None)
                     if lex is not None else None)
            spelled = (write(elem, rows, self.base_name(base),
                             s.attr('pitch'), surface_height,
                             self.operand(x), self.operand(y),
                             self.operand(value))
                       if write is not None else None)
        else:
            write = (getattr(lex, 'sub_group_block2d_store', None)
                     if lex is not None else None)
            spelled = (write(elem, rows, cols, self.base_name(base),
                             surface_width, surface_height, s.attr('pitch'),
                             self.operand(x), self.operand(y),
                             self.operand(value))
                       if write is not None else None)
        if spelled is None:
            raise IRError(f'{value}: a 2D block write, which this target '
                          f'does not spell')
        self.writer(spelled)

    def _emit_block_part(self, s: Stmt) -> None:
        """A read a run serves under SPMD: its element of the vector."""
        v, vec = s.target[0], s.args[0]
        named = s.attr('extern')
        self.declare(v, f'{self._blocks[vec.id]}[{s.attr("lane")}]', s,
                     name=named)
        if named:
            self.bind(v, named)

    def _emit_stmt(self, s: Stmt, yield_to: Tuple[Optional[str], ...]) -> None:
        w = self.writer
        op = s.op
        if op == Op.MARK or (op == Op.RAWSTMT and not s.text and s.accesses):
            # A statement that only says what is touched where it stands
            # (`IRBuilder.touches`) writes nothing, like a mark.
            return
        self._record_code(op, s)
        if op == Op.MATRIX_MAC:
            self._record_code_units(self._issues(s) - 1)
        self._record_mix(s)
        if id(s) in self._unread:
            # Left out of the text alone: what the body was weighed at, its
            # values named and written into their readers, stands.
            return

        if block_reads.is_block2d(s):
            self._emit_block2d(s)
            return
        if block_reads.is_block2d_store(s):
            self._emit_block2d_store(s)
            return
        if block_reads.is_block(s):
            self._emit_block(s)
            return
        if block_reads.is_part(s):
            self._emit_block_part(s)
            return

        if op == Op.CONST:
            v = s.target[0]
            lit = v.type.base.literal(s.attr('value'))
            self._consts[v.id] = self.splat(v, lit, s.attr('value'))
            return

        if op == Op.YIELD:
            self._emit_yield(s, yield_to)
            return

        if op == Op.RAWSTMT:
            if s.attr('bare_newline'):
                self.writer.Emptyline()
            elif s.attr('fmt'):
                w(s.text.format(*[self.operand(a) for a in s.args]))
            else:
                w(s.text)
            return

        if op == Op.RAWEXPR:
            v = s.target[0]
            decl = s.attr('decl')
            if decl is not None:
                # The declarator is the caller's text, not something rendered
                # from `v.type`: a pointer binding reads
                # `const float *const __restrict__ p`, and on the AMD
                # pointer-based path `auto p` with the type inside a cast on
                # the right.  The value still exists, so consumers address the
                # buffer rather than spelling its name.
                extern = s.attr('extern')
                if extern is not None:
                    self.bind(v, extern)
                w(f'{decl} = '
                  f'{s.text.format(*[self.operand(a) for a in s.args])};')
                hint = (self._lexic().global_hint(
                            re.search(r'\w+$', decl).group())
                        if s.attr('hinted') else None)
                if hint is not None:
                    w(hint)
                return
            text = s.text.format(*[self.operand(a) for a in s.args])
            self.declare(v, text, s)
            return

        if op == Op.MATH:
            v = s.target[0]
            self.declare(v, self._math(s, [self.operand(a, v.type)
                                           for a in s.args]), s)
            return

        if op == Op.RAWBLOCK:
            if s.attr('pragma'):
                w(f'#pragma {s.attr("pragma")}')
            for t in s.target:      # a value-producing block declares it first
                w(f'{self.ctype(t.type, t)} {self.name(t)};')
            with w.Block(s.text):
                self._emit_body(s.regions[0].body, yield_to)
            return

        if (op == Op.WAIT_COUNTER and s.args and self._async_lex is None
                and s.attr('engine') not in ('tdm',) + engines.REDUCE_ENGINES
                and retires(s)):
            # The wait for copies the body writes as loads and stores
            # (`_decide_async`): nothing of theirs is in flight.  A tensor
            # copy is never one of them, nor a reduction of a box.
            return

        if engines.spec_of(op) is not None:
            # A barrier, a fence, a counter wait, a priority, a matrix
            # instruction: what the registry writes it as on this target.
            if op == Op.MATRIX_MAC and engines.matrix_engine(s).work:
                # One operation over a whole tile, whose flops the emitter
                # is not told: the figure is left inexact rather than short.
                self._record_work()
            lowered = engines.lower(s, self._target(), name=self.operand)
            for text in lowered.lines:
                w(text)
            if lowered.result is not None:
                # An op with a result: declared as this emitter declares a
                # value, its type spelled by the target's lexic.
                self.declare(s.target[0], lowered.result, s)
            return

        if op == Op.ALLOC:
            v = s.target[0]
            t = v.type
            arena = s.attr('arena')
            if arena is not None:
                # A shared buffer is a window into the kernel's one arena, at
                # the offset the allocator gave it (`allocate`).  Declaring
                # `__shared__` here instead would allocate outside the arena
                # the launch is sized for, which is what the occupancy
                # calculation and the barrier placement both read.
                off = s.attr('offset')
                if off is None:
                    raise IRError(
                        f'{self.name(v)}: a window into {arena} that nothing '
                        f'placed; the body did not go through the allocator')
                if s.args and isinstance(off, str):
                    # A window into one stage of several, the stage its
                    # operand (`allocate._offset_of`).
                    off = off.format(*(self.operand(a) for a in s.args))
                extern = s.attr('extern')
                if extern is not None:
                    self.bind(v, extern)
                window = self.window_expr(arena, off)
                # The arena is an array of the kernel's floating-point type; a
                # buffer of another element -- the boolean a comparison
                # writes, an integer -- is a window of that type into it, and
                # `&arena[off]` is still a pointer to the arena's.  Where the
                # window is an offset rather than a pointer (explicit SIMD), it
                # is the same byte address counted in the other element, and
                # it is retyped all the same: `SlmPtr<bool> = SlmPtr<float> +
                # off` does not compile, which would break every SeisSol
                # `damageStep`.  The room reserved is in arena elements, so one
                # no larger than those fits.
                fp = getattr(self.context, 'fp_type', None)
                elem = getattr(t.elem, 'base', t.elem)
                if fp is not None and elem != fp:
                    lex = self._lexic()
                    window = (lex.shared_window_retype(window, elem.ctype())
                              if lex is not None
                              else f'reinterpret_cast<{elem.ctype()}*>({window})')
                w(f'{self.ctype(t, v)} {self.name(v)} = {window};')
                return
            qual = {MemSpace.CONSTANT: 'const '}.get(t.space, '')
            extern = s.attr('extern')
            if extern is not None:
                self.bind(v, extern)
            align = s.attr('align')
            spec = f'alignas({align}) ' if align else ''
            w(f'{spec}{qual}{t.elem.ctype()} {self.name(v)}[{t.volume}]'
              f'{s.attr("init", "")};')
            return

        if op == Op.RESOURCE:
            lex = self._lexic()
            text = (None if lex is None else
                    lex.buffer_resource(self.operand(s.args[0]), s.args[1]))
            if text is None:
                raise IRError('a buffer resource on a target without buffer '
                              'instructions (`Target.buffer_resources`)')
            self.declare(s.target[0], text, s)
            return

        if op == Op.MATRIX_DESC:
            # The layout's bits, and the start address the device adds from
            # where the allocator placed the buffer.
            lex = self._lexic()
            buffer = s.args[0]
            address = self.address(buffer, s.args[1:])
            text = None if lex is None else lex.matrix_descriptor(
                f'&{self.base_name(buffer)}[{address}]',
                engines.matrix_descriptor_bits(s.target[0].type))
            if text is None:
                raise IRError('a matrix descriptor on a target without '
                              'shared-memory matrix operands')
            self.declare(s.target[0], text, s)
            return

        if op == Op.TENSOR_DESC:
            lex = self._lexic()
            ndst = s.attr('ndst', 0)
            dst, src = s.args[0], s.args[1]
            dst_a = self.address(dst, s.args[2:2 + ndst])
            src_a = self.address(src, s.args[2 + ndst:])
            rows, cols = s.attr('shape')
            elem = s.target[0].type.elem
            text = None if lex is None or elem is None else (
                lex.tensor_descriptor(f'&{self.base_name(dst)}[{dst_a}]',
                                      f'&{self.base_name(src)}[{src_a}]',
                                      rows, cols, s.attr('pitch'),
                                      datatype=elem))
            if text is None:
                raise IRError('a tensor descriptor on a target without the '
                              'tensor data mover (`Target.tensor_copies`)')
            self.declare(s.target[0], text, s)
            return

        if op == Op.LOAD:
            lex = self._lexic()

            v = s.target[0]
            self._pin_load(s)
            self._keep_reread(s)
            addr = self.address(s.args[0], s.args[1:])
            if _through_buffer(s):
                # No select and no clamped address: the predicate is the
                # access's own (`_buffer_access`).
                named = s.attr('extern')
                self.declare(v, self._buffer_access(s, addr, v.type), s,
                             name=named)
                if named:
                    self.bind(v, named)
                return
            split = self._splits(s)
            if split and not self._in_registers(s):
                # Memory only.  A register image has no address to keep in
                # bounds, and a clamped subscript is one that varies by lane:
                # IGC can then keep no element of the array in a register of
                # its own, and SeisSol's F64 time derivative on PVC ran 2.7x
                # slower once its register-to-register copies were read
                # through `r6[g ? i : 0]` (`GlbToRegLoader._fresh_window`).
                addr = f'{self.operand(s.predicate)} ? ({addr}) : (0)'
            nontemporal = s.attr('nontemporal')
            if nontemporal:
                # The attribute is the kind of hint (`hints.cache_hint`), and
                # the lexic spells whichever it has -- where the target has one
                # for this type at all, which the builder decided where it
                # knew the target (`cache`, `IRBuilder._transfer`).
                dt, width = self.access_type(v.type, s.args[0])
                nontemporal = self._cache_policy(s, dt, width)
            pointer, addr = self._placed(s, addr)
            access = self.elem_access(s.args[0], addr, v.type,
                                      s.attr('align') == RELAXED,
                                      bool(s.attr('volatile')), pointer)
            # `extern` is the name the macro layer already gave this value.
            # Emitting under it is what lets a named load take the structured
            # path: the consumer still spells `v58_data`, while the address is
            # an operand rather than a string, so aliasing, liveness and the
            # swizzle all see the access.
            named = s.attr('extern')
            if nontemporal:
                # Passed only when asked for: `declare` is overridden by the
                # explicit-vector emitter, which never splits and whose
                # signature does not carry the argument.
                self.declare(v, f'{lex.glb_load(access, datatype=dt, length=width, nontemporal=nontemporal)}',
                             s, name=named, **({'split': True} if split else {}))
            else:
                self.declare(v, access, s, name=named,
                             **({'split': True} if split else {}))
            if named:
                self.bind(v, named)
            return

        if op == Op.LOAD_ASYNC:
            tok = s.target[0]
            t = s.attr('types', ())[0]
            name = f'v{tok.id}_{s.attr("hint", "ld")}'
            self._pending[tok.id] = name
            addr = self.address(s.load_base, s.load_index)
            # On AMD this is an ordinary global_load whose s_waitcnt we place
            # ourselves; on NVIDIA the scoreboard stalls at the first use and
            # the matching wait lowers to nothing.
            self.declare(Value(tok.id, t), f'{self.base_name(s.load_base)}[{addr}]',
                         s, name=name)
            return

        if op == Op.STORE:
            addr = self.address(s.args[0], s.args[2:])
            val = s.args[1]
            vt = val.type if isinstance(val, Value) else None
            if _through_buffer(s):
                w(self._buffer_access(s, addr, vt, self.operand(val)))
                return
            pointer, addr = self._placed(s, addr)
            access = self.elem_access(s.args[0], addr, vt,
                                      s.attr('align') == RELAXED,
                                      bool(s.attr('volatile')), pointer)
            # A store to global memory goes through the lexic, the same way
            # `Op.LOAD` above goes through `glb_load`: the nontemporal hint is
            # `__stcg` on NVIDIA and `__builtin_nontemporal_store` on AMD, and
            # neither is expressible as an assignment.  Without this the hint
            # would be silently dropped for every store that reaches here, and
            # a global store would have to stay on the text path.
            space = s.accesses[0].space if s.accesses else None
            lex = self._lexic()
            if s.effect & Effect.ATOMIC:
                # An add onto what memory holds (`atomics`): the lexic spells
                # it, as a statement whose result nothing reads, which is
                # what makes it the reduction and not the fetch.
                if space is not MemSpace.GLOBAL or lex is None:
                    raise IRError('an atomic store outside global memory, or '
                                  'with no lexic to spell it')
                dt, width = self.access_type(vt, s.args[0])
                w(lex.atomic_store(self.context, access, self.operand(val),
                                   None, dt, width))
                return
            if space is MemSpace.GLOBAL and lex is not None:
                dt, width = self.access_type(vt, s.args[0])
                hint = self._cache_policy(s, dt, width) or False
                w(lex.glb_store(access, self.operand(val),
                                datatype=dt, length=width, nontemporal=hint))
                return
            w(f'{access} = {self.operand(val)};')
            return

        if op == Op.PREFETCH:
            # Nothing where the target has no instruction: `run` has said so
            # once for the whole body, so this is not a silent drop.
            if self._prefetch_lex is None:
                return
            if s.attr('block2d'):
                # An element's storage by 2D block prefetches
                # (`Options.sycl_element_prefetch`, `pir.prefetch`).
                lex = self._lexic()
                spell = (getattr(lex, 'element_prefetch2d', None)
                         if lex is not None else None)
                nbytes = (int(s.attr('elems', 1))
                          * self.elem_size(s.prefetch_base))
                text = (spell(nbytes, self.base_name(s.prefetch_base))
                        if spell is not None else None)
                if text is None:
                    raise IRError(f'{s.prefetch_base}: a 2D block prefetch, '
                                  f'which this target does not spell')
                w(text)
                return
            addr = self.address(s.prefetch_base, s.prefetch_index)
            text = self._prefetch_lex.prefetch(
                f'&{self.base_name(s.prefetch_base)}[{addr}]',
                datatype=self.elem_type(s.prefetch_base),
                elems=s.attr('elems', 1), level=s.attr('level', 'l2'))
            if text:
                w(text)
            return

        if op == Op.COPY_ASYNC and s.attr('engine') == 'tdm':
            # Through its descriptor (`pir.tensors`), under its first wave's
            # predicate, which the body's writer put around it.
            lex = self._lexic()
            desc = s.attr('desc')
            text = (None if lex is None or desc is None
                    else lex.tensor_load(self.operand(desc)))
            if text is None:
                raise IRError('a tensor copy that names no descriptor '
                              '(`pir.tensors`), or on a target without the '
                              'tensor data mover (`Target.tensor_copies`)')
            w(text)
            return

        if op == Op.COPY_ASYNC and s.attr('engine') == 'tma':
            # The box through its map, the parameter's address; the
            # coordinates innermost first, as PTX counts them.
            coords = ', '.join(self.operand(c)
                               for c in reversed(s.copy_src_index))
            dst = (f'&{self.base_name(s.copy_dst)}'
                   f'[{self.address(s.copy_dst, s.copy_dst_index)}]')
            if s.attr('nring'):
                # Into a ring's slot, completing on its full barrier: the
                # thread the predicate picks, written around this, issues
                # it, and the producer's arrival announced the bytes.  No
                # cache policy (`IRBuilder.copy_tma` refuses one).
                w(f'tensorforge::tmaLoadOn({self._ring_slot(s)}, {dst}, '
                  f'&{s.attr("map").name}, true, {coords});')
                return
            # A cache policy is the copy's `.L2::cache_hint`, its policy
            # the template's (`engines.CACHE_POLICIES`).
            evict = engines.l2_evict_of(s.attr('cache'))
            policy = (f'<tensorforge::L2Evict::{evict}>' if evict is not None
                      else '')
            w(f'tensorforge::tmaLoad{policy}({self.name(s.attr("object"))}, '
              f'{dst}, &{s.attr("map").name}, {self._copy_bytes(s)}, '
              f'{coords});')
            return

        if op == Op.COPY_ASYNC and s.attr('engine') == 'bulk_reduce':
            # A run of shared memory added into global memory, no map:
            # under the predicate of the thread that issues it, which
            # `_emit_stmt` wrote around this.
            w(f'tensorforge::bulkReduceAdd('
              f'&{self.base_name(s.copy_dst)}'
              f'[{self.address(s.copy_dst, s.copy_dst_index)}], '
              f'&{self.base_name(s.copy_src)}'
              f'[{self.address(s.copy_src, s.copy_src_index)}], '
              f'{self._copy_bytes(s)});')
            return

        if op == Op.COPY_ASYNC and s.attr('engine') == 'tma_reduce':
            # The box of shared memory added into the tensor of its map,
            # the coordinates innermost first; under the predicate of the
            # thread that issues it, which `_emit_stmt` wrote around this.
            coords = ', '.join(self.operand(c)
                               for c in reversed(s.copy_dst_index))
            w(f'tensorforge::tmaReduceAdd(&{s.attr("map").name}, '
              f'&{self.base_name(s.copy_src)}'
              f'[{self.address(s.copy_src, s.copy_src_index)}], {coords});')
            return

        if op == Op.COPY_ASYNC:
            dst_b = self.base_name(s.copy_dst)
            src_b = self.base_name(s.copy_src)
            dst_a = self.address(s.copy_dst, s.copy_dst_index)
            src_a = self.address(s.copy_src, s.copy_src_index)
            elems = s.attr('elems', 1)
            zfill = s.attr('zfill', 0)
            if s.counter == 'bulk' and s.attr('nring'):
                # Into a ring's slot, as a box through a map goes there.
                w(f'tensorforge::bulkCopyOn({self._ring_slot(s)}, '
                  f'&{dst_b}[{dst_a}], &{src_b}[{src_a}], '
                  f'{self._copy_bytes(s)}, true);')
                return
            if s.counter == 'bulk':
                w(f'tensorforge::bulk_copy({self.name(s.attr("object"))}, '
                  f'&{dst_b}[{dst_a}], &{src_b}[{src_a}], '
                  f'{self._copy_bytes(s)});')
                return
            text = None
            if self._async_lex is not None and s.attr('form') == 'buffer':
                # The LDS-DMA through its source's resource (`pir.buffers`):
                # the element `src_a` of the binding the resource is over.
                resource = s.attr('resource')
                text = self._async_lex.buffer_load_lds(
                    self.operand(resource), src_a, f'&{dst_b}[{dst_a}]',
                    datatype=resource.type.elem)
                if text is None:
                    raise IRError('an LDS-DMA copy through a resource on a '
                                  'target without the buffer form of it')
            elif self._async_lex is not None:
                elem = self.elem_size(s.copy_dst)
                fills = ({} if s.copy_valid is None else
                         {'valid': _unwrap(self.operand(s.copy_valid))})
                text = self._async_lex.copy_async(
                    f'&{dst_b}[{dst_a}]', f'&{src_b}[{src_a}]',
                    self._copy_bytes(s), zfill * elem,
                    engine=s.attr('engine'), **fills)
            if text is not None:
                w(text)
            elif zfill:
                # No zero-filling copy here, and the fallbacks below would read
                # the elements the fill stands for -- which are past the
                # source.  The caller asks the lexic first and narrows; getting
                # here means it did not.
                raise IRError(
                    f'a copy of {elems} elements with {zfill} zero-filled is '
                    f'not available on this target')
            elif s.copy_valid is not None:
                # A copy that fills, as a load and a store: the source read
                # where the condition holds -- the conditional's other arm
                # reads nothing, and the address need be none -- and the
                # fill, zero, written where it does not.
                valid = _unwrap(self.operand(s.copy_valid))
                zero = self.zero(ScalarType(base_elem(s.copy_dst)
                                            or Datatype.F32))
                if elems == 1:
                    w(f'{dst_b}[{dst_a}] = ({valid}) ? {src_b}[{src_a}] : '
                      f'{zero};')
                else:
                    c = f'c{s.target[0].id}'
                    w(f'for (int {c} = 0; {c} < {elems}; ++{c}) '
                      f'{{ {dst_b}[({dst_a}) + {c}] = ({valid}) ? '
                      f'{src_b}[({src_a}) + {c}] : {zero}; }}')
            elif elems == 1:
                w(f'{dst_b}[{dst_a}] = {src_b}[{src_a}];')
            else:
                c = f'c{s.target[0].id}'
                w(f'for (int {c} = 0; {c} < {elems}; ++{c}) '
                  f'{{ {dst_b}[({dst_a}) + {c}] = {src_b}[({src_a}) + {c}]; }}')
            return

        if op == Op.COMMIT_ASYNC:
            # Nothing when the copies took the synchronous fallback: there is
            # no group to close, and `_decide_async` has already made that
            # decision once for the whole body.
            if self._async_lex is not None:
                txt = self._async_lex.commit_async()
                if txt:
                    w(txt)
            return

        if op == Op.WAIT:
            # released values simply alias the variable the issue declared
            tok = s.waited
            if tok is not None and tok.id in self._pending:
                for v in s.target:
                    self.bind(v, self._pending[tok.id])
            lex = self._lexic()
            if lex is None:
                return
            cls = s.attr('counter', 'copy')
            # One counter for both classes (`Target.one_wait_counter`) -- but
            # only while the copy path is actually the hardware one; if copies
            # fell back to plain assignments they are not in flight and must
            # not be counted.
            unified = (self._async_lex is not None
                       and self._target().one_wait_counter(self._copy_engine))
            n = s.attr('prior_unified' if unified else 'prior', 0)
            texts = []
            if cls in ('load', 'all'):
                texts.append(lex.wait_async_regs(n))
            if cls in ('copy', 'all') and self._async_lex is not None:
                texts.append(lex.wait_async(n))
            if cls == 'all' and self._copy_counter is not None:
                # Where the body's copies are waited for on a counter TF
                # writes, a drain is that counter at zero: the compiler
                # places no wait in front of a read of what they wrote.
                texts += list(engines.lower(
                    engines.wait_counter(self._copy_counter, 0),
                    self._target()).lines)
            if cls == 'all' and self._tensor_copies:
                # And on the tensor copies' counter, which counts them alone.
                texts += list(engines.lower(
                    engines.wait_counter('tensorcnt', 0),
                    self._target()).lines)
            if cls == 'all' and self._reductions:
                # And on the thread's bulk groups, where boxes it added into
                # a tensor may still be read.
                texts += list(engines.lower(
                    engines.wait_counter('bulk_group', 0),
                    self._target()).lines)
            # A full drain waits on every cursor of the body as well: one
            # with nothing in flight returns at once.  The wait for a bulk
            # copy is the wait for its barrier's phase (`WAIT_PHASE`).
            if cls == 'all':
                texts += [f'tensorforge::bulk_wait({c});'
                          for c in self._bulk_cursors]
            for txt in texts:
                if txt:
                    w(txt)
            return

        if op == Op.CALL and s.attr('assign'):
            target, value = s.args
            w(f'{self.operand(target)} = {self.operand(value)};')
            return

        if op == Op.CALL and s.attr('asm') is not None:
            # The operands are rendered here rather than baked into the
            # template, which is the whole point: the constraint list names
            # values the IR knows, so what produced an operand has a real
            # use and cannot be removed underneath the asm.  (A matrix
            # instruction is no such call: it is a `MATRIX_MAC`.)
            pairs = list(zip(s.attr('constraints'), s.args))
            w(engines.asm_text(s.attr('asm'), pairs, self.operand))
            return

        if op == Op.CALL:
            callee = s.attr('callee')
            if callee is not None and callee.startswith(('thread_idx_',
                                                          'raw_thread_idx_')):
                v = s.target[0]
                self.bind(v, self._thread_idx(callee[-1],
                                              callee.startswith('raw_')))
                return
            if callee is not None and callee.startswith('extern_'):
                # Bound, not declared: the macro layer already emits the name
                # around this body, so the value is a name that exists rather
                # than a call to make.  This is the seam -- the micro IR
                # reasons about a typed, uniformity-carrying value, the macro
                # IR owns what it is called and how it comes to exist.
                v = s.target[0]
                self.bind(v, callee[len('extern_'):])
                return
            if callee is not None and _FMA_CALL.search(callee):
                # A multiply-add whose operand arrives from another lane:
                # one instruction and two flops a lane, as any `fma`.  The
                # accumulator is the result, or -- for the void form that
                # adds into a reference -- the first operand; its type says
                # how wide the arithmetic is.
                #
                # Its flops, and not its work: `lanes.search` ranks the
                # candidates by the work a lane writes out, and counted
                # there these would move the lane choice on CDNA towards
                # the full wave -- which measured slower there at times.  A
                # change to the search to be measured on its own, not one
                # to make in passing with a count.
                acc = s.target[0] if s.target else (s.args[0] if s.args
                                                    else None)
                self._record_work('fma', acc, work=False)
            args = ', '.join(self.operand(a) for a in s.args)
            if not s.target:
                # A void intrinsic: invoked for what it does to a register it
                # takes by reference, so there is nothing to declare.  The
                # operands still went through `operand()`, which is the point
                # -- the arguments are values the IR knows, not baked-in names.
                w(f'{callee}({args});')
                return
            v = s.target[0]
            self.declare(v, f'{callee}({args})', s)
            return

        if op == Op.DECLARE:
            v = s.target[0]
            # No initializer to inline, so `declare()`'s folding machinery does
            # not apply -- this is the plain declaration, byte for byte what
            # the equivalent raw text would emit.
            w(f'{self.ctype(v.type, v)} {self.name(v)}{s.attr("init", "{}")};')
            return

        if op == Op.PACK:
            # Never inlined -- see `_plan_inlining`.  `{a, b}` is an
            # *initializer*, not an expression: `x * {a, b}` is not C++, and
            # inlining a pack into its consumer would produce exactly that as
            # soon as a splatted operand meets a multiply.  It has to keep its
            # own declaration, which is also how the vendor path uses it.
            v = s.target[0]
            parts = ', '.join(self.operand(a) for a in s.args)
            self.declare(v, f'{{{parts}}}', s)
            return

        if op == Op.EXTRACT:
            v = s.target[0]
            self.declare(v, f'{self.operand(s.args[0])}[{s.attr("lane")}]', s)
            return

        if op == Op.SLICE:
            # Elements of a vector: one is the element, more are a vector
            # of them.  A lane's value under SPMD is its own, so the width is
            # the type's.
            v = s.target[0]
            vec, offset = s.args
            src = self.operand(vec)
            width = v.type.length or 1
            if width == 1:
                expr = f'{src}[{offset}]'
            else:
                parts = ', '.join(f'{src}[{offset + i}]' for i in range(width))
                expr = f'{self.ctype(v.type, v)}{{{parts}}}'
            self.declare(v, expr, s)
            return

        if op == Op.INSERT:
            # A copy, with the run assigned into it: two statements, which
            # is why it is never inlined (`_plan_inlining`).
            v = s.target[0]
            vec, part, offset = s.args
            nm = self.name(v)
            w(f'{self.ctype(v.type, v)} {nm} = {self.operand(vec)};')
            width = (part.type.length or 1) if isinstance(part, Value) else 1
            if width == 1:
                w(f'{nm}[{offset}] = '
                  f'{self.operand(part, ScalarType(v.type.base))};')
            else:
                src = self.operand(part)
                for i in range(width):
                    w(f'{nm}[{offset + i}] = {src}[{i}];')
            return

        if op == Op.ACCUM:
            target, value = s.args
            w(f'{self.operand(target)} += {self.operand(value)};')
            return

        if op == Op.FOR:
            self._emit_for(s)
            return

        if op == Op.WHILE:
            self._emit_while(s)
            return

        if op == Op.EXIT:
            with w.If(_unwrap(self.operand(s.exit_cond))):
                w('break;')
            return

        if op == Op.IF:
            self._emit_if(s)
            return

        # A pure operation with several results.  The vendor spells it as a
        # call writing through references, which is a property of the
        # signature and not of the operation -- keeping that spelling out of
        # the IR is what lets CSE hash-cons it.
        if op == Op.SPLIT:
            callee = s.attr('callee')
            if callee is None:
                raise IRError(f'{Op.SPLIT} without a callee attribute')
            for t in s.target:
                w(f'{self.ctype(t.type, t)} {self.name(t)}{{}};')
            outs = ', '.join(self.name(t) for t in s.target)
            args = ', '.join(self.operand(a) for a in s.args)
            w(f'{callee}({outs}, {args});')
            return

        if op == Op.FUNCTION:
            self._emit_function(s)
            return

        # generic pure op
        if s.target:
            v = s.target[0]
            if _counts_as_work(op, v):
                # One operation, whatever it holds: at a lead width of two the
                # value is a pair and this is one packed FMA for two elements,
                # which is the difference the count exists to show.  Its
                # *flops* are the other half of that difference, so the value
                # goes along -- the pair performs twice the arithmetic of the
                # scalar in the same single operation.
                self._record_work(op, v)
            args = [self.operand(a) for a in s.args]
            if op in _INFIX and len(args) == 2:
                expr = self._infix(op, v, args)
            elif op == 'fma' and len(args) == 3:
                expr = self._fma(v, args, fused=bool(s.attr('fused')))
            elif op == 'select' and len(args) == 3:
                # The arms in the result's type: an immediate spelled bare is
                # a `double` in C++, and `p ? x : 0.0` turns a float select
                # into two conversions.
                expr = (f'{args[0]} ? {self.operand(s.args[1], v.type)} : '
                        f'{self.operand(s.args[2], v.type)}')
            elif op == 'neg' and len(args) == 1:
                expr = f'-{args[0]}'
            elif op in _LEXIC_BINOP and len(args) == 2:
                expr = self._lexic_binop(op, v, args)
            elif op in _LEXIC_UNOP and len(args) == 1:
                expr = self._lexic_unop(op, v, args)
            else:
                # Spelling an unrecognized name as a call is a guess at what
                # the op meant, and one that C++ resolves against whichever
                # headers the translation unit happens to have pulled in.  A
                # call the IR intends is an `Op.CALL` and says so.
                raise IRError(
                    f'no spelling for op {op!r} with {len(args)} operand(s); '
                    f'a function call belongs in `IRBuilder.call`')
            self.declare(v, expr, s)
            return

        raise IRError(f'no lowering for op {op!r}')

    # -- control flow ------------------------------------------------------ #

    def _emit_yield(self, s: Stmt, yield_to: Sequence[Optional[str]]) -> None:
        """What a region hands on, each value into its variable: all of them
        as they are ahead of the first assignment.  One that reads a variable
        assigned ahead of it here goes through a name of its own."""
        w = self.writer
        moves = [(target, self.operand(val), val)
                 for target, val in zip(yield_to, s.args)
                 if target is not None]     # token: lives only in the IR
        written: Set[str] = set()
        held = {}
        for target, src, val in moves:
            if src == target:
                continue
            if not written.isdisjoint(_NAMES.findall(src)):
                held[target] = f'{target}_next'
                w(f'const {self.ctype(val.type, val)} {held[target]} = '
                  f'{src};')
            written.add(target)
        for target, src, _ in moves:
            if src != target:
                w(f'{target} = {held.get(target, src)};')

    def _emit_for(self, s: Stmt) -> None:
        w = self.writer
        lo, hi, step = s.loop_bounds
        ind = s.induction

        # iter_args and results share one C++ variable: no copy at the latch,
        # and the loop reads like an ordinary accumulator loop.
        targets: List[Optional[str]] = []
        for arg, init, res in zip(s.iter_args, s.loop_inits, s.target):
            if isinstance(arg.type, TokenType):
                # a carried token is pure bookkeeping; the hardware counter is
                # what actually crosses the back edge
                targets.append(None)
                continue
            nm = self.name(arg)
            self.bind(res, nm)
            w(self.initializer(arg, nm, self.operand(init, arg.type)))
            targets.append(nm)

        extern = s.attr('extern')
        if extern is not None:
            self.bind(ind, extern)
        i = self.name(ind)
        cmp_ = '<' if not isinstance(step, int) or step > 0 else '>'
        if step == 1:
            advance = f'++{i}'
        elif step == -1:
            advance = f'--{i}'
        else:
            advance = f'{i} += {self.operand(step)}'
        # The induction's own type: the batch loop compares its induction
        # variable against `numElements`, so it is `SIZE` and not the
        # `int32_t` that `INDEX` renders to.
        ind_ctype = self.ctype(ind.type, ind)
        head = (f'{ind_ctype} {i} = {self.operand(lo)}; '
                f'{i} {cmp_} {self.operand(hi)}; {advance}')
        # unroll goes through Writer.For, which folds the pragma into the block
        # head; a separate statement would flush the enclosing speculation and
        # defeat empty-block elision.
        constant = all(isinstance(x, int) for x in (lo, hi, step)) and step
        trips = len(range(lo, hi, step)) if constant else 1
        scale, self._work_scale = self._work_scale, self._work_scale * trips
        copies = _code_copies(s.attr('unroll'), trips if constant else None)
        rolled = bool(constant and s.attr('rolled'))
        if not constant or copies < trips:
            self._record_code_units(_LOOP_OVERHEAD, written=not rolled)
            # the counter and the test, then the branch, once per iteration
            # that is not unrolled away
            mix = getattr(self.metrics, 'record_mix', None)
            if mix is not None:
                runs = scale * trips // max(copies, 1)
                mix('int', 2 * runs, 2 * self._code_scale)
                mix('branch', runs, self._code_scale)
        code_scale, self._code_scale = self._code_scale, self._code_scale * copies
        written_scale, self._written_scale = (
            self._written_scale, self._written_scale * (trips if rolled else copies))
        try:
            with w.For(head, unroll=s.attr('unroll') or False), \
                    self._lane_anchored(s, i):
                self._emit_body(s.regions[0].body, tuple(targets))
        finally:
            self._work_scale = scale
            self._code_scale = code_scale
            self._written_scale = written_scale

    @contextlib.contextmanager
    def _lane_anchored(self, s: Stmt, induction: str):
        """The body of a batch loop that asks for it (`for_(lane_anchor=True)`,
        `Options.sycl_lane_anchor`), with the lane spelled as a value of the
        loop: the lexic's hardware spelling of `x` becomes that plus the
        induction shifted down by 63 bits -- zero for every element, whose
        index is below 2^63, but no longer invariant in the loop, so that
        IGC's first attempt computes what the lane decides in the loop and
        not ahead of it.

        At the emission, in the text: the IR and the passes that read the lane
        (`block_reads._lane_offset` and the rest) see it as before, and the
        spellings the macro layer wrote into text (`_linear_idx`, `Symbol`'s
        guards and clamps) are reached as well.  Comments are left alone."""
        if not s.attr('lane_anchor'):
            yield
            return
        lane = self._thread_idx('x', raw=True)
        anchored = f'({lane} + (size_t)({induction} >> 63))'

        def rewrite(line: str) -> str:
            code, comment = _split_line_comment(line)
            return code.replace(lane, anchored) + comment
        with self.writer.rewriting(rewrite):
            yield

    def _emit_while(self, s: Stmt) -> None:
        """`Ty i = init; while (true) { ... i = next; }`.

        The induction and its successor share one C++ variable, as a `for`'s
        iter_arg and result do: the `yield` at the bottom is the assignment
        that closes the back edge, so nothing has to be copied at the latch.
        The head carries no condition -- every exit is a statement in the body,
        emitted where the answer it tests becomes available.
        """
        ind = s.induction
        extern = s.attr('extern')
        if extern is not None:
            self.bind(ind, extern)
        name = self.name(ind)
        ind_ctype = self.ctype(ind.type, ind)
        self.writer(f'{ind_ctype} {name} = '
                    f'{self.operand(s.loop_init, ind.type)};')
        # What it computes is counted for as often as it runs at most
        # (`IRBuilder.while_`), as what stands under a condition is.  And in
        # one that each lane leaves for itself a fence that waits for the
        # others (`_pin_load`, `_keep_reread`) waits for lanes that are behind
        # the loop by then.
        scale, converged = self._work_scale, self._converged
        self._work_scale = scale * (s.attr('most') or 1)
        self._converged = converged and not s.each_lane()
        try:
            with self.writer.While('true'):
                self._emit_body(s.regions[0].body, (name,))
        finally:
            self._work_scale, self._converged = scale, converged

    def _emit_if(self, s: Stmt) -> None:
        w = self.writer
        targets: List[Optional[str]] = []
        for res in s.target:
            if isinstance(res.type, TokenType):
                targets.append(None)
                continue
            nm = self.name(res)
            w(f'{self.ctype(res.type, res)} {nm};')
            targets.append(nm)

        # A lane guard says how many lanes take each arm; anything else is
        # taken by all of them or by none, and the count stands.
        active = s.attr('lanes_active')
        share = (active[0] / active[1]
                 if active and active[1] else None)
        outer = self._lane_scale
        converged = self._converged
        diverges = share is not None or getattr(
            s.cond, 'uniformity', Uniformity.LANE) < Uniformity.MULT
        # And one that some of the trips of the loop around it pass, how many
        # of how many: what those compute counts for as often.
        scale = self._work_scale
        trips = s.attr('trips_active') or (1, 1)
        cond = _unwrap(self.operand(s.cond))
        # The element blocks' two bodies (`BatchLoop._emit_versions`): an
        # element runs one of them, so the code an element's run fetches is
        # the larger one's -- the lesser arm's units are taken back out once
        # both are written (`_one_arm_of_two`).
        exclusive = (s.attr('guard') == 'element_blocks'
                     and len(s.regions) > 1)
        marks = [self._code_mark()] if exclusive else None
        then = w.If(cond)
        with then:
            if share is not None:
                self._lane_scale = outer * share
            self._work_scale = scale * trips[0] // trips[1]
            self._converged = converged and not diverges
            try:
                self._emit_body(s.regions[0].body, tuple(targets))
            finally:
                self._lane_scale = outer
                self._work_scale = scale
                self._converged = converged
        if marks is not None:
            marks.append(self._code_mark())
        if len(s.regions) > 1:
            # An arm that writes nothing is left out by the writer, its head
            # with it (`Writer.speculate`): behind such a first arm the
            # second is no `else` of anything, and is written under the
            # condition negated.
            other = (w.If(f'!({cond})') if getattr(then, 'elided', False)
                     else w.Block('else'))
            with other:
                if share is not None:
                    self._lane_scale = outer * max(0.0, 1.0 - share)
                self._converged = converged and not diverges
                try:
                    self._emit_body(s.regions[1].body, tuple(targets))
                finally:
                    self._lane_scale = outer
                    self._converged = converged
        if marks is not None:
            marks.append(self._code_mark())
            self._one_arm_of_two(*marks)

    def _code_mark(self) -> Tuple[int, int]:
        """The code units counted so far, as laid down and as written out
        (`BuildMetrics.code_units`, `written_code_units`)."""
        m = self.metrics
        return ((getattr(m, 'code_units', None) or 0,
                 getattr(m, 'written_code_units', None) or 0)
                if m is not None else (0, 0))

    def _one_arm_of_two(self, start, middle, end) -> None:
        """Count the code of two exclusive arms, written from `start` to
        `middle` and from `middle` to `end`, as the larger one's: what an
        element's run of the body fetches, and what fission and the
        instruction cache weigh (`generator._decide_fission`) -- the two
        bodies of the element blocks would otherwise look twice the body
        they are, and the derivative was cut in two for it (pvcport J6b)."""
        record = getattr(self.metrics, 'record_code', None)
        if record is not None:
            record(-min(middle[0] - start[0], end[0] - middle[0]))
        record = getattr(self.metrics, 'record_written_code', None)
        if record is not None:
            record(-min(middle[1] - start[1], end[1] - middle[1]))


def emit(body: Tuple[Stmt, ...], writer, context: Any = None,
         metrics: Any = None, whole: bool = False
         ) -> Optional[FrozenSet[str]]:
    """Lower ``body`` into ``writer``, in whichever model the lexic asks for.

    The choice is the lexic's because the lexic is where the rest of the
    model already lives -- the kernel attributes, the broadcast spelling, the
    wave barrier.  Splitting the decision between here and there could put
    an ESIMD kernel attribute on an SPMD body.

    ``metrics`` counts what is written (`common.metrics.BuildMetrics`).
    ``whole``: the body is a scope of its own in the text, so that a name
    it declares is read in it or nowhere, and the declarations nothing
    reads are left out (`passes.unread`).  The answer is then which names
    from around it the body spells, None where nobody looked.
    """
    target = getattr(context, 'target', None)
    simd = False
    if target is not None:
        try:
            simd = bool(getattr(target, 'explicit_simd', False))
        except Exception:
            simd = False
    if simd:
        from .emit_esimd import EsimdEmitter
        EsimdEmitter(writer, context, metrics=metrics).run(body)
        return None
    outside = Emitter(writer, context, metrics).run(body, whole)
    return outside if whole else None

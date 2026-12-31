# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""A generated CUDA kernel, executed on the host.

An interpreter for the subset of CUDA the generator emits: declarations,
assignments, `if`/`else`, counted `for`, ternaries, array and pointer
indexing, short vectors (`Vec`), the `cp.async` transfer and the bulk copy,
atomic accumulation, the cross-lane reads and the fold over the lanes
(`tensorforge::reduction`), the warp's matrix instruction, `mma.sync`,
with the TF32 split around it, and what a HIP build's products take: AMD's
fused DPP multiply-adds -- `hip.h`'s calls and the blocks of them gfx9 builds
write --, the row share and the tile transposes, and the wave's matrix
instructions with the BF16 split around them.  `evaluate_wave` runs the lanes
of one multiplication together over one memory, statement by statement
(`Lockstep`), which is what a cooperatively staged operand, an atomic and a
`readlane` need; `evaluate` runs one lane on its own.

A read of a slot nothing wrote yields a pseudo-random value derived from the
slot's identity (`Slot`), so two kernels, or a kernel and a NumPy evaluation
of its descriptors, see the same inputs without anyone supplying them.

Limits, stated rather than hidden: one block runs, for one batch element.  A
barrier is a no-op -- `evaluate_wave` advances its lanes together anyway, and
`evaluate` has no other lanes, so what they would have written to shared
memory reads as seed fill there.  A construct outside the subset raises
`Abort` rather than being guessed at.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import itertools
import math
import re
import struct
import warnings
import zlib
from typing import (Any, Collection, Dict, FrozenSet, List, NamedTuple,
                    Optional, Sequence, Set, Tuple, Union)

_DECL = re.compile(
    # `alignas(N)` is a declaration specifier, not a statement of its own: a
    # register staging array carries one so that a wide access may be cast
    # onto it, and the oracle has to read past it to find the array.
    r'^(?:alignas\s*\(\s*\d+\s*\)\s+)?'
    r'(?:const\s+)?(?:__restrict__\s+)?'
    # `uint32_t` is how a kernel built with `enable_wrap_loads` holds the flag
    # words it carries across the loop (`pir/wrap.py`), and without a match
    # the whole configuration would abort ahead of the loop -- the one path
    # that most needs an oracle would have none.
    r'(?:tensorforge::Vector(?:Relaxed)?T\s*<[^>]*>|float[234]|double[234]|'
    r'u?int(?:8|16|32|64)_t|float|double|int|unsigned|size_t|bool|auto|'
    # A TF32 half (`nvidia.TF32_HALF`): held here as the float it stands
    # for, which is what `mma.sync` multiplies (`Interp._mma`).  A BF16
    # element (`cuda.h`'s `bfloat16`): its slot holds what was written, read
    # as two bytes by the engine that reads it (`_bf16`).
    r'__float128|char|tensorforge::tf32|bfloat16)'
    r'(?P<ptr>\s*\*(?:\s*const)?(?:\s*__restrict__)?)?\s+'
    r'(?P<name>\w+)\s*(?P<arr>\[\s*(?P<dim>\d+)\s*\])?\s*'
    r'(?:\{\s*\}|=\s*(?P<init>.+))?$')
_FOR = re.compile(r'^for\s*\((?:const\s+)?\w+\s+(?P<v>\w+)\s*=\s*(?P<a>.+?);'
                  r'\s*\w+\s*(?P<cmp><=?|>=?)\s*(?P<b>.+?);\s*(?P<step>.+?)\)$')
_IF = re.compile(r'^if\s*\((?P<c>.*)\)$')
_WHILE = re.compile(r'^while\s*\((?P<c>.*)\)$')
#: The launch-control queue and the per-thread cursor through it
#: (`ClusterLaunchQueue`, `ClusterLaunchCursor` in `cuda.h`).
_LAUNCH_QUEUE = re.compile(r'^__shared__\s+tensorforge::ClusterLaunchQueue\s*<[^>]*>'
                           r'\s*(?P<name>\w+)$')
_LAUNCH_CURSOR = re.compile(r'^tensorforge::ClusterLaunchCursor\s*<[^>]*>'
                            r'\s*(?P<name>\w+)$')
_LAUNCH_START = re.compile(r'^(?P<name>\w+)\.start\s*\((?P<queue>\w+)\)$')
#: A declaration whose type is a namespaced vector type.
_VEC_DECL = re.compile(r'^tensorforge::Vector(?:Relaxed)?T\s*<[^>]*>\s+\w+')
#: One that starts it at zero, `tensorforge::VectorT<float, 2> acc{}`.
_VEC_ZERO = re.compile(r'^(?P<type>tensorforge::Vector(?:Relaxed)?T\s*<[^>]*>)'
                       r'\s+\w+\s*\{\s*\}$')

#: The spellings an atomic accumulation reaches memory through.  All of them
#: are `dest[i] += value` here; what differs between them is which
#: instruction the vendor's compiler picks, which is not a question the host
#: can answer or needs to.
_ATOMIC_ADD = re.compile(
    r'^(?:atomicAdd|atomicAdd_block|__builtin_amdgcn_global_atomic_fadd_f(?:32|64)'
    r'|__hip_atomic_fetch_add)\s*\(\s*&(?P<base>\w+)\s*\[(?P<idx>.*)\]\s*,'
    r'\s*(?P<val>.*?)\s*(?:,\s*__ATOMIC_\w+\s*,\s*__HIP_MEMORY_SCOPE_\w+\s*)?\)$')

#: And the fourth, which is not a call: CUDA has no intrinsic that names the
#: global space, so `cuda_lexic.atomic_store` restates it in PTX at the
#: access (`red.global.add`) to keep the compiler off the generic decision
#: tree.  Without this the oracle sees no write at all and reports an empty
#: result rather than a wrong one -- which is how it was found.
_ATOMIC_ADD_ASM = re.compile(
    r'^asm\s+volatile\s*\(\s*"red\.global\.add\.\w+\s*\[%0\],\s*%1;"\s*'
    r'::\s*"l"\s*\(\s*__cvta_generic_to_global\s*\(\s*&\s*(?P<base>\w+)\s*'
    r'\[(?P<idx>.*?)\]\s*\)\s*\)\s*,\s*"[df]"\s*\(\s*(?P<val>.*?)\s*\)'
    r'\s*:\s*"memory"\s*\)$')
#: The one that `launch_reduction.h` has for any operation,
#: `atomicUpdate<ReductionOperation<T, Op>>(&dest[i], value)`: an instruction
#: or a loop, and one access of the lane either way.
_ATOMIC_UPDATE = re.compile(
    r'^tensorforge::atomicUpdate\s*<\s*tensorforge::ReductionOperation\s*<'
    r'[^<>]*,\s*tensorforge::Operation::(?P<op>\w+)\s*>\s*>\s*\(\s*'
    r'&(?P<base>\w+)\s*\[(?P<idx>.*)\]\s*,\s*(?P<val>.*?)\s*\)$')
#: `*(SomeVecType*)&name[expr] = value`, captured for the interpreter
_VEC_STORE = re.compile(
    r'^\*\s*\(([^()]*?)\s*\*\)\s*&\s*(\w+)\s*\[(.+?)\]\s*=\s*(.+?);?$')
#: `*(SomeVecType*)&name[expr] = value`
_VEC_ASSIGN = re.compile(r'^\*\s*\([^)]*\)\s*&\s*\w+\s*\[.*\]\s*=')

#: `__pipeline_memcpy_async(&dst[i], &src[j], N)`.  The transfer half of
#: CUDA's pipeline primitives; the commit and the wait are the other half and
#: move nothing.  With a fourth argument, `Z`, the zero-filling form: `N - Z`
#: bytes read, the last `Z` written as zeros.
_ASYNC_COPY = re.compile(
    r'^__pipeline_memcpy_async\s*\(\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,\s*(?P<bytes>\d+)\s*'
    r'(?:,\s*(?P<zfill>.+?)\s*)?\)$')

#: `tensorforge::copyAsyncFill<N>(&dst[i], &src[j], S)` (`cuda.h`): a copy
#: that fills, `S` bytes read -- an expression, zero where its condition
#: fails -- and the rest of the `N` written as zeros.
_ASYNC_FILL = re.compile(
    r'^tensorforge::copyAsyncFill\s*<\s*(?P<bytes>\d+)\s*>\s*\(\s*&\s*'
    r'(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,\s*&\s*(?P<src>\w+)\s*'
    r'\[(?P<si>[^\]]*)\]\s*,\s*(?P<read>.+)\)$')

#: AMD's LDS-DMA as `HipLexic.copy_async` writes it, `global_load_lds` from
#: `&src[i]` in global memory to `&dst[j]` in the LDS, `N` bytes a lane.
_LDS_DMA = re.compile(
    r'^__builtin_amdgcn_global_load_lds\s*\(\s*'
    r'\(\s*__attribute__\s*\(\(\s*address_space\s*\(\s*1\s*\)\s*\)\)\s*\w+'
    r'\s*\*\s*\)\s*\(\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*\)\s*,\s*'
    r'\(\s*__attribute__\s*\(\(\s*address_space\s*\(\s*3\s*\)\s*\)\)\s*\w+'
    r'\s*\*\s*\)\s*\(\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*\)\s*,\s*'
    r'(?P<bytes>\d+)\s*,\s*0\s*,\s*0\s*\)$')

#: gfx1250's copy into the LDS as `HipLexic.copy_async` writes it,
#: `global_load_async_to_lds_bN` from `&src[i]` in global memory to `&dst[j]`
#: in the LDS -- each lane to its own address -- `N` bits a lane.
_ASYNC_LDS = re.compile(
    r'^__builtin_amdgcn_global_load_async_to_lds_b(?P<bits>\d+)\s*\(\s*'
    r'\(\s*__attribute__\s*\(\(\s*address_space\s*\(\s*1\s*\)\s*\)\)'
    r'\s*[\w:<>, ]+?\s*\*\s*\)\s*\(\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]'
    r'\s*\)\s*,\s*'
    r'\(\s*__attribute__\s*\(\(\s*address_space\s*\(\s*3\s*\)\s*\)\)'
    r'\s*[\w:<>, ]+?\s*\*\s*\)\s*\(\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]'
    r'\s*\)\s*,\s*0\s*,\s*0\s*\)$')

#: gfx1250's tensor copy as `HipLexic` writes it: the descriptor of a tile of
#: `rows` rows of `cols` elements of `T` from `&src[i]` in global memory, its
#: rows `pitch` apart, to `&dst[j]` in the LDS, row after row; and the copy
#: through one, which one wave issues.
_TENSOR_DESC = re.compile(
    r'^(?:const\s+)?tensorforge::TensorDescriptor\s+(?P<name>\w+)\s*=\s*'
    r'tensorforge::tensorDescriptor\s*<\s*(?P<type>[\w:]+)\s*>\s*\(\s*'
    r'&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,\s*'
    r'&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,\s*'
    r'(?P<rows>[^,]+),\s*(?P<cols>[^,]+),\s*(?P<pitch>[^,()]+)\)$')
_TENSOR_LOAD = re.compile(
    r'^tensorforge::tensorLoad\s*\(\s*(?P<desc>\w+)\s*\)$')

#: Bytes of the elements a tensor descriptor names.
_TENSOR_ELEMENT = {'float': 4, 'double': 8, 'int': 4, 'unsigned': 4,
                   'int32_t': 4, 'uint32_t': 4, 'int64_t': 8, 'uint64_t': 8}


class _TensorTile(NamedTuple):
    """A tensor descriptor: the tile it moves, `rows` rows of `cols`
    elements of `width` bytes, from `src` with its rows `pitch` apart, to
    `dst` row after row."""
    dst: Any
    src: Any
    rows: int
    cols: int
    pitch: int
    width: int


#: The buffer engine's helpers (`hip.h`, `pir.buffers`): a resource over
#: `bytes` bytes from `base`; a write or an atomic add through one, `N`
#: elements of `T` at an element index with an optional guard last (a read is
#: an expression, `BUFLOAD`); and the LDS-DMA through one, its LDS form.
_BUFFER_RESOURCE = re.compile(
    r'^(?:const\s+)?tensorforge::BufferResource\s+(?P<name>\w+)\s*=\s*'
    r'tensorforge::bufferResource\s*\(\s*(?P<base>.+?)\s*,'
    r'\s*(?P<bytes>[^,()]+)\)$')
_BUFFER_STORE = re.compile(
    r'^tensorforge::buffer(?P<op>Store|Add)\s*<\s*(?P<type>[\w:]+)\s*'
    r'(?:,\s*(?P<n>\d+)\s*(?:,\s*(?:true|false)\s*)?)?>'
    r'\s*\((?P<args>.*)\)$')
_BUFFER_LDS = re.compile(
    r'^tensorforge::bufferLoadLds\s*<\s*(?P<type>[\w:]+)\s*>\s*\(\s*'
    r'(?P<rsrc>\w+)\s*,\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*(?P<index>.+)\)$')

#: Bytes of the elements the buffer helpers name.
_BUFFER_ELEMENT = {'float': 4, 'double': 8, 'int': 4, 'unsigned': 4,
                   'int32_t': 4, 'uint32_t': 4, 'int64_t': 8, 'uint64_t': 8,
                   'size_t': 8, 'std::int32_t': 4, 'std::uint32_t': 4,
                   'std::int64_t': 8, 'std::uint64_t': 8, 'std::size_t': 8}


class _Resource(NamedTuple):
    """A buffer resource: `nbytes` bytes from `base`.  An element past them
    reads zero and is neither written nor added to -- what a guard makes of
    an access, its offset moved 2^31 past them.  Every element of a wide
    access for itself: the engine checks each 32-bit word (AMD's ISA guides,
    "Range Checking": CDNA 2 to 4 9.1.5.1, CDNA 5 9.4.1)."""
    base: Any
    nbytes: int

    def inside(self, index: int, size: int, keep=True) -> bool:
        return bool(keep) and index >= 0 and (index + 1) * size <= self.nbytes

#: A bulk copy's cursor, armed by the thread the condition names
#: (`tensorforge::bulk_arm`); the copy through it, which that thread issues for
#: the whole multiplication; and the wait on it, after which the bytes are
#: visible to the thread that waited.
_BULK_ARM = re.compile(
    r'^tensorforge::BulkCursor\s+(?P<name>\w+)\s*=\s*tensorforge::bulk_arm'
    r'\s*\(\s*(?P<bar>\w+)\s*,\s*(?P<leader>.+)\)$')
_BULK_COPY = re.compile(
    r'^tensorforge::bulk_copy\s*\(\s*(?P<cursor>\w+)\s*,'
    r'\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,\s*(?P<bytes>\d+)\s*\)$')
_BULK_WAIT = re.compile(r'^tensorforge::bulk_wait\s*\(\s*(?P<cursor>\w+)\s*\)$')

#: A ring of mbarriers (`cuda.h`, `IRBuilder.mbarrier_ring`): a barrier set up
#: for a count of arrivals a phase, a wait for the parity of a phase, an
#: arrival -- announcing bytes, or not -- and the copies that complete bytes
#: on one without arriving.  The barrier is `&ring[i]`.  AMD's ring of LDS
#: counters (`hip.h`, `ldsRingInit`, `ldsRingWait`, `ldsRingArrive`) is the
#: same protocol without the bytes, and the same model.
_MB = r'&\s*(?P<bar>\w+)\s*\[(?P<bi>[^\]]*)\]'
_MB_INIT = re.compile(
    rf'^tensorforge::(?:mbarrier|ldsRing)Init\s*\(\s*{_MB}\s*,'
    r'(?P<count>.+)\)$')
#: A wait's forms all wait alike here (`engines.RING_WAIT_FORMS`): with a
#: suspend-time hint (`mbarrierWaitSuspend`) and by test_wait
#: (`mbarrierWaitTest`).
_MB_WAIT = re.compile(
    rf'^tensorforge::(?:mbarrier|ldsRing)Wait(?:Suspend|Test)?\s*\(\s*{_MB}'
    r'\s*,(?P<parity>.+)\)$')
_MB_ARRIVE = re.compile(
    rf'^tensorforge::(?:mbarrier|ldsRing)Arrive\s*\(\s*{_MB}\s*,'
    r'(?P<issue>.+)\)$')
_MB_EXPECT = re.compile(
    rf'^tensorforge::mbarrierExpect\s*\(\s*{_MB}\s*,\s*(?P<bytes>\d+)u?\s*,'
    r'(?P<issue>.+)\)$')
_BULK_ON = re.compile(
    rf'^tensorforge::bulkCopyOn\s*\(\s*{_MB}\s*,'
    r'\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,\s*(?P<bytes>\d+)\s*,'
    r'(?P<issue>.+)\)$')
_TMA_ON = re.compile(
    rf'^tensorforge::tmaLoadOn\s*\(\s*{_MB}\s*,'
    r'\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<map>\w+)\s*,\s*(?P<issue>[^,]+),(?P<coords>.+)\)$')

#: `tensorforge::tileClaim(response, ring, issue)` (`cuda.h`): the high-order
#: tile's claim of a tile by cluster launch control, on the full barrier of
#: the 1-slot ring `ring` (`Interp._tile_claim`).
_TILE_CLAIM = re.compile(
    r'^tensorforge::tileClaim\s*\(\s*(?P<resp>\w+)\s*,\s*(?P<ring>\w+)\s*,'
    r'(?P<issue>.+)\)$')

#: `tensorforge::splitFloatTF32(upper, lower, value)` (`cuda.h`): the two
#: TF32 halves a 3xTF32 product multiplies, written through references.
_SPLIT_TF32 = re.compile(
    r'^tensorforge::splitFloatTF32\s*\(\s*(?P<upper>\w+)\s*,\s*(?P<lower>\w+)'
    r'\s*,\s*(?P<value>.+)\)$')

#: `tensorforge::splitFloatBF16x3(hi, mid, lo, first, second)` (`cuda.h`):
#: the three BF16 terms of two neighboring steps of K, each a 32-bit word
#: of two -- `first`'s low -- written through references.
_SPLIT_BF16 = re.compile(
    r'^tensorforge::splitFloatBF16x3\s*\(\s*(?P<hi>\w+)\s*,\s*(?P<mid>\w+)'
    r'\s*,\s*(?P<lo>\w+)\s*,(?P<values>.+)\)$')

#: `tensorforge::splitFloatx{4,8,16}BF16(t0, t1, t2, v0, ...)` (`hip.h`): the
#: three BF16 terms of as many values, a vector each, written through
#: references.
_SPLIT_BF16_VECTORS = re.compile(
    r'^tensorforge::splitFloatx(?P<count>4|8|16)BF16\s*\((?P<args>.+)\)$')

#: `tensorforge::ldmatrixX{n}(r0, ..., base, index)` (`cuda.h`): `n` (1, 2
#: or 4) 8x8 matrices of a warp's rows in shared memory, written through
#: references; `tensorforge::stmatrixX{n}(base, index, r0, ...)`, the
#: registers into the rows (`engines.matrix_load`, `matrix_store`).
_LDMATRIX = re.compile(
    r'^tensorforge::ldmatrixX(?P<count>[124])\s*\((?P<args>.+)\)$')
_STMATRIX = re.compile(
    r'^tensorforge::stmatrixX(?P<count>[124])\s*\((?P<args>.+)\)$')

#: The name of `mma.sync` as NVIDIA's path issues it (`MMAInstr`): the
#: shape, and the types of D, A, B and C.
_MMA_NAME = re.compile(
    r'^mma\.sync\.aligned\.m(?P<m>\d+)n(?P<n>\d+)k(?P<k>\d+)\.row\.col'
    r'\.(?P<d>\w+)\.(?P<a>\w+)\.(?P<b>\w+)\.(?P<c>\w+)\s')


class _Mma(NamedTuple):
    """One `mma.sync` statement: the shape, A's type, and the operand
    expressions of its four register groups, in the template's order."""
    m: int
    n: int
    k: int
    atype: str
    d: Tuple[str, ...]
    a: Tuple[str, ...]
    b: Tuple[str, ...]
    c: Tuple[str, ...]


def _top_level(text: str, sep: str) -> List[str]:
    """`text` split at every `sep` outside parentheses and string literals."""
    out, depth, quoted, start = [], 0, False, 0
    for i, ch in enumerate(text):
        if ch == '"':
            quoted = not quoted
        elif not quoted and ch == '(':
            depth += 1
        elif not quoted and ch == ')':
            depth -= 1
        elif not quoted and depth == 0 and ch == sep:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


@functools.lru_cache(maxsize=None)
def _mma_statement(stmt: str) -> Optional[_Mma]:
    """`stmt` as an `mma.sync`, or None where it is something else.

    The inline-asm form `MMAInstr.asmcall` writes: a template of adjacent
    string literals naming the instruction and four groups of `%i`
    placeholders -- D, A, B, C -- then the outputs and the inputs, each a
    constraint and an expression.  A read-write operand (`"+f"`) stands for
    D and C at once, which is how the accumulator is passed.
    """
    head = re.match(r'^asm\s*(?:volatile\s*)?\(', stmt)
    if head is None or 'mma.sync' not in stmt or not stmt.endswith(')'):
        return None
    parts = _top_level(stmt[head.end():-1], ':')
    if len(parts) != 3:
        raise Abort(f'mma.sync without outputs and inputs: {stmt!r}')
    template = ''.join(re.findall(r'"([^"]*)"', parts[0]))
    name = _MMA_NAME.match(template)
    groups = re.findall(r'\{([^}]*)\}', template)
    if name is None or len(groups) != 4:
        raise Abort(f'mma.sync of a form not modeled: {template!r}')
    operands = []
    for text in parts[1:]:
        for operand in _top_level(text, ','):
            if not operand.strip():
                continue
            om = re.match(r'^\s*"(?P<con>[^"]*)"\s*\((?P<expr>.*)\)\s*$',
                          operand, re.S)
            if om is None:
                raise Abort(f'mma.sync operand {operand!r}')
            operands.append(om.group('expr').strip())

    def group(text):
        return tuple(operands[int(p)] for p in
                     re.findall(r'%(\d+)', text))
    return _Mma(int(name.group('m')), int(name.group('n')),
                int(name.group('k')), name.group('a'),
                *(group(g) for g in groups))


def _to_float32(value: float) -> float:
    """`value` rounded to the nearest float."""
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return float('inf') if value > 0 else float('-inf')


def _tf32(value: float) -> float:
    """`value` as the TF32 operand of an `mma.sync` reads it: the upper 19
    bits of the float -- sign, exponent and ten mantissa bits.  An operand
    is a register, and the instruction ignores what the conversion that
    filled it did not clear; the lower half of a split is the raw remainder
    (`splitFloatTF32`), so it loses its last thirteen bits here, as it does
    on the device."""
    bits = struct.unpack('<I', struct.pack('<f', _to_float32(value)))[0]
    return struct.unpack('<f', struct.pack('<I', bits & 0xffffe000))[0]


def _round_tf32(value: float) -> float:
    """`cvt.rna.tf32.f32`: `value` rounded to ten mantissa bits, half away
    from zero.  The device rounds half to even from sm_90 on
    (`splitFloatTF32`); either is a decomposition, and what is checked here
    is that the lower half carries what the upper one dropped."""
    bits = struct.unpack('<I', struct.pack('<f', _to_float32(value)))[0]
    if (bits >> 23) & 0xff == 0xff:
        return value
    bits = (bits + 0x1000) & 0xffffe000
    return struct.unpack('<f', struct.pack('<I', bits & 0xffffffff))[0]


def _word(value) -> int:
    """The 32 bits a slot or a register holds: an integer as it is, a float
    as its bit pattern -- what an engine that reads the slot as raw bits
    sees, two BF16 in a word say."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value & 0xFFFFFFFF
    return struct.unpack('<I', struct.pack('<f', _to_float32(value)))[0]


def _bf16_bits(bits: int) -> float:
    """The BF16 number of the 16-bit pattern `bits`."""
    return struct.unpack('<f', struct.pack('<I', (bits & 0xFFFF) << 16))[0]


def _bf16(value) -> float:
    """A two-byte element of a BF16 operand as the engine reads it: a 16-bit
    pattern where the slot holds an integer, the upper sixteen bits of the
    float where it holds one -- a float written there is read as the
    instruction reads a TF32 register (`_tf32`), its low bits ignored."""
    if isinstance(value, int) and not isinstance(value, bool):
        return _bf16_bits(value)
    return _bf16_bits(_word(value) >> 16)


def _bf16_half(value, half: int) -> float:
    """BF16 number `half` -- 0 the low half, the lower K -- of the 32-bit
    word `value` holds: what a column of tensor memory holds of A over
    BF16, two steps of K."""
    return _bf16_bits(_word(value) >> (16 * half))


def _bf16_rne(value: float) -> int:
    """`value` rounded to BF16, to nearest even, as its 16 bits
    (`cvt.rn.bf16x2.f32`, `prepare.split_bf16`): an infinity stays one and
    a NaN a NaN, quieted (`packBF16x2`'s integer rounding; the instruction's
    NaN may be another)."""
    bits = _word(value)
    if (bits >> 23) & 0xFF == 0xFF:
        return (bits >> 16) | (0x40 if bits & 0x7FFFFF else 0)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _pack_bf16(count: int, *quads: Sequence[float]) -> 'Vec':
    """`tensorforge::packBF16x<count>`: the upper halves of the floats in
    `quads`, in their order."""
    out = Vec(_bf16(v) for quad in quads for v in quad)
    if len(out) != count:
        raise Abort(f'packBF16x{count} of {len(out)} terms')
    return out


def _split_bf16x3(value: float) -> Tuple[int, int, int]:
    """The three BF16 terms of `value`, each to nearest even and the
    remainder carried in F32 (`splitFloatBF16x3`, `forms.BF16_TRIPLE`), as
    16-bit patterns."""
    x = _to_float32(value)
    out = []
    for _ in range(3):
        h = _bf16_rne(x)
        out.append(h)
        x = _to_float32(x - _bf16_bits(h))
    return tuple(out)


#: The accumulation model of an engine's products on the oracle
#: (`reference.accumulation.mma`): `'tz2'` computes D as NVIDIA's engines
#: add it up, an instruction at a time.  An engine not named here -- every
#: one, unless a test asks -- sums its products in double, exactly enough
#: for the products' layouts, which is what the oracle checks.
ACCUMULATION: Dict[str, str] = {}


def _accumulate(engine: str, current: Optional[Sequence[float]],
                a: Sequence[Sequence[float]], b: Sequence[Sequence[float]],
                rows: Sequence[int], columns: Sequence[int]) -> List[float]:
    """D of one instruction, an element of it for each of `rows` and
    `columns`: the products of that row of `a` and that row of `b`, K of them
    in double, summed in their order, plus what D holds (`current`, None
    where the instruction writes D fresh) -- or, for an engine
    `ACCUMULATION` names, as its model adds them, the accumulator first."""
    import numpy as np
    start = np.zeros(len(rows)) if current is None else np.asarray(
        current, dtype=np.float64)
    a, b = (np.asarray(x, dtype=np.float64) for x in (a, b))
    # An infinity times a zero is a NaN here as on the device.
    with np.errstate(all='ignore'):
        products = a[np.asarray(rows)] * b[np.asarray(columns)]
        model = ACCUMULATION.get(engine)
        if model is None:
            total = np.zeros(len(products))
            for step in products.T:
                total += step
            return (total + start).tolist()
        from tensorforge.reference import accumulation
        return np.asarray(accumulation.mma(start, products, model, a.shape[1]),
                          dtype=np.float64).tolist()


#: `uint64_t d = tensorforge::matrixDescriptor(&buf[i], 0x...ull);` (`cuda.h`):
#: a shared-memory matrix descriptor, the operand's address and the bits of
#: every other field (`engines.matrix_descriptor_bits`).
_MATRIX_DESC = re.compile(
    r'^(?:const\s+)?(?:std::)?uint64_t\s+(?P<name>\w+)\s*=\s*'
    r'tensorforge::matrixDescriptor\s*\(\s*&\s*(?P<buf>\w+)\s*\[(?P<idx>.*)\]'
    r'\s*,\s*(?P<layout>0x[0-9a-fA-F]+)ull\s*\)$')
_WGMMA_FENCE = re.compile(r'^tensorforge::wgmmaFence\s*\(\s*\)$')
_WGMMA_COMMIT = re.compile(r'^tensorforge::wgmmaCommit\s*\(\s*\)$')
_WGMMA_WAIT = re.compile(
    r'^tensorforge::wgmmaWait\s*<\s*(?P<pending>\d+)\s*>\s*\(\s*\)$')
_PROXY_FENCE = re.compile(r'^tensorforge::fenceProxyAsync\s*\(\s*\)$')
#: An operand fence (`engines.operand_fence`): an empty volatile asm that
#: only tells the compiler what it may not move, nothing to execute.
_OPERAND_FENCE = re.compile(r'^asm\s+volatile\s*\(\s*""\s*:')
#: The instruction of a `wgmma.mma_async`: the shape, the types of D, A, B.
_WGMMA_NAME = re.compile(
    r'wgmma\.mma_async\.sync\.aligned\.m(?P<m>\d+)n(?P<n>\d+)k(?P<k>\d+)'
    r'\.(?P<d>\w+)\.(?P<a>\w+)\.(?P<b>\w+)\s+(?P<ops>[^;]*);')


class _MatrixDesc(NamedTuple):
    """A shared-memory matrix descriptor as a lane holds it: where its
    operand starts, and the bits of its other fields -- and the bytes a
    slot of its buffer stands for, as the buffer's variable was declared
    (`Interp.widths`; 0 where it says none): a BF16 operand in a buffer of
    four-byte words holds two terms a slot (`_descriptor_operand`)."""
    start: 'Ptr'
    layout: int
    unit: int = 0


class _Wgmma(NamedTuple):
    """One `wgmma.mma_async` statement: the shape, A's type, the operand
    expressions of D, of A (one descriptor, or registers), of B's
    descriptor, and `scale-d` -- the literal, or the expression of the
    register the predicate is set from."""
    m: int
    n: int
    k: int
    atype: str
    d: Tuple[str, ...]
    a: Tuple[str, ...]
    a_desc: bool
    b: str
    scale: str


class _InFlight:
    """What a register holds while a wgmma that writes it is in flight:
    nothing a thread may read.  The product's value lands in it at the wait
    that retires its group (`Interp._wgmma_wait`); before that the PTX ISA
    leaves an access undefined ("wgmma.mma_async": accessing the
    accumulator registers ... without first performing a wgmma.wait_group
    ... is undefined behavior), and every use of this raises."""

    __slots__ = ('name',)

    def __init__(self, name: str):
        self.name = name

    def _refuse(self, *args):
        raise Abort(f'{self.name} read while a wgmma has it in flight, ahead '
                    f'of the wait that retires it')

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __neg__ = __pos__ = __abs__ = _refuse
    __float__ = __int__ = __index__ = __bool__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = _refuse

    def __repr__(self):
        return f'<{self.name} in flight>'


@functools.lru_cache(maxsize=None)
def _wgmma_statement(stmt: str) -> Optional[_Wgmma]:
    """`stmt` as a `wgmma.mma_async`, or None where it is something else.

    The inline-asm form `engines._lower_wgmma` writes: a template naming
    the instruction with D's registers in braces, then A -- one placeholder
    for a descriptor, braces for registers --, B's descriptor, and
    `scale-d`, the literal or the predicate a `setp` ahead of it sets from
    an operand; then the outputs and the inputs, each a constraint and an
    expression.  The immediate scales of A and B are 1: TF32 is not negated."""
    head = re.match(r'^asm\s*(?:volatile\s*)?\(', stmt)
    if head is None or 'wgmma.mma_async' not in stmt or not stmt.endswith(')'):
        return None
    parts = _top_level(stmt[head.end():-1], ':')
    if len(parts) not in (3, 4):
        raise Abort(f'wgmma without outputs and inputs: {stmt!r}')
    template = ''.join(re.findall(r'"([^"]*)"', parts[0])).replace('\\n', '\n')
    name = _WGMMA_NAME.search(template)
    if name is None:
        raise Abort(f'wgmma of a form not modeled: {template!r}')
    operands = []
    for text in parts[1:3]:
        for operand in _top_level(text, ','):
            if not operand.strip():
                continue
            om = re.match(r'^\s*"(?P<con>[^"]*)"\s*\((?P<expr>.*)\)\s*$',
                          operand, re.S)
            if om is None:
                raise Abort(f'wgmma operand {operand!r}')
            operands.append(om.group('expr').strip())
    fields = [f.strip() for f in _top_level(
        re.sub(r'\{([^}]*)\}', lambda mo: '{' + mo.group(1).replace(',', ' ')
               + '}', name.group('ops')), ',')]
    # BF16 states the transposes of its operands, which TF32 has none of:
    # both K-major, 0, modeled.
    trans = ['0', '0'] if name.group('a') == 'bf16' else []
    if len(fields) != 6 + len(trans) or fields[4:] != ['1', '1'] + trans:
        raise Abort(f'wgmma operands not modeled: {name.group("ops")!r}')

    def group(text):
        return tuple(operands[int(p)] for p in re.findall(r'%(\d+)', text))
    scale = fields[3]
    if scale == 'p':
        setp = re.search(r'setp\.ne\.b32\s+p\s*,\s*%(\d+)\s*,\s*0\s*;',
                         template)
        if setp is None:
            raise Abort(f'wgmma predicate set by nothing modeled: {template!r}')
        scale = operands[int(setp.group(1))]
    elif scale not in ('0', '1'):
        raise Abort(f'wgmma scale-d {scale!r}')
    a_desc = not fields[1].startswith('{')
    a = group(fields[1])
    b = group(fields[2])
    if len(b) != 1:
        raise Abort(f'wgmma B of {len(b)} operands: {stmt!r}')
    return _Wgmma(int(name.group('m')), int(name.group('n')),
                  int(name.group('k')), name.group('a'), group(fields[0]),
                  a, a_desc, b[0], scale)


#: The swizzle a wgmma descriptor's two top bits state, in bytes (PTX ISA,
#: wgmma's "Matrix Descriptor Format": 0 none, 1 128-byte, 2 64-byte,
#: 3 32-byte).
_WGMMA_SWIZZLE = {0: 0, 1: 128, 2: 64, 3: 32}

#: The swizzle tcgen05's descriptor states in its three top bits (PTX ISA,
#: "tcgen05 Shared Memory Descriptor": 0 none, 2 128-byte, 4 64-byte, 6
#: 32-byte); 1, the 128-byte one with 32-byte atoms, is not modeled.
_TC_SWIZZLE = {0: 0, 2: 128, 4: 64, 6: 32}

#: A warpgroup's registers from here on (`engines.register_budget`).
_REGISTER_BUDGET = re.compile(
    r'^asm\s+volatile\s*\(\s*"setmaxnreg\.(?:inc|dec)\.sync\.aligned\.u32 '
    r'\d+;"\s*:::\s*"memory"\s*\)$')

#: Tensor memory (`MemSpace.TMEM`): `uint32_t t = tensorforge::tmemAlloc<C>
#: (&slot[0]);`, the free, the waits and the fences of the engine (`cuda.h`).
_TMEM_ALLOC = re.compile(
    r'^(?:const\s+)?uint32_t\s+(?P<name>\w+)\s*=\s*tensorforge::tmemAlloc\s*<'
    r'\s*(?P<cols>\d+)\s*>\s*\(\s*&\s*(?P<slot>\w+)\s*\[\s*0\s*\]\s*\)$')
_TMEM_DEALLOC = re.compile(
    r'^tensorforge::tmemDealloc\s*<\s*(?P<cols>\d+)\s*>\s*\((?P<tmem>.+)\)$')
_TC_QUIET = re.compile(r'^tensorforge::(?:tmemWaitLd|tmemWaitSt|'
                       r'tcgen05FenceBefore|tcgen05FenceAfter)\s*\(\s*\)$')
_TC_COMMIT = re.compile(
    r'^tensorforge::tcgen05Commit\s*\(\s*(?P<cursor>\w+)\s*,(?P<issue>.+)\)$')
#: `tensorforge::tcgen05CommitOn(&ring[i], issue)` (`cuda.h`): the products
#: committed onto a ring's slot, its empty side (`mbarrier_ring`).
_TC_COMMIT_ON = re.compile(
    r'^tensorforge::tcgen05CommitOn\s*\(\s*&\s*(?P<bar>\w+)\s*'
    r'\[(?P<bi>[^\]]*)\]\s*,(?P<issue>.+)\)$')
#: The product and the loads and stores of tensor memory, as the engines'
#: lowerings write them inside their asm.
_TC_MMA = re.compile(
    r'@e\s+tcgen05\.mma\.cta_group::1\.kind::(?P<kind>tf32|f16)\s+'
    r'\[%(?P<d>\d+)\]\s*,\s*'
    r'(?P<a>\[%\d+\]|%\d+)\s*,\s*%(?P<b>\d+)\s*,\s*%(?P<i>\d+)\s*,\s*'
    r'(?P<en>[01p])\s*;')
_TMEM_LDST = re.compile(
    r'tcgen05\.(?P<op>ld|st)\.sync\.aligned\.32x32b\.x(?P<n>\d+)\.b32\s+'
    r'(?P<ops>[^;]*);')

#: Columns of a lane of tensor memory, which addresses it here as
#: `lane * TMEM_ROW + column`.
_TMEM_ROW = 512


def _asm_operands(stmt: str):
    """An inline asm statement's template, with its escapes as the
    assembler reads them, and the expressions of its outputs and of its
    inputs; None where `stmt` is no asm."""
    head = re.match(r'^asm\s*(?:volatile\s*)?\(', stmt)
    if head is None or not stmt.endswith(')'):
        return None
    parts = _top_level(stmt[head.end():-1], ':')
    if len(parts) not in (3, 4):
        raise Abort(f'asm without outputs and inputs: {stmt!r}')
    template = ''.join(re.findall(r'"([^"]*)"', parts[0])).replace('\\n', '\n')
    lists = []
    for text in parts[1:3]:
        exprs = []
        for operand in _top_level(text, ','):
            if not operand.strip():
                continue
            om = re.match(r'^\s*"(?P<con>[^"]*)"\s*\((?P<expr>.*)\)\s*$',
                          operand, re.S)
            if om is None:
                raise Abort(f'asm operand {operand!r}')
            exprs.append(om.group('expr').strip())
        lists.append(tuple(exprs))
    return template, lists[0], lists[1]


#: AMD's fused DPP multiply-add as `hip.h` calls it,
#: `tensorforge::fmacdpp{4,8,16}<n>(c, a, b)`, or `fmadpp16`, the same sum in
#: another instruction.
_DPP_CALL = re.compile(r'^tensorforge::fmac?dpp(?P<step>4|8|16)\s*<\s*'
                       r'(?P<row>\d+)\s*>\s*\((?P<args>.*)\)$', re.S)
#: One instruction of a block of them, as `primitives.amd.dpp_block.render`
#: writes it: the row broadcast or the quad's, every row, bank and lane
#: written.
_DPP_LINE = re.compile(
    r'^v_fmac_f(?:32|64)_dpp\s+%(?P<c>\d+)\s*,\s*%(?P<a>\d+)\s*,\s*'
    r'%(?P<b>\d+)\s+(?:row_newbcast:(?P<row>\d+)|quad_perm:\[(?P<quad>\d),'
    r'(?P=quad),(?P=quad),(?P=quad)\])\s+row_mask:0xf\s+bank_mask:0xf\s+'
    r'bound_ctrl:1$')
#: A wait a block keeps in front of an instruction, or behind itself.
_DPP_WAIT = re.compile(r'^s_nop\s+\d+$')


class _DppRun(NamedTuple):
    """Fused DPP multiply-adds, in order: `(c, a, b, step, row)` each, `c`
    plus `a` -- as lane `row` of the caller's run of `step` lanes holds it --
    times `b`, into `c`; the operands as expressions.  `writes`: the
    registers the run writes."""
    steps: Tuple[Tuple[str, str, str, int, int], ...]
    writes: Tuple[str, ...]


@functools.lru_cache(maxsize=None)
def _dpp_statement(stmt: str) -> Optional[_DppRun]:
    """`stmt` as AMD's fused DPP multiply-adds, or None where it is something
    else: a call of `hip.h`'s, or a block of inline assembly that writes
    several (`primitives.amd.dpp_block`), the accumulators read-write
    outputs and the other operands inputs.  A block with a line this does
    not model aborts."""
    call = _DPP_CALL.match(stmt)
    if call is not None:
        args = [a.strip() for a in _top_level(call.group('args'), ',')]
        step, row = int(call.group('step')), int(call.group('row'))
        if len(args) != 3 or not 0 <= row < step:
            raise Abort(f'fmacdpp{step} of a form not modeled: {stmt!r}')
        return _DppRun(((args[0], args[1], args[2], step, row),),
                       (args[0],))
    if not re.match(r'^asm\b', stmt) or '_dpp ' not in stmt:
        return None
    parsed = _asm_operands(stmt)
    if parsed is None:
        return None
    template, outs, ins = parsed
    operands = outs + ins
    steps = []
    for line in template.split('\n'):
        line = line.replace('\\t', '').strip()
        if not line or _DPP_WAIT.match(line):
            continue
        dm = _DPP_LINE.match(line)
        if dm is None:
            raise Abort(f'a DPP block of a form not modeled: {line!r}')
        c, a, b = (int(dm.group(x)) for x in 'cab')
        if max(c, a, b) >= len(operands) or c >= len(outs):
            raise Abort(f'a DPP block writes no output of its own: {stmt!r}')
        step, row = ((16, int(dm.group('row'))) if dm.group('row') is not None
                     else (4, int(dm.group('quad'))))
        if not 0 <= row < step:
            raise Abort(f'a DPP block reads lane {row} of {step}: {stmt!r}')
        steps.append((operands[c], operands[a], operands[b], step, row))
    if not steps:
        raise Abort(f'a DPP block without a product: {stmt!r}')
    return _DppRun(tuple(steps), tuple(outs))


class _Tile(NamedTuple):
    """A lane exchange of `hip.h` that hands a tile of registers back:
    `outs` written from `ins` read -- the same ones where it works in place
    -- and what lane `l` gets as output `r`, `source(r, l)`: which input, and
    the lane whose copy of it.  `wave`: the lanes of the wave it is made for,
    where it is made for one."""
    outs: int
    ins: int
    source: Any
    wave: int = 0


def _transposed4(r: int, l: int) -> Tuple[int, int]:
    return l % 4, (l & ~3) + r


def _stacked_columns(run: int) -> _Tile:
    """`stackColumns<run, ...>`: a column of a per-element operand a
    register, eight of them, two elements of sixteen lanes a wave.  Lane `l`
    of the wave -- half `q`, and in it by its low bits element `e` and column
    `j` -- gets in output `r` the step ``2 run (r / run) + run q + r % run``
    of that element's column."""
    def source(r, l):
        q, e, j = l % 32 // 16, l % 16 // 8, l % 8
        step = 2 * run * (r // run) + run * q + r % run
        return j, (l & ~31) + 16 * e + step
    return _Tile(8, 8, source, 32)


#: The tile exchanges by name, and by their first parameter where they have
#: one: a transpose between registers and lanes each, four or sixteen lanes a
#: tile, or the row share of a tile's lanes that turns runs of four or eight
#: registers.  Stated here as the maps they are for, not composed of the
#: shuffles the header writes them with, so that a kernel run here is checked
#: against the map its emitter means; `test_amd_oracle.py` compares each with
#: the header's own code.
_TILES = {
    'transpose4x4b32': _Tile(4, 4, _transposed4),
    'transpose4x4b32Fused': _Tile(4, 4, _transposed4),
    'transpose16x16b32': _Tile(16, 0, lambda r, l: (l % 16, (l & ~15) + r)),
    'transpose16x4': _Tile(4, 4, lambda r, l: (
        l % 16 // 4, (l & ~15) + 4 * r + l % 4)),
    'transpose16x2': _Tile(2, 2, lambda r, l: (
        l % 16 // 8, (l & ~15) + 8 * r + l % 8)),
    'stackColumns<2>': _stacked_columns(2),
    'stackColumns<4>': _stacked_columns(4),
}

#: The flag behind the parameter says how the header writes the exchange.
_TILE_CALL = re.compile(r'^tensorforge::(?P<name>transpose\w+|stackColumns)\s*'
                        r'(?:<\s*(?P<run>\d+)\s*,\s*(?:true|false)\s*>\s*)?\('
                        r'(?P<args>.*)\)$', re.S)


@functools.lru_cache(maxsize=None)
def _tile_statement(stmt: str):
    """`stmt` as a tile exchange of `hip.h`: the exchange, the registers it
    writes and the expressions it reads, or None where it is something
    else."""
    call = _TILE_CALL.match(stmt)
    if call is None:
        return None
    name, run = call.group('name', 'run')
    tile = _TILES.get(name if run is None else f'{name}<{run}>')
    args = [a.strip() for a in _top_level(call.group('args'), ',')]
    if tile is None or len(args) != tile.outs + tile.ins:
        raise Abort(f'a tile exchange of a form not modeled: {stmt!r}')
    outs = tuple(args[:tile.outs])
    return tile, outs, tuple(args[tile.outs:]) or outs


class DerivedLayout(UserWarning):
    """A matrix instruction ran on the oracle with an operand's layout no
    document of AMD's states: its emulator's alone, or derived by a rule
    (`amd.layouts.established`), so that a right result here says the kernel
    agrees with that."""


class _MatrixModel(NamedTuple):
    """One of AMD's matrix instructions under its modifiers: its row of the
    catalog (`amd.catalog.MatrixOp`), and by lane and register of D the
    products summed there, one a step of K, each `((register, lane) of A,
    (register, lane) of B)`.  `copies`: every register an operand holds an
    element in once more, `(operand, (register, lane), the first such)`."""
    op: Any
    terms: Tuple[Tuple[Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...],
                       ...], ...]
    copies: Tuple[Tuple[int, Tuple[int, int], Tuple[int, int]], ...] = ()


#: The lane whose B lane `l` of an MFMA is given, by BLGP ("AMD Instinct
#: MI300" instruction set architecture, 7.1.5, table 29).
_BLGP = (lambda l: l, lambda l: l % 32, lambda l: l % 32 + 32,
         lambda l: (l + 16) % 64, lambda l: l % 16, lambda l: l % 16 + 16,
         lambda l: l % 16 + 32, lambda l: l % 16 + 48)


@functools.lru_cache(maxsize=None)
def _matrix_model(name: str, cbsz: int, abid: int, blgp: int) -> _MatrixModel:
    """The model of `__builtin_amdgcn_<name>`: the shape and the registers
    from the generator's catalog, which is checked against LLVM's tables,
    and the place of every element from its layout tables, which are AMD's
    (`amd.layouts`) -- an operand no document of AMD's places with a warning
    (`DerivedLayout`), one without any layout not at all.

    CBSZ and ABID hand one block's A to a run of blocks: under CBSZ `s` the
    blocks go in runs of `1 << s`, and each block of a run multiplies the A
    of the run's block ABID.  That is how AMD's matrix instruction
    calculator states it (`_get_cbsz_abid_transformed_block`) and what an
    MI300A does: SeisSol's order 4 kernels in F32, two multiplications a
    wave under CBSZ 3, agree with NumPy there.  The guide's formula ("AMD
    Instinct MI300" instruction set architecture, 7.1.5.1), lane `l % S + S
    ABID` for `S = 64 >> s`, says something else wherever a run is not all
    of the blocks.  BLGP permutes B's lanes (`_BLGP`).  The FP64 MFMAs
    ignore the first two and read the third as signs (7.1.5.3), which is not
    modeled."""
    from tensorforge.backend.instructions.compute.primitives.amd import (
        catalog, layouts)
    from tensorforge.common.basic_types import Datatype
    op = next(x for x in catalog.MATRIX_OPS if x.builtin == name)
    if op.arithmetic is not None:
        raise Abort(f'{name} multiplies in a format of its own, which is not '
                    f'modeled')
    if (cbsz, abid, blgp) != (0, 0, 0):
        if op.call is not catalog.Call.MFMA or op.a.dtype is Datatype.F64:
            raise Abort(f'{name} with cbsz {cbsz}, abid {abid}, blgp {blgp} '
                        f'is not modeled')
        if (not 0 <= cbsz <= 4 or 1 << cbsz > op.blocks
                or not 0 <= abid < 1 << cbsz or not 0 <= blgp < len(_BLGP)):
            raise Abort(f'{name} takes no cbsz {cbsz}, abid {abid}, blgp '
                        f'{blgp}')
    if not layouts.covers(op):
        raise Abort(f'{name}: nothing says where all of its elements lie')
    if not layouts.established(op):
        stated = sorted({layouts.provenance(op, w).value for w in 'ABD'})
        warnings.warn(f'{name}: no document places its elements; taken from: '
                      f'{", ".join(stated)}', DerivedLayout, stacklevel=2)
    terms = []
    for lane in range(op.wave):
        mine = []
        for slot in range(op.d.per_lane):
            block, row, column = layouts.element_at(op, 'D', slot, lane)
            source = (block >> cbsz << cbsz) + abid
            sums = []
            for k in range(op.k):
                a = layouts.position(op, 'A', row, k, source)
                b_slot, b_lane = layouts.position(op, 'B', k, column, block)
                sums.append((a, (b_slot, _BLGP[blgp](b_lane))))
            mine.append(tuple(sums))
        terms.append(tuple(mine))
    copies = []
    for at, which in enumerate('AB'):
        for lane in range(op.wave):
            for slot in range((op.a, op.b)[at].per_lane):
                block, *element = layouts.element_at(op, which, slot, lane)
                first = layouts.position(op, which, *element, block)
                if first != (slot, lane):
                    copies.append((at, (slot, lane), first))
    return _MatrixModel(op, tuple(terms), tuple(copies))


@functools.lru_cache(maxsize=None)
def _matrix_arguments(name: str, text: str):
    """The model of a matrix call and its operands' expressions, from the
    text of its arguments (`amd.catalog.Call`)."""
    from tensorforge.backend.instructions.compute.primitives.amd import catalog
    args = [a.strip() for a in _top_level(text, ',')]
    call = next((x.call for x in catalog.MATRIX_OPS if x.builtin == name),
                None)
    if call is None:
        raise Abort(f'{name}: a matrix instruction the catalog has no row '
                    f'for')
    if call is catalog.Call.MFMA and len(args) == 6:
        return _matrix_model(name, *(int(x) for x in args[3:])), args[:3]
    if call is catalog.Call.WMMA and len(args) == 3:
        return _matrix_model(name, 0, 0, 0), args
    if call is catalog.Call.WMMA_MODS and len(args) == 8:
        if any(args[i] not in ('0', 'false') for i in (0, 2, 4, 6, 7)):
            raise Abort(f'{name} with modifiers: {text!r}')
        return _matrix_model(name, 0, 0, 0), [args[i] for i in (1, 3, 5)]
    raise Abort(f'a matrix instruction of a form not modeled: '
                f'{name}({text})')


def _fragment(value, held, name: str) -> Tuple[float, ...]:
    """What one lane hands a matrix instruction for an operand, of which it
    holds `held` (`amd.catalog.Fragment`): the vector's elements, the lone
    value, or the zeros of an accumulator started at zero.  A BF16 or an F16
    register holds a number of that format, which the kernel made one ahead
    of the instruction; a value that is none was never converted."""
    from tensorforge.common.basic_types import Datatype
    if isinstance(value, Vec):
        out = tuple(value)
    elif held.per_lane == 1 or value == 0:
        out = (value,) * held.per_lane
    else:
        out = (value,)
    if len(out) != held.per_lane:
        raise Abort(f'{name} is given {len(out)} elements a lane where it '
                    f'reads {held.per_lane}')
    narrow = {Datatype.BF16: lambda v: _bf16_bits(_bf16_rne(v)),
              Datatype.F16: lambda v: struct.unpack(
                  '<e', struct.pack('<e', v))[0]}.get(held.dtype)
    if narrow is not None and any(narrow(v) != v for v in out):
        raise Abort(f'{name} is given a value that is no '
                    f'{held.dtype.name}: {out}')
    return out


class _Cursor(NamedTuple):
    """A lane's `tensorforge::BulkCursor`: which one, whether this lane
    issues the copies through it, and the barrier they complete on.

    The barrier is memory as far as `Races` goes in one respect: arming it
    writes it, and every wait reads it -- so a thread that waits before a
    barrier made the leader's arming visible to it is a race, as it is on the
    hardware.  The phases a copy completes are synchronization, and touch no
    slot here."""
    name: str
    leader: bool
    barrier: Optional['Ptr'] = None


class TensorMapArg(NamedTuple):
    """A tensor map the kernel is handed (`engines.TensorMap`): what a copy
    of the tensor memory accelerator reads a box through, passed as a
    parameter by value (`evaluate_wave`'s `scalars`, under the map's name).

    The tensor is the global array `buffer` from element `offset` on, of
    elements of `size` bytes; `dims` its extents and `strides` the elements
    from one index of each dimension to the next, outermost first, the
    innermost's 1 included; `box` the extents of a box; `swizzle` the bytes
    of NVIDIA's swizzle the box lies in in shared memory, 0 for none; `nan`
    whether what a box reads past the tensor's ends is NaN rather than
    zero.  `of` builds one from the map's static half."""
    buffer: str
    dims: Tuple[int, ...]
    strides: Tuple[int, ...]
    box: Tuple[int, ...]
    swizzle: int = 0
    size: int = 4
    offset: int = 0
    nan: bool = False

    @classmethod
    def of(cls, tmap: Any, buffer: str, offset: int = 0,
           dims: Optional[Sequence[int]] = None,
           strides: Optional[Sequence[int]] = None) -> 'TensorMapArg':
        """The map `tmap` (`engines.TensorMap`) over `buffer`, the extents
        and strides the launch binds given where the map leaves them."""
        dims = tuple(tmap.dims if dims is None else dims)
        strides = tuple(tmap.element_strides() if strides is None
                        else strides)
        if any(n is None for n in dims + strides):
            raise ValueError(f'{tmap.name}: an extent or a stride the launch '
                             f'binds is not given')
        return cls(buffer, dims, strides, tuple(tmap.box), tmap.swizzle,
                   tmap.elem.size(), offset, tmap.fill == 'nan')


#: A box copied through a tensor map (`tensorforge::tmaLoad`, `cuda_tma.h`):
#: the cursor whose leader issues it, the destination's element, the map,
#: the bytes announced, the coordinates innermost first.  A cache policy
#: (`tmaLoad<L2Evict::...>`) tells L2 what to keep, and moves the same box.
_TMA_LOAD = re.compile(
    r'^tensorforge::tmaLoad\s*(?:<\s*[\w:]+\s*>\s*)?\(\s*(?P<cursor>\w+)\s*,'
    r'\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<map>\w+)\s*,\s*(?P<bytes>\d+)\s*,(?P<coords>.+)\)$')


#: A store with a cache hint: `__stcg(&x, v)`, `__stcs`, or one under an L2
#: policy (`tensorforge::stL2<P>(&x, v)`, `cuda.h`).  The element after the
#: `&`, then the value.
_STORE_HINTED = re.compile(
    r'^(?:__stc[gs]|tensorforge::stL2\s*<\s*[\w:]+\s*>)'
    r'\s*\(\s*&(?P<rest>.*)\)$')


def _from_pointer(text: str) -> Optional[Tuple[str, str]]:
    """`(p + a)[i]`, an element counted from a pointer the text puts together
    (`Emitter._plan_addresses`), as `(p + a)` and `i`; None for any other."""
    depth = 0
    for at, ch in enumerate(text if text.startswith('(') else ''):
        depth += (ch == '(') - (ch == ')')
        if depth == 0:
            index = text[at + 1:].strip()
            if index.startswith('[') and index.endswith(']'):
                return text[:at + 1], index[1:-1]
            break
    return None


def _first_operand(text: str) -> Tuple[str, str]:
    """`text` split at its first comma outside brackets: a call's first
    operand and the rest."""
    depth = 0
    for at, ch in enumerate(text):
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            return text[:at].strip(), text[at + 1:].strip()
    raise Abort(f'a store under a cache policy without its value: {text!r}')


#: A box of shared memory added into the tensor of a map
#: (`tensorforge::tmaReduceAdd`): the map, the box's first element, the
#: coordinates innermost first; and the issuing thread's wait on its bulk
#: groups (`tensorforge::bulkWaitRead`).
_TMA_REDUCE = re.compile(
    r'^tensorforge::tmaReduceAdd\s*\(\s*&\s*(?P<map>\w+)\s*,'
    r'\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,(?P<coords>.+)\)$')
_BULK_WAIT_READ = re.compile(
    r'^tensorforge::bulkWaitRead\s*<\s*(?P<pending>\d+)\s*>\s*\(\s*\)$')
#: A run of shared memory added into global memory without a map
#: (`tensorforge::bulkReduceAdd`): the destination, the source, the bytes.
_BULK_REDUCE = re.compile(
    r'^tensorforge::bulkReduceAdd\s*\(\s*&\s*(?P<dst>\w+)\s*\[(?P<di>[^\]]*)\]\s*,'
    r'\s*&\s*(?P<src>\w+)\s*\[(?P<si>[^\]]*)\]\s*,\s*(?P<bytes>\d+)\s*\)$')


#: Scalar type -> bytes, for turning a copy's byte count into element slots.
#: The interpreter's memory is untyped, so the width has to come from the
#: declaration of the pointer being written.
_SCALAR_BYTES = {
    'float': 4, 'double': 8, 'half': 2, 'bfloat16': 2, '__float128': 16,
    'int8_t': 1, 'uint8_t': 1, 'int16_t': 2, 'uint16_t': 2,
    'int32_t': 4, 'uint32_t': 4, 'int64_t': 8, 'uint64_t': 8,
    'int': 4, 'char': 1, 'bool': 1,
}


def _scalar_bytes(stmt: str) -> Optional[int]:
    """The element size of a pointer declaration, from its type."""
    for word in re.findall(r'\w+', stmt):
        if word in _SCALAR_BYTES:
            return _SCALAR_BYTES[word]
    return None

# How many slots `evaluate(preset=...)` fills per array.  Larger than any
# operand a test case declares; the interpreter reads only what the kernel
# addresses, so the surplus is inert.
_PRESET_SLOTS = 4096


def _fill(mem: 'Slot', preset: Dict) -> None:
    """Write `preset` into `mem`: a value fills every slot of its array, a
    sequence the first slots one by one -- a flag per element, say."""
    for name, value in preset.items():
        if isinstance(value, (list, tuple)):
            for idx, one in enumerate(value):
                mem.write(name, idx, one)
            continue
        # generously wide: the interpreter only ever reads slots the
        # kernel addresses, so over-filling costs nothing
        for idx in range(_PRESET_SLOTS):
            mem.write(name, idx, value)


class _Held(NamedTuple):
    """What an operand that an engine reads by itself held when the
    instruction was issued: its slots in the buffer `base`, and the value of
    each."""
    base: str
    slots: Tuple[int, ...]
    values: Tuple

    @classmethod
    def of(cls, reads: Sequence[Tuple[str, int, object]]) -> '_Held':
        """Of `reads`, the base, the slot and the value of each: a slot of
        two BF16 terms once."""
        (base,) = {base for base, _, _ in reads}
        cells = {slot: value for _, slot, value in reads}
        return cls(base, tuple(cells), tuple(cells.values()))


class Slot:
    """Flat memory, addressed by ``(base, index)``."""

    def __init__(self, seed: int = 0):
        self.data: Dict[Tuple[str, int], float] = {}
        self.seed = seed
        #: Watches the accesses to the memory the lanes share, where one is
        #: asked for (`evaluate_wave`, `races`).
        self.tracker: Optional['Races'] = None
        #: Where the block's shared memory ends, in slots, and what reached
        #: outside it, a statement and way each; None where nobody asks
        #: (`evaluate_wave`, `shared`).
        self.end: Optional[int] = None
        self.strays: Dict[Tuple[str, str], 'Stray'] = {}
        #: By array, how many numbers the place it starts at is a multiple of
        #: (`evaluate_wave`, `starts`).
        self.starts: Dict[str, int] = {}
        #: By table of pointers, the entries that are null (`evaluate_wave`,
        #: `nulls`).
        self.nulls: Dict[str, Collection[int]] = {}
        #: The arrays that nothing is to reach (`evaluate_wave`,
        #: `unneeded`).
        self.unneeded: Set[str] = set()
        #: The statement the lanes are at, for those.
        self.statement = ''
        #: The operands `reread` found as they were, by identity, since a
        #: value was last written.
        self._unchanged: Dict[int, _Held] = {}

    def _stray(self, does: str, slot: int) -> None:
        """An access to `slot` of shared memory, which the block does not
        have.  Of a statement's the farthest is kept."""
        found = Stray(self.statement, does, slot, self.end)
        known = self.strays.setdefault((self.statement, does), found)
        if found.beyond > known.beyond:
            self.strays[self.statement, does] = found

    def _refuse(self, does: str, base: str, idx: int) -> None:
        """An access to what the element need not have (`unneeded`)."""
        raise Abort(f'{base}[{idx}] is {does}, and nothing is to need it: '
                    f'the pointer to it may lead nowhere')

    def read(self, base: str, idx: int) -> float:
        key = (base, int(idx))
        if (self.end is not None and base == Races.SHARED
                and not 0 <= key[1] < self.end):
            self._stray('reads', key[1])
        if base in self.unneeded:
            self._refuse('read', base, idx)
        if self.tracker is not None:
            slot = self.tracker.slot_of(key)
            if slot is not None:
                self.tracker.read(slot)
        if key not in self.data:
            h = hashlib.blake2b(f'{self.seed}:{base}:{idx}'.encode(),
                                digest_size=8).digest()
            self.data[key] = (struct.unpack('<Q', h)[0] % 20011) / 1009.0 - 9.9
        return self.data[key]

    def reread(self, held: _Held) -> Optional[int]:
        """Reads the slots of `held` once more: the first that holds another
        value now, or None.  Each is an access of the lane at hand, as by
        `read`, but all in one go: a tile multiplication reads thousands of
        slots, and each of the 128 lanes that wait for it reads them all."""
        base, slots, values = held
        if self.end is not None and base == Races.SHARED:
            # The farthest of a statement's is what is kept.
            for idx in (min(slots), max(slots)):
                if not 0 <= idx < self.end:
                    self._stray('reads', idx)
        if self.tracker is not None:
            self.tracker.reread(held)
        if id(held) not in self._unchanged:
            data = self.data
            for idx, value in zip(slots, values):
                now = data[base, idx]
                if now is not value and not _same(now, value):
                    return idx
            self._unchanged[id(held)] = held
        return None

    def peek(self, base: str, idx: int) -> float:
        """What `read` returns, without an access of its own: the check of a
        value an access read before (`Interp._tc_land`)."""
        tracker, self.tracker = self.tracker, None
        try:
            return self.read(base, idx)
        finally:
            self.tracker = tracker

    def write(self, base: str, idx: int, value) -> None:
        if isinstance(value, _InFlight):
            # A store reads the register it stores (`_InFlight`).
            value._refuse()
        key = (base, int(idx))
        if (self.end is not None and base == Races.SHARED
                and not 0 <= key[1] < self.end):
            self._stray('writes', key[1])
        if base in self.unneeded:
            self._refuse('written', base, idx)
        if self.tracker is not None:
            slot = self.tracker.slot_of(key)
            if slot is not None:
                self.tracker.write(slot, self.data.get(key), value)
        if self._unchanged:
            self._unchanged.clear()
        self.data[key] = value


class Stray(NamedTuple):
    """An access outside the shared memory that the launch gives the block:
    the memory has no end here, so the run goes on with a number nobody
    wrote.  On the hardware it is another block's, or no memory at all."""
    statement: str
    #: `reads` or `writes`.
    does: str
    slot: int
    #: How many slots the block has.
    end: int

    @property
    def beyond(self) -> int:
        """How many slots outside."""
        return self.slot - self.end + 1 if self.slot >= self.end \
            else -self.slot

    def __str__(self) -> str:
        where = 'past the end' if self.slot >= self.end else 'ahead of the start'
        return (f'`{self.statement}` {self.does} shared slot {self.slot}, '
                f'{self.beyond} {where} of the {self.end} the launch gives '
                f'the block')


def _same_bits(a, b) -> bool:
    """Whether two values are the same in memory: a zero's sign counts, and a
    NaN is the same as itself.  What is no number is never the same."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack('<d', a) == struct.pack('<d', b)
    return isinstance(a, int) and a == b


class Race(NamedTuple):
    """Two accesses to one slot of shared memory, or to one cell of a tensor
    in global memory, with nothing ordering them; or a barrier that not
    everyone it waits for reaches.

    `kind` is what the later access does against the earlier one: `RAW`, a
    read of what another lane wrote; `WAR`, a write over what another lane
    read; `WAW`, two lanes writing one slot; `FLIGHT`, an access to a slot an
    asynchronous copy is still landing in, by any lane, the issuing one
    included -- the copy is only done at the wait that retires it.

    `statement` is the later access, `behind` the earlier one where it is
    known.  `buffer` is the tensor by the kernel's name for it, `slot` the
    element of it, or the arena of shared memory.

    `ARRIVAL` and `COUNT` are a barrier's, and `slot` is -1 for both.
    `ARRIVAL`: `lane` is one the barrier waits for and that does not execute
    it there, `other` how many lanes do.  On the hardware that is a hang, or
    a rendezvous paired with the wrong one -- the lanes that skipped it meet
    the others at their next barrier, and from there on every barrier orders
    the wrong accesses.  `COUNT`: a counted barrier whose count, `other`, is
    not the threads of the warps its lanes are in, `lane` of them.
    """
    kind: str
    slot: int
    lane: int
    other: int
    statement: str
    buffer: str = 'shr'
    behind: str = ''

    def __str__(self) -> str:
        if self.kind == 'ARRIVAL':
            return (f'ARRIVAL: lane {self.lane} does not reach '
                    f'`{self.statement}`, which {self.other} lanes wait at')
        if self.kind == 'COUNT':
            return (f'COUNT: `{self.statement}` counts {self.other} threads, '
                    f'and the warps of its lanes hold {self.lane}')
        where = (f'shared slot {self.slot}' if self.buffer == Races.SHARED
                 else f'{self.buffer}[{self.slot}] in global memory')
        behind = f', behind `{self.behind}`' if self.behind else ''
        return (f'{self.kind} on {where}: lane {self.lane} against lane '
                f'{self.other} at `{self.statement}`{behind}')


class Races:
    """Which accesses to the memory the lanes share a barrier separates, and
    which it does not.

    Barrier intervals: two accesses of one slot by two lanes, at least one of
    them a write, are ordered exactly when both lanes took part in a barrier
    between them.  The interpreter runs its lanes in lockstep, so a missing
    barrier never changes a value here -- the reader always finds the write
    done.  What this does is say where the hardware would not have.

    The slots are those of shared memory and the cells of the tensors in
    global memory.  A tensor that a kernel stores and reads again goes from
    lane to lane there as well, where the two accesses do not agree whose a
    row is: stored with lane `l` at row `l` and read at row `16 + l`, say.
    To the compiler, which sees one thread, the two addresses are a constant
    apart and never meet, and it may take the load ahead of the store.

    Such a tensor is an element's, and a lane that has no element goes
    through the body all the same where the loop is a group's: with another
    element's pointers, storing nothing, what it computes dropped.  What it
    loads is not held against that element's stores.  Which lanes those are
    is said by the mask they store under (`_MASK`).  Of the first group of
    rows, which is loaded ahead of the loop, it says so only where that is
    the lane's own: where its own starts past the end, the batch's first
    takes its place, and the lane never enters the loop (`_FIRST`).  Without
    a mask each multiplication has an element of its own (`lanes`), and what
    loads another's has none.  Nor is a load held against a store where a lane
    drops it at once: one taken out of its guard (`split_predicated_load`,
    `pir.lane_bases`), by the lanes outside, which load the first cell or the
    first lane's instead, and of a vector the numbers that nothing reads,
    which came along with the lane's own.

    Stores that give a slot the same bits are no race among each other, as
    it holds them whichever lands last: a scalar that every lane computes
    and stores into one word.  Neither are atomic additions, in whatever
    order they arrive (`adding`).  Everything else is asked of each of them.
    A read lies behind them all, and so does any other store; and they all
    lie behind what the first of them replaced.  Of a copy the bits are not
    looked at.

    An asynchronous copy writes its destination when the wait that retires it
    runs, not when it is issued: `__pipeline_commit` closes the lane's open
    copies into a group, `__pipeline_wait_prior(n)` completes all but its `n`
    youngest.  Until then the slots are in flight, and touching them is a race
    for every lane.

    AMD's LDS-DMA (`global_load_lds`) is counted per wave instead, one copy a
    statement, in `vmcnt`: `__builtin_amdgcn_s_waitcnt` completes all but the
    wave's `n` youngest, and so does a `__syncthreads`, whose fence drains the
    counter -- the only barrier that does.

    Of a copy only the destination is followed that long.  Its source counts
    as read where the copy is issued, and nobody asks whether a store over
    it waited for the copy.

    Only the lanes the run drives are seen -- one multiplication, on one
    block -- so what is checked is the multiplication's own synchronization,
    which is all a barrier this generator places has to provide.

    A barrier orders the lanes it meets, and which those are is in its
    spelling (`reach`): `__syncwarp` meets the lanes of one warp its mask
    names, `barrier.sync id, count` the warps that arrive at barrier `id` --
    one multiplication's, the id being the multiplication's own -- and
    `__syncthreads` the block.  So two lanes of a multiplication wider than a
    warp are not ordered by a `__syncwarp`, however many of them execute it
    together here.  And every lane the barrier meets has to execute it: the
    lockstep run goes on without the ones a branch or a loop left behind,
    the hardware waits for them (`ARRIVAL`).

    The lanes of one wave of AMD's go through a program together, each
    access of them all behind the one before.  Between them a barrier is no
    instruction but still something to say, as the compiler is free to turn
    the two accesses around: a fence at the wave's scope (`_WAVE_FENCE`).
    It orders the lanes that go through it, waits for none, and speaks of
    all memory or of the kind it names.  Nothing else counts as one.
    """

    #: The base the shared arena is modeled under (`_base_env`).
    SHARED = 'shr'
    #: And those of the tensors in global memory: the parameter's name, or
    #: one entry of a table of pointers (`PtrTable`).
    _TENSOR = re.compile(r'm\d+(?:@\d+)?')
    #: Whether a lane has an element (`BatchLoop._active`): in this trip, or
    #: the first or the next one that `pir.wrap` loads for ahead.
    _MASK = re.compile(r'\bconst bool (?P<name>(?P<ahead>peel_|wrap_|)'
                       r'batchIdActive\d+) =')
    #: A tensor of the first or the next one.
    _AHEAD = re.compile(r'\b(peel_|wrap_)glb_m\d')
    #: The first group of a loop over groups of rows, and whether it is the
    #: lane's own or the batch's (`BatchLoop._first_group`).
    _FIRST = re.compile(r'size_t \w*batchIdGroup\d+First = '
                        r'\((?P<own>.+?)\) \? ')
    #: A load taken out of its guard, which its address still asks.
    _SPLIT = re.compile(r'_pre = .*?\[(.+?) \? \(.*\) : \(0\)')
    #: A load that every lane carries out (`pir.lane_bases`), and where the
    #: lanes a guard lets take what it got.
    _READ = re.compile(r'\b(\w+_read) = ')
    _TAKEN = re.compile(r'(?P<guard>\w+|\((?:[^()]|\([^()]*\))*\)) \? '
                        r'(?P<read>\w+_read) : ')
    #: The load of a vector, and nothing else.
    _VECTOR = re.compile(
        r'(?P<type>[\w:]+(?:<[^<>]*>)?) (?P<name>\w+) = '
        r'\*\((?:const )?(?P=type)\*\)&\w+\[[^\[\]]*\];')

    #: A barrier: everything the target spells as one for the lanes of a
    #: multiplication or the block -- the launch-control hand-off among
    #: them, whose `next` lets a response slot go behind a `__syncthreads`.
    _BARRIER = re.compile(
        r'^(?:__syncthreads|__syncwarp|__builtin_amdgcn_s_barrier)\s*\('
        r'|^asm\s+volatile\s*\(\s*"(?:barrier|bar)\.sync'
        r'|^tensorforge::(?:sync|join)NamedBarrier\b'
        r'|^tensorforge::joinRoleBarriers\b'
        r'|^cooperative_groups::this_grid\(\)\.sync\('
        r'|.*\blaunchCursor\d+\.next\s*\(')
    #: The first half of a rendezvous: an arrival at a named barrier that
    #: waits for nobody (`engines.ARRIVE`) -- `bar.arrive` on NVIDIA, the
    #: signal of a gfx1250 object.  What the arriving lane wrote ahead of it
    #: is what the lanes waiting at the same barrier read behind their wait.
    _ARRIVE = re.compile(
        r'^asm\s+volatile\s*\(\s*"(?:barrier|bar)\.arrive'
        r'|^tensorforge::arriveNamedBarrier\b')
    _COMMIT = re.compile(r'^__pipeline_commit\s*\(\s*\)$')
    _WAIT = re.compile(r'^__pipeline_wait_prior\s*\(\s*(\d+)\s*\)$')
    #: The fence of a wave's lanes, with the kinds of memory it is for, all
    #: of them where it names none.  A release or an acquire alone lets one
    #: of the two accesses pass.
    _WAVE_FENCE = re.compile(
        r'^__builtin_amdgcn_fence\s*\(\s*__ATOMIC_(?:ACQ_REL|SEQ_CST)\s*,'
        r'\s*"wavefront"(?P<of>(?:\s*,\s*"\w+")*)\s*\)$')
    #: A wait on gfx9's counters, the immediate `s_waitcnt` takes.
    _WAITCNT = re.compile(r'^__builtin_amdgcn_s_waitcnt\s*\(\s*(\d+)\s*\)$')
    #: The barrier whose fence drains `vmcnt` on AMD: HIP's `__syncthreads`
    #: is a release fence of the work-group, a barrier and an acquire.
    _DRAINS = re.compile(r'^__syncthreads\s*\(')
    #: Lanes per wave on the devices that have the LDS-DMA (CDNA2/3).
    DMA_WAVE = 64
    #: A wait on gfx1250's counter of its copies into the LDS.  Not drained
    #: by a block barrier: `__syncthreads` waits for no `asynccnt`.
    _WAIT_ASYNC = re.compile(
        r'^__builtin_amdgcn_s_wait_asynccnt\s*\(\s*(\d+)\s*\)$')
    #: Lanes per wave on gfx1250 and gfx1251, whose copies into the LDS are
    #: counted a wave at a time as well.
    ASYNC_WAVE = 32
    #: A wait on gfx1250's counter of its tensor copies, a wave's; not
    #: drained by a block barrier either.
    _WAIT_TENSOR = re.compile(
        r'^__builtin_amdgcn_s_wait_tensorcnt\s*\(\s*(\d+)\s*\)$')
    #: Lanes per wave whose tensor copies one counter counts.
    TENSOR_WAVE = 32
    #: The two barriers narrower than the block: a warp's, with its mask,
    #: and a counted one, with its operands -- `%n` naming the n-th input.
    _WARP_BARRIER = re.compile(r'^__syncwarp\s*\((?P<mask>.*)\)$')
    _NAMED_BARRIER = re.compile(
        r'^asm\s+volatile\s*\(\s*"(?:barrier|bar)\.(?:sync|arrive)'
        r'(?:\.aligned)?\s+'
        r'(?P<ops>[^";]*);?"\s*(?::\s*:\s*(?P<inputs>.*?))?\s*'
        r'(?::\s*"memory"\s*)?\)$')
    #: A gfx1250 object of the multiplication's, the element of the
    #: kernel's array its row picks (`HipLexic.sync_mult`): the row is the
    #: barrier's id, and the count the setup gave it is the multiplication's.
    _OBJECT_BARRIER = re.compile(
        r'^tensorforge::(?:sync|arrive)NamedBarrier\s*\(\s*&\s*\w+\s*'
        r'\[(?P<row>.*)\]\s*\)$')
    _INPUT = re.compile(r'"\w+"\s*\(')
    #: Lanes per warp, which a warp barrier's mask counts in.
    WARP = 32

    @classmethod
    def _inputs(cls, text: str) -> List[str]:
        """The expressions of an asm statement's input operands, in order."""
        out = []
        for m in cls._INPUT.finditer(text or ''):
            depth, k = 1, m.end()
            while depth and k < len(text):
                depth += {'(': 1, ')': -1}.get(text[k], 0)
                k += 1
            out.append(text[m.end():k - 1].strip())
        return out

    def reach(self, stmt: str) -> Tuple:
        """Whom the barrier `stmt` meets: `('warp', mask)`, the lanes of the
        warp whose bits `mask` sets, all of them for no mask; `('named', id,
        count)`, the lanes whose barrier `id` is this one, `count` of them;
        or `('block',)`.  The operands are expressions, each lane's own."""
        m = self._WARP_BARRIER.match(stmt)
        if m:
            return ('warp', m.group('mask').strip() or None)
        m = self._OBJECT_BARRIER.match(stmt)
        if m:
            return ('named', m.group('row').strip(), None)
        m = self._NAMED_BARRIER.match(stmt)
        if m:
            inputs = self._inputs(m.group('inputs'))
            ops = [o.strip() for o in m.group('ops').split(',')]
            resolved = [inputs[int(o[1:])] if re.fullmatch(r'%\d+', o) else o
                        for o in ops]
            return ('named', resolved[0],
                    resolved[1] if len(resolved) > 1 else None)
        return ('block',)

    def arrival(self, lane: int, present: int) -> None:
        """`lane` is waited for at the barrier being executed and does not
        execute it; `present` lanes do."""
        self._report('ARRIVAL', -1, present, lane=lane)

    def count(self, threads: int, counted: int) -> None:
        """The barrier being executed counts `counted` threads, where the
        warps of the lanes it meets hold `threads`."""
        self._report('COUNT', -1, counted, lane=threads)

    def __init__(self, limit: int = 64, lanes: Optional[int] = None,
                 text: str = ''):
        self.time = 0
        self.lane = 0
        self.statement = ''
        self.limit = limit
        #: How many lanes a multiplication has, where each has an element of
        #: its own; None where a mask says which lanes have one.
        self.lanes = lanes
        #: The lanes that have none, by what the mask is ahead of (`mask`).
        self._without: Dict[str, set] = {}
        #: The lanes whose first group of rows is another's (`first`).
        self._past = set()
        #: The kernel, and by name the vectors it reads number by number, with
        #: the numbers it reads (`parts_of`), and the loads that every lane
        #: carries out, with the guards that take them (`guard_of`).
        self._text = text
        self._parts: Optional[Dict[str, set]] = None
        self._taken: Optional[Dict[str, str]] = None
        self.found: List[Race] = []
        self._seen = set()
        #: slot -> the stores of what it holds, `(lane, when)`: the last
        #: one, behind those of the same bits that nothing orders with it.
        self._writes: Dict[int, Tuple[Tuple[int, int], ...]] = {}
        self._reads: Dict[int, Dict[int, int]] = {}
        #: What was last stored and copied into an operand (`_last`), by its
        #: identity, and the readers of each of its slots, once there is one
        #: (`reread`): since a slot was last written.  A copy that landed
        #: since leaves them, since its operand has none: each slot is asked.
        self._stored: Dict[int, Tuple[_Held, Optional[Dict[int, int]],
                                      Dict[str, int],
                                      List[Dict[int, int]]]] = {}
        #: slot -> the stores of what it held before those, and the reads
        #: of it (`lane -> when`).  No entry where the last was a copy.
        self._before: Dict[int, Tuple[Tuple[Tuple[int, int], ...],
                                      Dict[int, int]]] = {}
        #: The slots whose stores in `_writes` are atomic additions.
        self._added = set()
        #: lane -> other -> the time up to which what `other` did is
        #: ordered ahead of what `lane` does from now on: in any memory, and
        #: by a fence of one kind of it (`fence`), under its name.
        self._met: Dict[int, Dict[int, int]] = {}
        self._fenced: Dict[str, Dict[int, Dict[int, int]]] = {}
        #: The statements by the time they ran at.
        self._said: List[str] = ['']
        #: base -> whether it is a tensor in global memory (`slot_of`).
        self._tensors: Dict[str, bool] = {}
        self._flight: Dict[int, int] = {}
        self._open: Dict[int, set] = {}
        self._groups: Dict[int, List[set]] = {}
        #: Set while an asynchronous copy writes, so its slots go in flight.
        self.issuing = False
        #: Set while an atomic addition reads its slot and writes it.
        self.adding = False
        #: Set while the lane at hand drops what it loads (`guard_of`).
        self.outside = False
        #: The numbers of the vector being loaded that the kernel reads, where
        #: it does not read them all (`parts_of`), and whether the one at hand
        #: is none of them.
        self.parts: Optional[set] = None
        self.unread = False
        #: The cursor a bulk copy writing right now goes through, if one is.
        self.bulk: Optional[str] = None
        #: slot -> (cursor, when) of the bulk copy in flight into it, and
        #: (cursor, lane) -> when that lane last waited on the cursor.
        self._bulk_flight: Dict[int, Tuple[str, int]] = {}
        #: lane -> cursor -> when that lane last waited on the cursor.
        self._landed: Dict[int, Dict[str, int]] = {}
        #: slot -> the lane whose reduction of a box still reads it, and
        #: lane -> the slots each of its bulk groups reads, oldest first
        #: (`reduce_issue`, `reduce_wait`).
        self._reduce_flight: Dict[int, int] = {}
        self._bulk_groups: Dict[int, List[set]] = {}
        #: named barrier -> lane -> when it arrived without waiting.
        self._arrived: Dict[int, Dict[int, int]] = {}
        #: Set while an LDS-DMA copy writes: the wave it counts in -- for
        #: gfx1250's copies into the LDS, `('async', wave)`, and for its
        #: tensor copies `('tensor', wave)`.
        self.dma: Optional[int] = None
        #: wave -> its LDS-DMA copies in flight, oldest first, each the time
        #: it was issued and the slots it writes; slot -> (wave, time, lane)
        #: of the copy landing in it.
        self._dma: Dict[int, List[Tuple[int, set]]] = {}
        self._dma_flight: Dict[int, Tuple[int, int, int]] = {}
        #: slot -> the wave whose wait landed the copy last written to it:
        #: what every lane of that wave reads behind the wait, which is the
        #: wave's and not a lane's.
        self._dma_wave: Dict[int, int] = {}

    def slot_of(self, key: Tuple[str, int]):
        """What `key` of the interpreter's memory is here: a slot of shared
        memory by its number, a cell of a tensor in global memory as `key`
        has it, and None for what a lane has to itself."""
        base = key[0]
        if base == self.SHARED:
            return key[1]
        known = self._tensors.get(base)
        if known is None:
            known = self._tensors[base] = bool(self._TENSOR.fullmatch(base))
        return key if known else None

    def statement_kind(self, stmt: str) -> Optional[str]:
        """`'barrier'`, `'fence'`, `'arrive'`, `'commit'`, `'wait'`,
        `'vmcnt'`, `'asynccnt'`, `'tensorcnt'`, `'mask'`, `'first'` or
        None."""
        if self._MASK.match(stmt):
            return 'mask'
        if self._FIRST.match(stmt):
            return 'first'
        if self._WAVE_FENCE.match(stmt):
            return 'fence'
        if self._WAIT_TENSOR.match(stmt):
            return 'tensorcnt'
        if self._ARRIVE.match(stmt):
            return 'arrive'
        if self._BARRIER.match(stmt):
            return 'barrier'
        if self._COMMIT.match(stmt):
            return 'commit'
        if self._WAIT.match(stmt):
            return 'wait'
        if self._WAITCNT.match(stmt):
            return 'vmcnt'
        if self._WAIT_ASYNC.match(stmt):
            return 'asynccnt'
        return None

    @classmethod
    def asynccnt_of(cls, stmt: str) -> int:
        """The count an `s_wait_asynccnt` waits down to."""
        return int(cls._WAIT_ASYNC.match(stmt).group(1))

    def asynccnt(self, wave: int, keep: int) -> int:
        """gfx1250's copies into the LDS of `wave` land but its `keep`
        youngest -- as `vmcnt` lands the LDS-DMA's, on a counter of their
        own (`_dma`, under `('async', wave)`)."""
        return self.vmcnt(('async', wave), keep)

    @classmethod
    def tensorcnt_of(cls, stmt: str) -> int:
        """The count an `s_wait_tensorcnt` waits down to."""
        return int(cls._WAIT_TENSOR.match(stmt).group(1))

    def tensorcnt(self, wave: int, keep: int) -> int:
        """gfx1250's tensor copies of `wave` land but its `keep` youngest,
        on their own counter (`_dma`, under `('tensor', wave)`)."""
        return self.vmcnt(('tensor', wave), keep)

    @classmethod
    def vmcnt_of(cls, stmt: str) -> int:
        """The `vmcnt` a gfx9 `s_waitcnt` immediate waits down to: its low
        four bits and bits 14 and 15 above them; 63 waits for nothing."""
        imm = int(cls._WAITCNT.match(stmt).group(1))
        return (imm & 0xF) | ((imm >> 14) & 0x3) << 4

    def vmcnt(self, wave: int, keep: int) -> int:
        """The wave's LDS-DMA copies land but its `keep` youngest: now, each
        as a write of the lane whose bytes it moved.  How many slots
        landed."""
        copies = self._dma.get(wave, [])
        cut = max(0, len(copies) - keep)
        done, self._dma[wave] = copies[:cut], copies[cut:]
        landed = 0
        for when, slots in done:
            for slot in slots:
                found = self._dma_flight.get(slot)
                if found is None or found[:2] != (wave, when):
                    continue
                del self._dma_flight[slot]
                self._land(slot, found[2])
                self._dma_wave[slot] = wave
                landed += 1
        return landed

    def _own_wave(self, slot: int) -> bool:
        """Whether the last write of `slot` is a copy the reading lane's own
        wave waited for: the wait is the wave's, and its lanes go on in
        lockstep behind it."""
        wave = self._dma_wave.get(slot)
        if isinstance(wave, tuple) and wave[0] == 'tensor':
            return wave == ('tensor', self.lane // self.TENSOR_WAVE)
        if isinstance(wave, tuple):
            return wave == ('async', self.lane // self.ASYNC_WAVE)
        return wave == self.lane // self.DMA_WAVE

    def drains(self, stmt: str) -> bool:
        """Whether the barrier `stmt` waits for every LDS-DMA copy of the
        waves that reach it (`_DRAINS`)."""
        return bool(self._DRAINS.match(stmt))

    def tick(self, stmt: str) -> None:
        self.time += 1
        self.statement = stmt
        self._said.append(stmt)

    def barrier(self, lanes: List[int],
                arrived: Optional[Dict[int, int]] = None) -> None:
        """`lanes` meet: each is ordered behind what every other did so far
        -- and behind what a lane that only arrived (`arrived`, lane -> when)
        did up to its arrival, which waits for none of them."""
        self._meet(self._met, lanes)
        for a in lanes:
            row = self._met[a]
            for b, when in (arrived or {}).items():
                row[b] = max(row.get(b, -1), when)

    def _meet(self, met: Dict[int, Dict[int, int]], lanes: List[int]) -> None:
        for a in lanes:
            row = met.setdefault(a, {})
            for b in lanes:
                row[b] = self.time

    def fence(self, lanes: List[int], stmt: str) -> None:
        """`lanes`, all of one wave, go through the fence `stmt`: each is
        ordered behind what every other did so far, in the kinds of memory
        the fence names or in all."""
        kinds = re.findall(r'\w+', self._WAVE_FENCE.match(stmt).group('of'))
        for met in ([self._fenced.setdefault(kind, {}) for kind in kinds]
                    or [self._met]):
            self._meet(met, lanes)

    def release(self, lane: int) -> Tuple[int, Dict[int, int],
                                           Dict[str, int]]:
        """What `lane` releases arriving at an mbarrier now: the time, what
        it is ordered behind, and the bulk copies that landed for it -- for
        the lane that waits for the phase its arrival completes (`met`)."""
        return (self.time, dict(self._met.get(lane, {})),
                dict(self._landed.get(lane, {})))

    def met(self, lane: int, other: int, released) -> None:
        """`lane` waited for a phase of an mbarrier that `other`'s arrival
        completed, which released `released` (`release`): it is ordered
        behind what `other` did up to its arrival, and behind what `other`
        was ordered behind then -- and the bulk copies that had landed for
        `other` have landed for it (a ring's producer, behind its
        consumers' release of a slot)."""
        when, behind, landed = released
        row = self._met.setdefault(lane, {})
        row[other] = max(row.get(other, -1), when)
        for x, t in behind.items():
            row[x] = max(row.get(x, -1), t)
        mine = self._landed.setdefault(lane, {})
        for cursor, t in landed.items():
            mine[cursor] = max(mine.get(cursor, -1), t)

    def arrive(self, key: int, lane: int) -> None:
        """`lane` arrived at the named barrier `key` without waiting: the
        lanes that wait there next meet what it did up to now."""
        self._arrived.setdefault(key, {})[lane] = self.time

    def arrivals(self, key: int) -> Dict[int, int]:
        """The lanes that arrived at `key` since its last rendezvous, which
        that rendezvous completes."""
        return self._arrived.pop(key, {})

    def commit(self, lane: int) -> None:
        self._groups.setdefault(lane, []).append(self._open.pop(lane, set()))

    def wait(self, lane: int, stmt: str) -> None:
        keep = int(self._WAIT.match(stmt).group(1))
        groups = self._groups.get(lane, [])
        cut = max(0, len(groups) - keep)
        done, self._groups[lane] = groups[:cut], groups[cut:]
        for group in done:
            for slot in group:
                if self._flight.get(slot) == lane:
                    del self._flight[slot]
                    self._land(slot, lane)

    def _land(self, slot: int, lane: int) -> None:
        """A copy `lane` issued into `slot` is there now."""
        self._writes[slot] = ((lane, self.time),)
        self._reads.pop(slot, None)
        self._before.pop(slot, None)
        self._added.discard(slot)

    def reduce_issue(self, lane: int, slots) -> None:
        """`lane` issued a reduction of the box in `slots`, closed into a
        bulk group of its own: the accelerator reads them until the lane
        waits for the group (`reduce_wait`), and a write before is a race,
        whatever barrier stands between."""
        group = set(slots)
        self._bulk_groups.setdefault(lane, []).append(group)
        for slot in group:
            self._reduce_flight[slot] = lane

    def reduce_wait(self, lane: int, pending: int) -> None:
        """`lane` waited until at most `pending` of its bulk groups read on:
        the others' boxes are read, as if by the lane now -- so a write by
        another lane is ordered behind it by a barrier, as on the hardware."""
        groups = self._bulk_groups.get(lane, [])
        cut = max(0, len(groups) - pending)
        for group in groups[:cut]:
            for slot in group:
                if self._reduce_flight.get(slot) == lane:
                    del self._reduce_flight[slot]
                self._reads.setdefault(slot, {})[lane] = self.time
        self._bulk_groups[lane] = groups[cut:]

    def bulk_wait(self, lane: int, cursor: str) -> None:
        """`lane` waited on `cursor`: what the bulk copies through it wrote
        so far is visible to it."""
        self._landed.setdefault(lane, {})[cursor] = self.time

    def _bulk_read(self, slot: int) -> bool:
        """A read of a slot a bulk copy wrote: in flight for a lane that has
        not waited on the copy's cursor since, landed for one that has --
        every lane waits for itself, and no barrier is part of it."""
        found = self._bulk_flight.get(slot)
        if found is None:
            return False
        cursor, when = found
        if not self._landed_for(cursor, self.lane, when):
            self._report('FLIGHT', slot, -1)
        self._reads.setdefault(slot, {})[self.lane] = self.time
        return True

    def _ordered(self, slot, other: int, when: int) -> bool:
        """Whether what the lane at hand does to `slot` now lies behind what
        `other` did to it at `when`."""
        lane = self.lane
        if lane == other or self._met.get(lane, {}).get(other, -1) > when:
            return True
        met = self._fenced.get('global' if isinstance(slot, tuple)
                               else 'local')
        return met is not None and met.get(lane, {}).get(other, -1) > when

    def mask(self, stmt: str, lanes: List['Interp']) -> None:
        """`stmt` told each of `lanes` whether it has an element."""
        said = self._MASK.match(stmt)
        without = self._without.setdefault(said.group('ahead'), set())
        for it in lanes:
            (without.discard if it.env[said.group('name')]
             else without.add)(it.lane)

    def first(self, stmt: str, lanes: List['Interp']) -> None:
        """`stmt` told each of `lanes` its first group of rows."""
        own = self._FIRST.match(stmt).group('own')
        self._past.update(it.lane for it in lanes if not it.ev(own))

    def guard_of(self, stmt: str) -> Optional[str]:
        """The guard that the load `stmt` was taken out of, or None.  It
        stands in the address, or further on, where what the load got is
        taken."""
        read = '_read = ' in stmt and self._READ.search(stmt)
        if read:
            if self._taken is None:
                self._taken = {m.group('read'): m.group('guard')
                               for m in self._TAKEN.finditer(self._text)}
            return self._taken.get(read.group(1))
        found = '_pre = ' in stmt and self._SPLIT.search(stmt)
        if not found:
            return None
        guard = found.group(1)
        return guard[1:] if guard.count('(') > guard.count(')') else guard

    def parts_of(self, stmt: str) -> Optional[set]:
        """Which numbers of the vector that `stmt` loads the kernel reads;
        None where `stmt` is no such load, or the vector is used whole."""
        found = '*)&' in stmt and self._VECTOR.match(stmt + ';')
        if not found:
            return None
        if self._parts is None:
            said = {m.group('name'): []
                    for m in self._VECTOR.finditer(self._text)}
            for m in re.finditer(r'\b(\w+)\b(?:\[(\d+)\])?', self._text):
                if m.group(1) in said:
                    said[m.group(1)].append(m.group(2))
            # Without a number the name stands where it is declared.
            self._parts = {name: {int(k) for k in at if k is not None}
                           for name, at in said.items() if at.count(None) == 1}
        return self._parts.get(found.group('name'))

    def _for_none(self) -> bool:
        """Whether what the lane at hand loads of a tensor now is for an
        element it does not have (`mask`)."""
        if not self._without:
            return False
        ahead = self._AHEAD.search(self.statement)
        which = ahead.group(1) if ahead else ''
        return (self.lane in self._without.get(which, ())
                or which == 'peel_' and self.lane in self._past)

    def _dropped(self, slot, other: int) -> bool:
        """Whether the lane at hand and `other`, one of which loads `slot` and
        the other stores into it, are of two multiplications with an element
        each and the slot a cell of a tensor: the one that loads it is past
        the last element."""
        return (self.lanes is not None and isinstance(slot, tuple)
                and self.lane // self.lanes != other // self.lanes)

    def _landed_for(self, cursor: str, lane: int, when: int) -> bool:
        """Whether what a bulk copy through `cursor` wrote at `when` has
        landed for `lane`: it waited on the cursor since, or met a lane
        that had (`met`)."""
        return self._landed.get(lane, {}).get(cursor, -1) > when

    def _report(self, kind: str, slot, other: int,
                lane: Optional[int] = None, when: int = 0) -> None:
        lane = self.lane if lane is None else lane
        buffer, at = slot if isinstance(slot, tuple) else (self.SHARED, slot)
        key = (kind, buffer, self.statement, lane, other)
        if key in self._seen or len(self.found) >= self.limit:
            return
        self._seen.add(key)
        self.found.append(Race(kind, at, lane, other, self.statement, buffer,
                               self._said[when]))

    def read(self, slot) -> None:
        if self.adding or self.outside or self.unread:
            # Half of an access that is one (`write`), or a load dropped.
            return
        if isinstance(slot, tuple) and self._for_none():
            return
        if self._bulk_read(slot):
            return
        if slot in self._flight:
            self._report('FLIGHT', slot, self._flight[slot])
        if slot in self._dma_flight:
            self._report('FLIGHT', slot, self._dma_flight[slot][2])
        for other, when in reversed(self._writes.get(slot, ())):
            if not (self._ordered(slot, other, when)
                    or self._dropped(slot, other)):
                if not self._own_wave(slot):
                    self._report('RAW', slot, other, when=when)
                break
        self._reads.setdefault(slot, {})[self.lane] = self.time

    def _last(self, slots: Sequence[int]
              ) -> Tuple[Optional[Dict[int, int]], Dict[str, int]]:
        """The last store of each lane into one of `slots` of shared memory,
        and the last bulk copy through each cursor; for the first None where
        another copy is still in flight into one of them."""
        stores: Optional[Dict[int, int]] = {}
        copies: Dict[str, int] = {}
        for slot in slots:
            copy = self._bulk_flight.get(slot)
            if copy is not None:
                cursor, when = copy
                copies[cursor] = max(copies.get(cursor, -1), when)
                continue
            if slot in self._flight or slot in self._dma_flight:
                return None, copies
            for lane, when in self._writes.get(slot, ()):
                stores[lane] = max(stores.get(lane, -1), when)
        return stores, copies

    def reread(self, held: _Held) -> None:
        """`read` of each slot of `held`, by the lane at hand.  Behind the
        last store of a lane it lies behind all of them, so what it asks is
        that, and not each slot; where it does not, each slot says what is
        wrong with it."""
        lane, time = self.lane, self.time
        if (held.base != self.SHARED or self.adding or self.outside
                or self.unread):
            for idx in held.slots:
                slot = self.slot_of((held.base, idx))
                if slot is not None:
                    self.read(slot)
            return
        if id(held) not in self._stored:
            self._stored[id(held)] = (held, *self._last(held.slots), [])
        _, stores, copies, readers = self._stored[id(held)]
        if (stores is None
                or not all(self._ordered(0, other, when)
                           for other, when in stores.items())
                or not all(self._landed_for(cursor, lane, when)
                           for cursor, when in copies.items())):
            for slot in held.slots:
                self.read(slot)
            return
        if not readers:
            readers += [self._reads.setdefault(slot, {})
                        for slot in held.slots]
        for seen in readers:
            seen[lane] = time

    def write(self, slot, was=None, value=None) -> None:
        """A store of `value` into `slot`, which held `was`."""
        if self._stored:
            self._stored.clear()
        if slot in self._reduce_flight:
            # Over a box the accelerator may still be reading.
            self._report('FLIGHT', slot, self._reduce_flight[slot])
        landing = self._bulk_flight.pop(slot, None)
        if landing is not None and not self._landed_for(
                landing[0], self.lane, landing[1]):
            self._report('FLIGHT', slot, -1)
        if slot in self._flight and (not self.issuing
                                     or self._flight[slot] != self.lane):
            self._report('FLIGHT', slot, self._flight[slot])
        if slot in self._dma_flight:
            # A write over a copy still landing: which lands last is not said.
            self._report('FLIGHT', slot, self._dma_flight[slot][2])
        stores = self._writes.get(slot, ())
        apart = tuple(store for store in stores
                      if not self._ordered(slot, *store))
        if apart and self._own_wave(slot):
            apart = ()
        if self.adding or slot in self._added:
            same = self.adding and slot in self._added
        else:
            same = (slot in self._before and not self.issuing
                    and self.dma is None and self.bulk is None
                    and _same_bits(was, value))
        if apart and not same:
            self._report('WAW', slot, apart[-1][0], when=apart[-1][1])
        elif apart:
            # One more of the same bits, or one more addition.
            replaced, seen = self._before[slot]
            for other, when in replaced:
                if not self._ordered(slot, other, when):
                    self._report('WAW', slot, other, when=when)
            for other, when in seen.items():
                if not (self._ordered(slot, other, when)
                        or self._dropped(slot, other)):
                    self._report('WAR', slot, other, when=when)
        met = self._met.get(self.lane, {})
        for other, when in self._reads.get(slot, {}).items():
            # A slot of an operand has 128 readers, all met as a rule.
            if not (met.get(other, -1) > when
                    or self._ordered(slot, other, when)
                    or self._dropped(slot, other)):
                self._report('WAR', slot, other, when=when)
        if self.issuing:
            self._flight[slot] = self.lane
            self._open.setdefault(self.lane, set()).add(slot)
            return
        self._dma_wave.pop(slot, None)
        if self.dma is not None:
            # In flight until a wait of the wave's retires the copy.
            copies = self._dma.setdefault(self.dma, [])
            if not copies or copies[-1][0] != self.time:
                copies.append((self.time, set()))
            copies[-1][1].add(slot)
            self._dma_flight[slot] = (self.dma, self.time, self.lane)
            return
        if self.bulk is not None:
            # In flight until each lane waits on the cursor for itself.
            self._bulk_flight[slot] = (self.bulk, self.time)
            self._writes.pop(slot, None)
            self._reads.pop(slot, None)
            self._before.pop(slot, None)
            self._added.discard(slot)
            return
        reads = self._reads.pop(slot, {})
        if not same:
            self._before[slot] = (stores, reads)
            apart = ()
            (self._added.add if self.adding else self._added.discard)(slot)
        self._writes[slot] = (*apart, (self.lane, self.time))


class Ptr:
    """A pointer into :class:`Slot`, i.e. a base name plus an offset."""

    __slots__ = ('mem', 'base', 'off')

    def __init__(self, mem: Slot, base: str, off: int = 0):
        self.mem, self.base, self.off = mem, base, int(off)

    def __getitem__(self, i):
        return self.mem.read(self.base, self.off + int(i))

    def __setitem__(self, i, v):
        self.mem.write(self.base, self.off + int(i), v)

    def __add__(self, n):
        return Ptr(self.mem, self.base, self.off + int(n))


class Table(list):
    """The numbers of a table the generated file defines (`_MODULE_ARRAY`),
    from the one at its address on; `ahead` are those before it.

    An index below 0 does not count from the end, as it does in a Python list,
    and a read outside of the table is one past its definition, whatever
    becomes of the number: the oracle refuses it.  (A caller's buffer has no
    end here, `Slot`.)"""

    def __init__(self, numbers, ahead=()):
        super().__init__(numbers)
        self.ahead = ahead

    def __getitem__(self, i):
        i = int(i)
        if not -len(self.ahead) <= i < len(self):
            raise Abort(f'a lane reads number {i} of a table with '
                        f'{len(self)} from its address on and '
                        f'{len(self.ahead)} ahead of it')
        return super().__getitem__(i) if i >= 0 else self.ahead[i]

    def __add__(self, n):
        numbers, first = [*self.ahead, *self], len(self.ahead) + int(n)
        if not 0 <= first <= len(numbers):
            raise Abort(f'address {n} of a table with {len(self)} numbers '
                        f'from its address on and {len(self.ahead)} ahead '
                        f'of it')
        return Table(numbers[first:], numbers[:first])


class PtrTable:
    """An array of pointers, one per element -- an operand addressed through
    the elements' own pointers (`Addressing.PTR_BASED`): entry `e` points at
    an array of its own, the slots of `base@e`, or is null (`Slot.nulls`)."""

    __slots__ = ('mem', 'base')

    def __init__(self, mem: Slot, base: str):
        self.mem, self.base = mem, base

    def __getitem__(self, e):
        if int(e) in self.mem.nulls.get(self.base, ()):
            return None
        return Ptr(self.mem, f'{self.base}@{int(e)}')


def _address(p, i):
    """`&p[i]`.  Of a null pointer that is no null pointer, but one that
    nothing tells from the others."""
    if p is None:
        raise ValueError(f'an offset, {i}, added to a null pointer')
    return p + i if isinstance(p, (Ptr, Table)) else p


class Indices:
    """The launch's index list (`Addressing.INDEXED`) where a run is given
    none: element `n` is cell `n`, which reads what a strided operand would.
    A preset `elementIndices` replaces it (`evaluate_wave`)."""

    __slots__ = ()

    def __getitem__(self, n):
        return int(n)


class Vec(tuple):
    """A short vector value: `VectorT<T, N>`, `floatN`, or a `{a, b}` list.

    Arithmetic is elementwise, which is what the generated code means by it --
    GNU vector types on HIP, and on CUDA a struct whose operators are
    elementwise as well.

    A scalar in front of a product is its splat, as a GNU vector takes it:
    AMD's packed broadcast writes the component a move brought so
    (`amd.codegen._paired_columns`).  CUDA's struct has no operator for it,
    and a kernel written that way does not compile there.  Mixing with a
    scalar in any other way
    is deliberately *not* supported: the generator splats a broadcast operand
    into a full vector before the product, so a scalar meeting a vector here
    means the splat went missing and silently broadcasting it would hide
    exactly that.
    """

    def _zip(self, other, op):
        if not isinstance(other, Vec):
            raise Abort(f'vector op with a scalar {other!r}: the splat is missing')
        if len(self) != len(other):
            raise Abort(f'vector width mismatch: {len(self)} vs {len(other)}')
        return Vec(op(a, b) for a, b in zip(self, other))

    def __add__(self, o): return self._zip(o, lambda a, b: a + b)
    def __sub__(self, o): return self._zip(o, lambda a, b: a - b)
    def __mul__(self, o): return self._zip(o, lambda a, b: a * b)
    def __rmul__(self, o): return Vec(o * a for a in self)
    def __truediv__(self, o): return self._zip(o, lambda a, b: a / b)
    def __neg__(self): return Vec(-a for a in self)


#: `bool v = own[i];`: whatever the array holds, `v` is one of two.
_BOOL_DECL = re.compile(r'^(?:const\s+)?bool\s+\w+\s*=')


class _Break(Exception):
    """A `break`, carried to the loop it leaves; `lanes` are the lanes that
    take it, where lanes run together."""

    def __init__(self, lanes=None):
        super().__init__('break')
        self.lanes = lanes


class _LaunchCursor:
    """`ClusterLaunchCursor` on the host: the CTA ids the queue hands this
    block, in order (`launches`), then -1.  Per thread, as on the device:
    every lane advances its own, and they agree because they read one
    script."""

    def __init__(self, launches):
        self.launches = tuple(launches)
        self.at = 0

    def start(self, queue) -> None:
        self.at = 0

    def peek(self, queue) -> int:
        """What `next` hands out, without taking it."""
        return self.launches[self.at] if self.at < len(self.launches) else -1

    def next(self, queue) -> int:
        cta = self.peek(queue)
        if cta >= 0:
            self.at += 1
        return cta


class Abort(Exception):
    """Raised when the interpreter meets something outside its subset."""


#: The texts `wave_uniform` reads as the wave's, by the key `_wave_reads`
#: hands `Interp._wave_uniform`; and the key of each.
_WAVE_TEXTS: List[str] = []
_WAVE_KEYS: Dict[str, int] = {}


def _text_key(text: str) -> int:
    """The key `text` goes by in a translated expression."""
    key = _WAVE_KEYS.get(text)
    if key is None:
        key = _WAVE_KEYS[text] = len(_WAVE_TEXTS)
        _WAVE_TEXTS.append(text)
    return key


def _call_end(e: str, at: int) -> int:
    """The end of the call whose `(` stands just ahead of `at`."""
    depth = 1
    while at < len(e) and depth:
        depth += (e[at] == '(') - (e[at] == ')')
        at += 1
    return at


_WAVE_UNIFORM = re.compile(
    r'\btensorforge::wave_uniform\s*<\s*(\d+)\s*(?:,[^<>()]*)?>\s*\(')


def _wave_reads(e: str) -> str:
    """Every `tensorforge::wave_uniform<Lanes>(v)` of `e` as
    `WAVE_UNIFORM(Lanes, key)`, with `key` naming the text of `v`."""
    out, at = [], 0
    while True:
        m = _WAVE_UNIFORM.search(e, at)
        if m is None:
            out.append(e[at:])
            return ''.join(out)
        j = _call_end(e, m.end())
        key = _text_key(e[m.end():j - 1])
        out.append(f'{e[at:m.start()]}WAVE_UNIFORM({m.group(1)}, {key})')
        at = j


#: AMD's matrix instructions, as the builtins the generator calls
#: (`amd.catalog.MatrixOp.callee`), and the masked merges of `hip.h`.
_WAVE_CALL = re.compile(
    r'\b(?:__builtin_amdgcn_(?P<matrix>(?:mfma|wmma)_\w+)'
    r'|tensorforge::(?P<merge>dppUpdate|laneMerge)\s*<(?P<masks>[^<>()]*)>)'
    r'\s*\(')


def _wave_calls(e: str) -> str:
    """Every matrix instruction of `e` as `MATRIX("mfma_...", key)` and
    every masked merge as `MERGE("dppUpdate", masks, key)`, with `key`
    naming the text of the arguments -- other lanes of the wave are asked
    for theirs -- and `masks` that of the template's."""
    out, at = [], 0
    while True:
        m = _WAVE_CALL.search(e, at)
        if m is None:
            out.append(e[at:])
            return ''.join(out)
        j = _call_end(e, m.end())
        key = _text_key(e[m.end():j - 1])
        out.append(e[at:m.start()] + (
            f'MATRIX("{m.group("matrix")}", {key})' if m.group('matrix') else
            f'MERGE("{m.group("merge")}", {_text_key(m.group("masks"))}, '
            f'{key})'))
        at = j


def _dpp_source(ctrl: int):
    """The lane whose value DPP control `ctrl` hands lane `l`, both counted
    in the wave ("AMD Instinct MI300" instruction set architecture, table
    93): a permutation of each quad, a rotation of each row of sixteen, or
    one lane of the row for all of it."""
    if 0 <= ctrl <= 0xff:
        return lambda l: (l & ~3) + (ctrl >> 2 * (l & 3) & 3)
    if 0x121 <= ctrl <= 0x12f:
        return lambda l: (l & ~15) + (l - (ctrl & 15)) % 16
    if 0x150 <= ctrl <= 0x15f:
        return lambda l: (l & ~15) + (ctrl & 15)
    raise Abort(f'DPP control {ctrl:#x} is not modeled')


class _Merge(NamedTuple):
    """A masked merge of `hip.h`: what is merged and what it is merged into,
    as expressions; the lane of the wave a lane reads the first from; and
    whether a lane takes it."""
    value: str
    into: str
    source: Any
    taken: Any


@functools.lru_cache(maxsize=None)
def _merge_call(which: str, masks: str, text: str) -> _Merge:
    """`dppUpdate<ctrl, rows, banks, bound>(value, into)`, a DPP move that
    writes where both masks take the lane -- bit `r` of `rows` the sixteen
    lanes from `16 r` of the wave on, bit `b` of `banks` the four from `4 b`
    on of every row ("AMD Instinct MI300" instruction set architecture, the
    fields of VOP_DPP) -- or `laneMerge<mask>(value, into)`, a select by lane
    of the wave."""
    # The commas of nested template arguments are not the call's.
    held = re.sub(r'(\w)<([^<>()]*)>', lambda m: (
        f'{m.group(1)}<{m.group(2)}>'.replace(',', '\0')), text)
    args = [a.replace('\0', ',').strip() for a in _top_level(held, ',')]
    numbers = [int(re.sub(r'[uUlL]+$', '', x.strip()), 0)
               for x in masks.split(',')
               if x.strip() not in ('true', 'false')]
    if len(args) == 2 and which == 'laneMerge' and len(numbers) == 1:
        return _Merge(*args, lambda l: l, lambda l: numbers[0] >> l & 1)
    if len(args) == 2 and which == 'dppUpdate' and len(numbers) == 3:
        ctrl, rows, banks = numbers
        return _Merge(*args, _dpp_source(ctrl), lambda l: (
            rows >> l // 16 & banks >> l % 16 // 4 & 1))
    raise Abort(f'{which}<{masks}>({text}) is not modeled')


_REDUCTION = re.compile(
    r'\btensorforge::(?:reduction|reduceWave)\s*<'
    r'\s*tensorforge::ReductionOperation\s*<'
    r'[^<>]*,\s*tensorforge::Operation::(\w+)\s*>'
    r'\s*(?:,\s*(\d+)\s*,\s*(\d+)\s*(?:,[^<>()]*)?)?>\s*\(')


def _fold_reads(e: str) -> str:
    """Every `tensorforge::reduction<ReductionOperation<T, Op>, Block,
    Subblock, T>(v)` of `e` as `REDUCE("Op", Block, Subblock, key)`, with
    `key` naming the text of `v` as `_wave_reads` does, and every
    `tensorforge::reduceWave<ReductionOperation<T, Op>>(v)` as
    `REDUCEWAVE("Op", key)`."""
    out, at = [], 0
    while True:
        m = _REDUCTION.search(e, at)
        if m is None:
            out.append(e[at:])
            return ''.join(out)
        j = _call_end(e, m.end())
        key = _text_key(e[m.end():j - 1])
        run = f', {m.group(2)}, {m.group(3)}' if m.group(2) else ''
        out.append(f'{e[at:m.start()]}REDUCE{"" if run else "WAVE"}'
                   f'("{m.group(1)}"{run}, {key})')
        at = j


_LANE_READ = re.compile(
    r'\btensorforge::(?:readlane|broadcast\s*<\s*(\d+)\s*,\s*(\d+)\s*,'
    r'\s*(\d+)\s*>|movdpp16(?:Kept)?\s*<\s*(\d+)\s*>'
    r'|swap\s*<\s*(\d+)\s*>|gather\s*<\s*(\d+)\s*>)\s*\(')


def _lane_reads(e: str) -> str:
    """Every `tensorforge::readlane(v, L)` of `e` as `READLANE(v, L)`,
    every `tensorforge::gather<Block>(v, L)` as `GATHER(v, Block, L)`, every
    `tensorforge::broadcast<Block, Subblock, Lane>(v)` as
    `BROADCAST(v, Block, Subblock, Lane)`, every
    `tensorforge::movdpp16<Row>(v)`, kept or not, as `ROWSHARE(v, Row)`, and
    every `tensorforge::swap<Block>(v)` as `SWAP(v, Block)`:
    `v` as the name it is, in quotes, or as the key of its text where it is
    an expression, as `_wave_reads` hands one over.  Either way not as a
    value: by the time Python evaluated it, it would hold this lane's copy,
    which is the one thing the call is not asking for."""
    out, at = [], 0
    while True:
        m = _LANE_READ.search(e, at)
        if m is None:
            out.append(e[at:])
            return ''.join(out)
        depth, j, cut = 1, m.end(), None
        while j < len(e) and depth:
            depth += (e[j] == '(') - (e[j] == ')')
            if e[j] == ',' and depth == 1:
                cut = j
            j += 1
        gathered = m.group(6)
        named = gathered is not None or not any(m.groups())
        if named:
            text, lane = e[m.end():cut].strip(), e[cut + 1:j - 1].strip()
        else:
            text = e[m.end():j - 1].strip()
        if re.fullmatch(r'\w+', text):
            ref = f'"{text}"'
        else:
            ref = str(_text_key(text))
        if gathered is not None:
            call = f'GATHER({ref}, {gathered}, {_lane_reads(lane)})'
        elif named:
            call = f'READLANE({ref}, {lane})'
        elif m.group(4) is not None:
            call = f'ROWSHARE({ref}, {m.group(4)})'
        elif m.group(5) is not None:
            call = f'SWAP({ref}, {m.group(5)})'
        else:
            call = (f'BROADCAST({ref}, {m.group(1)}, {m.group(2)}, '
                    f'{m.group(3)})')
        out.append(e[at:m.start()] + call)
        at = j


#: What `tensorforge::ReductionOperation<T, Op>::applyOperation` does, by
#: the operation's name (`include/tensorforge_device/base.h`).
_FOLDS = {
    'Add': lambda a, b: a + b,
    'Mul': lambda a, b: a * b,
    'Min': lambda a, b: b if b < a else a,
    'Max': lambda a, b: b if a < b else a,
    'And': lambda a, b: a & b,
    'Or': lambda a, b: a | b,
    'Xor': lambda a, b: a ^ b,
}


def _pick(count, mult, *values):
    """`tensorforge::pick<count>(mult, values...)`."""
    if len(values) != int(count) or not 0 <= int(mult) < len(values):
        raise Abort(f'pick<{count}>({mult}, ...) among {len(values)} values')
    return values[int(mult)]


def _buffer_load(count, size, resource, index, keep=True):
    """`tensorforge::bufferLoad<T, count>(resource, index, keep)`: `count`
    elements of `size` bytes from element `index` of the resource, zero
    where `keep` is false and of those that lie past it (`_Resource`)."""
    if not isinstance(resource, _Resource) or not size:
        raise Abort(f'a buffer read through {resource!r} of {size} B')
    at = int(index)
    values = [resource.base[at + k]
              if resource.inside(at + k, int(size), keep) else 0.0
              for k in range(int(count))]
    return values[0] if int(count) == 1 else Vec(values)


def _same(a, b) -> bool:
    """Whether two lanes hold the same value: a pointer by where it points."""
    if isinstance(a, Ptr) and isinstance(b, Ptr):
        return (a.base, a.off) == (b.base, b.off)
    return a == b


#: A function with its namespace, which is not that of TensorForge's own, and
#: the types that a template is given, ahead of what it is called with.
_CALLED = re.compile(r'(?<![\w:])(?!tensorforge::)\w+(?:::\w+)+(?:<[^<>()]*>)?'
                     r'(?=\s*\()')


def python_name(function: str) -> str:
    """The name in a lane's environment of a function that somebody writes and
    the kernel calls (`Op.FUNCTION`)."""
    return function.split('<')[0].replace('::', '__')


def _py(expr: str) -> str:
    """Translate a C expression into a Python one."""
    e = expr
    # `base.h`'s integer literals: `0_i64` is the null a pointer table holds
    # for a masked element (`compute.multi_element`).
    e = re.sub(r'\b(\d+)_i(?:32|64)\b', r'\1', e)
    # A float literal's suffix, and only a literal's: a name may end in a
    # digit and an `f` as well -- a table named by its numbers' digest,
    # `tf_ellw_..c0f` -- which a rule on the last digit alone cut short.
    e = re.sub(r'(?<![\w.])(\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)'
               r'[fF]\b', r'\1', e)
    # An integer suffix says which type the literal has, which Python's
    # integers do not care about: `0u` is the `0` a `size_t` select holds,
    # and `0x0000ffffu` the mask of a warp barrier.
    e = re.sub(r'\b(0[xX][0-9a-fA-F]+|\d+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b',
               r'\1', e)
    # An address as a number: a null pointer's is 0, which the others' is not.
    e = re.sub(r'\breinterpret_cast\s*<\s*(?:std::)?u?int64_t\s*>\s*(?=\()',
               'WORD', e)
    e = re.sub(r'\b(?:static_cast|reinterpret_cast|const_cast)\s*<[^>]*>\s*', '', e)
    # the C-style cast to a memory-space pointer a global window is bound
    # through: `(tensorforge::SpacePtrRestrict<double, ...>)&m0[...]`
    e = re.sub(r'\(\s*tensorforge::\w+<[^()]*>\s*(?:const\s*)?\)\s*', '', e)
    # AMD's matrix instructions and masked merges, their operands' texts by
    # key (`Interp._matrix`, `Interp._merge`): ahead of every rewrite that
    # would reach into them.
    e = _wave_calls(e)
    # `wave_uniform<Lanes>(v)` reads the first lane's copy of a value every
    # lane of the wave holds alike.  Its text is handed over by a key, since
    # the rewrites below would reach into a string, and evaluated by
    # `Interp._wave_uniform` in every lane of the wave: they have to agree.
    e = _wave_reads(e)
    # `reduction<..., Block, Subblock, T>(v)`, the all-reduce over the lanes
    # of a block (`Interp._reduce`): its text by key, as above.
    e = _fold_reads(e)
    # The lane that takes to memory what `reduceWave` made
    # (`launch_reduction.h`).
    e = re.sub(r'\btensorforge::leadsWave\s*\(\s*\)', 'LEADSWAVE()', e)
    # `pick<G>(m, a, b, ...)`: multiplication `m`'s value among `G`.
    e = re.sub(r'\btensorforge::pick\s*<\s*(\d+)\s*>\s*\(', r'PICK(\1, ', e)
    # `opaqueZero()`, the zero an `asm volatile` hands over so that an
    # address is formed where it is read (`hip.h`): zero.
    e = re.sub(r'\btensorforge::opaqueZero\s*\(\s*\)', '0', e)
    # `opaqueZeroAfter(x)`: zero as well, after `x` (`hip.h`), a name or an
    # expression the emitter inlined.
    e = re.sub(r'\btensorforge::opaqueZeroAfter\s*\(', 'ZEROAFTER(', e)
    # `opaque(x)`, `x` an `asm volatile` hands back unchanged (`hip.h`).
    e = re.sub(r'\btensorforge::opaque\s*\(', '(', e)
    # `bufferLoad<T, N>(r, i, keep)`: `N` elements of `T` through the
    # resource `r` (`_buffer_load`), the element's size said here.  A third
    # template argument is a request of the caches, never a value.
    e = re.sub(r'\btensorforge::bufferLoad\s*<\s*([\w:]+)\s*'
               r'(?:,\s*(\d+)\s*(?:,\s*(?:true|false)\s*)?)?>\s*\(',
               lambda m: (f'BUFLOAD({m.group(2) or 1}, '
                          f'{_BUFFER_ELEMENT.get(m.group(1), 0)}, '), e)
    e = re.sub(r'\b__ldc[gs]\s*\(\s*&', 'DEREF(', e)
    # A load under an L2 policy (`tensorforge::ldL2<P>`): a policy, never a
    # value.
    e = re.sub(r'\btensorforge::ldL2\s*<\s*[\w:]+\s*>\s*\(\s*&', 'DEREF(', e)
    e = re.sub(r'\b__ldg\s*\(\s*&', 'DEREF(', e)
    e = re.sub(r'\b__builtin_nontemporal_load\s*\(\s*&', 'DEREF(', e)
    # `readlane(v, L)` reads lane `L`'s copy of `v`, and `broadcast<Block,
    # Subblock, Lane>(v)`, the template form the operand broadcast takes on
    # a narrow extent, the copy of a lane `_broadcast` resolves, since which
    # lane it reads depends on the reading lane's own index.  `v` a name, or
    # an expression the emitter inlined (`_lane_reads`).  `gather<Block>(v,
    # L)` is the same with `L` a value of each lane's own
    # (`MultilinearInstruction._ell_plan`, a shuffle's `engines.
    # RELAYOUT_STRATEGIES`).
    e = _lane_reads(e)
    # `tensorforge::fma(a, b, c)`, the vector FMA CUDA's lexic names so that
    # sm_100 can pair it.  The same `a * b + c` the infix spelling computes.
    e = re.sub(r'\btensorforge::fma\s*\(', 'FMA(', e)
    # The access of 16 bytes that holds an address, or one behind it, and
    # where in it the address lies (`cuda.h`, `Interp._place`).
    e = re.sub(r'\btensorforge::placeInAccess\s*<\s*(\d+)\s*>\s*\(',
               r'PLACE(\1, ', e)
    e = re.sub(r'\btensorforge::covering\s*<\s*(\d+)\s*,\s*(\d+)\s*>\s*\(',
               r'COVERING(\1, \2, ', e)
    # The address of a warp's quarter of tensor memory's lanes (`cuda.h`).
    e = re.sub(r'\btensorforge::tmemWarpAddress\s*\(', 'TMEMADDR(', e)
    # The lane `elect.sync` picks among its warp's (`cuda.h`,
    # `Interp._elect`).
    e = re.sub(r'\btensorforge::electOne\s*\(\s*\)', 'ELECT()', e)
    # The high-order tile's next tile, a claim's answer or the static
    # stride's (`cuda.h`, `Interp._tile_next`).
    e = re.sub(r'\btensorforge::tileNext\s*\(', 'TILENEXT(', e)
    # The math library's `fma(a, b, c)` a lexic spells for an FMA the compiler
    # is to keep where it stands (`Lexic.fused_fma`): the same arithmetic.
    e = re.sub(r'(?<![\w:])fma\s*\(', 'FMA(', e)
    # The standard library's functions, which the environment holds by their
    # own names.
    e = re.sub(r'\bstd::(?=\w+\s*\()', '', e)
    # The reinterpretations between a float and a TF32 register: the oracle
    # holds a TF32 half as the float it stands for (`Interp._mma`), so both
    # are the value itself.
    e = re.sub(r'\b__(?:float_as_uint|uint_as_float)\s*\(', '(', e)
    # A function in a namespace of its own is one that somebody writes: in the
    # environment by its name with `__` for `::`.
    e = _CALLED.sub(lambda m: python_name(m.group()), e)
    e = e.replace('&&', ' and ').replace('||', ' or ')
    e = re.sub(r'(?<![=!<>&|])!(?!=)', ' not ', e)
    # `*(SomeVecType*)&p[i]` -> `VLOAD(ADDR(p, i), N)`.  Done before the
    # `&p[i]` rewrite below so the address form is still intact to match on.
    def _vec_width(ty: str) -> int:
        m = re.search(r'<[^,>]*,\s*(\d+)\s*>', ty) or re.search(r'(\d)\s*$', ty.strip())
        return int(m.group(1)) if m else 1
    pat = re.compile(r'\*\s*\(([^()]*?)\s*\*\)\s*&(\w+)\[')
    out, i = [], 0
    while i < len(e):
        m = pat.match(e, i)
        if not m:
            out.append(e[i]); i += 1; continue
        depth, j = 1, m.end()
        while j < len(e) and depth:
            depth += (e[j] == '[') - (e[j] == ']')
            j += 1
        out.append(f'VLOAD({_vec_width(m.group(1))}, {m.group(2)}, '
                   + e[m.end():j - 1] + ')')
        i = j
    e = ''.join(out)
    # A pointer cast to its element type's plain pointer, which a merged
    # run's member is where the language types memory spaces: `(v == 0) ?
    # (const double *)glb_m3 : ...` -- the pointer itself.
    e = re.sub(r'\(\s*(?:const\s+)?(?:float|double)\s*(?:const\s*)?\*\s*\)\s*',
               '', e)
    # `packBF16x4(v)`, `packBF16x8(lo, hi)` and `packBF16x16`: the upper halves
    # of floats as a vector of BF16 (`hip.h`), here of the numbers they are,
    # whatever type its elements have.
    e = re.sub(r'\btensorforge::packBF16x(4|8|16)\s*(?:<\s*\w+\s*>\s*)?\(',
               r'PACKBF16(\1, ', e)
    # A vector value-initialized inside an expression -- the zero a guarded
    # wide read selects where its guard fails, `g ? *(VectorT<float, 4>*)&p[i]
    # : tensorforge::VectorT<float, 4>{}` -- is that many zeros; with numbers
    # in the braces it is the literal below, its type said once more.
    e = re.sub(r'\btensorforge::Vector(?:Relaxed)?T\s*<[^<>]*?,\s*(\d+)\s*>'
               r'\s*\{\s*\}',
               lambda m: 'VEC(' + ', '.join(['0.0'] * int(m.group(1))) + ')',
               e)
    e = re.sub(r'\btensorforge::Vector(?:Relaxed)?T\s*<[^<>]*>\s*(?=\{)', '',
               e)
    # `{a, b}` in an expression is a vector literal.  A bare `{}` is
    # zero-initialization and is handled by `_DECL`, so it never reaches here.
    # What a function takes of a cell's rows (`base.h`) is one within a second
    # pair of braces.
    e = re.sub(r'\btensorforge::Numbers\s*<[^<>]*>\s*\{\s*(\{[^{}]*\})\s*\}',
               r'\1', e)
    e = re.sub(r'\{\s*([^{}]+?)\s*\}', r'VEC(\1)', e)

    def _subscript(at):
        """The end of the subscript whose `[` stands just ahead of `at`."""
        depth, j = 1, at
        while j < len(e) and depth:
            depth += (e[j] == '[') - (e[j] == ']')
            j += 1
        return j

    out, i = [], 0                                    # &p[i] -> ADDR(p, i)
    while i < len(e):
        m = re.compile(r'&(\w+)\[').match(e, i)
        if not m:
            out.append(e[i]); i += 1; continue
        j = _subscript(m.end())
        first = e[m.end():j - 1]
        if j < len(e) and e[j] == '[':
            # `&p[e][i]`: entry `e` of a table of pointers, and slot `i` of
            # the array it points at.
            k = _subscript(j + 1)
            out.append(f'ADDR({m.group(1)}[{first}], ' + e[j + 1:k - 1] + ')')
            i = k
            continue
        out.append(f'ADDR({m.group(1)}, ' + first + ')')
        i = j
    e = ''.join(out)
    e = e.replace('true', 'True').replace('false', 'False')
    e = e.replace('nullptr', 'None')
    # ternary: rightmost ? : first, and only the group it sits in
    #
    # Taking everything before the `?` as the condition works for an
    # expression that *is* a ternary and for nothing else.  A select emitted
    # inside an fma reads `x + ((c) ? a : b) * y`, where the prefix is
    # `x + ((c` -- unbalanced, and the whole configuration aborts on an
    # expression that is perfectly well formed.  So the group is found from
    # the `?` outwards: back to the paren that opens it, forward to the one
    # that closes it.
    while '?' in e:
        q = e.rindex('?')

        depth = 0
        start = None
        inner = False          # this ternary is the true arm of another
        for i in range(q - 1, -1, -1):
            if e[i] == ')':
                depth += 1
            elif e[i] == '(':
                if depth == 0:
                    start = i
                    break
                depth -= 1
            elif depth == 0 and (e[i] == '?' or (
                    e[i] == ':' and e[i - 1:i + 1] != '::'
                    and e[i:i + 2] != '::')):
                # `a ? b : c ? d : e` is `a ? b : (c ? d : e)`
                start = i
                inner = e[i] == '?'
                break
        if start is None:
            start = -1

        depth = 0
        colon = None
        stop = None
        for i in range(q + 1, len(e)):
            if e[i] == '(':
                depth += 1
            elif e[i] == ')':
                if depth == 0:
                    stop = i
                    break
                depth -= 1
            elif e[i] == ':' and depth == 0 and colon is None:
                colon = i
            elif e[i] == ':' and depth == 0 and inner:
                stop = i                # the outer ternary's own `:`
                break
        if colon is None:
            raise Abort(f'unbalanced ternary in {expr!r}')
        if stop is None:
            stop = len(e)

        cond, a, b = e[start + 1:q], e[q + 1:colon], e[colon + 1:stop]
        e = e[:start + 1] + f'(({a}) if ({cond}) else ({b}))' + e[stop:]
    return e


def _cdiv(a, b):
    """`a / b` as C has it: between integers the quotient truncated toward
    zero, where Python's `/` is not an integer at all; between numbers by
    zero, where Python raises, infinity or no number.  A lane past the rows
    divides what stands in the padding."""
    if isinstance(a, int) and isinstance(b, int):
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _cmod(a, b):
    """`a % b` as C has it between integers: what is left of `_cdiv`'s
    quotient, signed like `a`, where Python's takes the sign of `b`."""
    if isinstance(a, int) and isinstance(b, int):
        return a - b * _cdiv(a, b)
    return a % b


#: What reads the registers of other lanes in a translated expression
#: (`_lane_reads`), and what the lanes do together (`_wave_reads`).
_TOGETHER = frozenset(('READLANE', 'GATHER', 'BROADCAST', 'ROWSHARE', 'SWAP',
                       'MERGE', 'REDUCE', 'REDUCEWAVE'))


class _CArithmetic(ast.NodeTransformer):
    """`/` and `%` of a translated expression through `_cdiv` and
    `_cmod`.  Which of the two meanings applies is the operands' type, and
    that is known when the expression is evaluated, not in its text.

    And no read of other lanes where the condition of a `?:`, or what is ahead
    of an `&&` or an `||`, decides whether a lane evaluates it: here the
    values are there all the same, but on a device the warp's shuffle is then
    run by some of its lanes -- on a GH200 it stops the launch."""

    def visit_IfExp(self, node):
        return self._decided(node, (node.body, node.orelse))

    def visit_BoolOp(self, node):
        return self._decided(node, node.values[1:])

    def _decided(self, node, parts):
        for part in parts:
            for call in ast.walk(part):
                if (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id in _TOGETHER):
                    raise Abort(f'{call.func.id} in {ast.unparse(node)!r}: '
                                f'only the lanes that a condition sends there '
                                f'run it')
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        self.generic_visit(node)
        name = {ast.Div: 'CDIV', ast.Mod: 'CMOD'}.get(type(node.op))
        if name is None:
            return node
        return ast.copy_location(
            ast.Call(ast.Name(name, ast.Load()), [node.left, node.right], []),
            node)


#: What a compiled expression finds besides a lane's own names.
_GLOBALS = {'__builtins__': {}, 'CDIV': _cdiv, 'CMOD': _cmod}


@functools.lru_cache(maxsize=None)
def _compiled(expr: str):
    """`expr` translated (`_py`) and compiled, once for every lane and
    every trip that evaluates it."""
    tree = _CArithmetic().visit(ast.parse(_py(expr).strip(), mode='eval'))
    return compile(ast.fix_missing_locations(tree), '<kernel>', 'eval')


#: The statements `Interp.assign` found to be a plain binding, sum or store:
#: the target, the index into it, the value -- none for a declaration without
#: one -- and whether it is added.  Which branch such a statement takes
#: depends on its text alone, and every lane and every trip of a loop runs it
#: again.
_PLAIN: Dict[str, Tuple[str, Optional[str], Optional[str], bool]] = {}

#: How many texts of statements or expressions stay read from one run to the
#: next.  A run of the space-time predictor of order 6 reads 130,000, which
#: hold 400 MB, and the kernel after it has few of them.
KEPT = 1 << 16


def _let_go(lanes: Sequence['Interp']) -> None:
    """The `lanes` of a run that is over.  What a lane names holds the lane,
    and so do the others it ran with, so by itself every value of theirs
    would stay until the collector comes by."""
    for lane in lanes:
        lane.env.clear()
        vars(lane).clear()


def _forget() -> None:
    """Drop what was read of the texts, behind a run after which that is of
    more than `KEPT`.  All of it at once: a translation names the texts it
    reads in other lanes by their keys (`_text_key`)."""
    if max(len(_PLAIN), _compiled.cache_info().currsize) <= KEPT:
        return
    for read in (_compiled, _mma_statement, _wgmma_statement, _dpp_statement,
                 _tile_statement, _matrix_arguments, _merge_call):
        read.cache_clear()
    for kept in (_PLAIN, _WAVE_TEXTS, _WAVE_KEYS):
        kept.clear()


#: The waits `Interp.ring_wait_pending` answers for.
_RING_WAITS = ('tensorforge::mbarrierWait', 'tensorforge::ldsRingWait')


#: How many expressions a lane may evaluate, a trip of a loop counted as one,
#: before the run is given up: a loop that does not end would hold it for good.
LIMIT = 400000


class Interp:
    def __init__(self, mem: Slot, env: Dict[str, object],
                 limit: int = LIMIT):
        self.mem = mem
        self.env = dict(env)
        self.budget = limit
        #: Which lane this is, for `Races`.
        self.lane = getattr(self.env.get('threadIdx'), 'x', 0)
        #: The lanes of a wave, which the masks of a merge count (`_merge`).
        self.wave = 64
        #: The CTA ids a launch-control queue hands this block (`_LaunchCursor`).
        self.launches: Tuple[int, ...] = ()
        #: wgmma products this lane issued and no commit closed yet, the
        #: groups committed and not retired (oldest first), and the value
        #: each register written by one in flight will hold, with how many
        #: products in flight write it (`_wgmma`, `_wgmma_wait`).
        self.wg_open: List[Tuple] = []
        self.wg_groups: List[List[Tuple]] = []
        self.wg_pending: Dict[Any, float] = {}
        self.wg_writers: Dict[Any, int] = {}
        #: By cursor: whether this lane noted an arrival through it since its
        #: last wait (`BulkCursor::pending`), and the phases of its mbarrier
        #: it waited for (`_mbarrier_wait`).
        self.mb_pending: Dict[str, bool] = {}
        self.mb_waits: Dict[str, int] = {}
        #: Element size per pointer name, from the type in its declaration.
        #: An async copy is measured in bytes and the memory here is untyped,
        #: so this is the only place the two can be reconciled.
        self.widths: Dict[str, int] = {}
        self.env['DEREF'] = lambda p, i=0: p[i] if isinstance(p, Ptr) else p
        self.env['ADDR'] = _address
        self.env['WORD'] = lambda p: 0 if p is None else p
        #: The other lanes of the wave, set by `Lockstep`.  Empty for a
        #: single-lane run, where a cross-lane read has no defined answer and
        #: says so instead of quietly returning this lane's copy.
        self.peers: List['Interp'] = []
        #: The run this lane takes part in, set by `Lockstep`.
        self.lockstep: Optional['Lockstep'] = None
        self.env['READLANE'] = self._readlane
        self.env['BROADCAST'] = self._broadcast
        self.env['GATHER'] = self._gather
        self.env['ROWSHARE'] = self._row_share
        self.env['SWAP'] = self._swap
        self.env['MERGE'] = self._merge
        self.env['MATRIX'] = self._matrix
        self.env['PACKBF16'] = _pack_bf16
        self.env['__popc'] = lambda word: (int(word) & 0xffffffff).bit_count()
        self.env['WAVE_UNIFORM'] = self._wave_uniform
        self.env['ELECT'] = self._elect
        self.env['REDUCE'] = self._reduce
        self.env['REDUCEWAVE'] = self._reduce_wave
        self.env['LEADSWAVE'] = lambda: (not self._whole_wave()
                                         or self.lane % self.wave == 0)
        self.env['PICK'] = _pick
        self.env['BUFLOAD'] = _buffer_load
        self.env['VEC'] = lambda *xs: Vec(xs)
        self.env['FMA'] = lambda a, b, c: a * b + c
        self.env['ZEROAFTER'] = lambda value: 0
        # `tensorforge::tmemWarpAddress`: the lane 32 (w % 4) of the warp w
        # this thread is in, in the address's upper half.
        self.env['TILENEXT'] = self._tile_next
        self.env['TMEMADDR'] = lambda base, column: (
            int(base) + ((32 * ((self.lane // 32) % 4)) << 16) + int(column))
        self.env['VLOAD'] = self._vector
        self.env['PLACE'] = self._place
        self.env['COVERING'] = lambda n, ahead, p: self._vector(
            n, p, n * ahead - self._place(n, p))
        for fn in ('min', 'max', 'abs'):
            self.env[fn] = __builtins__[fn] if isinstance(__builtins__, dict) \
                else getattr(__builtins__, fn)
        self.env['fabs'] = abs
        # The libraries spell an elementwise `max`/`min` of floating-point
        # numbers this way.
        self.env['fmax'] = self.env['max']
        self.env['fmin'] = self.env['min']

        def exp(x):
            # Past the largest double, what `std::exp` gives: infinity.
            try:
                return math.exp(x)
            except OverflowError:
                return math.inf

        def log(x):
            # Of a test's numbers, some of which are not positive.
            return math.log(x if x > 0 else abs(x) + 1e-9)
        for name, fn in (('sqrt', lambda x: abs(x) ** 0.5), ('exp', exp),
                         ('log', log),
                         ('pow', lambda a, b: abs(a) ** b),
                         ('tanh', math.tanh), ('sin', math.sin),
                         ('cos', math.cos), ('erf', math.erf)):
            self.env[name] = fn
        # The neutral element a max- or min-fold starts from (`<cmath>`'s
        # macro).
        self.env['INFINITY'] = math.inf

    def _readlane(self, name, lane):
        """Lane `lane`'s copy of `name` -- or, where `name` is the key of a
        text (`_lane_reads`), what that text comes to in lane `lane`.

        Requires a lockstep run: the lanes have to have reached this point
        together, or the peer's binding is from a different statement.  In a
        single-lane run there are no peers and this aborts rather than
        returning the local copy -- a cross-lane read that silently reads
        across nothing is how a broadcast disappears from the model without
        anything noticing.
        """
        lane = int(lane)
        if not self.peers:
            raise Abort(f'readlane({name!r}, {lane}) outside a lockstep run')
        if not 0 <= lane < len(self.peers):
            raise Abort(f'readlane({name!r}, {lane}): no such lane')
        peer = self.peers[lane]
        if not isinstance(name, str):
            return peer.ev(_WAVE_TEXTS[int(name)])
        if name not in peer.env:
            # The lane was masked off where this value was defined.  On the
            # hardware the register holds whatever it held before, which is
            # not something to invent a number for.
            raise Abort(f'readlane({name!r}, {lane}): lane {lane} never '
                        f'defined it -- it was masked off there')
        return peer.env[name]

    def _reduce(self, op: str, block: int, subblock: int, key: int):
        """`tensorforge::reduction<ReductionOperation<T, op>, block,
        subblock, T>(text)`, the text `key` names, for this lane: the fold
        of every `subblock`-th lane of this lane's run of `block` lanes, as
        `include/tensorforge_device/cuda.h` computes it -- a butterfly that
        combines with the lane at distance `block / 2` first, down to
        `subblock`, in that order, which a floating-point sum depends on;
        a vote for a flag.  Every lane of the run has to take part: the
        hardware's exchange reads a register of each.  Once per statement
        and run of lanes (`Lockstep.wave_cache`)."""
        fold = _FOLDS.get(op)
        run = self.lockstep
        if fold is None:
            raise Abort(f'reduction over {op!r}')
        if run is None:
            raise Abort(f'reduction<{op}> outside a lockstep run')
        block, subblock = int(block), int(subblock)
        me = self.env['threadIdx']
        group = (me.y, me.z, me.x // block)
        cached = run.wave_cache.get(('reduce', group, block, subblock, key))
        if cached is None:
            text = _WAVE_TEXTS[int(key)]
            values = {}
            for it in run.current:
                t = it.env['threadIdx']
                if (t.y, t.z, t.x // block) == group:
                    values[t.x] = it.ev(text)
            if len(values) != block:
                raise Abort(f'reduction<{op}, {block}> over {len(values)} '
                            f'lanes taking part')
            if all(isinstance(v, bool) for v in values.values()):
                if op not in ('And', 'Or'):
                    raise Abort(f'reduction<{op}> of flags')
                cached = {}
                for x in values:
                    mine = [values[y] for y in values
                            if y % subblock == x % subblock]
                    cached[x] = all(mine) if op == 'And' else any(mine)
            else:
                cached = dict(values)
                step = block // 2
                while step >= subblock:
                    cached = {x: fold(v, cached[x ^ step])
                              for x, v in cached.items()}
                    step //= 2
            run.wave_cache[('reduce', group, block, subblock, key)] = cached
        return cached[me.x]

    def _whole_wave(self) -> bool:
        """`tensorforge::wholeWave()`: whether the block has all the lanes of
        this one's wave."""
        block = self.env['blockDim']
        return (self.lane | self.wave - 1) < block.x * block.y * block.z

    def _reduce_wave(self, op: str, key: int):
        """`tensorforge::reduceWave<ReductionOperation<T, op>>(text)`, the
        text `key` names: `op` over the lanes of this one's wave, all of which
        have to take part, or what the lane holds itself where the block does
        not have them all (`launch_reduction.h`)."""
        run, text = self.lockstep, _WAVE_TEXTS[int(key)]
        if not self._whole_wave():
            return self.ev(text)
        if run is None:
            raise Abort(f'reduceWave<{op}> outside a lockstep run')
        wave = self.lane // self.wave
        if ('all', wave, key) not in run.wave_cache:
            values = [it.ev(text) for it in run.current
                      if it.lane // self.wave == wave]
            if len(values) != self.wave:
                raise Abort(f'reduceWave<{op}> over {len(values)} lanes of '
                            f'{self.wave}')
            run.wave_cache[('all', wave, key)] = functools.reduce(
                _FOLDS[op], values)
        return run.wave_cache[('all', wave, key)]

    def _wave_uniform(self, lanes: int, key: int):
        """`tensorforge::wave_uniform<lanes>(text)`, the text `key` names:
        its value in the first lane of this lane's `lanes`, which every lane
        of them that executes it holds alike.

        Checked rather than taken on trust: the lanes of the run that take
        part are asked for their copies, and a value they do not agree on is
        an `Abort`, since the hardware would hand every lane the first one's.
        Once per statement and group of lanes (`Lockstep.wave_cache`).  A
        lane run on its own has nothing to ask, and takes its own.
        """
        text = _WAVE_TEXTS[int(key)]
        run = self.lockstep
        if run is None:
            return self.ev(text)
        lanes = int(lanes)
        group = self.lane // lanes
        cached = run.wave_cache.get((group, lanes, key), self)
        if cached is not self:
            return cached
        values = [it.ev(text) for it in run.current
                  if it.lane // lanes == group]
        if any(not _same(v, values[0]) for v in values[1:]):
            raise Abort(f'wave_uniform<{lanes}>({text}): the lanes of the wave '
                        f'hold different values')
        run.wave_cache[(group, lanes, key)] = values[0]
        return values[0]

    def _elect(self) -> bool:
        """`tensorforge::electOne()`: whether this lane is the one
        `elect.sync` picks among its warp's -- here the warp's lowest; the
        kernels do not depend on which, the lane picked issuing and
        committing all of a trip's products (`multi_element`).  The full
        mask asks every lane of the warp to execute it together: a warp some
        of whose lanes the run has not brought here is an `Abort`, as the
        instruction is undefined then.  Once per statement and warp
        (`Lockstep.wave_cache`).  A lane run on its own is its warp's one."""
        if self.lockstep is None:
            return True
        run = self.lockstep
        warp = self.lane // Races.WARP
        picked = run.wave_cache.get(('elect', warp))
        if picked is None:
            lanes = [it.lane for it in run.current
                     if it.lane // Races.WARP == warp]
            if len(lanes) != Races.WARP:
                raise Abort(f'elect.sync in {len(lanes)} lanes of warp '
                            f'{warp}: its full mask asks for all '
                            f'{Races.WARP}')
            picked = run.wave_cache[('elect', warp)] = min(lanes)
        return self.lane == picked

    def _broadcast(self, name: str, block: int, subblock: int, lane: int):
        """`tensorforge::broadcast<Block, Subblock, Lane>(name)` for this lane.

        Modeled from the definition in `include/tensorforge_device/cuda.h`
        rather than from what it is used for.  The degenerate case returns the
        lane's own copy; otherwise it is a `__shfl_sync` with a *width*, which
        splits the warp into segments of `Block` lanes and resolves the source
        within the caller's own segment:

            src = (L // Block) * Block
                  + ((Subblock * Lane + L % Subblock) % Block)

        `L` is the lane's place in the warp or the wave, so a segment wider
        than the multiplication reaches the lanes of the next one (`_moved`):
        two multiplications of a wave of AMD's that hold half of an operator
        each read both halves.

        Without this the narrow extents -- the ones whose operand broadcast
        takes the template form -- would have no numerical coverage at all:
        every such case would abort, and an abort that a caller turns into a
        skip looks exactly like a pass.
        """
        block, subblock, lane = int(block), int(subblock), int(lane)
        self._within_wave('broadcast', block)
        if block == 1 or block == subblock:
            if not isinstance(name, str):
                return self.ev(_WAVE_TEXTS[int(name)])
            if name not in self.env:
                raise Abort(f'broadcast({name!r}): not defined in this lane')
            return self.env[name]
        me = self.lane
        return self._moved(name, me // block * block
                           + (subblock * lane + me % subblock) % block)

    def _gather(self, name: str, block: int, lane):
        """`tensorforge::gather<Block>(name, lane)` for this lane: lane
        `lane` of this lane's own run of `Block` lanes, as `__shfl_sync`
        with a width resolves it (`include/tensorforge_device/cuda.h`) and
        `ds_bpermute` (`hip.h`) -- a run of the warp's or the wave's lanes,
        whichever multiplications they compute for (`_moved`)."""
        block = int(block)
        self._within_wave('gather', block)
        return self._moved(name,
                           self.lane // block * block + int(lane) % block)

    def _within_wave(self, what: str, block: int) -> None:
        """What `hip.h` asserts of a shuffle over runs of `block` lanes: the
        lanes of one wave are all it reaches."""
        if block > self.wave:
            raise Abort(f'{what}<{block}> over a wave of {self.wave}')

    def _moved(self, name, lane: int):
        """What lane `lane` of the block hands a move or a shuffle.  Either
        reads the lanes of the warp or the wave, whichever multiplication they
        compute for: a narrow one reaches into the others' -- on purpose where
        an MFMA of several blocks leaves each of them a part of every other's
        result (`amd.reorder`).

        The lane has to take part.  One the mask holds off hands nothing over
        -- a DPP move and `ds_bpermute` read zero from it, `__shfl_sync`
        leaves the result undefined -- where `v_readlane` reads the register
        whatever the mask (`_readlane`).  A broadcast under a guard its source
        lane does not pass is such a read, and aborts."""
        lock = self.lockstep
        if lock is None:
            raise Abort(f'a move of {name!r} outside a lockstep run')
        lanes = lock.wave_cache.get('lanes')
        if lanes is None:
            lanes = lock.wave_cache['lanes'] = {it.lane: it
                                                for it in lock.current}
        if lane not in lanes:
            what = name if isinstance(name, str) else _WAVE_TEXTS[int(name)]
            raise Abort(f'a move of {what!r} reads lane {lane} of the block, '
                        f'which does not execute it')
        peer = lanes[lane]
        return peer._readlane(name, peer.env['threadIdx'].x)

    def _row_share(self, name, row: int):
        """`tensorforge::movdpp16<row>(name)` for this lane, kept or not:
        what lane `row` of its row of sixteen holds (`hip.h`:
        `row_newbcast:n` on CDNA, `row_share:n` from gfx10 on).  The rows are
        the wave's, sixteen lanes of the block from every sixteenth on."""
        return self._moved(name, (self.lane & ~15) + int(row))

    def _swap(self, name, block: int):
        """`tensorforge::swap<block>(name)` for this lane: the lane whose
        number differs in the bit of value `block / 2` -- the halves of every
        run of `block` lanes of the wave exchanged (`hip.h`)."""
        self._within_wave('swap', int(block))
        return self._moved(name, self.lane ^ int(block) // 2)

    def _merge(self, which: str, masks: int, key: int):
        """A masked merge of `hip.h` (`_merge_call`), for this lane."""
        merge = _merge_call(which, _WAVE_TEXTS[int(masks)],
                            _WAVE_TEXTS[int(key)])
        lane = self.lane % self.wave
        if not merge.taken(lane):
            return self.ev(merge.into)
        moved = merge.source(lane) - lane
        if not moved:
            return self.ev(merge.value)
        return self._moved(_text_key(merge.value), self.lane + moved)

    def _exchange(self, stmt: str, tile: _Tile, outs, ins) -> None:
        """A tile exchange of `hip.h` (`_tile_statement`): every output from
        what the lanes hold before it, in place or not.  Every lane it reads
        has to take part, as a DPP instruction asks (`_moved`); the runs
        of four and sixteen lanes are the wave's."""
        lock = self.lockstep
        if lock is None:
            raise Abort(f'a tile exchange outside a lockstep run: {stmt!r}')
        if tile.wave not in (0, self.wave):
            raise Abort(f'an exchange over a wave of {tile.wave} in one of '
                        f'{self.wave}: {stmt!r}')
        held = lock.wave_cache.get(('tile', stmt))
        if held is None:
            held = {it.lane: [it.ev(text) for text in ins]
                    for it in lock.current}
            lock.wave_cache[('tile', stmt)] = held
        for r, text in enumerate(outs):
            which, lane = tile.source(r, self.lane)
            if lane not in held:
                raise Abort(f'a tile exchange in lane {self.lane} reads lane '
                            f'{lane}, which does not run it: {stmt!r}')
            self._store_register(self._register(text), held[lane][which])

    def _matrix(self, name: str, key: int):
        """One of AMD's matrix instructions, for this lane: its registers of
        D, `C + A B`, from what every lane of the wave hands in -- once per
        statement and wave (`Lockstep.wave_cache`).

        The wave is the instruction's, `op.wave` consecutive threads of the
        block, so the multiplications that share one take part together.  An
        MFMA runs for every lane whatever the mask ("AMD Instinct MI300"
        instruction set architecture, 7.1.2: it "ignores exec mask from MODE
        and forces it to 1 for all threads").  So it writes the registers of
        a lane that a condition holds off, which the compiler takes for
        untouched, and aborts here (`Lockstep.outside`).  A lane that has left
        the loop over the elements has nothing to lose, but it hands in what
        its registers happen to hold: a product that reads one aborts, and
        one that does not is as good as in a whole wave.  A WMMA wants the
        whole wave ("CDNA5" instruction set architecture, 7.12: "EXEC must be
        set to all 1's").  RDNA 3's holds A and B once in either half of it,
        and which copy a lane multiplies is said nowhere: they have to agree.

        Summed in double precision in the order of K, from C on: a check of
        which elements meet, not of how the hardware rounds."""
        from tensorforge.backend.instructions.compute.primitives.amd import (
            catalog)
        lock = self.lockstep
        if lock is None:
            raise Abort(f'{name} outside a lockstep run')
        (op, terms, copies), operands = _matrix_arguments(
            name, _WAVE_TEXTS[int(key)])
        wave = self.lane // op.wave
        result = lock.wave_cache.get(('matrix', wave, name, key))
        if result is None:
            held = {it.lane % op.wave: tuple(
                        _fragment(it.ev(text), fragment, name) for
                        text, fragment in zip(operands, (op.a, op.b, op.d)))
                    for it in lock.current if it.lane // op.wave == wave}
            if op.call is not catalog.Call.MFMA and len(held) != op.wave:
                raise Abort(f'{name} in {len(held)} of the wave\'s {op.wave} '
                            f'lanes')
            off = sorted(l for l in lock.outside if l // op.wave == wave)
            if off:
                raise Abort(f'{name} under a condition that holds off lane '
                            f'{off[0]} of its wave, whose registers it '
                            f'writes as well')
            for at, (slot, lane), (first, where) in copies:
                one, other = held[lane][at][slot], held[where][at][first]
                if one != other and (one == one or other == other):
                    raise Abort(f'{name} is given one element of '
                                f'{"AB"[at]} twice and not the same: {one} in '
                                f'lane {lane}, {other} in lane {where}')
            result = {}
            for lane, (_, _, start) in held.items():
                sums = []
                for total, products in zip(start, terms[lane]):
                    for (a, a_lane), (b, b_lane) in products:
                        if a_lane not in held or b_lane not in held:
                            raise Abort(
                                f'{name} in lane {lane} reads lanes {a_lane} '
                                f'and {b_lane} of the wave, not both of which '
                                f'run it')
                        total = total + held[a_lane][0][a] * held[b_lane][1][b]
                    sums.append(total)
                result[lane] = sums[0] if len(sums) == 1 else Vec(sums)
            lock.wave_cache[('matrix', wave, name, key)] = result
        return result[self.lane % op.wave]

    def _dpp(self, run: _DppRun, stmt: str) -> None:
        """AMD's fused DPP multiply-adds (`_dpp_statement`), for the lanes of
        this multiplication: `c += a' b` each, every lane its own `c`, `a'`
        the value `a` holds in lane `row` of the caller's quad (`fmacdpp4`,
        `quad_perm:[n,n,n,n]`), group of eight (`fmacdpp8`, `dpp8`) or row of
        sixteen (`fmacdpp16`, `row_newbcast:n` on CDNA, `row_share:n` from
        gfx10 on), as `hip.h` defines them -- the lanes counted from the
        multiplication's first, which starts such a run of the wave.

        Modeled from those definitions, not from what the emitter means by
        them, which is what makes it a check of the emitter.  The lanes run
        it together: once per statement and multiplication, each
        instruction reading what every lane holds before it, in the order
        written -- a block's later instruction sees the sums of the earlier
        ones, and its broadcast of an accumulator what the block wrote
        there (`dpp_block._schedule`).  Summed in double precision, as
        everything here.  A source lane that does not run the statement, or
        lies past the multiplication, aborts: what its register holds is not
        a value to invent.
        """
        lock = self.lockstep
        if lock is None:
            raise Abort(f'a DPP multiply-add outside a lockstep run: {stmt!r}')
        group = self.peers
        key = ('dpp', id(group), stmt)
        regs = lock.wave_cache.get(key)
        if regs is None:
            lanes = {it.env['threadIdx'].x: it for it in lock.current
                     if it.peers is group}
            names = list(dict.fromkeys(x for s in run.steps for x in s[:3]))
            regs = {lane: {x: it.ev(x) for x in names}
                    for lane, it in lanes.items()}
            for c, a, b, step, row in run.steps:
                if (self.lane - self.env['threadIdx'].x) % step:
                    raise Abort(f'a DPP multiply-add over runs of {step} '
                                f'lanes in a multiplication that starts '
                                f'inside one: {stmt!r}')
                sums = {}
                for lane in regs:
                    source = (lane // step) * step + row
                    if source not in regs:
                        raise Abort(f'a DPP multiply-add in lane {lane} reads '
                                    f'lane {source}, which does not run it: '
                                    f'{stmt!r}')
                    sums[lane] = regs[lane][c] + regs[source][a] * regs[lane][b]
                for lane, value in sums.items():
                    regs[lane][c] = value
            lock.wave_cache[key] = regs
        mine = regs[self.env['threadIdx'].x]
        for text in run.writes:
            am = re.match(r'^(\w+)\s*\[(.*)\]$', text)
            if am:
                self.env[am.group(1)][int(self.ev(am.group(2)))] = mine[text]
            elif re.match(r'^\w+$', text):
                self.env[text] = mine[text]
            else:
                raise Abort(f'a DPP multiply-add writes {text!r}')

    def _mma(self, mma: _Mma, stmt: str) -> None:
        """One `mma.sync`, for the warp this lane is in.

        The instruction is the warp's: every lane hands in its fragments
        and every lane gets its part of `D` back, so it is evaluated once
        per statement and warp, from the operands every lane holds before
        any of them has written its result (`Lockstep.wave_cache`).  The
        warp is the hardware's -- 32 consecutive threads of the block -- so
        the lanes of several multiplications that share one take part
        together, and a warp that is not whole at the statement aborts:
        the instruction is `.aligned`.

        The fragment layouts are PTX's, stated here from the ISA's tables
        rather than taken from the emitter, which is what makes this a check
        of it: lane `l` of the warp is `g = l / 4` and `t = l % 4`; register
        `i` of A holds row `g + 8 (i % (m / 8))`, column `t + 4 (i / (m /
        8))`; register `i` of B row `t + 4 i`, column `g`; register `i` of C
        and D row `g + 8 (i / 2)`, column `2 t + i % 2`.  That covers every
        shape the path issues: `m16n8k4` and `m16n8k8` in TF32, `m8n8k4`,
        `m16n8k4`, `m16n8k8` and `m16n8k16` in FP64.

        A TF32 operand is read as the instruction reads its register
        (`_tf32`); the products are summed in double precision, as every
        other sum of the oracle is.
        """
        run = self.lockstep
        if run is None:
            raise Abort(f'mma.sync outside a lockstep run: {stmt!r}')
        warp = self.lane // 32
        key = ('mma', warp, stmt)
        result = run.wave_cache.get(key)
        if result is None:
            lanes = {it.lane % 32: it for it in run.current
                     if it.lane // 32 == warp}
            if len(lanes) != 32:
                raise Abort(f'mma.sync with {len(lanes)} lanes of the warp '
                            f'taking part')
            m, n, k = mma.m, mma.n, mma.k
            mregs = m // 8
            if (m % 8 or n != 8 or len(mma.a) != m * k // 32
                    or len(mma.b) != k * n // 32 or len(mma.c) != m * n // 32
                    or len(mma.d) != len(mma.c)):
                raise Abort(f'mma.sync of a shape not modeled: {stmt!r}')
            read = _tf32 if mma.atype == 'tf32' else (lambda v: v)
            A = [[0.0] * k for _ in range(m)]
            B = [[0.0] * n for _ in range(k)]
            C = [[0.0] * n for _ in range(m)]
            for l, it in lanes.items():
                g, t = l // 4, l % 4
                for i, text in enumerate(mma.a):
                    A[g + 8 * (i % mregs)][t + 4 * (i // mregs)] = \
                        read(it.ev(text))
                for i, text in enumerate(mma.b):
                    B[t + 4 * i][g] = read(it.ev(text))
                for i, text in enumerate(mma.c):
                    C[g + 8 * (i // 2)][2 * t + i % 2] = it.ev(text)
            result = {}
            for l in lanes:
                g, t = l // 4, l % 4
                out = []
                for i in range(len(mma.d)):
                    r, c = g + 8 * (i // 2), 2 * t + i % 2
                    out.append(C[r][c] + sum(A[r][x] * B[x][c]
                                             for x in range(k)))
                result[l] = out
            run.wave_cache[key] = result
        for text, value in zip(mma.d, result[self.lane % 32]):
            am = re.match(r'^(\w+)\s*\[(.*)\]$', text)
            if am:
                self.env[am.group(1)][self.ev(am.group(2))] = value
            elif re.match(r'^\w+$', text):
                self.env[text] = value
            else:
                raise Abort(f'mma.sync writes {text!r}')

    def _register(self, text: str):
        """The register an operand expression names: a variable, or an
        element of an array -- as a key, and how to write it."""
        am = re.match(r'^(\w+)\s*\[(.*)\]$', text)
        if am:
            return (am.group(1), int(self.ev(am.group(2))))
        if re.match(r'^\w+$', text):
            return text
        raise Abort(f'wgmma writes {text!r}')

    def _store_register(self, key, value) -> None:
        if isinstance(key, tuple):
            self.env[key[0]][key[1]] = value
        else:
            self.env[key] = value

    def _wgmma_current(self, text: str):
        """What a product reads of the register `text` as C: the value a
        product in flight will leave there, where one writes it -- products
        of one shape accumulate in their order -- and its own value
        otherwise."""
        key = self._register(text)
        if key in self.wg_pending:
            return self.wg_pending[key]
        return self.ev(text)

    @staticmethod
    def _descriptor_operand(lanes, text: str, rows: int, k: int,
                            what: str, stmt: str, form: str = 'wgmma',
                            element: str = 'tf32'):
        """The `rows` x `k` operand the descriptor `text` names, as the
        warpgroup's lanes hold it -- alike, or the instruction has none to
        read -- from shared memory, by the canonical K-major layout its bits
        state (PTX ISA, "Asynchronous Warpgroup Level Matrix Shared Memory
        Layout" and "Matrix Descriptor Format"): core matrices of eight rows
        of 16 bytes, the leading byte offset (bits 16 to 29, in 16-byte
        units) between those next to each other along K and the stride byte
        offset (bits 32 to 45) between those next to each other along the
        rows; swizzled (bits 62 and 63), atoms of eight rows of 32, 64 or
        128 bytes, K along a row and the stride byte offset between atoms,
        each address's 16-byte chunk XORed with its row in the atom.  An
        element of a TF32 operand is four bytes, read as the instruction
        reads it (`_tf32`); of a BF16 one (`element`) two, a slot each
        (`_bf16`); at the address its slot has with the buffer at 0 -- the
        operand is placed on its atom.  (A BF16 slot's address is twice its
        number, where the arena's slots are four bytes: the same bits of
        the swizzle where the buffer starts on its atom in BF16 elements,
        as `IRBuilder.matrix_desc` asks of its placement.)  A BF16 operand
        in a buffer of four-byte words (`_MatrixDesc.unit`: the high-order
        tile's 6xBF16 operands) holds two terms a slot, the lower address in
        the low half (`_bf16_half`).  Returns the
        matrix and the slots read, for the check where the product is
        retired.

        tcgen05's format (`form`) the same but for its fixed bits -- 0b001
        from bit 46, the leading offset relative (bit 52 clear) -- and its
        swizzle, three bits from bit 61 ("tcgen05 Shared Memory
        Descriptor")."""
        descs = [it.ev(text) for it in lanes.values()]
        first = descs[0]
        if not isinstance(first, _MatrixDesc):
            raise Abort(f'wgmma {what} through no descriptor: {stmt!r}')
        if any(not isinstance(d, _MatrixDesc) or d.layout != first.layout
               or d.start.base != first.start.base
               or d.start.off != first.start.off for d in descs):
            raise Abort(f'the warpgroup\'s lanes hold different descriptors '
                        f'of {what}: {stmt!r}')
        layout = first.layout
        lbo = ((layout >> 16) & 0x3FFF) << 4
        sbo = ((layout >> 32) & 0x3FFF) << 4
        if form == 'tcgen05':
            swizzle = _TC_SWIZZLE.get((layout >> 61) & 7)
            if swizzle is None or (layout >> 46) & 7 != 1 \
                    or (layout >> 52) & 1:
                raise Abort(f'tcgen05 {what}: a descriptor of a form not '
                            f'modeled: {stmt!r}')
        else:
            swizzle = _WGMMA_SWIZZLE[(layout >> 62) & 3]
            if (layout >> 46) & 7:
                raise Abort(f'wgmma {what}: a descriptor of tcgen05\'s '
                            f'format: {stmt!r}')
        if (layout >> 49) & 7 or layout & 0x3FFF:
            raise Abort(f'{form} {what}: a descriptor with a base offset or '
                        f'an address in its layout: {stmt!r}')
        bits = {0: 0, 32: 1, 64: 2, 128: 3}[swizzle]
        size, read = {'tf32': (4, _tf32), 'bf16': (2, _bf16)}[element]
        # A slot's bytes: an element's, or a word of two BF16 terms.
        unit = 4 if element == 'bf16' and first.unit == 4 else size
        start = first.start.off * unit
        matrix = [[0.0] * k for _ in range(rows)]
        reads = []
        for r in range(rows):
            for x in range(k):
                kb = x * size
                if swizzle:
                    if kb >= swizzle:
                        raise Abort(f'wgmma {what}: K of {k} past a row of '
                                    f'{swizzle} bytes')
                    off = (r // 8) * sbo + (r % 8) * swizzle + kb
                else:
                    off = (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 \
                        + kb % 16
                address = start + off
                address ^= ((address >> 7) & ((1 << bits) - 1)) << 4
                slot = address // unit
                value = first.start.mem.read(first.start.base, slot)
                reads.append((first.start.base, slot, value))
                matrix[r][x] = (read(value) if unit == size else
                                _bf16_half(value, (address // size) % 2))
        return matrix, reads

    def _wgmma(self, wg: _Wgmma, stmt: str) -> None:
        """One `wgmma.mma_async`, for the warpgroup this lane is in: the
        four warps of 128 consecutive threads of the block.

        Evaluated once per statement and warpgroup, from the operands every
        lane holds before any of them has executed it
        (`Lockstep.wave_cache`); a warpgroup that is not whole at the
        statement aborts: the instruction is `.aligned`.  The layouts are
        PTX's, stated here from the ISA rather than taken from the emitter
        (PTX ISA, "wgmma ... Register Fragments"): lane `l` of warp `w` of
        the warpgroup is `g = l / 4` and `t = l % 4`; register `i` of D
        holds row `16 w + g + 8 ((i % 4) / 2)`, column `8 (i / 4) + 2 t +
        i % 2`; register `i` of A, where A is in registers, row `16 w + g +
        8 (i % 2)`, column `t + 4 (i / 2)`.  A and B in shared memory are
        read through their descriptors (`_descriptor_operand`), B as its N
        rows of K.  `scale-d` 0 makes D = A * B, 1 makes D = A * B + D.

        Nothing is written here: the products of each lane are noted as in
        flight, its D registers then hold nothing readable (`_InFlight`),
        and the values land at the wait that retires the group the commit
        closed them into (`_wgmma_wait`).  What they read is checked
        unchanged there."""
        run = self.lockstep
        if run is None:
            raise Abort(f'wgmma outside a lockstep run: {stmt!r}')
        team = self.lane // 128
        key = ('wgmma', team, stmt)
        cached = run.wave_cache.get(key)
        if cached is None:
            lanes = {it.lane % 128: it for it in run.current
                     if it.lane // 128 == team}
            if len(lanes) != 128:
                raise Abort(f'wgmma with {len(lanes)} lanes of the warpgroup '
                            f'taking part')
            m, n, k = wg.m, wg.n, wg.k
            depth = {'tf32': 8, 'bf16': 16}.get(wg.atype)
            if ((m, k) != (64, depth) or n % 8 or not 8 <= n <= 256
                    or len(wg.d) != n // 2
                    or (not wg.a_desc and (len(wg.a) != 4
                                           or wg.atype != 'tf32'))):
                raise Abort(f'wgmma of a shape not modeled: {stmt!r}')
            reads = []
            if wg.a_desc:
                A, got = self._descriptor_operand(lanes, wg.a[0], m, k, 'A',
                                                  stmt, element=wg.atype)
                reads.append(_Held.of(got))
            else:
                A = [[0.0] * k for _ in range(m)]
                for l, it in lanes.items():
                    w, g, t = l // 32, (l % 32) // 4, l % 4
                    for i, text in enumerate(wg.a):
                        A[16 * w + g + 8 * (i % 2)][t + 4 * (i // 2)] = \
                            _tf32(it.ev(text))
            B, got = self._descriptor_operand(lanes, wg.b, n, k, 'B', stmt,
                                              element=wg.atype)
            reads.append(_Held.of(got))
            scales = {bool(it.ev(wg.scale)) for it in lanes.values()}
            if len(scales) != 1:
                raise Abort(f'the warpgroup\'s lanes disagree on scale-d: '
                            f'{stmt!r}')
            accumulate = scales.pop()
            rows, columns, held = [], [], []
            for l, it in lanes.items():
                w, g, t = l // 32, (l % 32) // 4, l % 4
                for i, text in enumerate(wg.d):
                    rows.append(16 * w + g + 8 * ((i % 4) // 2))
                    columns.append(8 * (i // 4) + 2 * t + i % 2)
                    if accumulate:
                        held.append(it._wgmma_current(text))
            out = _accumulate('wgmma', held if accumulate else None, A, B,
                              rows, columns)
            result = {}
            for at, (l, it) in enumerate(lanes.items()):
                a_regs = () if wg.a_desc else tuple(
                    (text, it.ev(text)) for text in wg.a)
                result[l] = (out[at * len(wg.d):(at + 1) * len(wg.d)], a_regs)
            cached = (result, tuple(reads))
            run.wave_cache[key] = cached
        result, reads = cached
        values, a_regs = result[self.lane % 128]
        written = []
        for text, value in zip(wg.d, values):
            reg = self._register(text)
            self.wg_pending[reg] = value
            self.wg_writers[reg] = self.wg_writers.get(reg, 0) + 1
            self._store_register(reg, _InFlight(text))
            written.append(reg)
        self.wg_open.append((tuple(written), a_regs, reads, stmt))

    def _mb_key(self, m, stmt: str) -> Tuple[str, int]:
        """The slot of shared memory the barrier `&ring[i]` of a ring
        statement is, the key its state is kept by."""
        bar = self.ev(m.group('bar'))
        if not isinstance(bar, Ptr):
            raise Abort(f'an mbarrier in no buffer: {stmt!r}')
        return bar.base, bar.off + int(self.ev(m.group('bi')))

    def _mb_state(self, key, stmt: str) -> Dict:
        state = getattr(self.mem, 'mb_ring', {}).get(key)
        if state is None:
            raise Abort(f'an mbarrier at {key[0]}[{key[1]}] nobody set up: '
                        f'{stmt!r}')
        return state

    def _mb_complete(self, state: Dict) -> None:
        """The phase completes once every arrival it counts is in and the
        bytes announced on it have landed (PTX ISA, "mbarrier", "Phase
        completion"); the next begins with the count again."""
        if state['pending'] == 0 and state['tx'] == 0:
            state['history'][state['phases']] = state['arrivers']
            state['phases'] += 1
            state['pending'] = state['count']
            state['arrivers'] = []

    def _mb_arrive(self, key, state: Dict, stmt: str) -> None:
        if state['pending'] <= 0:
            raise Abort(f'an arrival at {key[0]}[{key[1]}] past the '
                        f'{state["count"]} its phase counts: {stmt!r}')
        state['pending'] -= 1
        tracker = self.mem.tracker
        state['arrivers'].append(
            (self.lane, tracker.release(self.lane) if tracker is not None
             else None))
        self._mb_complete(state)

    def _tile_claim(self, m, stmt: str) -> None:
        """`tensorforge::tileClaim`: by the thread its predicate picks, a
        claim of the next tile -- the block's next granted CTA id of its
        script (`launches`), or -1 past it -- written into the response as
        a copy completing on the ring's full barrier does: the arrival that
        announces 16 bytes, the bytes landed at once.  A granted CTA is
        cancelled: the grid's run passes it over (`evaluate_wave`)."""
        if not bool(self.ev(m.group('issue'))):
            return
        ring = self.ev(m.group('ring'))
        response = self.ev(m.group('resp'))
        if not isinstance(ring, Ptr) or not isinstance(response, Ptr):
            raise Abort(f'a claim on unknown buffers: {stmt!r}')
        key = (ring.base, ring.off)
        state = self._mb_state(key, stmt)
        claims = self.mem.__dict__.setdefault('tile_claims', {})
        block = getattr(self.env.get('blockIdx'), 'x', 0)
        n = claims.get(block, 0)
        claims[block] = n + 1
        script = tuple(self.launches or ())
        cta = script[n] if n < len(script) else -1
        if cta >= 0:
            cancelled = self.mem.__dict__.setdefault('tile_cancelled', set())
            if cta in cancelled or cta == block:
                raise Abort(f'a claim granted CTA {cta}, which ran or was '
                            f'granted before: {stmt!r}')
            cancelled.add(cta)
        state['tx'] += 16
        self._mb_arrive(key, state, stmt)
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.bulk = f'mbar:{key[0]}:{key[1]}'
        try:
            response[0] = float(cta)
        finally:
            if tracker is not None:
                tracker.bulk = None
        state['tx'] -= 16
        self._mb_complete(state)

    def _tile_next(self, response, ring, parity, claiming, tile, grid,
                   tiles) -> int:
        """`tensorforge::tileNext`: the static stride's next tile where the
        launch is no CTA a tile; else the claim's answer, behind the wait
        for the phase of parity `parity` of the ring's full barrier -- one
        that has not completed would never return."""
        if not claiming:
            nxt = int(tile) + int(grid)
            return nxt if nxt < int(tiles) else -1
        if not isinstance(ring, Ptr) or not isinstance(response, Ptr):
            raise Abort('a claim\'s answer from unknown buffers')
        key = (ring.base, ring.off)
        state = self._mb_state(key, 'tileNext')
        if state['phases'] % 2 == int(parity) & 1:
            raise Abort(f'thread {self.lane} waits for the answer of a claim '
                        f'of parity {int(parity) & 1}, which has completed '
                        f'{state["phases"]} phases: it would never return')
        tracker = self.mem.tracker
        if tracker is not None:
            for lane, released in state['history'].get(state['phases'] - 1,
                                                       ()):
                tracker.met(self.lane, lane, released)
            tracker.bulk_wait(self.lane, f'mbar:{key[0]}:{key[1]}')
        return int(response[0])

    def ring_wait_pending(self, stmt: str) -> bool:
        """Whether `stmt` is a wait on a ring's mbarrier (`mbarrierWait`)
        for a phase that has not completed: the lane cannot pass it yet,
        and a role waiting there hands over to the other (`Lockstep._arms`).
        Reads nothing a race is about; a barrier nobody set up is the wait's
        own to refuse."""
        if not stmt.startswith(_RING_WAITS):
            return False
        m = _MB_WAIT.match(stmt)
        if m is None:
            return False
        bar = self.ev(m.group('bar'))
        if not isinstance(bar, Ptr):
            return False
        state = getattr(self.mem, 'mb_ring', {}).get(
            (bar.base, bar.off + int(self.ev(m.group('bi')))))
        if state is None:
            return False
        return state['phases'] % 2 == int(self.ev(m.group('parity'))) & 1

    def _ring_statement(self, stmt: str) -> None:
        """A ring's statement (`cuda.h`, `mbarrierInit` and its kin).  The
        lanes run in lockstep, a role's branch after the other's: a wait for
        a phase that has not completed here would wait for a statement
        behind it in this order, which no ring the generator builds needs --
        the producer's round of a slot is ahead of its consumers', and their
        release of it a round ahead of the producer's next -- and is refused
        as the hang it is.  Through a ring the roles hand over: a lane that
        waited met what the arrivals of the phase it waited for did, and
        the bytes the phase counted have landed for it (`Races`)."""
        tracker = self.mem.tracker
        m = _MB_INIT.match(stmt)
        if m:
            key = self._mb_key(m, stmt)
            count = int(self.ev(m.group('count')))
            if count < 1:
                raise Abort(f'an mbarrier for {count} arrivals: {stmt!r}')
            rings = getattr(self.mem, 'mb_ring', None)
            if rings is None:
                rings = self.mem.mb_ring = {}
            rings[key] = {'count': count, 'pending': count, 'tx': 0,
                          'phases': 0, 'arrivers': [], 'history': {}}
            # The setup writes the barrier, which every wait reads: a wait
            # no barrier orders behind the setup is a race.
            Ptr(self.mem, key[0], key[1])[0] = 1.0
            return
        m = _MB_WAIT.match(stmt)
        if m:
            key = self._mb_key(m, stmt)
            state = self._mb_state(key, stmt)
            parity = int(self.ev(m.group('parity'))) & 1
            Ptr(self.mem, key[0], key[1])[0]
            if state['phases'] % 2 == parity:
                raise Abort(f'thread {self.lane} waits for a phase of parity '
                            f'{parity} of the mbarrier at {key[0]}[{key[1]}], '
                            f'which has completed {state["phases"]}: it would '
                            f'never return: {stmt!r}')
            done = state['phases'] - 1
            if tracker is not None:
                for lane, released in state['history'].get(done, ()):
                    tracker.met(self.lane, lane, released)
                tracker.bulk_wait(self.lane, f'mbar:{key[0]}:{key[1]}')
            # tcgen05's products committed onto it, landed for the waiter
            # (`tcgen05CommitOn`).
            self._tc_land(f'mbar:{key[0]}:{key[1]}')
            return
        m = _MB_ARRIVE.match(stmt)
        if m:
            key = self._mb_key(m, stmt)
            state = self._mb_state(key, stmt)
            if bool(self.ev(m.group('issue'))):
                self._mb_arrive(key, state, stmt)
            return
        m = _MB_EXPECT.match(stmt)
        if m:
            key = self._mb_key(m, stmt)
            state = self._mb_state(key, stmt)
            if bool(self.ev(m.group('issue'))):
                state['tx'] += int(m.group('bytes'))
                self._mb_arrive(key, state, stmt)
            return
        m = _BULK_ON.match(stmt) or _TMA_ON.match(stmt)
        if m is None:
            raise Abort(f'a ring statement not modeled: {stmt!r}')
        key = self._mb_key(m, stmt)
        state = self._mb_state(key, stmt)
        if not bool(self.ev(m.group('issue'))):
            return
        if tracker is not None:
            tracker.bulk = f'mbar:{key[0]}:{key[1]}'
        try:
            if 'map' in m.groupdict():
                moved = self._tma_box(m, stmt)
            else:
                moved = self._bulk_bytes(m, stmt)
        finally:
            if tracker is not None:
                tracker.bulk = None
        state['tx'] -= moved
        self._mb_complete(state)

    def _bulk_bytes(self, m, stmt: str) -> int:
        """A bulk copy's bytes, from `src` to `dst` (`_bulk_copy`'s rules):
        what it moved, which the barrier's announced bytes count down."""
        dst = self.env.get(m.group('dst'))
        src = self.env.get(m.group('src'))
        # The source may be a table of the generated file, which the run
        # holds as its numbers (`_MODULE_ARRAY`): a prepared operator.
        if not isinstance(dst, Ptr) or not isinstance(src, (Ptr, list)):
            raise Abort(f'bulk copy between unknown buffers: {stmt!r}')
        width = self.widths.get(m.group('dst'))
        nbytes = int(m.group('bytes'))
        if width is None or nbytes % width or nbytes % 16:
            raise Abort(f'bulk copy of {nbytes} B into {m.group("dst")!r}, '
                        f'whose element size is {width!r}: {stmt!r}')
        di = int(self.ev(m.group('di')))
        si = int(self.ev(m.group('si')))
        _table_reach(src, si, nbytes // width, stmt)
        for k in range(nbytes // width):
            dst[di + k] = src[si + k]
        return nbytes

    def _tma_box(self, m, stmt: str) -> int:
        """A box through a tensor map (`_tma_load`'s rules): what it moved."""
        tmap = self.env.get(m.group('map'))
        if not isinstance(tmap, TensorMapArg):
            raise Abort(f'a copy through {m.group("map")!r}, which is no '
                        f'tensor map the kernel is handed: {stmt!r}')
        dst = self.env.get(m.group('dst'))
        if not isinstance(dst, Ptr):
            raise Abort(f'tensor map copy into an unknown buffer: {stmt!r}')
        width = self.widths.get(m.group('dst'))
        if width != tmap.size:
            raise Abort(f'a box of {tmap.size}-byte elements into '
                        f'{m.group("dst")!r}, whose element size is '
                        f'{width!r}: {stmt!r}')
        coords = [int(self.ev(c)) for c in _top_level(m.group('coords'),
                                                      ',')][::-1]
        start = (dst.off + int(self.ev(m.group('di')))) * width
        placed = list(self._box(tmap, coords, start, width, stmt))
        src = Ptr(self.mem, tmap.buffer, tmap.offset)
        arena = Ptr(self.mem, dst.base)
        fill = float('nan') if tmap.nan else 0.0
        for at, slot in placed:
            arena[slot] = fill if at is None else src[at]
        volume = 1
        for n in tmap.box:
            volume *= n
        return volume * tmap.size

    def _tmem_alloc(self, ta, stmt: str) -> None:
        """`tensorforge::tmemAlloc`: the columns from lane 0 and column 0 on
        -- an address is the lane in its upper half and the column in its
        lower.  The block's first warp allocates them, writes the address
        into the slot and gives up the block's permit to allocate again
        (PTX ISA, "tcgen05.relinquish_alloc_permit"), so that an allocation
        behind it is undefined on the hardware, and refused here.  Every
        thread reads the slot behind the helper's barrier: its own slot,
        which has to be the one the first warp wrote -- the block's, not a
        multiplication's.  The write is the block's first thread's; the
        reads are not memory here."""
        slot = self.ev(ta.group('slot'))
        if not isinstance(slot, Ptr):
            raise Abort(f'tensor memory allocated through no slot: {stmt!r}')
        block = getattr(self.env.get('blockIdx'), 'x', 0)
        tm = getattr(self.mem, 'tmem_blocks', None)
        if tm is None:
            tm = self.mem.tmem_blocks = {}
        key = (slot.base, slot.off)
        if self.lane == 0:
            if block in tm:
                raise Abort(f'block {block} allocates tensor memory again, '
                            f'having given up its permit to allocate: '
                            f'undefined on the hardware: {stmt!r}')
            tm[block] = key
            slot[0] = 0
            self.mem.tmem_columns = int(ta.group('cols'))
        elif tm.get(block) != key:
            raise Abort(f'thread {self.lane} reads the address of the tensor '
                        f'memory from {slot.base}[{slot.off}], where the '
                        f'block\'s first warp wrote it to '
                        f'{tm.get(block)!r}: the slot is not the block\'s: '
                        f'{stmt!r}')
        self.env[ta.group('name')] = 0

    def _mbarrier_phases(self) -> Dict:
        """The phases each mbarrier a cursor is on has completed, by its slot
        (`_Cursor.barrier`): 0 where its leader armed it (`bulk_arm`), one
        more for each arrival -- a copy its leader issues through it, a
        commit of tcgen05's -- as it counts one arrival a phase."""
        phases = getattr(self.mem, 'mbarrier_phases', None)
        if phases is None:
            phases = self.mem.mbarrier_phases = {}
        return phases

    def _mbarrier_arrive(self, cursor: '_Cursor', stmt: str) -> None:
        key = (cursor.barrier.base, cursor.barrier.off)
        phases = self._mbarrier_phases()
        if key not in phases:
            raise Abort(f'an arrival on an mbarrier nobody armed, '
                        f'{key[0]}[{key[1]}]: {stmt!r}')
        phases[key] += 1

    def _mbarrier_wait(self, cursor: '_Cursor', stmt: str) -> None:
        """`bulk_wait`: where an arrival was noted through the cursor since
        the lane's last wait, the lane waits for the parity of its next
        phase on the mbarrier its own cursor names.  Its leader's arrivals
        have to have completed exactly that one: none, and the wait never
        returns -- the mbarrier is another than the one the arrivals went to,
        or nobody armed it; two, and the parity is the current phase's,
        which the wait waits out."""
        if not self.mb_pending.get(cursor.name):
            return
        self.mb_pending[cursor.name] = False
        key = (cursor.barrier.base, cursor.barrier.off)
        phases = self._mbarrier_phases()
        if key not in phases:
            raise Abort(f'thread {self.lane} waits on the mbarrier '
                        f'{key[0]}[{key[1]}], which nobody armed -- not the '
                        f'one its cursor\'s leader armed: it would never '
                        f'complete: {stmt!r}')
        done = self.mb_waits.get(cursor.name, 0)
        ahead = phases[key] - done
        if ahead != 1:
            raise Abort(f'thread {self.lane} waits for phase {done} of the '
                        f'mbarrier {key[0]}[{key[1]}], which has completed '
                        f'{phases[key]}: '
                        + ('it would never complete' if ahead % 2 == 0
                           else 'its waits are out of step with the '
                           'arrivals') + f': {stmt!r}')
        self.mb_waits[cursor.name] = done + 1

    def _tc_state(self) -> Dict:
        """What tcgen05 has in flight in the block: the products issued and
        not committed (`open`), those committed onto each cursor's mbarrier
        and not landed (`bound`), and for each cell of tensor memory how many
        products in flight write it (`writers`) and what the last of them
        leaves there (`values`)."""
        state = getattr(self.mem, 'tc_state', None)
        if state is None:
            import numpy as np
            cells = 128 * _TMEM_ROW
            state = {'open': [], 'bound': [], 'values': np.zeros(cells),
                     'writers': np.zeros(cells, dtype=np.int64)}
            self.mem.tc_state = state
        return state

    def _tmem_cell(self, lane: int, column: int, stmt: str, what: str):
        columns = getattr(self.mem, 'tmem_columns', None)
        if columns is None or not 0 <= lane < 128 or not 0 <= column < columns:
            raise Abort(f'{what} of tensor memory at lane {lane}, column '
                        f'{column}, outside what the block allocated '
                        f'({columns} columns): {stmt!r}')
        return lane * _TMEM_ROW + column

    def _tcgen05_asm(self, stmt: str) -> None:
        """A tcgen05 instruction written as inline asm: the product, or a
        warp's load or store of tensor memory."""
        template, outs, ins = _asm_operands(stmt)
        mm = _TC_MMA.search(template)
        if mm:
            self._tcgen05_mma(mm, template, ins, stmt)
            return
        ls = _TMEM_LDST.search(template)
        if ls:
            self._tmem_ldst(ls, outs, ins, stmt)
            return
        raise Abort(f'tcgen05 instruction not modeled: {stmt!r}')

    def _tcgen05_mma(self, mm, template: str, ins, stmt: str) -> None:
        """One `tcgen05.mma.cta_group::1.kind::tf32` -- or `kind::f16` over
        BF16 --, issued by the thread whose predicate `e` holds, for the
        block.

        The instruction descriptor as PTX states it ("tcgen05 Instruction
        descriptor"): D's format FP32 (bits 4-5: 1), A's and B's TF32 (bits
        7-9 and 10-12: 2) under `kind::tf32`, BF16 (1) under `kind::f16`,
        both K-major (bits 15 and 16 clear), N >> 3 from bit 17 and M >> 4
        from bit 24 -- M = 128 modeled, row r of D lane r of tensor memory,
        its column j the column `d + j` ("Data path layout": M = 128, one
        CTA).  K 8 over TF32, 16 over BF16.  A through its descriptor
        (`_descriptor_operand`, tcgen05's format) or from tensor memory,
        lane r its row, K along the columns -- a TF32 a column, two BF16, the
        lower K in the low half; B through its descriptor, its N rows of K.
        `enable-input-d` 0 makes D = A * B.

        Nothing is written here: the product is noted as in flight, and its
        cells of tensor memory hold its values from the wait for the phase
        of the mbarrier its commit named on (`_tc_land`)."""
        import numpy as np
        setp = re.search(r'setp\.ne\.b32\s+e\s*,\s*%(\d+)\s*,\s*0\s*;',
                         template)
        if setp is None:
            raise Abort(f'tcgen05.mma issued by no predicate modeled: '
                        f'{stmt!r}')
        if not bool(self.ev(ins[int(setp.group(1))])):
            return
        idesc = int(self.ev(ins[int(mm.group('i'))]))
        n = ((idesc >> 17) & 0x3F) << 3
        m = ((idesc >> 24) & 0x1F) << 4
        element, form, k = {'tf32': ('tf32', 2, 8),
                            'f16': ('bf16', 1, 16)}[mm.group('kind')]
        if ((idesc >> 4) & 3, (idesc >> 7) & 7, (idesc >> 10) & 7,
                (idesc >> 15) & 3, m) != (1, form, form, 0, 128) or n % 16:
            raise Abort(f'tcgen05.mma of an instruction descriptor not '
                        f'modeled ({idesc:#x}): {stmt!r}')
        d_address = int(self.ev(ins[int(mm.group('d'))]))
        if d_address >> 16:
            raise Abort(f'tcgen05.mma with D from lane {d_address >> 16}, '
                        f'where an M = 128 product starts at lane 0: '
                        f'{stmt!r}')
        d_column = d_address & 0xFFFF
        state = self._tc_state()
        reads = []
        a_text = mm.group('a')
        if a_text.startswith('['):
            a_address = int(self.ev(ins[int(a_text[2:-1])]))
            A = [[0.0] * k for _ in range(m)]
            per = 1 if element == 'tf32' else 2
            for r in range(m):
                for x in range(k):
                    cell = self._tmem_cell(r + (a_address >> 16),
                                           (a_address & 0xFFFF) + x // per,
                                           stmt, 'A')
                    if state['writers'][cell]:
                        raise Abort(f'tcgen05.mma reads A from tensor memory '
                                    f'a product in flight writes: {stmt!r}')
                    value = self.mem.read('tmem', cell)
                    if x % per == 0:
                        reads.append(('tmem', cell, value))
                    A[r][x] = (_tf32(value) if per == 1
                               else _bf16_half(value, x % per))
        else:
            A, got = self._descriptor_operand(
                {0: self}, ins[int(a_text[1:])], m, k, 'A', stmt, 'tcgen05',
                element)
            reads += got
        B, got = self._descriptor_operand(
            {0: self}, ins[int(mm.group('b'))], n, k, 'B', stmt, 'tcgen05',
            element)
        reads += got
        en = mm.group('en')
        if en == 'p':
            pset = re.search(r'setp\.ne\.b32\s+p\s*,\s*%(\d+)\s*,\s*0\s*;',
                             template)
            if pset is None:
                raise Abort(f'enable-input-d set by nothing modeled: '
                            f'{stmt!r}')
            enable = bool(self.ev(ins[int(pset.group(1))]))
        else:
            enable = en == '1'
        # All of D lies in what the block allocated where two corners do.
        first = self._tmem_cell(0, d_column, stmt, 'D')
        self._tmem_cell(m - 1, d_column + n - 1, stmt, 'D')
        rows, columns = (x.ravel() for x in np.indices((m, n)))
        cells = first + rows * _TMEM_ROW + columns
        held = None
        if enable:
            # What D holds: the value of a product in flight that writes it
            # -- products accumulate in their order --, tensor memory's
            # otherwise.
            held = state['values'][cells]
            for i in np.flatnonzero(state['writers'][cells] == 0).tolist():
                held[i] = self.mem.read('tmem', int(cells[i]))
        state['values'][cells] = _accumulate('tcgen05', held, A, B, rows,
                                             columns)
        state['writers'][cells] += 1
        state['open'].append((cells, tuple(reads), stmt))

    def _tc_land(self, cursor: str) -> None:
        """The products committed onto `cursor`'s mbarrier -- a cursor's
        name, or a ring's barrier (`mbar:<buffer>:<slot>`) -- landed, and
        every product committed before them: a commit tracks all of its
        thread's products issued before it (PTX ISA, "tcgen05.commit"), so
        the phase its products arrive at completes behind theirs.  The
        values of the cells no product still in flight writes go to tensor
        memory, and what each read is checked unchanged -- a write of an
        operand ahead of the wait is a race with the engine.  The check
        accesses nothing (`Slot.peek`): the products' reads are their
        issuing thread's where it issued them, which the commit's arrival
        orders for a thread that waits for it.  The lane that lands them
        here need not be one that waited for that arrival: in the roles of
        `multi_element._tcgen05_roles` the products' own wait for D lands
        those whose slots a producer of another role refills later."""
        state = getattr(self.mem, 'tc_state', None)
        if state is None:
            return
        bound = state['bound']
        last = max((i for i, (key, _) in enumerate(bound) if key == cursor),
                   default=None)
        if last is None:
            return
        landing = [record for _, records in bound[:last + 1]
                   for record in records]
        del bound[:last + 1]
        writers, values = state['writers'], state['values']
        for cells, reads, issued in landing:
            for base, slot, value in reads:
                if not _same(self.mem.peek(base, slot), value):
                    raise Abort(f'{base}[{slot}] written while the tcgen05 '
                                f'product reading it is in flight: {issued!r}')
            writers[cells] -= 1
            done = cells[writers[cells] == 0]
            for cell, value in zip(done.tolist(), values[done].tolist()):
                self.mem.write('tmem', cell, value)

    def _tmem_ldst(self, ls, outs, ins, stmt: str) -> None:
        """A warp's `tcgen05.ld` or `tcgen05.st` of `.32x32b.x{N}`: thread t
        of warp w the lane 32 (w % 4) + t, N columns from the address's on
        -- the address's lane the warp's quarter, which is all it reaches
        ("Tensor Memory", "Access restrictions").  A cell a product in
        flight writes is neither read nor written."""
        count = int(ls.group('n'))
        load = ls.group('op') == 'ld'
        address = int(self.ev(ins[-1] if load else ins[0]))
        quarter = 32 * ((self.lane // 32) % 4)
        if address >> 16 != quarter:
            raise Abort(f'warp {self.lane // 32} reaches the lanes '
                        f'{quarter} on, not {address >> 16}: {stmt!r}')
        state = self._tc_state()
        lane = quarter + self.lane % 32
        exprs = outs if load else ins[1:]
        if len(exprs) != count:
            raise Abort(f'tcgen05.{ls.group("op")} of {count} columns with '
                        f'{len(exprs)} operands: {stmt!r}')
        for i, text in enumerate(exprs):
            cell = self._tmem_cell(lane, (address & 0xFFFF) + i, stmt,
                                   ls.group('op'))
            if state['writers'][cell]:
                raise Abort(f'tensor memory at lane {lane}, column '
                            f'{(address & 0xFFFF) + i} reached while a '
                            f'product writes it: {stmt!r}')
            if load:
                self._store_register(self._register(text),
                                     self.mem.read('tmem', cell))
            else:
                self.mem.write('tmem', cell, self.ev(text))

    def _wgmma_wait(self, pending: int, stmt: str) -> None:
        """`wgmma.wait_group N` for this lane: every group but the `N` most
        recent ones retired, oldest first -- the values their products
        leave land in the registers no product still in flight writes, and
        what each read is checked unchanged, its A registers and the slots
        of shared memory it read through its descriptors: a write of them
        ahead of the wait is a race with the engine."""
        mem = self.mem
        while len(self.wg_groups) > pending:
            for written, a_regs, reads, issued in self.wg_groups.pop(0):
                for held in reads:
                    slot = mem.reread(held)
                    if slot is not None:
                        raise Abort(f'{held.base}[{slot}] written while the '
                                    f'wgmma reading it is in flight: '
                                    f'{issued!r}')
                for text, value in a_regs:
                    if not _same(self.ev(text), value):
                        raise Abort(f'{text} written while the wgmma reading '
                                    f'it as A is in flight: {issued!r}')
                for reg in written:
                    self.wg_writers[reg] -= 1
                    if not self.wg_writers[reg]:
                        del self.wg_writers[reg]
                        self._store_register(reg, self.wg_pending.pop(reg))

    def _matrix_operands(self, m, stmt: str, what: str):
        """`(count, parts, lanes)` of a matrix transfer: how many matrices,
        its operands split at the top level, and the lanes of this lane's
        warp by their place in it -- all 32, as the instruction is
        `.aligned`: a warp that is not whole at it aborts."""
        run = self.lockstep
        if run is None:
            raise Abort(f'{what} outside a lockstep run: {stmt!r}')
        count = int(m.group('count'))
        parts = [p.strip() for p in _top_level(m.group('args'), ',')]
        if len(parts) != count + 2:
            raise Abort(f'{what} of {count} matrices with {len(parts)} '
                        f'operands: {stmt!r}')
        warp = self.lane // 32
        lanes = {it.lane % 32: it for it in run.current
                 if it.lane // 32 == warp}
        if len(lanes) != 32:
            raise Abort(f'{what} with {len(lanes)} lanes of the warp taking '
                        f'part')
        return count, parts, lanes

    def _ldmatrix(self, lm, stmt: str) -> None:
        """One `ldmatrixX{n}`, for the warp this lane is in: once per
        statement and warp, from the rows its lanes name.

        Modeled from PTX's statement of the instruction ("Warp-level matrix
        load instruction: ldmatrix") rather than from what it is used for:
        lane `l` names the 16-byte row `l % 8` of matrix `l / 8`, four
        floats from `base + index` -- the first `8 n` lanes, whose rows the
        `n` matrices are -- and register `i` of lane `t` is the 32-bit word
        `t % 4` of row `t / 4` of matrix `i`."""
        count, parts, lanes = self._matrix_operands(lm, stmt, 'ldmatrix')
        run = self.lockstep
        key = ('ldmatrix', self.lane // 32, stmt)
        rows = run.wave_cache.get(key)
        if rows is None:
            rows = {}
            for l, it in lanes.items():
                if l >= 8 * count:
                    continue
                base = it.ev(parts[count])
                at = int(it.ev(parts[count + 1]))
                rows[l] = [base[at + w] for w in range(4)]
            run.wave_cache[key] = rows
        t = self.lane % 32
        for i in range(count):
            self.env[parts[i]] = rows[8 * i + t // 4][t % 4]

    def _stmatrix(self, sm, stmt: str) -> None:
        """One `stmatrixX{n}`: the row this lane names, of the matrices the
        first `8 n` lanes name the rows of -- lane `l` row `l % 8` of matrix
        `l / 8`, at `base + index` -- from the registers of the lanes that
        hold it: word `w` of row `r` of matrix `i` is register `i` of lane
        `4 r + w`.

        `_ldmatrix` the other way round, from PTX's statement ("Warp-level
        matrix store instruction: stmatrix").  Each lane writes the row it
        names, so that the race check sees every write as the lane's whose
        address it went to."""
        count, parts, lanes = self._matrix_operands(sm, stmt, 'stmatrix')
        l = self.lane % 32
        if l >= 8 * count:
            return
        i, r = divmod(l, 8)
        base = self.ev(parts[0])
        at = int(self.ev(parts[1]))
        for w in range(4):
            base[at + w] = lanes[4 * r + w].ev(parts[2 + i])

    def ev(self, expr: str):
        self.budget -= 1
        if self.budget < 0:
            raise Abort('budget exhausted')
        try:
            return eval(_compiled(expr), _GLOBALS, self.env)
        except Abort:
            raise
        except Exception as exc:
            raise Abort(f'{expr!r}: {exc}')

    def run(self, block: List) -> None:
        for node in block:
            kind = node[0]
            if kind == 'expr':
                self.assign(node[1])
            elif kind == 'if':
                if self.ev(node[1]):
                    self.run(node[2])
                elif node[3] is not None:
                    self.run(node[3])
            elif kind == 'for':
                v, a, cmp_, b, step = node[1:6]
                self.env[v] = self.ev(a)
                inc = 1 if '++' in step or '+=' in step else -1
                if '+=' in step or '-=' in step:
                    inc = self.ev(step.split('=')[1]) * (1 if '+=' in step else -1)
                while (self.env[v] < self.ev(b) if '<' in cmp_
                       else self.env[v] > self.ev(b)):
                    self.run(node[6])
                    self.env[v] += inc
                    self.budget -= 1
                    if self.budget < 0:
                        raise Abort('budget exhausted')
            elif kind == 'while':
                while self.ev(node[1]):
                    try:
                        self.run(node[2])
                    except _Break:
                        break
                    self.budget -= 1
                    if self.budget < 0:
                        raise Abort('budget exhausted')
            elif kind == 'break':
                raise _Break()
            elif kind == 'block':
                self.run(node[1])

    def _async_copy(self, cp, stmt: str) -> None:
        """Move `bytes` worth of elements from one buffer to another: those
        the copy reads, and zeros for the rest -- the last `zfill` bytes of
        the pipeline's four-argument form, everything past the `read` bytes
        of a copy that fills (`tensorforge::copyAsyncFill`), which at zero
        reads nothing of its source, wherever it points."""
        dst = self.env.get(cp.group('dst'))
        src = self.env.get(cp.group('src'))
        if not isinstance(dst, Ptr) or not isinstance(src, (Ptr, Table)):
            raise Abort(f'async copy between unknown buffers: {stmt!r}')
        width = self.widths.get(cp.group('dst'))
        nbytes = int(cp.group('bytes'))
        if width is None or nbytes % width:
            raise Abort(f'async copy of {nbytes} B into {cp.group("dst")!r}, '
                        f'whose element size is {width!r}: {stmt!r}')
        groups = cp.groupdict()
        if groups.get('read') is not None:
            read = int(self.ev(groups['read']))
        elif groups.get('zfill') is not None:
            read = nbytes - int(self.ev(groups['zfill']))
        else:
            read = nbytes
        if not 0 <= read <= nbytes or read % width:
            raise Abort(f'async copy reading {read} of {nbytes} B, in '
                        f'elements of {width}: {stmt!r}')
        di = int(self.ev(cp.group('di')))
        si = int(self.ev(cp.group('si')))
        # In flight until the wait that retires it, for `Races`; the values
        # land at once, which no race-free reader can tell apart.
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.issuing = True
        try:
            for k in range(nbytes // width):
                dst[di + k] = src[si + k] if k < read // width else 0.0
        finally:
            if tracker is not None:
                tracker.issuing = False

    def _buffer_store(self, bs, stmt: str) -> None:
        """`tensorforge::bufferStore<T, N>(resource, index, value, keep)`:
        written where `keep` holds and inside the resource, nowhere else
        (`_Resource`).  `bufferAdd<T>`, the engine's atomic add: added to
        what memory holds instead, by every lane that reaches it, as
        `_ATOMIC_ADD` is."""
        args = _top_level(bs.group('args'), ',')
        size = _BUFFER_ELEMENT.get(bs.group('type'))
        if len(args) not in (3, 4) or size is None:
            raise Abort(f'buffer write not modeled: {stmt!r}')
        resource = self.ev(args[0])
        if not isinstance(resource, _Resource):
            raise Abort(f'a buffer write through {resource!r}: {stmt!r}')
        at, value = int(self.ev(args[1])), self.ev(args[2])
        keep = self.ev(args[3]) if len(args) == 4 else True
        count = int(bs.group('n') or 1)
        add = bs.group('op') == 'Add'
        if add and count != 1:
            raise Abort(f'an atomic add of {count} numbers at once: {stmt!r}')
        values = list(value) if isinstance(value, Vec) else [value]
        if len(values) != count:
            raise Abort(f'{len(values)} numbers through a buffer write of '
                        f'{count}: {stmt!r}')
        for k, new in enumerate(values, at):
            if resource.inside(k, size, keep):
                resource.base[k] = ((resource.base[k] or 0.0) + new if add
                                    else new)

    def _buffer_lds(self, bl, stmt: str) -> None:
        """The LDS-DMA through a resource, its LDS form: the LDS-DMA's one
        destination a wave (`_lds_dma`), each lane's element read through
        the resource -- zero past it, and written all the same."""
        resource = self.env.get(bl.group('rsrc'))
        dst = self.env.get(bl.group('dst'))
        if not isinstance(resource, _Resource) or not isinstance(dst, Ptr):
            raise Abort(f'buffer LDS-DMA between unknown buffers: {stmt!r}')
        size = _BUFFER_ELEMENT.get(bl.group('type'))
        width = self.widths.get(bl.group('dst'))
        if size != 4 or (width is not None and width != size):
            raise Abort(f'buffer LDS-DMA of {bl.group("type")!r} into '
                        f'{bl.group("dst")!r}, whose element size is '
                        f'{width!r}: {stmt!r}')
        wave = self.lane // Races.DMA_WAVE
        first = self
        if self.lockstep is not None:
            first = min((it for it in self.lockstep.current
                         if it.lane // Races.DMA_WAVE == wave),
                        key=lambda it: it.lane, default=self)
        base = first.env.get(bl.group('dst'))
        if not isinstance(base, Ptr):
            raise Abort(f'buffer LDS-DMA into an unknown buffer: {stmt!r}')
        base = base + int(first.ev(bl.group('di')))
        value = _buffer_load(1, size, resource, self.ev(bl.group('index')))
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.dma = wave
        try:
            base[self.lane % Races.DMA_WAVE] = value
        finally:
            if tracker is not None:
                tracker.dma = None

    def _lds_dma(self, dm, stmt: str) -> None:
        """AMD's LDS-DMA: what the instruction writes, not what its operands
        name.

        The destination is one address a wave -- the address of the first of
        its lanes executing the copy, which the compiler reads into M0 -- and
        lane t of the wave writes t elements past it.  A lane whose own address is
        another is written where the hardware puts it, and what it was meant
        to read there is not: the copy is checked by the values it leaves.
        In flight until a wait of the wave's retires it (`Races.vmcnt`).
        """
        src = self.env.get(dm.group('src'))
        dst = self.env.get(dm.group('dst'))
        if not isinstance(dst, Ptr) or not isinstance(src, Ptr):
            raise Abort(f'LDS-DMA between unknown buffers: {stmt!r}')
        width = self.widths.get(dm.group('dst'))
        nbytes = int(dm.group('bytes'))
        if width is None or nbytes != width:
            raise Abort(f'LDS-DMA of {nbytes} B into {dm.group("dst")!r}, '
                        f'whose element size is {width!r}: {stmt!r}')
        wave = self.lane // Races.DMA_WAVE
        first = self
        if self.lockstep is not None:
            first = min((it for it in self.lockstep.current
                         if it.lane // Races.DMA_WAVE == wave),
                        key=lambda it: it.lane, default=self)
        base = first.env.get(dm.group('dst'))
        if not isinstance(base, Ptr):
            raise Abort(f'LDS-DMA into an unknown buffer: {stmt!r}')
        base = base + int(first.ev(dm.group('di')))
        value = src[int(self.ev(dm.group('si')))]
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.dma = wave
        try:
            base[self.lane % Races.DMA_WAVE] = value
        finally:
            if tracker is not None:
                tracker.dma = None

    def _async_lds(self, am, stmt: str) -> None:
        """gfx1250's copy into the LDS: every lane writes where its own
        address says -- one element, or a vector of them -- and the copy is
        in flight until a wait of the lane's wave on `asynccnt` retires it
        (`Races.asynccnt`).  A block barrier does not: its fence waits for
        no `asynccnt`."""
        src = self.env.get(am.group('src'))
        dst = self.env.get(am.group('dst'))
        if not isinstance(dst, Ptr) or not isinstance(src, Ptr):
            raise Abort(f'copy into the LDS between unknown buffers: {stmt!r}')
        width = self.widths.get(am.group('dst'))
        nbytes = int(am.group('bits')) // 8
        if width is None or nbytes % width:
            raise Abort(f'copy of {nbytes} B into {am.group("dst")!r}, whose '
                        f'element size is {width!r}: {stmt!r}')
        base = dst + int(self.ev(am.group('di')))
        start = int(self.ev(am.group('si')))
        values = [src[start + k] for k in range(nbytes // width)]
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.dma = ('async', self.lane // Races.ASYNC_WAVE)
        try:
            for k, value in enumerate(values):
                base[k] = value
        finally:
            if tracker is not None:
                tracker.dma = None

    def _tensor_desc(self, td, stmt: str) -> None:
        """A tensor descriptor: the tile it names, from the source's element
        at `si`, its rows `pitch` apart, to the destination's at `di`."""
        src = self.env.get(td.group('src'))
        dst = self.env.get(td.group('dst'))
        if not isinstance(dst, Ptr) or not isinstance(src, Ptr):
            raise Abort(f'tensor descriptor between unknown buffers: {stmt!r}')
        width = _TENSOR_ELEMENT.get(td.group('type'))
        known = self.widths.get(td.group('dst'))
        if width is None or (known is not None and known != width):
            raise Abort(f'tensor descriptor of {td.group("type")!r} into '
                        f'{td.group("dst")!r}, whose element size is '
                        f'{known!r}: {stmt!r}')
        self.env[td.group('name')] = _TensorTile(
            dst + int(self.ev(td.group('di'))),
            src + int(self.ev(td.group('si'))),
            int(self.ev(td.group('rows'))), int(self.ev(td.group('cols'))),
            int(self.ev(td.group('pitch'))), width)

    def _tensor_load(self, tl, stmt: str) -> None:
        """gfx1250's tensor copy: one instruction of the wave that reaches
        it, so the copy is made once -- by the first of the wave's lanes
        executing it -- row after row into the LDS, and in flight until a
        wait of that wave's on `tensorcnt` retires it (`Races.tensorcnt`).
        A block barrier does not: its fence waits for no `tensorcnt`."""
        tile = self.env.get(tl.group('desc'))
        if not isinstance(tile, _TensorTile):
            raise Abort(f'tensor copy through an unknown descriptor: {stmt!r}')
        wave = self.lane // Races.TENSOR_WAVE
        if self.lockstep is not None:
            first = min((it.lane for it in self.lockstep.current
                         if it.lane // Races.TENSOR_WAVE == wave),
                        default=self.lane)
            if first != self.lane:
                return
        values = [tile.src[r * tile.pitch + c]
                  for r in range(tile.rows) for c in range(tile.cols)]
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.dma = ('tensor', wave)
        try:
            for k, value in enumerate(values):
                tile.dst[k] = value
        finally:
            if tracker is not None:
                tracker.dma = None

    def _box(self, tmap: 'TensorMapArg', coords: List[int], start: int,
             width: int, stmt: str):
        """The elements of a box at `coords` (outermost first) whose shared
        bytes start at `start`: for each, where it is in the tensor -- None
        past an end -- and its slot in shared memory, the arena counted in
        elements of `width` bytes (`_tma_load`)."""
        rank = len(tmap.box)
        if len(coords) != rank:
            raise Abort(f'{len(coords)} coordinates into a map of {rank} '
                        f'dimensions: {stmt!r}')
        if (coords[-1] * tmap.size) % 16:
            raise Abort(f'a box starting {coords[-1] * tmap.size} bytes into '
                        f'a row, off 16: an illegal instruction: {stmt!r}')
        if start % 128:
            raise Abort(f'a box starting {start} bytes into shared memory, '
                        f'off 128: {stmt!r}')
        bits = {0: 0, 32: 1, 64: 2, 128: 3}[tmap.swizzle]
        pitch = tmap.swizzle or tmap.box[-1] * width
        volume = 1
        for n in tmap.box:
            volume *= n
        for k in range(volume):
            at, rest = [], k
            for n in reversed(tmap.box):
                at.append(rest % n)
                rest //= n
            at.reverse()
            where = [c + i for c, i in zip(coords, at)]
            inside = all(0 <= w < n for w, n in zip(where, tmap.dims))
            row = k // tmap.box[-1]
            address = start + row * pitch + at[-1] * width
            address ^= ((address >> 7) & ((1 << bits) - 1)) << 4
            yield (sum(w * t for w, t in zip(where, tmap.strides))
                   if inside else None), address // width

    @staticmethod
    def _place(count: int, at: Ptr) -> int:
        """Where `at` lies in the access of `count` numbers that holds it.
        Each array starts at a place of its own, by its name: an element's
        pointer promises nothing but its type, and what the run is told of
        its layout (`Slot.starts`)."""
        grain = 1 if at.mem is None else at.mem.starts.get(at.base, 1)
        return (zlib.crc32(at.base.encode()) * grain + at.off) % count

    def _vector(self, count: int, src: Ptr, at: int) -> Vec:
        """The `count` numbers from `src[at]` on, in one load."""
        tracker = self.mem.tracker
        if tracker is None or tracker.parts is None:
            return Vec(src[at + k] for k in range(count))
        loaded = []
        for k in range(count):
            tracker.unread = k not in tracker.parts
            loaded.append(src[at + k])
        tracker.unread = False
        return Vec(loaded)

    def _add(self, dst: Ptr, at: int, value, op: str = 'Add') -> None:
        """An atomic addition into `dst[at]`, or another operation of
        `_FOLDS`: one access, that needs no order with another of its kind
        (`Races.adding`)."""
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.adding = True
        try:
            dst[at] = _FOLDS[op](dst[at] or 0.0, value)
        finally:
            if tracker is not None:
                tracker.adding = False

    def _tma_reduce(self, tr, stmt: str) -> None:
        """A box of shared memory added into the tensor of a map (PTX ISA,
        "cp.reduce.async.bulk.tensor", `.add`), by the lane that reaches it
        -- the one its guard picks -- in the layout a copy through the map
        leaves (`_box`), what lies past the tensor's ends left out.  Added
        here; the box is read until that lane's wait on its bulk groups
        retires the reduction (`Races.reduce_issue`)."""
        tmap = self.env.get(tr.group('map'))
        if not isinstance(tmap, TensorMapArg):
            raise Abort(f'a reduction through {tr.group("map")!r}, which is '
                        f'no tensor map the kernel is handed: {stmt!r}')
        src = self.env.get(tr.group('src'))
        if not isinstance(src, Ptr):
            raise Abort(f'tensor reduction of an unknown buffer: {stmt!r}')
        width = self.widths.get(tr.group('src'))
        if width != tmap.size:
            raise Abort(f'a box of {tmap.size}-byte elements in '
                        f'{tr.group("src")!r}, whose element size is '
                        f'{width!r}: {stmt!r}')
        coords = [int(self.ev(c)) for c in _top_level(tr.group('coords'),
                                                      ',')][::-1]
        start = (src.off + int(self.ev(tr.group('si')))) * width
        dst = Ptr(self.mem, tmap.buffer, tmap.offset)
        arena = Ptr(self.mem, src.base)
        slots = []
        for at, slot in list(self._box(tmap, coords, start, width, stmt)):
            value = arena[slot]
            slots.append(slot)
            if at is not None:
                self._add(dst, at, value)
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.reduce_issue(tracker.lane, slots)

    def _bulk_reduce(self, br, stmt: str) -> None:
        """A run of shared memory added into global memory (PTX ISA,
        "cp.reduce.async.bulk", `.add`), by the lane that reaches it -- the
        one its guard picks: both starts on sixteen bytes, the run a multiple
        of sixteen, every element added.  Added here; the run is read until
        that lane's wait on its bulk groups retires the reduction
        (`Races.reduce_issue`), as a box's (`_tma_reduce`)."""
        dst = self.env.get(br.group('dst'))
        src = self.env.get(br.group('src'))
        if not isinstance(dst, Ptr) or not isinstance(src, Ptr):
            raise Abort(f'a bulk reduction between unknown buffers: {stmt!r}')
        width = self.widths.get(br.group('src'))
        if width is None or self.widths.get(br.group('dst'), width) != width:
            raise Abort(f'a bulk reduction between elements of '
                        f'{self.widths.get(br.group("dst"))!r} and {width!r} '
                        f'bytes: {stmt!r}')
        nbytes = int(br.group('bytes'))
        di = int(self.ev(br.group('di')))
        si = int(self.ev(br.group('si')))
        if (nbytes % 16 or (dst.off + di) * width % 16
                or (src.off + si) * width % 16):
            raise Abort(f'a bulk reduction of {nbytes} B from element '
                        f'{src.off + si} into {dst.off + di}: not on sixteen '
                        f'bytes: {stmt!r}')
        slots = []
        arena = Ptr(self.mem, src.base)
        for k in range(nbytes // width):
            value = arena[src.off + si + k]
            slots.append(src.off + si + k)
            self._add(dst, di + k, value)
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.reduce_issue(tracker.lane, slots)

    def _tma_load(self, tl, stmt: str) -> None:
        """A box through a tensor map, by the leader of the cursor for the
        lanes it is for, as a bulk copy (PTX ISA, "cp.async.bulk.tensor",
        `.tile`): the box's element `(i...)` -- outermost first -- is the
        tensor's at the coordinates plus `i`, or the fill where that lies
        past an end; in shared memory the box's rows lie one after the
        other, a swizzled box's each the swizzle's span long, and each
        address's 16-byte chunk is XORed with its 128-byte line, one, two or
        three bits for a swizzle of 32, 64 or 128 bytes -- the address in
        shared memory, with the arena at 0.  So a box starts on 128 bytes,
        which is checked, and a box placed off the swizzle's period lands
        where the hardware puts it, which is not where a buffer of the
        swizzle reads it.  In flight until the wait for the cursor's phase
        (`Races.bulk_wait`); the bytes announced are the whole box's, or
        the phase would never complete; and the box starts on 16 bytes
        along its rows, which the hardware otherwise refuses."""
        cursor = self.env.get(tl.group('cursor'))
        if not isinstance(cursor, _Cursor):
            raise Abort(f'tensor map copy through an unarmed cursor: '
                        f'{stmt!r}')
        self.mb_pending[cursor.name] = True
        if not cursor.leader:
            return
        self._mbarrier_arrive(cursor, stmt)
        tmap = self.env.get(tl.group('map'))
        if not isinstance(tmap, TensorMapArg):
            raise Abort(f'a copy through {tl.group("map")!r}, which is no '
                        f'tensor map the kernel is handed: {stmt!r}')
        dst = self.env.get(tl.group('dst'))
        if not isinstance(dst, Ptr):
            raise Abort(f'tensor map copy into an unknown buffer: {stmt!r}')
        width = self.widths.get(tl.group('dst'))
        if width != tmap.size:
            raise Abort(f'a box of {tmap.size}-byte elements into '
                        f'{tl.group("dst")!r}, whose element size is '
                        f'{width!r}: {stmt!r}')
        coords = [int(self.ev(c)) for c in _top_level(tl.group('coords'),
                                                      ',')][::-1]
        volume = 1
        for n in tmap.box:
            volume *= n
        if int(tl.group('bytes')) != volume * tmap.size:
            raise Abort(f'{tl.group("bytes")} bytes announced for a box of '
                        f'{volume * tmap.size}: the phase would not '
                        f'complete: {stmt!r}')
        start = (dst.off + int(self.ev(tl.group('di')))) * width
        placed = list(self._box(tmap, coords, start, width, stmt))
        src = Ptr(self.mem, tmap.buffer, tmap.offset)
        arena = Ptr(self.mem, dst.base)
        fill = float('nan') if tmap.nan else 0.0
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.bulk = cursor.name
        try:
            for at, slot in placed:
                arena[slot] = fill if at is None else src[at]
        finally:
            if tracker is not None:
                tracker.bulk = None

    def _bulk_copy(self, bc, stmt: str) -> None:
        """The copy through a bulk cursor: the leader moves the bytes for the
        whole multiplication, every other lane only notes it."""
        cursor = self.env.get(bc.group('cursor'))
        if not isinstance(cursor, _Cursor):
            raise Abort(f'bulk copy through an unarmed cursor: {stmt!r}')
        self.mb_pending[cursor.name] = True
        if not cursor.leader:
            return
        self._mbarrier_arrive(cursor, stmt)
        dst = self.env.get(bc.group('dst'))
        src = self.env.get(bc.group('src'))
        # The source may be a table of the generated file (`_bulk_bytes`).
        if not isinstance(dst, Ptr) or not isinstance(src, (Ptr, list)):
            raise Abort(f'bulk copy between unknown buffers: {stmt!r}')
        width = self.widths.get(bc.group('dst'))
        nbytes = int(bc.group('bytes'))
        if width is None or nbytes % width or nbytes % 16:
            raise Abort(f'bulk copy of {nbytes} B into {bc.group("dst")!r}, '
                        f'whose element size is {width!r}: {stmt!r}')
        di = int(self.ev(bc.group('di')))
        si = int(self.ev(bc.group('si')))
        _table_reach(src, si, nbytes // width, stmt)
        tracker = self.mem.tracker
        if tracker is not None:
            tracker.bulk = cursor.name
        try:
            for k in range(nbytes // width):
                dst[di + k] = src[si + k]
        finally:
            if tracker is not None:
                tracker.bulk = None

    def _plain(self, target: str, at: Optional[str], value: Optional[str],
               adds: bool, stmt: str) -> None:
        """`target = value`, `target[at] = value` or either with `+=`: the
        value before the index, as every form of it evaluates them.  Zero
        where a declaration names none."""
        result = self.ev(value) if value else 0.0
        if at is not None:
            base, index = self.env[target], self.ev(at)
            base[index] = base[index] + result if adds else result
        elif not adds:
            self.env[target] = result
        elif target in self.env:
            self.env[target] = self.env[target] + result
        else:
            raise Abort(f'{stmt!r}: {target} is not defined')

    def assign(self, stmt: str) -> None:
        plain = _PLAIN.get(stmt)
        if plain is not None:
            self._plain(*plain, stmt)
            return
        text = stmt
        sh = _STORE_HINTED.match(stmt)
        if sh:
            # A store with a hint is the assignment it hints.
            lhs, rhs = _first_operand(sh.group('rest'))
            counted = _from_pointer(lhs)
            if counted is None:
                self.assign(f'{lhs} = {rhs}')
            else:
                value = self.ev(rhs)
                self.ev(counted[0])[self.ev(counted[1])] = value
            return
        mma = _mma_statement(stmt)
        if mma is not None:
            self._mma(mma, stmt)
            return
        wg = _wgmma_statement(stmt)
        if wg is not None:
            self._wgmma(wg, stmt)
            return
        dpp = _dpp_statement(stmt)
        if dpp is not None:
            self._dpp(dpp, stmt)
            return
        tile = _tile_statement(stmt)
        if tile is not None:
            self._exchange(stmt, *tile)
            return
        if re.match(r'^asm\b', stmt) and 'tcgen05.' in stmt:
            self._tcgen05_asm(stmt)
            return
        if _REGISTER_BUDGET.match(stmt):
            # A warpgroup's registers (`setmaxnreg`): where values are held
            # is no value's.
            return
        ta = _TMEM_ALLOC.match(stmt)
        if ta:
            self._tmem_alloc(ta, stmt)
            return
        td = _TMEM_DEALLOC.match(stmt)
        if td:
            state = self._tc_state()
            if state['open'] or any(records for _, records
                                    in state['bound']) \
                    or state['writers'].any():
                raise Abort(f'tensor memory freed with products in flight: '
                            f'{stmt!r}')
            if self.lane == 0:
                # Freed: an access behind this reaches no column.
                self.mem.tmem_columns = None
            return
        if _TC_QUIET.match(stmt):
            return
        tc = _TC_COMMIT.match(stmt)
        if tc:
            # The products the issuing thread issued, onto the cursor's
            # mbarrier, which they arrive at once complete: they land at the
            # wait for its phase (`bulk_wait`).  Every thread notes it.
            cursor = self.env.get(tc.group('cursor'))
            if not isinstance(cursor, _Cursor):
                raise Abort(f'tcgen05 commit onto an unarmed cursor: '
                            f'{stmt!r}')
            self.mb_pending[cursor.name] = True
            if bool(self.ev(tc.group('issue'))):
                self._mbarrier_arrive(cursor, stmt)
                state = self._tc_state()
                state['bound'].append((tc.group('cursor'), state['open']))
                state['open'] = []
            return
        tc = _TC_COMMIT_ON.match(stmt)
        if tc:
            # The products the issuing thread issued, onto a ring's slot,
            # which they arrive at once complete: the arrival here, the
            # products bound to it -- they land where a thread waits for
            # its phase, or for a later commit's (`_tc_land`).
            if bool(self.ev(tc.group('issue'))):
                key = self._mb_key(tc, stmt)
                ring = self._mb_state(key, stmt)
                state = self._tc_state()
                state['bound'].append((f'mbar:{key[0]}:{key[1]}',
                                       state['open']))
                state['open'] = []
                self._mb_arrive(key, ring, stmt)
            return
        md = _MATRIX_DESC.match(stmt)
        if md:
            start = self.ev(md.group('buf'))
            if not isinstance(start, Ptr):
                raise Abort(f'a matrix descriptor of no buffer: {stmt!r}')
            self.env[md.group('name')] = _MatrixDesc(
                start + int(self.ev(md.group('idx'))),
                int(md.group('layout'), 16),
                self.widths.get(md.group('buf')) or 0)
            return
        if _WGMMA_FENCE.match(stmt) or _PROXY_FENCE.match(stmt) or \
                _OPERAND_FENCE.match(stmt):
            # Orderings the lanes here keep anyway: they run statement by
            # statement, and what a product reads is read where it is
            # issued -- and checked unchanged where it is retired.
            return
        if _WGMMA_COMMIT.match(stmt):
            self.wg_groups.append(self.wg_open)
            self.wg_open = []
            return
        ww = _WGMMA_WAIT.match(stmt)
        if ww:
            self._wgmma_wait(int(ww.group('pending')), stmt)
            return
        lm = _LDMATRIX.match(stmt)
        if lm:
            self._ldmatrix(lm, stmt)
            return
        sm = _STMATRIX.match(stmt)
        if sm:
            self._stmatrix(sm, stmt)
            return
        sb = _SPLIT_BF16.match(stmt)
        if sb:
            # Each term of the two values to nearest even, the remainder
            # carried; the first value's in the low half of each word.
            values = _top_level(sb.group('values'), ',')
            if len(values) != 2:
                raise Abort(f'splitFloatBF16x3 of {len(values)} values: '
                            f'{stmt!r}')
            first, second = (_split_bf16x3(self.ev(v)) for v in values)
            for name, low, high in zip(('hi', 'mid', 'lo'), first, second):
                self.env[sb.group(name)] = low | high << 16
            return
        sb = _SPLIT_BF16_VECTORS.match(stmt)
        if sb:
            # `hip.h`'s split of four, eight or sixteen values: a vector a
            # term, here of the BF16 numbers.
            args = [a.strip() for a in _top_level(sb.group('args'), ',')]
            if len(args) != 3 + int(sb.group('count')):
                raise Abort(f'a BF16 split of {len(args) - 3} values: '
                            f'{stmt!r}')
            split = [_split_bf16x3(self.ev(text)) for text in args[3:]]
            for name, term in zip(args[:3], zip(*split)):
                self.env[name] = Vec(_bf16_bits(bits) for bits in term)
            return
        sp = _SPLIT_TF32.match(stmt)
        if sp:
            # The upper half rounded, the lower the remainder as it is: what
            # the device keeps of it is the instruction's to decide (`_tf32`).
            value = self.ev(sp.group('value'))
            upper = _round_tf32(value)
            self.env[sp.group('upper')] = upper
            self.env[sp.group('lower')] = value - upper
            return
        lq = _LAUNCH_QUEUE.match(stmt)
        if lq:
            # The response slots in shared memory, which only the cursor reads.
            self.env[lq.group('name')] = lq.group('name')
            return
        lc = _LAUNCH_CURSOR.match(stmt)
        if lc:
            self.env[lc.group('name')] = _LaunchCursor(self.launches)
            return
        ls = _LAUNCH_START.match(stmt)
        if ls and isinstance(self.env.get(ls.group('name')), _LaunchCursor):
            self.env[ls.group('name')].start(self.ev(ls.group('queue')))
            return
        if stmt.startswith(('tensorforge::mbarrier', 'tensorforge::bulkCopyOn',
                            'tensorforge::tmaLoadOn',
                            'tensorforge::ldsRing')):
            self._ring_statement(stmt)
            return
        tc = _TILE_CLAIM.match(stmt)
        if tc:
            self._tile_claim(tc, stmt)
            return
        bm = _BULK_ARM.match(stmt)
        if bm:
            barrier = self.env.get(bm.group('bar'))
            if not isinstance(barrier, Ptr):
                raise Abort(f'bulk cursor on an unknown barrier: {stmt!r}')
            cursor = _Cursor(bm.group('name'), bool(self.ev(bm.group('leader'))),
                             barrier)
            if cursor.leader:
                barrier[0] = 1.0
                self._mbarrier_phases()[(barrier.base, barrier.off)] = 0
            self.env[cursor.name] = cursor
            self.mb_pending[cursor.name] = False
            self.mb_waits[cursor.name] = 0
            return
        tm = _TMA_LOAD.match(stmt)
        if tm:
            self._tma_load(tm, stmt)
            return
        tr = _TMA_REDUCE.match(stmt)
        if tr:
            self._tma_reduce(tr, stmt)
            return
        br = _BULK_REDUCE.match(stmt)
        if br:
            self._bulk_reduce(br, stmt)
            return
        bw = _BULK_WAIT_READ.match(stmt)
        if bw:
            tracker = self.mem.tracker
            if tracker is not None:
                tracker.reduce_wait(tracker.lane, int(bw.group('pending')))
            return
        bc = _BULK_COPY.match(stmt)
        if bc:
            self._bulk_copy(bc, stmt)
            return
        bw = _BULK_WAIT.match(stmt)
        if bw:
            cursor = self.env.get(bw.group('cursor'))
            if not isinstance(cursor, _Cursor):
                raise Abort(f'bulk wait on an unarmed cursor: {stmt!r}')
            self._mbarrier_wait(cursor, stmt)
            self._tc_land(bw.group('cursor'))
            cursor.barrier[0]
            tracker = self.mem.tracker
            if tracker is not None:
                tracker.bulk_wait(tracker.lane, cursor.name)
            return
        td = _TENSOR_DESC.match(stmt)
        if td:
            self._tensor_desc(td, stmt)
            return
        tl = _TENSOR_LOAD.match(stmt)
        if tl:
            self._tensor_load(tl, stmt)
            return
        if re.search(r'tensor_load_to_lds|tensorforge::tensor(?:Load|'
                     r'Descriptor)\b', stmt):
            raise Abort(f'tensor copy not modeled: {stmt!r}')
        br = _BUFFER_RESOURCE.match(stmt)
        if br:
            base = self.ev(br.group('base'))
            if not isinstance(base, Ptr):
                raise Abort(f'a buffer resource over no buffer: {stmt!r}')
            self.env[br.group('name')] = _Resource(
                base, int(self.ev(br.group('bytes'))))
            return
        bs = _BUFFER_STORE.match(stmt)
        if bs:
            self._buffer_store(bs, stmt)
            return
        bl = _BUFFER_LDS.match(stmt)
        if bl:
            self._buffer_lds(bl, stmt)
            return
        if re.match(r'^(?:const\s+)?tensorforge::(?:BufferResource|buffer'
                    r'(?:Store|Add|LoadLds))\b', stmt):
            raise Abort(f'buffer access not modeled: {stmt!r}')
        # A global window bound through a memory-space pointer,
        # `tensorforge::SpacePtrRestrict<double, tensorforge::GlobalMemspace>
        # const glb_m0 = ...`, is a pointer to its element type here: the
        # comma inside the template arguments would keep `_DECL` from matching
        # it.
        stmt = re.sub(r'^tensorforge::SpacePtr\w*\s*<\s*((?:const\s+)?[\w:]+)\s*,[^>]*>'
                      r'\s*(?:const\s+)?(\w+\s*=)', r'\1 * const \2', stmt)
        m = _DECL.match(stmt)
        am = re.match(r'^(?:const\s+)?auto\s*&\s*(\w+)\s*=\s*(.+)$', stmt)
        if am:
            self.env[am.group(1)] = self.ev(am.group(2))   # alias: same object
            return
        vm = _VEC_STORE.match(stmt)
        if vm:
            # `*(SomeVecType*)&name[expr] = value;`  The components go to
            # consecutive slots, which is the whole content of a wide store --
            # and the reason this has to be modeled rather than skipped: a
            # cyclic reader of a blocked image produces plausible code and
            # wrong numbers, and nothing else in the harness looks at numbers.
            _ty, name, idx, rhs = vm.groups()
            base = self.env.get(name)
            if base is None:
                raise Abort(f'store into unknown {name!r}')
            val = self.ev(rhs)
            start = int(self.ev(idx))
            if not isinstance(val, Vec):
                val = Vec([val])
            for k, comp in enumerate(val):
                base[start + k] = comp
            return
        if '::' in stmt and _VEC_ASSIGN.match(stmt):
            # A widened store in a form `_VEC_STORE` does not parse.  Refused
            # rather than skipped: a skipped store leaves its destination at
            # zero, and a kernel evaluated that way still agrees with itself.
            raise Abort(f'vector assignment not modeled: {stmt!r}')
        dm = _LDS_DMA.match(stmt)
        if dm:
            self._lds_dma(dm, stmt)
            return
        if 'global_load_lds' in stmt:
            raise Abort(f'LDS-DMA not modeled: {stmt!r}')
        am = _ASYNC_LDS.match(stmt)
        if am:
            self._async_lds(am, stmt)
            return
        if 'global_load_async_to_lds' in stmt:
            raise Abort(f'copy into the LDS not modeled: {stmt!r}')
        cp = _ASYNC_COPY.match(stmt) or _ASYNC_FILL.match(stmt)
        if cp:
            # The transfer half of the pipeline primitives.  It moves data, so
            # it is carried out here rather than left to the catch-all below
            # with the commit and the wait, which do not: `Slot` fills an
            # unwritten address from its seed, so a skipped transfer would
            # still produce a full destination of plausible numbers, none of
            # which had been through it.
            #
            # Completion is not modeled and does not need to be.  The wait is
            # the only point at which the copy is guaranteed done, this
            # interpreter is sequential, and finishing early is the one
            # rounding of `cp.async` that no reader here can observe.
            self._async_copy(cp, stmt)
            return
        if 'memcpy_async' in stmt or 'copyAsyncFill' in stmt:
            # Another spelling.  Refused rather than swallowed: a transfer
            # that quietly does nothing produces plausible numbers, as
            # above.
            raise Abort(f'async copy not modeled: {stmt!r}')
        if (('pipeline' in stmt or '::' in stmt)
                and not _VEC_DECL.match(stmt) and 'tensorforge::' not in stmt
                and 'std::' not in stmt
                # `::` is also what separates an inline asm's empty output
                # list from its inputs, and `red.global.add` is written that
                # way.  Swallowed here, the accumulation it performs would
                # simply not happen on the host: the oracle reported no
                # write to the destination at all rather than a wrong one.
                and not _ATOMIC_ADD_ASM.match(stmt)
                # Nor is a function that the run was given.
                and not any(python_name(name) in self.env
                            for name in _CALLED.findall(stmt))):
            # The commit and the wait of the pipeline primitives, the grid
            # barrier: statements with no effect on the values compared here.
            # A declaration whose *type* is namespaced is not one of those --
            # swallowing `tensorforge::VectorT<float,2> v = ...` would leave
            # the name unbound -- and neither is a call into `tensorforge::`
            # or the standard library.
            return
        if m and m.group('name') not in ('return',):
            name = m.group('name')
            if m.group('ptr') or m.group('arr'):
                self.widths[name] = _scalar_bytes(stmt)
            if m.group('ptr') and m.group('arr') and m.group('init'):
                # A table of pointers, which a merged run indexes by its
                # counter (`DeclareOperandTable`).
                self.env[name] = [self.ev(p) for p in _top_level(
                    m.group('init').strip()[1:-1], ',')]
                return
            if m.group('arr'):
                self.env[name] = Ptr(self.mem, f'{name}#{id(self.env)}')
                # What a list leaves out is zero.
                begin = (_top_level(m.group('init').strip()[1:-1], ',')
                         if m.group('init') else [])
                for i in range(int(m.group('dim'))):
                    self.env[name][i] = (self.ev(begin[i]) if i < len(begin)
                                         else 0.0)
                return
            init = m.group('init')
            zero = _VEC_ZERO.match(stmt)
            if zero:
                init = zero.group('type') + '{}'
            elif init and _BOOL_DECL.match(stmt):
                init = f'(({init}) != 0)'
            if not m.group('ptr'):
                _PLAIN[text] = name, None, init, False
            self.env[name] = self.ev(init) if init else 0.0
            return
        cm = re.match(r'^(\w+)\s*(\[.*\])?\s*\+=(.*)$', stmt)
        if cm:
            # `target += value`, an accumulator updated in place
            # (`IRBuilder.accumulate`).
            name, at, rhs = cm.groups()
            _PLAIN[text] = (name, at.strip()[1:-1] if at else None,
                            rhs.strip(), True)
            self._plain(*_PLAIN[text], stmt)
            return
        if '=' in stmt and not re.search(r'[=!<>]=', stmt.split('=')[0] + '='):
            lhs, rhs = stmt.split('=', 1)
            lhs, rhs = lhs.strip(), rhs.strip()
            am = re.match(r'^(\w+)\s*(?:\[(.*)\])?$', lhs)
            if am is None:
                raise Abort(f'unsupported lhs {lhs!r}')
            _PLAIN[text] = am.group(1), am.group(2), rhs, False
            self._plain(*_PLAIN[text], stmt)
            return
        if stmt.startswith('__builtin_assume(__isGlobal('):
            # What a pointer points into is the compiler's to know.
            return
        if re.match(r'^(__syncthreads|__syncwarp|__threadfence)\s*\(', stmt):
            return
        if re.match(r'^__builtin_amdgcn_sched_barrier\s*\(', stmt):
            return                      # a fence for the compiler's schedule
        if _NO_VALUE.match(stmt):
            # The engines' orderings and hints (`pir.engines`): a priority, a
            # scheduling group, a memory fence, a counter wait, a gfx1250
            # object's setup and rendezvous, a cache hint for the next
            # element's data (`pir.prefetch`), the wait for the grid
            # launched ahead (`pir.griddep`; one grid runs here), a value
            # pinned to its place in the instruction stream (`hip.h`'s
            # `pin`) -- nothing a value changes by.  The rendezvous
            # themselves are the race tracker's.
            return
        if stmt.startswith('using namespace '):
            return
        am = _ATOMIC_ADD.match(stmt) or _ATOMIC_ADD_ASM.match(stmt)
        if am:
            # `dest[i] += value`, and every lane that reaches this statement
            # performs one.  That is the whole content of an atomic here: the
            # interpreter runs the lanes in lockstep over one shared `Slot`,
            # so summing the arrivals *is* the hardware's guarantee, and the
            # ordering an atomic also promises does not change a sum.
            #
            # Modeled rather than skipped, and rather than treated as a
            # store.  Skipping would leave the accumulation out of the
            # comparison entirely, and the atomic path without numerical
            # coverage on the host; treating it as `=` would agree with the
            # correct answer whenever exactly one lane arrives, which is
            # precisely the case that is never in doubt.
            base, index, value = am.group('base'), am.group('idx'), am.group('val')
            self._add(self.env[base], self.ev(index), self.ev(value))
            return
        am = _ATOMIC_UPDATE.match(stmt)
        if am:
            self._add(self.env[am.group('base')], self.ev(am.group('idx')),
                      self.ev(am.group('val')), am.group('op'))
            return
        if stmt.startswith('extern ') or stmt.startswith('__shared__'):
            return                      # the shared arena, modeled as a base
        if re.match(r'^(?:const\s+)?auto\s*\*?\s*\w+', stmt) and '=' not in stmt:
            return
        raise Abort(f'unsupported statement {stmt!r}')


#: Statements of the engines with no effect on a value (`Interp.assign`).
_NO_VALUE = re.compile(
    r'^(?:__builtin_amdgcn_(?:s_setprio|sched_group_barrier|fence|s_waitcnt'
    r'|s_wait_asynccnt|s_wait_tensorcnt)|__threadfence_block'
    r'|__atomic_signal_fence'
    r'|tensorforge::(?:sync|arrive|join)NamedBarrier(?:<[^>]*>)?'
    r'|tensorforge::joinRoleBarriers<[^>]*>'
    r'|tensorforge::gridDependencyWait'
    r'|tensorforge::pin'
    r'|tensorforge::prefetch(?:Runs)?(?:L1|L2|Hinted)(?:<[^>]*>)?)\s*\(')


def _parenthesized(text: str) -> bool:
    """Whether every parenthesis of `text` outside its string literals is
    closed."""
    depth, quoted = 0, False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            depth += (ch == '(') - (ch == ')')
    return depth <= 0


#: A name that the emitter numbers: that of one value, in the whole text.
_NUMBERED = re.compile(r'\bv\d+(?:_\w+)?\b')


def _in_scope(body: List) -> List:
    """`body`, whose values are named inside the braces that declare them.

    The run itself would not notice, since a lane keeps every name that it
    has met.  Where a name stands first, there it is declared."""
    homes: Dict[str, int] = {}
    scopes = itertools.count()

    def names(text: str, within: Tuple[int, ...]) -> None:
        for name in _NUMBERED.findall(text):
            if homes.setdefault(name, within[-1]) not in within:
                raise Abort(f'{name}: used outside of the braces that declare '
                            f'it: {text!r}')

    def walk(block: List, within: Tuple[int, ...]) -> None:
        within = (*within, next(scopes))
        for kind, *parts in block:
            # What a loop's head declares belongs to the loop.
            inner = (*within, next(scopes)) if kind == 'for' else within
            for part in parts:
                if isinstance(part, str):
                    names(part, inner)
                elif part:
                    walk(part, inner)

    walk(body, ())
    return body


def parse(src: str) -> List:
    """Line-based parse into nested statement nodes."""
    lines = []
    #: An inline asm spread over several lines, `mma.sync`'s, as one
    #: statement: its template and operand lists are one call.
    held = None
    for raw in src.splitlines():
        t = raw.split('//')[0].strip()
        if held is not None:
            held = f'{held} {t}'
            if not _parenthesized(held):
                continue
            t, held = held, None
        elif re.match(r'^asm\s*(?:volatile\s*)?\(', t) and not _parenthesized(t):
            held = t
            continue
        if not t or t.startswith('#'):
            continue
        while t.endswith('{') and len(t) > 1:     # `for (...) {` on one line
            lines.append(t[:-1].strip())
            t = '{'
        lines.append(t)

    pos = 0

    def block() -> List:
        nonlocal pos
        out = []
        while pos < len(lines):
            t = lines[pos]
            if t == '}':
                pos += 1
                return out
            pos += 1
            if t == '{':
                out.append(('block', block()))
                continue
            m = _IF.match(t)
            if m:
                if pos < len(lines) and lines[pos] == '{':
                    pos += 1
                    body = block()
                else:
                    body = [('expr', lines[pos].rstrip(';'))]
                    pos += 1
                els = None
                if pos < len(lines) and lines[pos].startswith('else'):
                    pos += 1
                    if pos < len(lines) and lines[pos] == '{':
                        pos += 1
                        els = block()
                out.append(('if', m.group('c'), body, els))
                continue
            m = _FOR.match(t)
            if m:
                if pos < len(lines) and lines[pos] == '{':
                    pos += 1
                    body = block()
                else:
                    body = [('expr', lines[pos].rstrip(';'))]
                    pos += 1
                out.append(('for', m.group('v'), m.group('a'), m.group('cmp'),
                            m.group('b'), m.group('step'), body))
                continue
            m = _WHILE.match(t)
            if m:
                if pos < len(lines) and lines[pos] == '{':
                    pos += 1
                    body = block()
                else:
                    body = [('expr', lines[pos].rstrip(';'))]
                    pos += 1
                out.append(('while', m.group('c'), body))
                continue
            if t.rstrip(';').strip() == 'break':
                out.append(('break',))
                continue
            out.append(('expr', t.rstrip(';')))
        return out

    return _in_scope(block())


def _kernel_start(src: str) -> int:
    """Where the kernel's body opens: the first brace after `__global__`.

    Not the file's first brace -- the generator writes what the kernel
    reads by name ahead of it, a parameter table's struct or a table of
    numbers at namespace scope, and either has braces of its own."""
    at = src.find('__global__')
    return src.index('{', max(at, 0))


def _first_kernel(src: str) -> str:
    """`src` up to the end of its first kernel where others are behind it: a
    file may hold the same body under other launch bounds
    (`Options.ceiling_dispatch`), or a kernel for small batches or for large
    ones (`Options.batch_dispatch`, `Options.lanes_dispatch`), whose operands
    and tables have names of their own."""
    head = src.find('__global__')
    behind = src.find('__global__', head + 1)
    if head < 0 or behind < 0:
        return src
    depth = 0
    for brace in re.finditer('[{}]', src[head:behind]):
        depth += 1 if brace[0] == '{' else -1
        if depth == 0:
            return src[:head + brace.end()]
    return src[:behind]


_COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)

#: A table of numbers at namespace scope, as `Lexic.module_constant` spells
#: one on CUDA and HIP, for an NVIDIA device under AdaptiveCpp, or anywhere
#: else.
_MODULE_ARRAY = re.compile(
    r'(?:static\s+__device__|(?:__device__\s+)?(?:const|constexpr))\s+'
    r'[\w:]+\s+(?P<name>\w+)\s*'
    r'\[\s*\d+\s*\]\s*=\s*\{(?P<values>[^}]*)\}\s*;')


def _table_reach(src, at: int, count: int, stmt: str) -> None:
    """A copy out of a table of the generated file reads inside it: the
    table ends where its numbers do, and a slot past them is a read past
    the definition.  (A buffer of memory has no end here.)"""
    if isinstance(src, list) and not (0 <= at and at + count <= len(src)):
        raise Abort(f'a copy of {count} elements from {at} on out of a table '
                    f'of {len(src)}: {stmt!r}')


def _number(text: str):
    """A literal of such a table: an integer -- unsigned, a word of two BF16
    terms say, with its suffix -- or a float with its suffix."""
    text = text.strip()
    try:
        return int(text.rstrip('uU'))
    except ValueError:
        return float(text.rstrip('fF'))


class _Names(NamedTuple):
    """The names a source uses for what `_base_env` binds."""
    tables: Tuple[str, ...]
    values: Tuple[str, ...]
    constants: Dict[str, List]
    operands: Tuple[str, ...]
    offsets: Tuple[str, ...]
    strides: Tuple[str, ...]
    slots: Tuple[str, ...]
    counts: Tuple[str, ...]
    flags: Tuple[str, ...]
    indexed: bool


@functools.lru_cache(maxsize=4)
def _names(src: str) -> _Names:
    """Read off the source once for all the lanes that run it."""
    def found(pattern, text=src):
        return tuple(dict.fromkeys(re.findall(pattern, text)))
    head = src[:_kernel_start(src)] if '{' in src else ''
    body = _COMMENT.sub('', src[len(head):])
    # A text that no compiler takes has no numbers.  One without parameters
    # is no kernel but a body, which names what it reads itself.
    taken = head and not re.search(r'\(\s*\)\s*$', head)
    for name in found(r'\b(m\d+)\b', body) if taken else ():
        if not (re.search(rf'\b{name}\b', head)
                or re.search(rf'\b{name}\s*=[^=]', body)):
            raise Abort(f'{name}: the kernel neither takes nor declares it')
    return _Names(
        # An operand declared a pointer to pointers is a table of them, one
        # per element.
        tables=found(r'\*\s*(?:const\s*)?\*\s*(?:__restrict__\s*)?(m\d+)\b'),
        # An operand passed by value: a scalar the whole batch shares.
        values=found(r'[(,]\s*(?:const\s+)?(?:float|double|__float128|'
                     r'u?int\d+_t)\s+(m\d+)\s*(?=[,)])', head),
        # Numbers the file defines ahead of the kernel, at namespace scope
        # (`Generator.module_table_definitions`).
        constants={m.group('name'): [_number(v) for v in
                                     m.group('values').split(',')]
                   for m in _MODULE_ARRAY.finditer(head)},
        operands=found(r'\b(m\d+)\b'),
        offsets=found(r'\b(\w*_extraOffset)\b'),
        strides=found(r'\b(m\d+_stride)\b'),
        slots=found(r'\b(m\d+_slot)\b'),
        counts=found(r'\b(numElements\d+)\b'),
        flags=found(r'\b(flags\d+)\b'),
        indexed=re.search(r'\belementIndices\b', src) is not None)


def _base_env(src: str, mem: Slot, tid: int, lanes: int = 256,
              mults: int = 1, mult: int = 0, block: int = 0,
              grid: int = 1) -> Dict[str, object]:
    """The names a kernel body starts with, for one lane.

    `blockDim` follows the launcher.  `blockDim.x` appears in no generated
    kernel today, but `blockDim.y` is the stride of the batch loop in most of
    them, and a fixed 1 there is a guess that happens to agree only while
    `numElements` is 1.  `mult` is the multiplication of the block the lane
    belongs to, `threadIdx.y`; `block` the block of a grid of `grid`.
    """
    env = {
        'threadIdx': type('T', (), {'x': tid, 'y': mult, 'z': 0})(),
        'blockIdx': type('B', (), {'x': block, 'y': 0, 'z': 0})(),
        'blockDim': type('D', (), {'x': lanes, 'y': mults, 'z': 1})(),
        'gridDim': type('G', (), {'x': grid, 'y': 1, 'z': 1})(),
    }
    names = _names(src)
    for name in names.tables:
        env.setdefault(name, PtrTable(mem, name))
    # The number its one slot holds.
    for name in names.values:
        env.setdefault(name, mem.read(name, 0))
    # A table the lanes index.
    for name, numbers in names.constants.items():
        env.setdefault(name, Table(numbers))
    for name in names.operands:
        env.setdefault(name, Ptr(mem, name))
    for name in names.offsets:
        env.setdefault(name, 0)
    # The address parameters bound at run time (`ElementAddressing`): a slot
    # of 0, and a stride that keeps the elements of every operand a test
    # declares apart, as the preset's width does.  `scalars` sets others.
    for name in names.strides:
        env.setdefault(name, _PRESET_SLOTS)
    for name in names.slots:
        env.setdefault(name, 0)
    if names.indexed:
        env.setdefault('elementIndices', Indices())
    for name in names.counts:
        env.setdefault(name, 1)
    for name in names.flags:
        env.setdefault(name, None)
    env['totalShrMemPtr'] = Ptr(mem, 'shr')
    return env


#: Whether `Lockstep` runs the two arms of an `if` as coroutines
#: (`Lockstep._arms`): an arm whose next statement is a wait on a ring's
#: mbarrier for a phase that has not completed (`Interp.ring_wait_pending`)
#: hands over to the other arm, and the run resumes it once the other has
#: gone as far as it can -- so that roles waiting on each other's
#: mbarriers run as they do on the device, a role's region a loop of its
#: own.  Where neither arm can go on, the run is the hang it would be: the
#: wait refuses as it always did.  False runs an arm whole before the
#: other, as the oracle did before roles: a wait can then only be met by a
#: statement ahead of it in that order.
COROUTINE_ARMS = True


class Lockstep:
    """Drives a set of lanes through one body together.

    A cross-lane read is only answerable if the lanes have reached the same
    statement, so they are advanced statement by statement rather than lane by
    lane. Divergence is handled by partitioning: an `if` runs its arms on the
    lanes that take them, a `for` iterates while any lane is still in range,
    and a lane that is masked off simply does not execute the statements
    inside -- which is why a `readlane` of a value it never defined aborts
    rather than inventing one.

    `groups` are the lanes that read across each other, each a
    multiplication of the block; all of them together unless given.
    """

    def __init__(self, interps: List['Interp'],
                 groups: Optional[List[List['Interp']]] = None):
        self.interps = interps
        for group in groups if groups is not None else [interps]:
            for it in group:
                it.peers = group
        for it in interps:
            it.lockstep = self
        #: The lanes executing the statement at hand, and what of it was read
        #: as the wave's (`Interp._wave_uniform`).
        self.current: List['Interp'] = interps
        self.wave_cache: Dict = {}
        #: The lanes a condition around it holds off, by their numbers: those
        #: of an `if`'s other arm, and those done with a loop inside the one
        #: over the elements.  They come back to what their registers hold.
        #: Those that have left the outermost loop do not.
        self.outside: FrozenSet[int] = frozenset()
        self.tracker: Optional[Races] = interps[0].mem.tracker if interps \
            else None
        #: Statements executed so far: whether a round of coroutine arms
        #: went anywhere (`_arms`).
        self.steps = 0

    def _tracked(self, stmt: str, lanes: List['Interp']) -> None:
        """One statement under `Races`: the synchronization it is, and which
        lane each access belongs to."""
        tracker = self.tracker
        tracker.tick(stmt)
        kind = tracker.statement_kind(stmt)
        if kind == 'arrive':
            _, ident, _ = tracker.reach(stmt)
            for it in lanes:
                tracker.arrive(int(it.ev(ident)), it.lane)
        if kind == 'barrier' and tracker.drains(stmt):
            # The fence ahead of the barrier: the copies of every wave that
            # reaches it land first, and the barrier orders them.
            waves = sorted({it.lane // Races.DMA_WAVE for it in lanes})
            if sum(tracker.vmcnt(w, 0) for w in waves):
                tracker.tick(stmt)
        if kind == 'vmcnt':
            keep = tracker.vmcnt_of(stmt)
            for wave in sorted({it.lane // Races.DMA_WAVE for it in lanes}):
                tracker.vmcnt(wave, keep)
        if kind == 'asynccnt':
            keep = tracker.asynccnt_of(stmt)
            for wave in sorted({it.lane // Races.ASYNC_WAVE for it in lanes}):
                tracker.asynccnt(wave, keep)
        if kind == 'tensorcnt':
            keep = tracker.tensorcnt_of(stmt)
            for wave in sorted({it.lane // Races.TENSOR_WAVE for it in lanes}):
                tracker.tensorcnt(wave, keep)
        if kind == 'fence':
            for wave in sorted({it.lane // it.wave for it in lanes}):
                tracker.fence([it.lane for it in lanes
                               if it.lane // it.wave == wave], stmt)
        if kind == 'barrier':
            for present, waited, arrived in self._meetings(stmt, lanes):
                tracker.barrier([it.lane for it in present], arrived)
                missing = [it.lane for it in waited
                           if it not in present and it.lane not in arrived]
                if missing:
                    tracker.arrival(missing[0], len(present))
        guard = tracker.guard_of(stmt)
        tracker.parts = tracker.parts_of(stmt)
        for it in lanes:
            tracker.lane = it.lane
            if kind == 'commit':
                tracker.commit(it.lane)
            elif kind == 'wait':
                tracker.wait(it.lane, stmt)
            tracker.outside = guard is not None and not it.ev(guard)
            it.assign(stmt)
        tracker.outside = False
        if kind == 'mask':
            tracker.mask(stmt, lanes)
        elif kind == 'first':
            tracker.first(stmt, lanes)

    def _meetings(self, stmt: str, lanes: List['Interp']):
        """The rendezvous one barrier statement is, as `(present, waited,
        arrived)`: the lanes executing it that meet one another there, every
        lane of the run that has to be among them (`Races.reach`), and of a
        named barrier the lanes that arrived at it ahead without waiting.

        A lane's warp is its thread index in the block over the warp size,
        which is where the run places it (`evaluate_wave`): the lanes of one
        multiplication, and the multiplications one after another.
        """
        reach = self.tracker.reach(stmt)
        warp = Races.WARP
        if reach[0] == 'block':
            return [(lanes, self.interps, {})]
        out = []
        if reach[0] == 'warp':
            mask_of = (lambda it: int(it.ev(reach[1])) & 0xffffffff) \
                if reach[1] else (lambda it: 0xffffffff)
            keys = {}
            for it in lanes:
                keys.setdefault((it.lane // warp, mask_of(it)), []).append(it)
            for (w, mask), present in keys.items():
                waited = [it for it in self.interps if it.lane // warp == w
                          and mask >> (it.lane % warp) & 1]
                out.append((present, waited, {}))
            return out
        _, ident, count = reach
        keys = {}
        for it in lanes:
            keys.setdefault(int(it.ev(ident)), []).append(it)
        for key, present in keys.items():
            waited = [it for it in self.interps if int(it.ev(ident)) == key]
            if count is not None:
                # The barrier counts warps as they arrive, a warp's worth of
                # threads each, so a count the lanes of the id do not fill
                # completes early -- ordering only the warps it counted -- or
                # never.
                warps = {it.lane // warp for it in waited}
                counted = int(present[0].ev(count))
                if counted != len(warps) * warp:
                    self.tracker.count(len(warps) * warp, counted)
            out.append((present, waited, self.tracker.arrivals(key)))
        return out

    def run(self, block: List, lanes: Optional[List['Interp']] = None) -> None:
        """`block` for `lanes` (all of the run's by default).  Where every
        arm of the run waits (`_arms`), the hang it would be: the waiting
        lanes take their wait, which refuses it."""
        for stmt, waiting in self._exec(block, lanes):
            self.current, self.wave_cache = waiting, {}
            for it in waiting:
                it.assign(stmt)
            raise Abort(f'every arm of the run waits, at {stmt!r}')

    def _at(self, lanes: List['Interp'], outside: FrozenSet[int]) -> None:
        """`lanes` execute the next statement, `outside` held off."""
        self.current, self.outside, self.wave_cache = lanes, outside, {}

    def _arms(self, arms, looped: bool):
        """The arms of an `if`, `(block, lanes, outside)` each, as coroutines:
        each runs until it finishes or its next statement is a ring wait that
        cannot return yet, then the next; a round in which none went any
        further hands the wait of the first still waiting up -- to the arms
        of an enclosing `if`, which may complete its phase, or to `run`.
        Where none waits, the arms run whole one after the other, as they
        always did."""
        running = [self._exec(*arm, looped) for arm in arms]
        waits = {}
        while running:
            before = self.steps
            for arm in list(running):
                try:
                    waits[id(arm)] = next(arm)
                except StopIteration:
                    running.remove(arm)
                    waits.pop(id(arm), None)
            if running and self.steps == before:
                yield waits[id(running[0])]

    def _exec(self, block: List, lanes: Optional[List['Interp']] = None,
              outside: FrozenSet[int] = frozenset(), looped: bool = False):
        """`run` as a generator: what it yields is a wait the lanes cannot
        pass yet, `(statement, lanes waiting)` -- only with `COROUTINE_ARMS`,
        resumed by the arms of an `if` (`_arms`).  `outside` are the lanes
        held off (`Lockstep.outside`), and `looped` is whether a loop runs
        the block."""
        lanes = self.interps if lanes is None else lanes
        if not lanes:
            return
        for node in block:
            kind = node[0]
            self._at(lanes, outside)
            if kind == 'expr':
                while COROUTINE_ARMS and node[1].startswith(_RING_WAITS):
                    waiting = [it for it in lanes
                               if it.ring_wait_pending(node[1])]
                    if not waiting:
                        break
                    yield node[1], waiting
                    self._at(lanes, outside)
                self.steps += 1
                lanes[0].mem.statement = node[1]
                if self.tracker is not None:
                    self._tracked(node[1], lanes)
                else:
                    for it in lanes:
                        it.assign(node[1])
            elif kind == 'if':
                taken = [it for it in lanes if it.ev(node[1])]
                other = [it for it in lanes if it not in taken]
                arms = [(node[2], taken, outside.union(
                    it.lane for it in other))]
                if node[3] is not None:
                    arms.append((node[3], other, outside.union(
                        it.lane for it in taken)))
                if COROUTINE_ARMS and len(arms) == 2 and taken and other:
                    yield from self._arms(arms, looped)
                else:
                    for arm in arms:
                        yield from self._exec(*arm, looped)
            elif kind == 'for':
                v, a, cmp_, b, step = node[1:6]
                for it in lanes:
                    it.env[v] = it.ev(a)
                inc = 1 if '++' in step or '+=' in step else -1
                while True:
                    self._at(lanes, outside)
                    active = [it for it in lanes
                              if (it.env[v] < it.ev(b) if '<' in cmp_
                                  else it.env[v] > it.ev(b))]
                    if not active:
                        break
                    done = outside
                    if looped and len(active) < len(lanes):
                        done = outside.union({it.lane for it in lanes}
                                             - {it.lane for it in active})
                    yield from self._exec(node[6], active, done, True)
                    self._at(active, done)
                    for it in active:
                        it.env[v] += (it.ev(step.split('=')[1]) *
                                      (1 if '+=' in step else -1)
                                      if ('+=' in step or '-=' in step) else inc)
                        it.budget -= 1
                        if it.budget < 0:
                            raise Abort('budget exhausted')
            elif kind == 'while' and looped and any(
                    _leaves(n) for n in node[2]):
                yield from self._each_leaves(node, lanes, outside)
            elif kind == 'while':
                # Left by a `break` every lane takes at once: the loops that
                # break here -- the launch-control traversal -- leave on a
                # condition every thread of the block reads alike.
                while True:
                    self._at(lanes, outside)
                    active = [it for it in lanes if it.ev(node[1])]
                    if not active:
                        break
                    if len(active) != len(lanes):
                        raise Abort('lanes disagree on whether to enter a '
                                    'while loop')
                    try:
                        yield from self._exec(node[2], active, outside,
                                              True)
                    except _Break as left:
                        if len(left.lanes) != len(active):
                            raise Abort('a break some lanes of a loop take '
                                        'and others do not')
                        break
                    for it in active:
                        it.budget -= 1
                        if it.budget < 0:
                            raise Abort('budget exhausted')
            elif kind == 'break':
                raise _Break(lanes)
            elif kind == 'block':
                yield from self._exec(node[1], lanes, outside, looped)

    def _each_leaves(self, node, lanes: List['Interp'],
                     outside: FrozenSet[int]):
        """A `while` inside of the traversal, which each lane leaves for
        itself: where its `if (...) { break; }` holds for some, the others go
        on behind it, and the lanes that have left wait behind the loop."""
        inside = list(lanes)
        while inside:
            self._at(inside, outside)
            inside = [it for it in inside if it.ev(node[1])]
            for part in node[2]:
                left = outside.union({it.lane for it in lanes}
                                     - {it.lane for it in inside})
                if not inside:
                    break
                if not _leaves(part):
                    yield from self._exec([part], inside, left, True)
                    continue
                self._at(inside, left)
                inside = [it for it in inside if not it.ev(part[1])]
            for it in inside:
                it.budget -= 1
                if it.budget < 0:
                    raise Abort('budget exhausted')


def _leaves(node) -> bool:
    """Whether `node` is `if (...) { break; }`."""
    return (node[0] == 'if' and node[3] is None
            and [n[0] for n in node[2]] == ['break'])


#: `dim3 block(threads, mults, 1)` in the generated launcher.  The lane count
#: belongs to the kernel, not to the test that runs it, and this is where the
#: kernel states it.
_BLOCK_DIM = re.compile(r'\bblock\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*\d+\s*\)')


def launch_geometry(launcher: str) -> Tuple[int, int]:
    """``(lanes per multiplication, multiplications per block)``.

    Running more lanes than the launcher asks for is not a harmless surplus.
    A hop loop is only guarded where the extent does not divide evenly, so the
    invented lanes execute unguarded copies at their own offsets and read past
    the end of the operand -- which reads as a generator overrun and is not
    one.  It would stay invisible if the async copy were swallowed, because a
    lane that copies nothing reads nothing either.
    """
    m = _BLOCK_DIM.search(launcher)
    if not m:
        raise Abort('launcher states no block dimensions')
    return int(m.group(1)), int(m.group(2))


#: `config.sharedMemBytes = 1040 * sizeof(double);` in the generated launcher.
_SHARED_BYTES = re.compile(r'\bconfig\.sharedMemBytes = (\d+) \* sizeof\(')

#: Where a multiplication's window of shared memory starts, in the kernel: so
#: many elements behind the one before it (`ShrMemAlloc`).
_SHARED_WINDOW = re.compile(
    r'\btotalShrMem\[(\d+) \* (?:threadIdx\.y|tfMult) \+ \d+\]')


def launch_shared(launcher: str, kernel: str = '',
                  mults: Optional[int] = None) -> int:
    """How many elements of shared memory the launcher asks for: what
    `evaluate_wave` takes as `shared`.

    With `mults`, for a run of `kernel` on fewer multiplications than the
    launcher's block has: less the windows of the others, so that the end is
    as near to the last one run as it is to the block's last.  Sections may
    space theirs differently; then by the nearest, which leaves the others
    more than they have.
    """
    m = _SHARED_BYTES.search(launcher)
    if not m:
        raise Abort('launcher states no shared memory')
    windows = [int(n) for n in _SHARED_WINDOW.findall(kernel)]
    _, launched = launch_geometry(launcher)
    if mults is None or mults >= launched or not windows:
        return int(m.group(1))
    return int(m.group(1)) - (launched - mults) * min(windows)


def evaluate_wave(src: str, lanes: int, seed: int = 0,
                  globals_only: bool = False,
                  preset: Optional[Dict[str, object]] = None,
                  mults: int = 1,
                  races: Optional[List[Race]] = None,
                  elements: int = 1, block: bool = False,
                  launches: Union[Sequence[int], Dict[int, Sequence[int]]] = (),
                  grid: int = 1,
                  scalars: Optional[Dict[str, object]] = None,
                  wave: int = 64,
                  limit: int = LIMIT, shared: Optional[int] = None,
                  strays: Optional[List[Stray]] = None,
                  starts: Optional[Dict[str, int]] = None,
                  nulls: Optional[Dict[str, Collection[int]]] = None,
                  unneeded: Optional[Dict[str, Collection[int]]] = None
                  ) -> Dict:
    """Run one kernel body for `lanes` lanes together; return the memory.

    The difference from calling `evaluate` per lane is that the lanes share
    one memory *and* can see each other's registers, which is what a
    `readlane` needs. Everything a single-lane run could check, this checks
    too; what it adds is the cross-lane traffic -- the broadcast of an operand
    and the peeled tail of a widened lead dimension, neither of which a
    single-lane run can evaluate.

    `lanes` is the kernel's own, from `launch_geometry`, not a round number:
    see there for what a surplus lane does with the copies modeled.

    `races`, a list, collects the accesses to shared memory and to the
    tensors in global memory that no barrier orders (`Races`).  `elements`
    is the element count the kernel is handed:
    with one block of one multiplication the batch loop then visits each of
    them in turn, which is what carries a write across its back edge.
    `launches` are the CTA ids a launch-control queue hands the block after
    its own, in order (`_LaunchCursor`) -- or, by block, what each block's
    claims are granted (`Interp._tile_claim`): a dict from a block to its
    CTA ids, the blocks they cancel never run.

    `grid` runs every block of a grid that many blocks wide, one after the
    other on the one memory: a block's traversal of the batch is then its
    share of it, as the launch hands it out.  Blocks take no part in each
    other's work, so in turn is as good an order as any.

    `scalars` are kernel parameters passed by value, by name -- an operand's
    stride or slot bound at run time (`m3_stride`), its extra offset.  And
    the functions that somebody writes and the kernel calls, by
    `python_name`: of Python, each takes numbers and tuples of them and gives
    back a number, or an object with the members that the kernel reads.
    A preset `elementIndices` is the launch's index list, read as memory; the
    identity without one (`Indices`).

    `wave` is how many lanes a wave of the target has, which nothing in the
    text says: the masks of AMD's DPP merges count it (`Interp._merge`), and
    a fence at a wave's scope orders as many (`Races.fence`).

    `limit` is how many expressions a lane may evaluate before the run is
    given up (`Abort`), for a kernel that needs more than the default grants.

    `shared` is how many elements of shared memory the launch gives the block
    (`launch_shared`), and `strays`, a list, collects what reaches outside
    them (`Stray`): a lane past the rows of an operand reads on behind it,
    and drops what it reads, so the numbers do not show it.  Elements of the
    kernel's type, one a slot, as the allocator counts them.

    `starts` is, by array, how many numbers the place it starts at is a
    multiple of, where its layout says so (`Interp._place`).

    `nulls` are, by table of pointers, the entries that are null: of an
    output that an element leaves out (`Tensor.optional`).  `unneeded` are
    those that nothing may read or write through (`Abort`): of an input that
    the element needs for such outputs alone, or of what the kernel reaches
    under a condition that does not hold for it.

    The lanes run are those of the block's first multiplication, unless
    `block` asks for all `mults` of them.  What the block does together
    before its batch loop -- copying an operand all elements read into
    shared memory, each thread its share -- is only whole with every thread
    of the block taking part: run with the first multiplication alone, the
    other shares read as uninitialized shared memory.  The lanes of each
    multiplication read across their own multiplication only.
    """
    src = _first_kernel(src)
    body = src[_kernel_start(src):]
    mem = Slot(seed)
    if preset:
        _fill(mem, preset)
    # Whether a multiplication has an element of its own, or a mask says
    # which lanes have one (`Races`).
    own = None if Races._MASK.search(body) else lanes
    if races is not None:
        mem.tracker = Races(lanes=own, text=body)
    if strays is not None:
        mem.end = shared
    mem.starts.update(starts or {})
    mem.nulls.update(nulls or {})
    mem.unneeded.update(f'{table}@{int(entry)}' for table, entries
                        in (unneeded or {}).items() for entry in entries)
    #: The names of every lane of every block.  Scratch arrays go by their
    #: identity, so none may take another's place before the last block ran.
    names: List[Dict[str, object]] = []
    try:
        for cta in range(grid):
            if cta in getattr(mem, 'tile_cancelled', ()):
                # A CTA a claim cancelled (`Interp._tile_claim`): the block
                # that claimed it took its tile, and it never runs.
                continue
            if races is not None and cta:
                # Each block its own shared memory and its own copies in
                # flight: no access of one block orders or meets another's.
                races.extend(mem.tracker.found)
                mem.tracker = Races(lanes=own, text=body)
            groups = []
            for mult in range(mults if block else 1):
                group = []
                for tid in range(lanes):
                    env = _base_env(src, mem, tid, lanes=lanes, mults=mults,
                                    mult=mult, block=cta, grid=grid)
                    for name in _names(src).counts:
                        env[name] = elements
                    # A mask the preset gives is one the kernel is handed;
                    # without one, the pointer is null and every element
                    # counts.
                    for name in preset or ():
                        if (re.fullmatch(r'flags\d+', name)
                                or name == 'elementIndices'):
                            env[name] = Ptr(mem, name)
                    env.update(scalars or {})
                    interp = Interp(mem, env, limit)
                    interp.wave = wave
                    interp.lane = tid + mult * lanes
                    interp.launches = tuple(
                        launches.get(cta, ()) if isinstance(launches, dict)
                        else launches)
                    group.append(interp)
                groups.append(group)
            interps = [it for group in groups for it in group]
            names += [it.env for it in interps]
            try:
                Lockstep(interps, groups).run(parse(body))
            finally:
                _let_go(interps)
            if getattr(mem, 'tmem_columns', None) is not None:
                # PTX ISA, "tcgen05.alloc": what a block allocated, it frees
                # before it exits.
                raise Abort(f'block {cta} exits holding the tensor memory it '
                            f'allocated')
    finally:
        # The races found up to an abort as well: what the run met before
        # the statement it refused.
        if races is not None:
            races.extend(mem.tracker.found)
            mem.tracker = None
        if strays is not None:
            strays.extend(mem.strays.values())
        _forget()
    if globals_only:
        return {k: v for k, v in mem.data.items() if k[0].startswith('m')}
    return {(k[0].split('#')[0], k[1]): v for k, v in mem.data.items()}


def evaluate(src: str, tid: int = 0, seed: int = 0,
             globals_only: bool = False,
             preset: Optional[Dict[str, object]] = None,
             scalars: Optional[Dict[str, object]] = None,
             limit: int = LIMIT) -> Dict:
    """Run one kernel body for one thread; return the resulting memory.

    ``preset`` maps a global array name to a value every one of its slots is
    filled with before the run, or to a sequence of values for its first
    slots, one each.  Unwritten slots otherwise take a
    pseudo-random value derived from their identity, which is what makes two
    runs comparable --- but it also means an input cannot be *chosen*.  Being
    able to zero one operand turns this into a reference-free sensitivity
    test: if the result does not move when a term's operand is zeroed, the
    kernel is not using that term.
    """
    src = _first_kernel(src)
    body = src[_kernel_start(src):]
    mem = Slot(seed)
    if preset:
        _fill(mem, preset)
    env = _base_env(src, mem, tid)
    if preset and 'elementIndices' in preset:
        env['elementIndices'] = Ptr(mem, 'elementIndices')
    env.update(scalars or {})
    interp = Interp(mem, env, limit)
    try:
        interp.run(parse(body))
    finally:
        _let_go([interp])
        _forget()
    if globals_only:
        return {k: v for k, v in mem.data.items() if k[0].startswith('m')}
    # scratch arrays are keyed by env identity, which no other run shares;
    # key them by name and index, so that two runs compare
    return {(k[0].split('#')[0], k[1]): v for k, v in mem.data.items()}

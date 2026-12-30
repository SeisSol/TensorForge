# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Emit a driver that measures a kernel instead of checking it.

Structurally a sibling of :mod:`driver_emit` and deliberately not a mode of it:
that one exists to answer "is this right", reads its inputs from files and
writes its outputs to files, and every one of those decisions is wrong for a
measurement. What the two share is the part that must not be derived twice --
:func:`driver_emit.collect_operands` for which buffers exist and in which
order, and :func:`driver_emit.launcher_call_expr` for how the launcher wants
them spelled.

## One binary, two modes

`time` runs warm-up launches, then `iters` launches, and prints one JSON object.
`profile` runs warm-up launches and then exactly `iters` more, prints nothing,
and lets the vendor tool do the measuring. The same binary in both cases, so
the thing profiled is the thing timed -- and `rocprof-compute`, which re-runs
the whole application once per counter pass, gets an application whose runtime
is one argument away from short.

`list` prints the workloads the binary holds and the symbol each generated,
which is what a manifest is checked against.

`compare` says whether the kernels compute what they are timed for: every
element is computed once, at every batch of a list, and each output held
against what NumPy makes of the same numbers (`harness.expected`), which
`TFB_EXPECTED` names the directory of.  Everything else has to be as it was:
the inputs, and an element of every buffer behind the last one computed.
`check` needs no such numbers and says less: a checksum of the outputs, by
which to tell two builds apart.

## What the warm-up is for

The launcher caches its grid size in a function-local `static` and performs the
occupancy query and `cudaFuncSetAttribute` on the first call only. The first
launch is a different measurement from the rest, and at the batch sizes worth
running it is also the slowest by a wide margin. Discarding it is not hygiene,
it is the difference between measuring a kernel and measuring a one-off setup.

## What a launch finds in the cache

Every launch takes the same elements, unless asked otherwise: whatever of
them fits a cache is there when the launch starts.  A solver's launch finds
less.  Its elements were last touched a time step ago, and the rest of the
step came in between.  `TFB_ELEMENTS=n` at run time sets `n` elements up,
and every launch takes the next `batch` of them, from the first again where
fewer are left; with more bytes in them than the last cache holds, a launch
reads memory.  Kernels that wait for memory change places between the two.

## Launches that run at once

The launches of a run follow each other on one stream, and each has the whole
device.  A solver that hands the parts of a time step to several streams has
some of its launches there at once, and each has a part of it.
`TFB_STREAMS=n` at run time sends the launches to `n` streams in turn, every
one over elements of its own: at least `n` batches are set up.  A form that is
fast because it spreads over the device, and one that does more with less of
it, change places between the two.

## Two clocks, because they answer different things

Wall time over `iters` back-to-back launches on one stream, divided by `iters`,
includes the launch overhead -- which is what SeisSol pays, launching thousands
of small kernels per timestep. Event time around a single launch excludes the
queueing and is what a roofline wants. Neither is "the" time and both are
reported. Of launches on several streams there is wall time only: the run's,
divided by its launches.

SYCL gets wall time only. The launcher submits internally and does not hand its
event back, so there is nothing to query; reported as absent rather than as a
zero, so a caller can tell "no device clock here" from "took no time".

## Inputs

Filled on the host with a deterministic pattern in [0.5, 1.5) and copied once,
outside the timed region. The values matter for speed: zeros and denormals are
not representative on any of these machines, and a buffer left uninitialized
can contain both. And they matter for `compare`: every tensor and every
scalar passed at run time has values of its own, so that one taken for
another shows, and they repeat after `PERIOD` elements, so that NumPy has
that many to compute whatever the batch is.

A batch-constant operand whose numbers the description gives holds those
numbers instead (`host_values`).  SeisSol's operators are those numbers, so
they are as representative as anything, and a generator that builds them into
its code computes with them whatever the buffer holds: only with them in the
buffer too does a kernel that reads it compute the same thing, which is what
`check` compares two builds by.

## A sequence of launches

A kernel cut into launches (`emit_sequence_tu`) is one workload whose
`launch` issues its launches one after the other on one stream, the
temporaries passed between them in global memory: the wall clock is then the
sequence's with every launch's overhead in it, and the device clock spans the
first launch to the last.  `tfb_launches_<tag>` says how many there are.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorforge.common.basic_types import Datatype, FlagMode
from tensorforge.common.matrix import prepare

from . import layout
from .driver_emit import (collect_operands, launcher_call_expr,
                          reads_index_list)


def slug(name: str) -> str:
    """A C++ identifier fragment for a workload name.

    Workload names come from case modules and from captured kernel symbols, so
    they are not identifiers. Sanitized rather than hashed, because the point of
    the name in the source is that someone reading a compiler error can tell
    which workload it belongs to.
    """
    out = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    return out if out[:1].isalpha() or out[:1] == "_" else f"w_{out}"


# ----------------------------------------------------------------------
# Per-workload translation unit
# ----------------------------------------------------------------------

_TU_PREAMBLE = {
    "cuda": '#include <cuda_runtime.h>\n',
    "hip": '#include <hip/hip_runtime.h>\n',
    "sycl": '#include <sycl/sycl.hpp>\n',
}

_TU_MACROS_CUDAHIP = r"""
#define DEV_MALLOC(p, n)       (void)%(p)sMalloc(&(p), (n))
#define DEV_FREE(p)            (void)%(p)sFree((p))
#define DEV_MEMCPY_H2D(d,h,n)  (void)%(p)sMemcpy((d),(h),(n),%(p)sMemcpyHostToDevice)
"""


def _macros(backend: str) -> str:
    if backend == "cuda":
        return (
            "#define DEV_MALLOC(p, n)       (void)cudaMalloc(&(p), (n))\n"
            "#define DEV_FREE(p)            (void)cudaFree((p))\n"
            "#define DEV_MEMCPY_H2D(d,h,n)  (void)cudaMemcpy((d),(h),(n),cudaMemcpyHostToDevice)\n"
            "#define DEV_MEMCPY_D2H(h,d,n)  (void)cudaMemcpy((h),(d),(n),cudaMemcpyDeviceToHost)\n"
            "#define DEV_STREAM_PTR(s)      ((void*)(s))\n")
    if backend == "hip":
        return (
            "#define DEV_MALLOC(p, n)       (void)hipMalloc(&(p), (n))\n"
            "#define DEV_FREE(p)            (void)hipFree((p))\n"
            "#define DEV_MEMCPY_H2D(d,h,n)  (void)hipMemcpy((d),(h),(n),hipMemcpyHostToDevice)\n"
            "#define DEV_MEMCPY_D2H(h,d,n)  (void)hipMemcpy((h),(d),(n),hipMemcpyDeviceToHost)\n"
            "#define DEV_STREAM_PTR(s)      ((void*)(s))\n")
    # SYCL: allocations need the queue, which the driver hands over before any
    # setup call. A TU-local pointer keeps the macros nullary in the queue the
    # way the CUDA/HIP ones are.
    return (
        "extern sycl::queue* tfb_queue;\n"
        "#define DEV_MALLOC(p, n) do { (p) = static_cast<decltype(p)>("
        "sycl::malloc_device((n), *tfb_queue)); } while(0)\n"
        "#define DEV_FREE(p)            sycl::free((p), *tfb_queue)\n"
        "#define DEV_MEMCPY_H2D(d,h,n)  tfb_queue->memcpy((d),(h),(n)).wait()\n"
        "#define DEV_MEMCPY_D2H(h,d,n)  tfb_queue->memcpy((h),(d),(n)).wait()\n"
        "#define DEV_STREAM_PTR(s)      ((void*)(s))\n")


#: The elements after which the numbers of a batch repeat (`_fill`).  Few,
#: since NumPy computes a kernel for each of them; and a prime, so that an
#: element taken for another one a block's or a warp's elements away is one
#: with other numbers.
PERIOD = 61


def _start(alias: str) -> int:
    """Where in the pattern a tensor's values begin, by its name."""
    return zlib.crc32(alias.encode()) & 0xffff


def _fill(ctype: str, host: str, count: str, once: str, alias: str) -> str:
    """Deterministic non-degenerate values, cast to the operand's own type:
    `once` of them, and from there on the same again.

    Knuth's multiplicative hash over the index rather than an RNG: the same
    buffer contents on every run and on every host, so a timing difference
    between two runs is not a difference in what was in the arrays.  From
    another index on for every tensor, so that two of one shape hold
    different numbers.  A condition holds for some elements and not for
    others.  `filled` has the same for NumPy.
    """
    value = (f"0.5 + (double)(((i + {_start(alias)}u) * 2654435761u) "
             f"& 65535u) / 65536.0")
    value = (f"{value} >= 1.0" if ctype == "bool"
             else f"static_cast<{ctype}>({value})")
    return (f"        {{ {ctype}* q = ({ctype}*){host};\n"
            f"          const size_t n = {count};\n"
            f"          const size_t once = std::min(n, {once});\n"
            f"          for (size_t i = 0; i < once; ++i)\n"
            f"            q[i] = {value};\n"
            f"          for (size_t i = once; i < n; i += once)\n"
            f"            std::memcpy(q + i, q, "
            f"std::min(once, n - i) * sizeof({ctype})); }}")


def filled(count: int, dtype, alias: str) -> np.ndarray:
    """The first `count` of the values `_fill` writes into the buffer of
    `alias`, one of `dtype`."""
    hashed = (np.arange(count, dtype=np.int64) + _start(alias)) * 2654435761
    values = 0.5 + (hashed & 65535) / 65536.0
    return values >= 1 if np.dtype(dtype) == bool else values.astype(dtype)


@dataclass(frozen=True)
class Region:
    """Where the checksum reads an output: the box of cells the kernel
    writes, in the storage the export lays the tensor out in -- column-major
    over `sizes`, from `starts`.

    The box and not the buffer, because generators agree on the box and not
    on the rest: gemmforge writes the rows an aligned count pads the box to,
    and zeroes a whole destination before a copy, where TensorForge leaves
    what it does not compute alone -- and a checksum over the buffer would
    compare those, which nobody reads, instead of the numbers."""
    alias: str
    starts: Tuple[int, ...]
    sizes: Tuple[int, ...]
    lo: Tuple[int, ...]
    hi: Tuple[int, ...]


@dataclass
class Buffer:
    """A device buffer the entry points own: one tensor for the whole batch,
    or one block for a batch-constant one, and how it is filled, passed and
    summed.

    `stem` names it in the source -- `d_<stem>`, and `d_p_<stem>` for the
    pointer table of a `pointer_based` one.  `written` makes the table's
    pointees mutable, which a launch writing through it needs, and holds the
    buffer against NumPy's numbers where there are any.  `host` is
    what a batch-constant operand holds, in its storage order, where the
    description gave the numbers: SeisSol's operators are those numbers, and
    a kernel that takes them from the description and one that reads the
    buffer then agree.  `summed` puts it into the checksum, over `region`
    where there is one and over the whole buffer where not.  `room`: the
    numbers of an element with those behind it that a kernel may write over
    (`DriverOperand.room`), where that is more than `per`."""
    stem: str
    alias: str
    ctype: str
    per: int
    addressing: str
    written: bool = False
    host: Optional[Sequence[float]] = None
    summed: bool = False
    region: Optional[Region] = None
    room: int = 0

    @property
    def slab(self) -> int:
        """The numbers from one element to the next."""
        return max(self.per, self.room)


_DATATYPE_OF = {"float": Datatype.F32, "double": Datatype.F64}


def host_values(op) -> Optional[List[float]]:
    """What a batch-constant operand's buffer holds, from the description's
    numbers, in the storage the generator chose for it -- compressed by its
    `pack_index`, split into the parts `storage_parts` says -- the way the
    correctness harness prepares it (`runner.run_case`).  `None` where the
    description gives no numbers or the storage is one the harness cannot
    write, which leaves the buffer to the pattern."""
    if op.values is None or op.addressing != "none":
        return None
    dt = _DATATYPE_OF.get(op.ctype)
    if dt is None or op.storage_parts not in (1, 2, prepare.BF16_PARTS):
        return None
    flat = np.asarray(op.values, dtype=layout.np_dtype(dt))
    if op.pack_index is not None:
        flat = layout.pack(flat[None, :], np.asarray(op.pack_index), dt)
    if op.storage_parts == 2:
        try:
            flat = layout.split_tf32(
                flat, dt, planar=(op.storage_volume // 2
                                  if op.storage_planar else 0))
        except ValueError:
            return None
    elif op.storage_parts == prepare.BF16_PARTS:
        try:
            flat = layout.split_bf16(
                flat, dt, planar=(op.storage_volume // prepare.BF16_PARTS
                                  if op.storage_planar else 0))
        except ValueError:
            return None
    per = op.storage_volume or op.volume
    if flat.size != per:
        return None
    return [float(v) for v in flat]


def operand_buffer(op, stem: str, written: bool,
                   regions: Optional[Dict[str, Region]]) -> Buffer:
    """The buffer of one launcher operand of TensorForge's.

    `storage_volume` and not `volume`: the batch stride the kernel uses is
    `Tensor.storage_volume()` (ptr_manip.py), which is the compressed count
    for a sparse tensor.  Allocating the dense volume would be harmless;
    allocating less than the stride would not, and the two names being one
    letter apart is reason enough to say which is meant."""
    alias = op.alias or op.kernel_name
    return Buffer(
        stem=stem, alias=alias, ctype=op.ctype,
        per=op.storage_volume or op.volume, addressing=op.addressing,
        written=written, host=host_values(op),
        summed=(alias in regions) if regions is not None else op.is_sink,
        region=(regions or {}).get(alias), room=op.room)


def _check_addressing(ops, indexed: bool = True) -> None:
    for op in ops:
        if op.is_scalar:
            continue
        kinds = ("strided", "none", "pointer_based") + (
            ("indexed", "indexed_pointer") if indexed else ())
        if op.addressing not in kinds:
            raise NotImplementedError(
                f"operand {op.kernel_name} uses {op.addressing!r} addressing; "
                f"the measurement driver handles "
                f"{', '.join(repr(k) for k in kinds)} and 'scalar'")
        per = op.storage_volume or op.volume
        if (op.addressing != "none"
                and (op.offset or op.stride != per or op.slots != 1)):
            # One element after another, as the bare kinds lay the batch
            # out: a stride, an offset or slots of the operand's own would
            # need the buffer's length and the checksum's walk restated.
            raise NotImplementedError(
                f"operand {op.kernel_name} has address parameters of its own; "
                f"the measurement driver lays out the bare kinds")
        if op.residence == "argument":
            raise NotImplementedError(
                f"operand {op.kernel_name} is passed by value; the "
                f"measurement driver keeps every operand on the device")


def _literal(value: float, ctype: str) -> str:
    text = repr(float(value))
    return text + "f" if ctype == "float" else text


def _slab(b: Buffer) -> Tuple[str, str]:
    """The scalars from one element of the buffer to the next, and how many
    lie ahead of an element's data: `TFB_ELEMENT_SHIFT` in both for a pointer
    table (`tfb_element_shift`, 0 unless asked)."""
    if b.addressing == "pointer_based":
        return (f"((size_t){b.slab}u + tfb_element_shift())",
                "tfb_element_shift()")
    return f"(size_t){b.slab}u", "(size_t)0"


def _span(b: Buffer) -> str:
    elements = "" if b.addressing == "none" else " * batch"
    return f"{_slab(b)[0]}{elements} * {layout.element_bytes(b.ctype)}"


def _room(b: Buffer) -> str:
    """The bytes a buffer has: `_span`, and an element behind them that no
    launch may write (`tfb_strays`)."""
    elements = "2u" if b.addressing == "none" else "(batch + 1u)"
    return f"{_slab(b)[0]} * {elements} * {layout.element_bytes(b.ctype)}"


def _fill_function(b: Buffer) -> str:
    """`fill_<stem>`, which writes to the host what the buffer holds before
    the first launch: the pattern, and over it the numbers the description
    gives."""
    pattern = _fill(b.ctype, "h", f"({_room(b)}) / "
                    f"{layout.element_bytes(b.ctype)}",
                    f"(size_t){PERIOD}u * {_slab(b)[0]}", b.alias)
    given = (f"\n        std::memcpy(h, h_{b.stem}, sizeof(h_{b.stem}));"
             if b.host is not None else "")
    return (f"static void fill_{b.stem}(void* h, size_t batch) {{\n"
            f"        (void)batch;\n{pattern}{given} }}")


def buffer_code(buffers: Sequence[Buffer]) -> Tuple[List[str], List[str],
                                                     List[str], List[str]]:
    """Declarations, allocations, fills and frees for `buffers`."""
    decls, allocs, fills, frees = [], [], [], []
    for b in buffers:
        room = _room(b)
        decls.append(f"static {b.ctype}* d_{b.stem} = nullptr;")
        allocs.append(f"    DEV_MALLOC(d_{b.stem}, {room});")
        if b.addressing in ("pointer_based", "indexed_pointer"):
            # The pointers are *contiguous and in order*: element i lives at
            # `slab + i * per`, exactly where a STRIDED operand would put it.
            #
            # This is a choice and not the only one, which is why it is said
            # here rather than left to be inferred.  A pointer table is a
            # permutation of the batch, and the permutation is a first-order
            # term in what the kernel costs: identity keeps the coalescing a
            # STRIDED operand gets, and a scattered table would measure the
            # scatter as much as the code.  Identity is therefore the *upper
            # bound* on what pointer indirection can achieve, and a number
            # from it must not be read as what a mesh-ordered SeisSol batch
            # will see.  `TFB_ELEMENT_ORDER=shuffled` at run time is the
            # second layout (`tfb_element_order`): the table points at a
            # fixed permutation of the slabs, as an index list names one.
            #
            # An indexed pointer's table is one entry a cell, in the cells'
            # order: the index list is what names the element's.
            #
            # `i * per` and not `i`: `d_X` is a `ctype*`, so `+ i` advances by
            # one scalar where the kernel indexes by one batch element.
            ptr_bytes = "batch * sizeof(void*)"
            # `const` unless a launch writes through it.  `float**` does not
            # convert to `const float**` -- the language forbids it, because
            # through the second one could store a `const float*` into the
            # first's pointee -- so the table has the constness the writing
            # launcher's parameter has, and a launch that only reads a table
            # another one writes through is handed it cast.
            ptr_elem = b.ctype if b.written else f"const {b.ctype}"
            decls.append(f"static {ptr_elem}** d_p_{b.stem} = nullptr;")
            allocs.append(f"    DEV_MALLOC(d_p_{b.stem}, {ptr_bytes});")
            reorder = ("      tfb_reorder(h, batch);\n"
                       if b.addressing == "pointer_based" else "")
            # `TFB_ELEMENT_SHIFT=k` at run time: each element `k` scalars into
            # a slab `k` longer than its data (`_slab`), so that the elements'
            # alignment steps through the batch -- a layout of the element
            # blocks' fallback (`Options.sycl_element_blocks`).  A pointer
            # table of the batch's own only: an index list's cells are not
            # slabs of this buffer's.
            step, into = _slab(b)
            fills.append(
                f"    {{ void** h = (void**)std::malloc({ptr_bytes});\n"
                f"      if (!h) {{ std::fprintf(stderr, \"host alloc\\n\"); "
                f"std::exit(2); }}\n"
                f"      for (size_t i = 0; i < batch; ++i)\n"
                f"        h[i] = d_{b.stem} + i * {step} + {into};\n"
                + reorder +
                f"      DEV_MEMCPY_H2D(d_p_{b.stem}, h, {ptr_bytes});\n"
                f"      std::free(h); }}")
            frees.append(f"    DEV_FREE(d_p_{b.stem}); d_p_{b.stem} = nullptr;")
        if b.host is not None:
            values = ", ".join(_literal(v, b.ctype) for v in b.host)
            decls.append(f"static const {b.ctype} h_{b.stem}[] = {{{values}}};")
        decls.append(_fill_function(b))
        # Through a heap copy where the numbers are given, too: on PVC
        # (OpenCL) a copy straight out of the read-only array never completed
        # once the large inputs were in place, and every benchmark from batch
        # 4096 on sat in its setup until the timeout.
        fills.append(
            f"    {{ void* h = std::malloc({room});\n"
            f"      if (!h) {{ std::fprintf(stderr, \"host alloc\\n\"); "
            f"std::exit(2); }}\n"
            f"      fill_{b.stem}(h, batch);\n"
            f"      DEV_MEMCPY_H2D(d_{b.stem}, h, {room});\n"
            f"      std::free(h); }}")
        frees.append(f"    DEV_FREE(d_{b.stem}); d_{b.stem} = nullptr;")
    return decls, allocs, fills, frees


def indices_code() -> Tuple[List[str], List[str], List[str], List[str]]:
    """The launch's index list of a kernel that reads one: the cells in
    `tfb_element_order`'s order -- the identity, or the permutation
    `TFB_ELEMENT_ORDER=shuffled` asks for at run time."""
    return (["static unsigned* d_elementIndices = nullptr;"],
            ["    DEV_MALLOC(d_elementIndices, batch * sizeof(unsigned));"],
            ["    { std::vector<size_t> tfb_order(batch);\n"
             "      tfb_element_order(tfb_order.data(), batch);\n"
             "      unsigned* h = (unsigned*)std::malloc("
             "batch * sizeof(unsigned));\n"
             "      if (!h) { std::fprintf(stderr, \"host alloc\\n\"); "
             "std::exit(2); }\n"
             "      for (size_t i = 0; i < batch; ++i) "
             "h[i] = (unsigned)tfb_order[i];\n"
             "      DEV_MEMCPY_H2D(d_elementIndices, h, "
             "batch * sizeof(unsigned));\n"
             "      std::free(h); }"],
            ["    DEV_FREE(d_elementIndices); d_elementIndices = nullptr;"])


def flags_code() -> Tuple[List[str], List[str], List[str], List[str]]:
    """The batch flags of a kernel whose flag mode requires them: every
    element on."""
    return (["static unsigned* d_flags = nullptr;"],
            ["    DEV_MALLOC(d_flags, batch * sizeof(unsigned));"],
            ["    { unsigned* h = (unsigned*)std::malloc("
             "batch * sizeof(unsigned));\n"
             "      if (!h) { std::fprintf(stderr, \"host alloc\\n\"); "
             "std::exit(2); }\n"
             "      for (size_t i = 0; i < batch; ++i) h[i] = 1u;\n"
             "      DEV_MEMCPY_H2D(d_flags, h, batch * sizeof(unsigned));\n"
             "      std::free(h); }"],
            ["    DEV_FREE(d_flags); d_flags = nullptr;"])


def start_code(tag: str, buffers: Sequence[Buffer],
               tables: Sequence[str] = ()) -> List[str]:
    """What a launch opens with: what holds an entry an element -- the
    batch's own buffers, its pointer tables, and `tables`, the index list and
    the flags -- from the element on that `tfb_start_<tag>` named.  Under the
    namespace's names, which these hide, so that the call behind them reads
    as it does without.  The cells an index list names stay where they are:
    the list moves, and picks others."""
    lines = []
    for b in buffers:
        if b.addressing == "pointer_based":
            name, step = f"d_p_{b.stem}", "tfb_first"
        elif b.addressing == "strided":
            name, step = f"d_{b.stem}", f"tfb_first * (size_t){b.per}u"
        else:
            continue
        lines.append(f"  auto* const {name} = tfb_{tag}::{name} + {step};")
    return lines + [f"  auto* const {name} = tfb_{tag}::{name} + tfb_first;"
                    for name in tables]


def _dump_line(stem: str, span: str) -> str:
    """Where `$TFB_DUMP` names a directory, the summed buffer's bytes as the
    device left them, `<stem>.bin` in it: what a checksum that differs
    between two builds is made of, element by element."""
    return (f'    if (const char* dir = std::getenv("TFB_DUMP")) {{ '
            f'std::string path = std::string(dir) + "/{stem}.bin"; '
            f'if (FILE* f = std::fopen(path.c_str(), "wb")) {{ '
            f'std::fwrite(h, 1, {span}, f); std::fclose(f); }} }}')


def _region_sum(b: Buffer, span: str) -> str:
    """The checksum over `b.region`: every element's box, each cell weighted
    by its place in the buffer, as the whole buffer's cells are."""
    r = b.region
    strides = [1]
    for size in r.sizes[:-1]:
        strides.append(strides[-1] * size)
    count = "batch" if b.addressing != "none" else "1"
    lines = [f"  {{ void* h = std::malloc({span});",
             "    if (!h) { std::fprintf(stderr, \"host alloc\\n\"); "
             "std::exit(2); }",
             f"    DEV_MEMCPY_D2H(h, d_{b.stem}, {span});",
             _dump_line(b.stem, span),
             f"    const {b.ctype}* p = (const {b.ctype}*)h;",
             f"    for (size_t e = 0; e < {count}; ++e)"]
    indent = "    "
    for d in reversed(range(len(r.lo))):
        indent += "  "
        lines.append(f"{indent}for (size_t x{d} = {r.lo[d]}u; "
                     f"x{d} < {r.hi[d]}u; ++x{d})")
    offset = " + ".join(f"(x{d} - {r.starts[d]}u) * {strides[d]}u"
                        for d in range(len(r.lo))) or "0"
    indent += "  "
    slab, into = _slab(b)
    lines.append(f"{indent}{{ const size_t i = e * {slab} + {into} + "
                 f"{offset};")
    lines.append(f"{indent}  const double w = (double)((i % 1021u) + 1u);")
    lines.append(f"{indent}  acc += (double)p[i] * w; "
                 f"mag += std::fabs((double)p[i]) * w; }}")
    lines.append("    std::free(h); }")
    return "\n".join(lines)


def checksum_code(buffers: Sequence[Buffer]) -> List[str]:
    """The checksum's statements over every summed buffer.  Where the
    outputs are named (`Region`), in the order of their names, so that two
    translation units holding the same outputs under other stems add them
    up in one order."""
    out = []
    summed = [b for b in buffers if b.summed]
    if any(b.region is not None for b in buffers):
        summed.sort(key=lambda b: b.alias)
    for b in summed:
        elem = layout.element_bytes(b.ctype)
        span = _span(b)
        if b.region is not None:
            out.append(_region_sum(b, span))
            continue
        # Weighted, so that a kernel writing the right values in the wrong
        # places is not the same number as one writing them in the right
        # ones -- which a plain sum would make it.
        out.append(
            f"  {{ const size_t n = ({span}) / {elem};\n"
            f"    void* h = std::malloc({span});\n"
            f"    if (!h) {{ std::fprintf(stderr, \"host alloc\\n\"); "
            f"std::exit(2); }}\n"
            f"    DEV_MEMCPY_D2H(h, d_{b.stem}, {span});\n"
            f"{_dump_line(b.stem, span)}\n"
            f"    const {b.ctype}* p = (const {b.ctype}*)h;\n"
            f"    for (size_t i = 0; i < n; ++i) {{\n"
            f"      const double w = (double)((i % 1021u) + 1u);\n"
            f"      acc += (double)p[i] * w; "
            f"mag += std::fabs((double)p[i]) * w; }}\n"
            f"    std::free(h); }}")
    return out


def compare_code(buffers: Sequence[Buffer]) -> List[str]:
    """The statements that hold the first `done` elements of every written
    buffer against NumPy's numbers for them, by the name of its tensor
    (`tfb_against`), and the rest of it and every other buffer against what
    the setup put there (`tfb_strays`)."""
    out = []
    for b in buffers:
        slab, into = _slab(b)
        batched = b.addressing != "none"
        count = "done" if batched else "(size_t)1"
        against = (f"    tfb_against<{b.ctype}>(dir, \"{slug(b.alias)}\", "
                   f"(const {b.ctype}*)h, {count}, (size_t){b.per}u, {slab}, "
                   f"{into});\n" if b.written else "")
        out.append(
            f"  {{ const size_t room = {_room(b)};\n"
            f"    void* h = std::malloc(room);\n"
            f"    void* was = std::malloc(room);\n"
            f"    if (!h || !was) {{ std::fprintf(stderr, \"host alloc\\n\"); "
            f"std::exit(2); }}\n"
            f"    DEV_MEMCPY_D2H(h, d_{b.stem}, room);\n"
            f"    fill_{b.stem}(was, batch);\n"
            f"{against}"
            f"    tfb_strays<{b.ctype}>(\"{slug(b.alias)}\", "
            f"(const {b.ctype}*)h, (const {b.ctype}*)was, "
            f"{count if b.written else '(size_t)0'}, (size_t){b.slab}u, "
            f"{slab}, {into}, {'batch + 1u' if batched else '(size_t)2'});\n"
            f"    std::free(was);\n    std::free(h); }}")
    return out


def entry_points(tag: str, decls: Sequence[str], allocs: Sequence[str],
                 fills: Sequence[str], frees: Sequence[str],
                 launch: Sequence[str], buffers: Sequence[Buffer],
                 symbol: str, launches: int, code: str = "") -> str:
    """The entry points every workload's translation unit defines, with the
    `buffers` in `namespace tfb_<tag>`, and beside them `code` -- what a
    sequence of launches puts there of its own.  `launch` takes the elements
    from the first on, or from the one `start` named since the setup
    (`start_code`, which opens the launch's lines)."""
    nl = "\n"
    sums, compares = checksum_code(buffers), compare_code(buffers)
    return (
        f"\nnamespace tfb_{tag} {{\nstatic size_t tfb_first = 0;\n"
        f"{nl.join(decls)}\n{code}\n}}\n"
        f"\nextern \"C\" void tfb_setup_{tag}(size_t batch) {{\n"
        f"  using namespace tfb_{tag};\n  tfb_first = 0;\n"
        f"{nl.join(allocs)}\n{nl.join(fills)}\n}}\n"
        f"\nextern \"C\" void tfb_start_{tag}(size_t first) {{\n"
        f"  tfb_{tag}::tfb_first = first;\n}}\n"
        f"\nextern \"C\" void tfb_launch_{tag}(void* stream, size_t batch) {{\n"
        f"  using namespace tfb_{tag};\n{nl.join(launch)}\n}}\n"
        f"\nextern \"C\" void tfb_teardown_{tag}() {{\n"
        f"  using namespace tfb_{tag};\n{nl.join(frees)}\n}}\n"
        f"\nextern \"C\" double tfb_checksum_{tag}(size_t batch, "
        f"double* magnitude) {{\n"
        f"  using namespace tfb_{tag};\n  double acc = 0.0, mag = 0.0;\n"
        f"{nl.join(sums) if sums else '  (void)batch;'}\n"
        f"  if (magnitude) *magnitude = mag;\n  return acc;\n}}\n"
        f"\nextern \"C\" void tfb_compare_{tag}(size_t batch, size_t done, "
        f"const char* dir) {{\n"
        f"  using namespace tfb_{tag};\n"
        f"  (void)batch; (void)done; (void)dir;\n{nl.join(compares)}\n}}\n"
        f"\nextern \"C\" const char* tfb_symbol_{tag}() {{\n"
        f"  return \"{symbol}\";\n}}\n"
        f"\nextern \"C\" unsigned tfb_launches_{tag}() {{\n"
        f"  return {launches}u;\n}}\n")


#: The order a pointer table points at the batch's slabs and an index list
#: names its cells in: the identity, or with `TFB_ELEMENT_ORDER=shuffled` at
#: run time a fixed permutation (Fisher-Yates over a fixed LCG), so that one
#: binary measures both an ordered batch and a scattered one.
_ELEMENT_ORDER = r"""
/* `TFB_ELEMENT_SHIFT`: the scalars each element of a pointer table lies into a
   slab that many longer than its data, 0 unless asked -- elements at every
   alignment the step reaches, for the element blocks' fallback.  Read once:
   the fill and the checksum ask for it in their loops, a value and a cell at
   a time, and one getenv each made a check on SNG2 take half an hour. */
static inline size_t tfb_element_shift() {
  static const size_t shift = [] {
    const char* how = std::getenv("TFB_ELEMENT_SHIFT");
    return how == nullptr ? 0 : (size_t)std::strtoul(how, nullptr, 10);
  }();
  return shift;
}
static inline void tfb_element_order(size_t* order, size_t batch) {
  for (size_t i = 0; i < batch; ++i) order[i] = i;
  const char* how = std::getenv("TFB_ELEMENT_ORDER");
  if (how == nullptr || std::strcmp(how, "shuffled") != 0) return;
  unsigned long long state = 0x9E3779B97F4A7C15ull;
  for (size_t i = batch; i > 1; --i) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const size_t j = (size_t)((state >> 33) % i);
    const size_t t = order[i - 1]; order[i - 1] = order[j]; order[j] = t;
  }
}
/* A pointer table laid out slab by slab, put in that order: entry i is then
   slab order[i]'s, as an index list's entry i names cell order[i]. */
static inline void tfb_reorder(void** h, size_t batch) {
  std::vector<size_t> order(batch);
  tfb_element_order(order.data(), batch);
  std::vector<void*> was(h, h + batch);
  for (size_t i = 0; i < batch; ++i) h[i] = was[order[i]];
}
"""


#: What `compare` has of an output, a line of JSON.
_AGAINST = r"""
/* Whether `x` is a number, by its bits: a compiler told that everything is
   (icpx, unless asked otherwise) has one answer to any other question. */
static inline bool tfb_number(double x) {
  unsigned long long bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ffu) != 0x7ffu;
}
static inline void tfb_field(const char* name, double x) {
  if (tfb_number(x)) std::printf(", \"%s\": %.9g", name, x);
  else std::printf(", \"%s\": null", name);
}
/* An output, `elements` of `per` numbers, each `into` a slab of `slab`, held
   against NumPy's, which are in the file of its name in `dir`: a row of `per`
   doubles for every element until the inputs repeat, NaN for a cell there is
   nothing to say of.  Prints how many `cells` were compared, how many of them
   are `lost`, no number where NumPy has one, how far the farthest of the
   others is `off`, and one of them: the first lost, or else the farthest. */
template <typename T>
static void tfb_against(const char* dir, const char* name, const T* p,
                        size_t elements, size_t per, size_t slab,
                        size_t into) {
  const size_t rows = @PERIOD@u;
  std::vector<double> want(rows * per + 1);
  FILE* f = std::fopen((std::string(dir) + "/" + name + ".bin").c_str(),
                       "rb");
  const size_t held =
      f ? std::fread(want.data(), sizeof(double), want.size(), f) : 0;
  if (f) std::fclose(f);
  std::printf("{\"output\": \"%s\"", name);
  if (held != rows * per) {
    std::printf(", \"error\": \"%s\"}\n",
                f ? "NumPy's numbers are of another layout"
                  : "no numbers of NumPy's");
    return;
  }
  size_t cells = 0, lost = 0, element = 0, slot = 0;
  double off = 0.0, largest = 0.0;
  for (size_t i = 0; i < held; ++i)
    if (tfb_number(want[i])) largest = std::max(largest, std::fabs(want[i]));
  for (size_t e = 0; e < elements; ++e) {
    const double* row = want.data() + (e % rows) * per;
    const T* found = p + e * slab + into;
    for (size_t i = 0; i < per; ++i) {
      if (!tfb_number(row[i])) continue;
      ++cells;
      const double x = (double)found[i];
      const bool number = tfb_number(x);
      const double by = number ? std::fabs(x - row[i]) : 0.0;
      if (number ? lost == 0 && by > off : lost == 0) {
        element = e;
        slot = i;
      }
      if (!number) ++lost;
      off = std::max(off, by);
    }
  }
  std::printf(", \"cells\": %zu, \"lost\": %zu", cells, lost);
  tfb_field("off", off);
  tfb_field("largest", largest);
  std::printf(", \"element\": %zu, \"slot\": %zu", element, slot);
  tfb_field("expected", want[(element % rows) * per + slot]);
  tfb_field("found", (double)p[element * slab + into + slot]);
  std::printf("}\n");
}
/* The numbers of a buffer of `slabs` that are not, to the bit, what `was`
   there before the launches, but for those the launches compute: `per` of
   each of the first `elements`, `into` the slab.  Prints how many there are
   of them, where there are any, and the place of the first: the element, and
   the number in its slab. */
template <typename T>
static void tfb_strays(const char* name, const T* p, const T* was,
                       size_t elements, size_t per, size_t slab, size_t into,
                       size_t slabs) {
  size_t strays = 0, element = 0, slot = 0;
  for (size_t e = 0; e < slabs; ++e)
    for (size_t i = 0; i < slab; ++i) {
      if (e < elements && i >= into && i < into + per) continue;
      const size_t at = e * slab + i;
      if (std::memcmp(p + at, was + at, sizeof(T)) == 0) continue;
      if (strays++ == 0) {
        element = e;
        slot = i;
      }
    }
  if (strays)
    std::printf("{\"strays\": \"%s\", \"numbers\": %zu, \"element\": %zu, "
                "\"slot\": %zu}\n", name, strays, element, slot);
}
""".replace('@PERIOD@', str(PERIOD))


def tu_head(backend: str, includes_src: str) -> str:
    """What every workload's translation unit starts with."""
    lang = "sycl" if backend in ("oneapi", "acpp", "esimd", "sycl") else backend
    return ("// generated by tests/harness/driver_bench.py -- do not edit\n"
            "#include <algorithm>\n#include <cmath>\n#include <cstdio>\n"
            "#include <cstdlib>\n#include <cstring>\n#include <string>\n"
            "#include <vector>\n"
            + _TU_PREAMBLE[lang]
            + _macros(lang)
            + _ELEMENT_ORDER
            + _AGAINST
            + "\n" + includes_src + "\n")


def emit_workload_tu(generator, backend: str, name: str,
                     includes_src: str,
                     regions: Optional[Dict[str, Region]] = None) -> str:
    """One translation unit: the kernel, its launcher, and the entry points.

    The entry points are uniform (`setup`, `launch`, `teardown`, ...) so the
    driver can hold a table of function pointers and never see a launcher
    signature.  That is what lets one binary carry every workload of a
    configuration: the driver TU is identical for all of them and does not
    have to be regenerated when a workload's operands change.

    `regions` names the kernel's outputs and the boxes they are written over
    (`Region`); the checksum then reads those and nothing else.  Without, it
    reads every buffer the kernel writes, whole.
    """
    ops = collect_operands(generator)
    _check_addressing(ops)
    tag = slug(name)
    buffers = [operand_buffer(op, op.kernel_name, op.is_sink, regions)
               for op in ops if not op.is_scalar]
    decls, allocs, fills, frees = buffer_code(buffers)
    tables = []
    if generator.flag_mode() is FlagMode.REQUIRED:
        tables.append("d_flags")
        for part, extra in zip((decls, allocs, fills, frees), flags_code()):
            part.extend(extra)
    if reads_index_list(ops):
        tables.append("d_elementIndices")
        for part, extra in zip((decls, allocs, fills, frees), indices_code()):
            part.extend(extra)

    call = launcher_call_expr(generator, ops, batch="batch",
                              stream="DEV_STREAM_PTR(stream)", flags="d_flags")
    body = entry_points(tag, decls, allocs, fills, frees,
                        [*start_code(tag, buffers, tables), f"  {call};"],
                        buffers, f"kernel_{generator.get_base_name()}", 1)
    return (tu_head(backend, includes_src)
            + generator.get_header() + "\n"
            + generator.get_kernel() + "\n"
            + generator.get_launcher() + "\n"
            + body)


#: What TensorForge's header and launcher open with: the launch types, under
#: a guard.  A sequence defines them once, at namespace scope, ahead of the
#: namespace its kernels go into -- defined inside it, they would make
#: `tfb_<tag>::tensorforge` the namespace every `tensorforge::` in the kernels
#: finds first, and the runtime's would be out of reach.
_LAUNCH_TYPES = re.compile(r"#ifndef TENSORFORGE_LAUNCH_TYPES\n.*?\n#endif\n",
                           re.S)


def emit_sequence_tu(generators: Sequence, backend: str, name: str,
                     includes_src: str,
                     regions: Optional[Dict[str, Region]] = None
                     ) -> Tuple[str, str]:
    """One translation unit for a kernel cut into launches: the kernel and
    launcher of every launch, and the entry points of `emit_workload_tu`,
    whose `launch` issues the launches one after the other on one stream.

    A tensor is one buffer for every launch that names it, by its name in
    the description: a temporary passed from one launch to the next is
    written by the first and read by the second, as SeisSol's scratch memory
    is.  Where two launches store a batch-constant operand differently -- a
    generator may prepare one for the instruction that reads it -- each gets
    its own; a tensor of the batch stored two ways is refused, since no one
    buffer could be both.

    The kernels go into `namespace tfb_<tag>`.  Two launches of a sequence
    can be the same kernel -- the same product of two operators on two inputs
    -- which is then defined once; two sequences can share one too, and the
    namespaces keep them apart in one binary.

    Returns the source and the symbol it names the sequence by, a digest of
    its kernels and of the order they are launched in.
    """
    tag = slug(name)
    shapes: Dict[str, Tuple] = {}
    uses: Dict[str, List] = {}
    pieces = []
    for n, gen in enumerate(generators):
        ops = collect_operands(gen)
        # A sequence's launches share their buffers by name, and an index
        # list per launch is not something they share yet.
        _check_addressing(ops, indexed=False)
        keys = {}
        for op in ops:
            if op.is_scalar:
                continue
            alias = op.alias or op.kernel_name
            shape = (op.addressing, op.ctype, op.storage_volume or op.volume,
                     op.storage_parts, op.pack_index)
            key = alias
            if shapes.setdefault(alias, shape) != shape:
                if op.addressing != "none":
                    raise ValueError(
                        f"{name}: the launches store {alias} two ways, "
                        f"{shapes[alias][:3]} and {shape[:3]}")
                key = f"{alias}#{n}"
            keys[op.kernel_name] = key
            uses.setdefault(key, []).append(op)
        pieces.append((gen, ops, keys))
    buffers: Dict[str, Buffer] = {}
    for i, (key, ops) in enumerate(uses.items()):
        buffers[key] = operand_buffer(ops[0], f"b{i}",
                                      any(op.is_sink for op in ops), regions)
        if regions is None:
            buffers[key].summed = buffers[key].written

    launches: List[str] = []
    kernels: Dict[str, object] = {}
    needs_flags = False
    for gen, ops, keys in pieces:
        needs_flags |= gen.flag_mode() is FlagMode.REQUIRED

        def argument(op, keys=keys):
            b = buffers[keys[op.kernel_name]]
            if op.addressing != "pointer_based":
                return f"d_{b.stem}"
            if b.written and not op.is_sink:
                return f"const_cast<const {b.ctype}**>(d_p_{b.stem})"
            return f"d_p_{b.stem}"

        call = launcher_call_expr(gen, ops, batch="batch",
                                  stream="DEV_STREAM_PTR(stream)",
                                  flags="d_flags", buffer=argument)
        launches.append(f"  {call};")
        kernels.setdefault(gen.get_base_name(), gen)

    first = next(iter(kernels.values()))
    found = _LAUNCH_TYPES.search(first.get_header())
    if found is None:
        raise ValueError("the generator's header does not open with the "
                         "launch types a sequence defines ahead of its "
                         "kernels")
    code = "\n".join(gen.get_header() + "\n" + gen.get_kernel() + "\n"
                     + gen.get_launcher() for gen in kernels.values())
    decls, allocs, fills, frees = buffer_code(list(buffers.values()))
    if needs_flags:
        for part, extra in zip((decls, allocs, fills, frees), flags_code()):
            part.extend(extra)
    symbol = "sequence_" + hashlib.sha256(
        "\n".join([code] + launches).encode()).hexdigest()[:16]
    body = entry_points(tag, decls, allocs, fills, frees,
                        start_code(tag, list(buffers.values()),
                                   ["d_flags"] if needs_flags else [])
                        + launches,
                        list(buffers.values()), symbol, len(launches), code)
    return tu_head(backend, includes_src) + found.group(0) + body, symbol


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

_DRIVER_PREAMBLE_CUDA = r"""
#include <cuda_runtime.h>
#define DEV_SET_DEVICE(i)      (void)cudaSetDevice((i))
#define DEV_STREAM_T           cudaStream_t
#define DEV_STREAM_CREATE(s)   (void)cudaStreamCreate(&(s))
#define DEV_STREAM_DESTROY(s)  (void)cudaStreamDestroy((s))
#define DEV_STREAM_SYNC(s)     (void)cudaStreamSynchronize((s))
#define DEV_STREAM_PTR(s)      ((void*)(s))
#define DEV_HAS_EVENTS         1
#define DEV_EVENT_T            cudaEvent_t
#define DEV_EVENT_CREATE(e)    (void)cudaEventCreate(&(e))
#define DEV_EVENT_DESTROY(e)   (void)cudaEventDestroy((e))
#define DEV_EVENT_RECORD(e,s)  (void)cudaEventRecord((e),(s))
#define DEV_EVENT_SYNC(e)      (void)cudaEventSynchronize((e))
#define DEV_EVENT_MS(o,a,b)    (void)cudaEventElapsedTime(&(o),(a),(b))
#define DEV_EVENTS_LAST_ONLY   0
#define DEV_ERROR()            (cudaPeekAtLastError() == cudaSuccess \
    ? nullptr : cudaGetErrorName(cudaPeekAtLastError()))
"""

_DRIVER_PREAMBLE_HIP = r"""
#include <hip/hip_runtime.h>
#define DEV_SET_DEVICE(i)      (void)hipSetDevice((i))
#define DEV_STREAM_T           hipStream_t
#define DEV_STREAM_CREATE(s)   (void)hipStreamCreate(&(s))
#define DEV_STREAM_DESTROY(s)  (void)hipStreamDestroy((s))
#define DEV_STREAM_SYNC(s)     (void)hipStreamSynchronize((s))
#define DEV_STREAM_PTR(s)      ((void*)(s))
#define DEV_HAS_EVENTS         1
#define DEV_EVENT_T            hipEvent_t
#define DEV_EVENT_CREATE(e)    (void)hipEventCreate(&(e))
#define DEV_EVENT_DESTROY(e)   (void)hipEventDestroy((e))
#define DEV_EVENT_RECORD(e,s)  (void)hipEventRecord((e),(s))
#define DEV_EVENT_SYNC(e)      (void)hipEventSynchronize((e))
#define DEV_EVENT_MS(o,a,b)    (void)hipEventElapsedTime(&(o),(a),(b))
#define DEV_EVENTS_LAST_ONLY   0
#define DEV_ERROR()            (hipPeekAtLastError() == hipSuccess \
    ? nullptr : hipGetErrorName(hipPeekAtLastError()))
"""

# The queue is in-order and owned here; the workload TUs allocate through it.
# A SYCL launcher submits internally and returns void, so there is no event of
# its own to time -- but on an in-order queue the command it submitted is the
# queue's last one (sycl_ext_oneapi_in_order_queue_events), and with profiling
# on, that event carries the device's start and end.  Recorded after the
# launch it is the kernel; the "before" record is the previous command and is
# not used.  A launcher that submitted more than one command would be timed
# by its last, and so would a workload of several launches -- for which the
# driver therefore reports no device clock (`DEV_EVENTS_LAST_ONLY`).  Without
# the extension, absence is reported as absence.
_DRIVER_PREAMBLE_SYCL = r"""
#include <sycl/sycl.hpp>
sycl::queue* tfb_queue = nullptr;
#define DEV_SET_DEVICE(i)      (void)(i)
#define DEV_STREAM_T           sycl::queue*
#define DEV_STREAM_CREATE(s)   do { \
    (s) = new sycl::queue(sycl::default_selector_v, \
                          sycl::property_list{sycl::property::queue::in_order(), \
                              sycl::property::queue::enable_profiling()}); \
    tfb_queue = (s); } while(0)
#define DEV_STREAM_DESTROY(s)  do { delete (s); tfb_queue = nullptr; } while(0)
#define DEV_STREAM_SYNC(s)     (s)->wait()
#define DEV_STREAM_PTR(s)      ((void*)(s))
/* An error is an exception. */
#define DEV_ERROR()            (const char*)nullptr
#ifdef SYCL_EXT_ONEAPI_IN_ORDER_QUEUE_EVENTS
#include <optional>
/* The last event as an event: DPC++ 2025.0 returns one, 2025.2 an
   `std::optional` of one, empty before the queue's first command. */
inline sycl::event tfb_last_event(const sycl::event &e) { return e; }
inline sycl::event tfb_last_event(const std::optional<sycl::event> &e) {
  return e ? *e : sycl::event();
}
#define DEV_HAS_EVENTS         1
#define DEV_EVENT_T            sycl::event
#define DEV_EVENT_CREATE(e)    (void)(e)
#define DEV_EVENT_DESTROY(e)   (void)(e)
#define DEV_EVENT_RECORD(e,s)  ((e) = tfb_last_event((s)->ext_oneapi_get_last_event()))
#define DEV_EVENT_SYNC(e)      (e).wait()
#define DEV_EVENT_MS(o,a,b)    ((o) = (float)(1e-6 * (double)( \
    (b).get_profiling_info<sycl::info::event_profiling::command_end>() - \
    (b).get_profiling_info<sycl::info::event_profiling::command_start>())))
#define DEV_EVENTS_LAST_ONLY   1
#else
#define DEV_HAS_EVENTS         0
#endif
"""

_DRIVER_BODY = r"""
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct TfbWorkload {
  const char* name;
  void (*setup)(size_t);
  void (*start)(size_t);
  void (*launch)(void*, size_t);
  void (*teardown)();
  const char* (*symbol)();
  double (*checksum)(size_t, double*);
  void (*compare)(size_t, size_t, const char*);
  unsigned (*launches)();
};

%(decls)s

static const TfbWorkload tfb_table[] = {
%(table)s
};
static const size_t tfb_count = sizeof(tfb_table) / sizeof(tfb_table[0]);

static void usage() {
  std::fprintf(stderr,
      "usage: driver <time|profile|check|compare|list> [workload|all] "
      "[batch] [iters] [warmup] [device]\n"
      "       compare takes several batches, by commas, and $TFB_EXPECTED\n");
  std::exit(2);
}

static double percentile(std::vector<double>& xs, double q) {
  if (xs.empty()) return 0.0;
  std::sort(xs.begin(), xs.end());
  size_t i = (size_t)(q * (double)(xs.size() - 1) + 0.5);
  return xs[i];
}

/* The number the environment gives `variable`, 0 where it gives none. */
static size_t asked(const char* variable) {
  const char* how = std::getenv(variable);
  return how == nullptr ? (size_t)0 : (size_t)std::strtoull(how, nullptr, 10);
}

/* Ends the run where the device refused memory or a launch, or faulted in one:
   behind a fault every launch returns at once, which by the clock would be the
   fastest kernel of all. */
static void unless_failed(const TfbWorkload& w, size_t batch) {
  const char* error = DEV_ERROR();
  if (error == nullptr) return;
  std::fflush(stdout);
  std::fprintf(stderr, "%%s at %%zu elements: the device says %%s\n", w.name,
               batch, error);
  std::exit(4);
}

typedef std::vector<DEV_STREAM_T> Streams;

/* The launches of a run: each goes to the next of the streams and takes the
   next `batch` of the elements set up -- `TFB_ELEMENTS` of them, no fewer
   than a batch a stream --, from the first again where fewer are left than a
   batch a stream: the same ones every time where a batch is all there is, and
   no two streams ever have an element in common. */
struct Walk {
  const TfbWorkload& w;
  const size_t batch;
  const Streams& streams;
  const size_t elements;
  size_t next = 0, turn = 0;
  Walk(const TfbWorkload& w, size_t batch, const Streams& streams)
      : w(w), batch(batch), streams(streams),
        elements(std::max(asked("TFB_ELEMENTS"), batch * streams.size())) {}
  void launch() {
    if (turn == 0 && next + batch * streams.size() > elements) next = 0;
    w.start(next);
    w.launch(DEV_STREAM_PTR(streams[turn]), batch);
    next += batch;
    turn = (turn + 1) %% streams.size();
  }
  void wait() const {
    for (DEV_STREAM_T stream : streams) DEV_STREAM_SYNC(stream);
  }
};

/* Every element set up computed by one launch, as many of them as whole
   batches cover, and each output held against NumPy's numbers for it
   (`tfb_against`): a line of JSON for the batch, and one an output. */
static void compare_one(const TfbWorkload& w, size_t batch,
                        const Streams& streams, const char* dir) {
  Walk walk(w, batch, streams);
  w.setup(walk.elements);
  const size_t launches = walk.elements / batch;
  for (size_t i = 0; i < launches; ++i) walk.launch();
  walk.wait();
  unless_failed(w, batch);
  std::printf("{\"workload\": \"%%s\", \"batch\": %%zu, \"elements\": %%zu}\n",
              w.name, batch, launches * batch);
  w.compare(walk.elements, launches * batch, dir);
  std::fflush(stdout);
  w.teardown();
}

static void run_one(const TfbWorkload& w, bool timing, size_t batch,
                    size_t iters, size_t warmup, const Streams& streams) {
  Walk walk(w, batch, streams);
  w.setup(walk.elements);

  for (size_t i = 0; i < warmup; ++i) walk.launch();
  walk.wait();

  if (!timing) {
    /* The profiler is the clock. Exactly `iters` dispatches follow the
       warm-up, so a kernel-iteration filter has a fixed range to name. */
    for (size_t i = 0; i < iters; ++i) walk.launch();
    walk.wait();
    unless_failed(w, batch);
    w.teardown();
    return;
  }

  /* Wall: back to back, synchronized once at the end, so the launch overhead
     is inside the measurement the way it is in a solve. */
  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < iters; ++i) walk.launch();
  walk.wait();
  auto t1 = std::chrono::steady_clock::now();
  double wall_ns =
      (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
          .count() / (double)iters;

  std::vector<double> ev;
#if DEV_HAS_EVENTS
  /* An event that stands for the last command of the queue times the last
     of several launches, which is no time of the workload's; and one launch
     at a time is none of launches that run at once. */
  if (streams.size() == 1 && !(DEV_EVENTS_LAST_ONLY && w.launches() > 1)) {
  const DEV_STREAM_T stream = streams[0];
  DEV_EVENT_T a, b;
  DEV_EVENT_CREATE(a);
  DEV_EVENT_CREATE(b);
  for (size_t i = 0; i < iters; ++i) {
    DEV_EVENT_RECORD(a, stream);
    walk.launch();
    DEV_EVENT_RECORD(b, stream);
    DEV_EVENT_SYNC(b);
    float ms = 0.0f;
    DEV_EVENT_MS(ms, a, b);
    ev.push_back((double)ms * 1e6);
  }
  DEV_EVENT_DESTROY(a);
  DEV_EVENT_DESTROY(b);
  }
#endif
  unless_failed(w, batch);

  std::printf("{\"workload\": \"%%s\", \"symbol\": \"%%s\", \"batch\": %%zu, "
              "\"elements\": %%zu, \"streams\": %%zu, \"iters\": %%zu, "
              "\"warmup\": %%zu, \"launches\": %%u, \"wall_ns\": %%.3f",
              w.name, w.symbol(), batch, walk.elements, streams.size(), iters,
              warmup, w.launches(), wall_ns);
  if (ev.empty()) {
    std::printf(", \"event_ns\": null");
  } else {
    double sum = 0.0;
    for (double x : ev) sum += x;
    std::printf(", \"event_ns\": %%.3f, \"event_ns_min\": %%.3f, "
                "\"event_ns_p50\": %%.3f, \"event_ns_p90\": %%.3f",
                sum / (double)ev.size(), percentile(ev, 0.0),
                percentile(ev, 0.5), percentile(ev, 0.9));
  }
  std::printf("}\n");
  std::fflush(stdout);

  w.teardown();
}

int main(int argc, char** argv) {
  if (argc < 2) usage();
  const std::string mode = argv[1];

  if (mode == "list") {
    for (size_t i = 0; i < tfb_count; ++i)
      std::printf("{\"workload\": \"%%s\", \"symbol\": \"%%s\", "
                  "\"launches\": %%u}\n",
                  tfb_table[i].name, tfb_table[i].symbol(),
                  tfb_table[i].launches());
    return 0;
  }
  const char* expected = std::getenv("TFB_EXPECTED");
  if (mode != "time" && mode != "profile" && mode != "check" &&
      (mode != "compare" || expected == nullptr))
    usage();
  if (argc < 3) usage();

  const std::string which = argv[2];
  const size_t batch  = (argc >= 4) ? (size_t)std::atoll(argv[3]) : 1024u;
  const size_t iters  = (argc >= 5) ? (size_t)std::atoll(argv[4])
                                    : (mode == "time" ? 200u : 1u);
  const size_t warmup = (argc >= 6) ? (size_t)std::atoll(argv[5]) : 10u;
  const int device    = (argc >= 7) ? std::atoi(argv[6]) : 0;

  DEV_SET_DEVICE(device);
  /* What a kernel computes is looked at on one stream, launches are timed on
     `TFB_STREAMS` of them in turn, one unless more are asked for. */
  Streams streams(1);
  if (mode == "time" || mode == "profile")
    streams.resize(std::max(asked("TFB_STREAMS"), (size_t)1));
  for (DEV_STREAM_T& each : streams) DEV_STREAM_CREATE(each);
  const DEV_STREAM_T stream = streams[0];

  bool ran = false;
  for (size_t i = 0; i < tfb_count; ++i) {
    if (which != "all" && which != tfb_table[i].name) continue;
    if (mode == "compare") {
      for (const char* list = argc >= 4 ? argv[3] : "1024"; *list;) {
        char* end = nullptr;
        const size_t size = (size_t)std::strtoull(list, &end, 10);
        if (size == 0) usage();
        compare_one(tfb_table[i], size, streams, expected);
        list = *end == ',' ? end + 1 : end;
      }
      ran = true;
      continue;
    }
    if (mode == "check") {
      /* One launch, then the sinks read back and reduced.  Not a reference
         comparison -- the driver has no oracle -- but enough to tell two
         builds of one workload apart, which is what an experiment on a
         patched kernel needs and what the timing modes cannot give.  The
         magnitude is the same sum over the values' absolute values: what a
         difference between two checksums is to be read against, since the
         signed sum can cancel to anything. */
      const TfbWorkload& w = tfb_table[i];
      w.setup(batch);
      w.launch(DEV_STREAM_PTR(stream), batch);
      DEV_STREAM_SYNC(stream);
      unless_failed(w, batch);
      double magnitude = 0.0;
      const double checksum = w.checksum(batch, &magnitude);
      std::printf("{\"workload\": \"%%s\", \"batch\": %%zu, "
                  "\"checksum\": %%.17g, \"magnitude\": %%.17g}\n",
                  w.name, batch, checksum, magnitude);
      w.teardown();
      ran = true;
      continue;
    }
    run_one(tfb_table[i], mode == "time", batch, iters, warmup, streams);
    ran = true;
  }

  for (DEV_STREAM_T each : streams) DEV_STREAM_DESTROY(each);
  if (!ran) {
    std::fprintf(stderr, "no workload named %%s in this binary\n",
                 which.c_str());
    return 3;
  }
  return 0;
}
"""


def emit_driver(names: Sequence[str], backend: str) -> str:
    """The driver TU for one binary, given the workloads it will be linked with.

    Depends on the names alone. A workload whose object failed to compile is
    left out of `names` and the binary links without it -- which is the whole
    reason the build drops rather than raises: a corpus containing cases the
    toolchain refuses is still worth the numbers for the rest.
    """
    lang = "sycl" if backend in ("oneapi", "acpp", "esimd", "sycl") else backend
    preamble = {"cuda": _DRIVER_PREAMBLE_CUDA,
                "hip": _DRIVER_PREAMBLE_HIP,
                "sycl": _DRIVER_PREAMBLE_SYCL}[lang]

    decls, table = [], []
    for name in names:
        tag = slug(name)
        decls.append(
            f'extern "C" void tfb_setup_{tag}(size_t);\n'
            f'extern "C" void tfb_start_{tag}(size_t);\n'
            f'extern "C" void tfb_launch_{tag}(void*, size_t);\n'
            f'extern "C" void tfb_teardown_{tag}();\n'
            f'extern "C" const char* tfb_symbol_{tag}();\n'
            f'extern "C" double tfb_checksum_{tag}(size_t, double*);\n'
            f'extern "C" void tfb_compare_{tag}(size_t, size_t, '
            f'const char*);\n'
            f'extern "C" unsigned tfb_launches_{tag}();')
        escaped = name.replace('\\', '\\\\').replace('"', '\\"')
        table.append(f'  {{"{escaped}", tfb_setup_{tag}, tfb_start_{tag}, '
                     f'tfb_launch_{tag}, tfb_teardown_{tag}, '
                     f'tfb_symbol_{tag}, tfb_checksum_{tag}, '
                     f'tfb_compare_{tag}, tfb_launches_{tag}}},')

    return preamble + (_DRIVER_BODY % {
        "decls": "\n".join(decls),
        "table": "\n".join(table),
    })

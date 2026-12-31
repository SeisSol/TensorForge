# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Emit a standalone C++ driver that exercises one generated launcher.

Design:

* Inputs are binary files that the driver ``fread``\\ s into host memory.
* Outputs are binary files the driver ``fwrite``\\ s after a D->H copy.
* All buffer sizes and argument order are resolved from the
  :class:`Generator`'s symbol table — we don't re-parse the emitted C++.
* STRIDED, NONE, pointer-based and the indexed addressings are handled,
  with the parameters an operand's address takes of its own
  (`ElementAddressing`); any other addressing is refused with
  ``NotImplementedError`` when the driver is emitted.
* Where the kernel reads the launch's index list, the driver reads it from
  ``in_elementIndices.bin``, one ``unsigned`` per element, and an indexed
  operand's buffer is as long as the cells the list names (`device_layout`).

The same template covers CUDA and HIP because their runtime APIs agree
on ``*Malloc`` / ``*Memcpy`` / ``*Stream`` up to the prefix. A tiny
backend-selection block at the top picks between them.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable, List, Optional

from tensorforge.backend.symbol import SymbolType
from tensorforge.common.basic_types import (RUNTIME, DataFlowDirection,
                                            FlagMode, GeneralLexicon,
                                            Residence, element_addressing)
from tensorforge.plan import stacking

from .layout import ctype, element_bytes


def runtime_scalar(name: Optional[str]) -> float:
    """What a scalar known only at run time is passed as: a number of its
    own, the same every time and never 1, so that a factor left out or taken
    for another shows in the numbers."""
    return (300 + zlib.crc32((name or '').encode()) % 600) / 1024


@dataclass
class DriverOperand:
    """One launcher operand, as seen from the host side.

    A launcher exposes two kinds of operands:

    * **Batched tensors** — pointer + per-call extraOffset; allocated and
      copied per case.
    * **Scalar literals** — passed by value (e.g. ``alpha`` synthesized
      by ``GemmDescr`` for ``alpha != 1``); the runtime value is baked
      into the kernel call site at emit time.

    ``is_scalar=True`` means the operand carries a host-side literal in
    ``scalar_value``; the buffer fields (``shape``, ``volume``) are zero
    in that case.
    """
    kernel_name: str
    alias: str | None
    is_source: bool
    is_sink: bool
    shape: tuple
    volume: int
    ctype: str
    addressing: str
    is_scalar: bool = False
    scalar_value: float | None = None
    #: ``memory``, or ``argument`` for an operand the launcher takes by value
    #: -- from a host pointer, which it copies into the kernel's argument.
    residence: str = "memory"
    #: Scalars one batch element occupies, from ``Tensor.storage_volume``.
    #: Equal to ``volume`` for a dense tensor and smaller for a sparse one.
    storage_volume: int = 0
    #: Scalars one *logical element* occupies, from ``Tensor.storage_parts``.
    #: One unless the generator decided to store this operand prepared, in
    #: which case the host has to write the prepared form -- the kernel is
    #: already addressing it that way.
    storage_parts: int = 1
    #: Whether those parts are planar -- every element's first part, then every
    #: element's second -- from ``Tensor.storage_planar``; adjacent otherwise.
    storage_planar: bool = False
    #: For a sparse tensor, the F-order cell of one element that each storage
    #: slot holds; ``None`` when the tensor is stored dense and the two orders
    #: are the same thing.
    pack_index: tuple | None = None
    #: The numbers the description gives this operand, one per *cell* of its
    #: box in column-major order -- the order ``pack_index`` names cells in --
    #: or ``None`` where it gives none.  A kernel may take those numbers from
    #: the description instead of reading the buffer: a literal, a value
    #: passed by argument, a diagonal it collapses a reduction to.  A driver
    #: filling the buffer with anything else then compares a kernel that
    #: reads its input with one that does not, and the difference it reports
    #: is the fill's.
    values: tuple | None = None
    #: Where an element's data is in the operand's device buffer
    #: (`device_layout`): elements between two elements' -- or two cells'
    #: -- data, where the kind steps by a stride; the offset known when the
    #: kernel was generated; the pointers a cell holds and which of them.
    #: For a stride or a slot the kernel takes at run time, the value the
    #: driver passes (`RUNTIME_STRIDE_PAD`, the last slot).
    stride: int = 0
    offset: int = 0
    slots: int = 1
    slot: int = 0
    runtime_stride: bool = False
    runtime_slot: bool = False
    #: The scalars that each element starts on a multiple of, and has to
    #: itself up to the next one (`Tensor.padded`); 0 for none.
    padded: int = 0

    @property
    def room(self) -> int:
        """The scalars from an element's first on that a kernel may write:
        what it stores, and what is behind it for nobody."""
        return _up(self.storage_volume or self.volume, self.padded)

    @property
    def block(self) -> int:
        """The scalars that an element a pointer reaches has: its room behind
        the operand's offset."""
        return _up(self.offset + (self.storage_volume or self.volume),
                   self.padded)


def _up(count: int, unit: int) -> int:
    """`count`, up to the next multiple of `unit` where there is one."""
    return -(-count // unit) * unit if unit else count


#: What a stride the kernel takes at run time is bound to: one element's
#: storage and this many elements more.  Not the default, so a kernel that
#: ignored the argument reads another element's data; eight keeps whatever
#: alignment the element's storage had, up to 32 bytes of floats.
RUNTIME_STRIDE_PAD = 8

#: How many numbers ahead of an operand's data the launcher gets the pointer
#: that reaches every element, and the extra offset that leads back to it:
#: what adds it nowhere, or twice, reads other data.
AHEAD = 3


def _address_fields(t, storage: int) -> dict:
    """`DriverOperand`'s address fields for tensor `t`, one element of which
    stores `storage` scalars."""
    params = element_addressing(t.addressing)
    if params is None:
        return {}
    padded = t.padded // t.datatype.size()
    if params.stride is RUNTIME:
        stride = _up(storage + RUNTIME_STRIDE_PAD, padded)
    elif params.stride is None:
        stride = storage
    else:
        stride = params.stride
    return dict(stride=stride, offset=params.offset, slots=params.slots,
                slot=(params.slots - 1 if params.slot is RUNTIME
                      else params.slot),
                runtime_stride=params.stride is RUNTIME,
                runtime_slot=params.slot is RUNTIME, padded=padded)


def reads_index_list(ops) -> bool:
    """Whether the kernel takes the launch's index list."""
    return any(op.addressing in ("indexed", "indexed_pointer") for op in ops)


def device_layout(op, batch: int, indices=None):
    """`(length, starts)`: how many scalars the operand's device buffer
    holds for a launch of `batch` elements over the index list `indices`,
    and where each element's data starts in it.

    One element's data is `op.storage_volume` scalars from its start.  A
    strided operand steps by its stride; an indexed one too, by the cell its
    entry of the list names; the pointer kinds keep one block of `offset +
    storage` per element or per cell, each pointer at its block's start, and
    in it the room that is the element's own (`DriverOperand.block`).
    The compile-time offset is part of every start.  `device_layout_code`
    states the same lengths and pointers in C++.
    """
    per = op.storage_volume or op.volume
    if op.addressing == "none":
        return per, [0] * batch
    cells = (int(max(indices)) + 1) if indices is not None and len(indices) else 0
    if op.addressing == "strided":
        return (batch * op.stride + op.offset + op.room,
                [e * op.stride + op.offset for e in range(batch)])
    if op.addressing == "indexed":
        return (cells * op.stride + op.offset + op.room,
                [int(indices[e]) * op.stride + op.offset
                 for e in range(batch)])
    block = op.block
    if op.addressing == "pointer_based":
        return batch * block, [e * block + op.offset for e in range(batch)]
    if op.addressing == "indexed_pointer":
        return (cells * block,
                [int(indices[e]) * block + op.offset for e in range(batch)])
    raise NotImplementedError(f"operand {op.kernel_name}: no device layout for "
                              f"{op.addressing!r} addressing")


def pointer_entry(op, element: int, indices=None) -> int:
    """Which entry of an operand's table of pointers is element `element`'s:
    its own, or that of its cell, which has `slots` of them."""
    if op.addressing == "indexed_pointer":
        return int(indices[element]) * op.slots + op.slot
    return int(element)


def _left_out(op, absent) -> str:
    """The statement that makes null the pointers of the elements that leave
    an output out, or need an input for nothing."""
    entry = (f"h_elementIndices[e] * (size_t){op.slots}u + {op.slot}u"
             if op.addressing == "indexed_pointer" else "e")
    elements = ", ".join(str(e) for e, out in enumerate(absent) if out)
    return (f"    for (size_t e : {{{elements}}}) if (e < batch)"
            f" h_p_{op.kernel_name}[{entry}] = nullptr;")


def device_layout_code(op, per_name: str = "") -> str:
    """The length of `device_layout`, as C++ over `batch` and `cells`."""
    per = op.storage_volume or op.volume
    if op.addressing == "none":
        return f"(size_t){per}u"
    if op.addressing == "strided":
        return f"(batch * (size_t){op.stride}u + {op.offset + op.room}u)"
    if op.addressing == "indexed":
        return f"(cells * (size_t){op.stride}u + {op.offset + op.room}u)"
    block = op.block
    if op.addressing == "pointer_based":
        return f"(batch * (size_t){block}u)"
    if op.addressing == "indexed_pointer":
        return f"(cells * (size_t){block}u)"
    raise NotImplementedError(f"operand {op.kernel_name}: no device layout for "
                              f"{op.addressing!r} addressing")


def collect_operands(generator, scalars=None) -> List[DriverOperand]:
    """Walk the global scope of the generator that built the kernel
    (`Generator.built`) and materialize operand metadata.

    The global scope's insertion order is the same order the launcher takes
    its parameters in, so host-side args line up by index -- for everything
    the launcher takes.  A stand-in is in the scope because the body resolves
    it there and out of the signature because it is not passed: it names,
    inside a loop, whichever member the counter selects.  Counting it here
    hands the launcher two arguments more than it has parameters, which is a
    compile error at the call and says nothing about where it came from.
    """
    ops: List[DriverOperand] = []
    for sym in generator.built._scopes.get_global_scope().values():
        t = sym.obj
        if getattr(t, 'is_variant', False):
            continue
        if getattr(t, 'residence', None) is Residence.MODULE:
            # A copy the file defines (`operator_copies`): no parameter.
            continue
        if getattr(t, 'selection', None) is not None:
            # A member of a family, whose address the kernel computes: the
            # family and the number that chooses are the parameters.
            continue
        if sym.stype == SymbolType.Scalar:
            # A scalar literal (alpha) passes its value.  A runtime scalar --
            # SeisSol's `power(k)` in the time derivative -- has none: the
            # driver passes `runtime_scalar`, or the value a case asks for by
            # alias (`scalars`, a case's `SCALARS`).
            known = (getattr(t, 'has_values', lambda: False)()
                     and t.get_values() is not None)
            value = (float(t.get_values()[0]) if known
                     else runtime_scalar(t.alias))
            if scalars and t.alias in scalars:
                value = float(scalars[t.alias])
            ops.append(DriverOperand(
                kernel_name=sym.name, alias=t.alias,
                is_source=True, is_sink=False,
                shape=(), volume=0,
                ctype=ctype(t.datatype), addressing="scalar",
                is_scalar=True, scalar_value=value,
            ))
            continue
        if sym.stype != SymbolType.Batch and not getattr(sym, "inlined", False):
            # Other symbol kinds (Data, SharedMem, …) are kernel-internal --
            # but one the generator inlined from the description's numbers
            # (`inline_constants`) is still a launcher parameter, unread.
            continue
        direction = t.direction
        is_src = direction in (DataFlowDirection.SOURCE,
                               DataFlowDirection.SOURCESINK)
        is_snk = direction in (DataFlowDirection.SINK,
                               DataFlowDirection.SOURCESINK)
        # One element's memory.  A stacked build (`Options.stack_elements`)
        # gives what an element owns a last axis of `k` elements of the batch,
        # each in memory of its own (`stacking.factor`), and the kernel still
        # reaches element `e` through its own pointer or at `e` times one
        # element's volume.  Sized from the stacked shape, every element of
        # the host buffer was `k` times as large: the reference read a third
        # axis it does not have, and the kernel the first `1/k` of each.
        k = stacking.factor(t)
        shape = tuple(t.get_actual_shape())
        volume, storage = int(t.get_actual_volume()), int(t.storage_volume())
        if k > 1:
            shape, volume, storage = shape[:-1], volume // k, storage // k
        ops.append(DriverOperand(
            kernel_name=sym.name,
            alias=t.alias,
            is_source=is_src,
            is_sink=is_snk,
            storage_volume=storage,
            storage_parts=int(getattr(t, "storage_parts", 1)),
            storage_planar=bool(getattr(t, "storage_planar", False))
            and int(getattr(t, "storage_parts", 1)) > 1,
            pack_index=t.storage_map(),
            values=_cell_values(t),
            # the kernel addresses the *stored* region: memory spans
            # upper - lower and address 0 is `lower`, so the host buffer is
            # bbox-shaped, not shape-shaped (see DataView.get_dim_strides)
            shape=shape,
            volume=volume,
            ctype=ctype(t.datatype),
            # The kind: what an operand's buffer is shaped by.  Its own
            # parameters are the fields beside it.
            addressing=str(t.addressing.kind),
            residence=("argument" if getattr(t, "passed_by_value", False)
                       else "memory"),
            **_address_fields(t, storage),
        ))
    return ops


def _cell_values(t):
    """`DriverOperand.values`: the description's numbers by cell of the box,
    column-major, or None.

    The cells of the *box*: the numbers come shaped as the tensor is, and
    the box need not be all of it nor start at its corner -- SeisSol's
    `kDivMT` is 120 by 120 with a box from column 1 to 117 of 96 rows.
    Laid out whole, they would land a column and more off the cells the
    buffer's slots name."""
    if not getattr(t, 'has_values', lambda: False)():
        return None
    import numpy as np
    data = t.get_values()
    if data is None:
        return None
    box = t.get_bbox()
    cells = np.asarray(data, dtype=float)[
        tuple(slice(lo, hi) for lo, hi in zip(box.lower(), box.upper()))]
    return tuple(float(v) for v in cells.flatten(order='F'))


def launcher_call_expr(generator, ops: List[DriverOperand], *,
                       batch: str = "batch",
                       stream: str = "DEV_STREAM_PTR(stream)",
                       flags: str = "d_flags",
                       buffer: Optional[Callable[[DriverOperand], str]] = None,
                       indices: str = "d_elementIndices") -> str:
    """The launcher call, as one C++ expression.

    Separated from ``emit`` because it is the second half of what
    ``collect_operands`` knows: that one says which buffers exist and in which
    order, this one says how the launcher wants them spelled. Every driver has
    to agree with the generator about both, and two drivers deriving the
    parameter order independently is how they come to disagree about a
    signature that has changed under one of them.

    ``flags`` is only read when the kernel's flag mode is ``REQUIRED``; the
    caller owns the buffer of that name, since whether it needs allocating is
    the caller's business and not this expression's.

    ``buffer`` spells the argument of a batched operand where the caller's
    buffers are not ``d_<kernel name>`` -- a sequence of launches shares one
    buffer per tensor between them -- and its ``extraOffset`` still follows
    from here.

    ``indices`` is the launch's index list, where the kernel reads one; the
    caller owns that buffer as it owns the flags.  A stride or a slot the
    kernel takes at run time is passed as `collect_operands` chose it.
    """
    call_args = []
    for op in ops:
        if op.is_scalar:
            # Bake the constant in. The literal needs the type suffix so
            # we don't accidentally widen/narrow at the call site.
            suffix = {
                "float": "f",
                "double": "",
                "__float128": "q",
            }.get(op.ctype) or ""

            call_args.append(f"static_cast<{op.ctype}>({op.scalar_value!r}{suffix})")
        else:
            if buffer is not None:
                call_args.append(buffer(op))
            elif op.addressing in ("pointer_based", "indexed_pointer"):
                call_args.append(f"d_p_{op.kernel_name}")
            elif op.residence == "argument":
                # by value: the launcher copies it out of host memory
                call_args.append(
                    f"static_cast<const {op.ctype}*>(h_{op.kernel_name})")
            else:
                call_args.append(f"d_{op.kernel_name}")
            # The launcher only takes an ``extraOffset`` for operands of an
            # element; NONE-addressed bindings drop it (see the launcher
            # signature in generator output).
            if op.addressing in ("strided", "indexed"):
                call_args[-1] = f"{call_args[-1]} - {AHEAD}"
                call_args.append(f"{AHEAD}u")
            elif op.addressing != "none":
                call_args.append("0u")
            if op.addressing != "none":
                if op.runtime_stride:
                    call_args.append(f"(size_t){op.stride}u")
                if op.runtime_slot:
                    call_args.append(f"(size_t){op.slot}u")
    # The launcher signature has one ``numElements{i}`` parameter per
    # section. With a single descr or only fence-less chains the section
    # count is 1 — the default. ``SiblingDescr`` / ``GridBarrierDescr``
    # between descrs split sections, raising the count.
    built = generator.built
    heads = getattr(built, "count_heads", None)
    # Sections after a block barrier run over their predecessor's count
    # (`BlockBarrierDescr`): one parameter per group, not per section.
    num_sections = (len(heads()) if heads is not None
                    else len(getattr(built, "_sections", [None])))
    for _ in range(num_sections):
        call_args.append(batch)
    if reads_index_list(ops):
        call_args.append(indices)
    # Whether a ``flags{i}`` parameter sits beside each of them is the
    # kernel's flag mode; see ``FlagMode``.
    flag_mode = generator.flag_mode()
    for _ in range(num_sections):
        if flag_mode is FlagMode.REQUIRED:
            call_args.append(flags)
        elif flag_mode is FlagMode.OPTIONAL:
            call_args.append("nullptr")    # flags{i}: no skip-flags here
    call_args.append(stream)
    return f"launcher_{generator.get_base_name()}({', '.join(call_args)})"


# ----------------------------------------------------------------------
# Template pieces
# ----------------------------------------------------------------------

_PREAMBLE_CUDA = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define DEV_MALLOC(p, n)       cudaMalloc(&(p), (n))
#define DEV_FREE(p)            cudaFree((p))
#define DEV_MEMCPY_H2D(d,h,n)  cudaMemcpy((d),(h),(n),cudaMemcpyHostToDevice)
#define DEV_MEMCPY_D2H(h,d,n)  cudaMemcpy((h),(d),(n),cudaMemcpyDeviceToHost)
#define DEV_STREAM_T           cudaStream_t
#define DEV_STREAM_CREATE(s)   cudaStreamCreate(&(s))
#define DEV_STREAM_DESTROY(s)  cudaStreamDestroy((s))
#define DEV_STREAM_SYNC(s)     cudaStreamSynchronize((s))
#define DEV_SET_DEVICE(i)      cudaSetDevice((i))
#define DEV_STREAM_PTR(s)      ((void*)(s))
"""

_PREAMBLE_HIP = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#define DEV_MALLOC(p, n)       (void)hipMalloc(&(p), (n))
#define DEV_FREE(p)            (void)hipFree((p))
#define DEV_MEMCPY_H2D(d,h,n)  (void)hipMemcpy((d),(h),(n),hipMemcpyHostToDevice)
#define DEV_MEMCPY_D2H(h,d,n)  (void)hipMemcpy((h),(d),(n),hipMemcpyDeviceToHost)
#define DEV_STREAM_T           hipStream_t
#define DEV_STREAM_CREATE(s)   (void)hipStreamCreate(&(s))
#define DEV_STREAM_DESTROY(s)  (void)hipStreamDestroy((s))
#define DEV_STREAM_SYNC(s)     (void)hipStreamSynchronize((s))
#define DEV_SET_DEVICE(i)      (void)hipSetDevice((i))
#define DEV_STREAM_PTR(s)      ((void*)(s))
"""


# SYCL is structurally different from CUDA/HIP: there is no "stream", there
# is a queue; allocations go through USM (sycl::malloc_device), and the
# launcher itself takes a sycl::queue* rather than an opaque pointer. We
# wrap the differences in the same DEV_* macros to keep the main template
# uniform — the queue is the "stream", just spelled differently.
#
# The launcher TU already #includes <sycl/sycl.hpp>; the driver does too,
# so the macros can use sycl:: directly.
_PREAMBLE_SYCL = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <sycl/sycl.hpp>

// USM device allocations need the queue. We capture the active queue in
// a TU-local pointer set by DEV_STREAM_CREATE so the malloc/memcpy macros
// stay nullary in the queue argument. Single-threaded drivers only.
static sycl::queue* g_tf_queue = nullptr;

#define DEV_MALLOC(p, n) \
    do { (p) = static_cast<decltype(p)>(sycl::malloc_device((n), *g_tf_queue)); } while(0)
#define DEV_FREE(p)            sycl::free((p), *g_tf_queue)
#define DEV_MEMCPY_H2D(d,h,n)  g_tf_queue->memcpy((d),(h),(n)).wait()
#define DEV_MEMCPY_D2H(h,d,n)  g_tf_queue->memcpy((h),(d),(n)).wait()
#define DEV_STREAM_T           sycl::queue*
#define DEV_STREAM_CREATE(s)   do { \
    (s) = new sycl::queue(sycl::default_selector_v); \
    g_tf_queue = (s); \
} while(0)
#define DEV_STREAM_DESTROY(s)  do { delete (s); g_tf_queue = nullptr; } while(0)
#define DEV_STREAM_SYNC(s)     (s)->wait()
#define DEV_SET_DEVICE(i)      (void)(i)   /* SYCL picks device via selector */
#define DEV_STREAM_PTR(s)      ((void*)(s))
"""


# CUDA/HIP cast the stream to a void* before passing it to the launcher;
# the SYCL launcher already takes void* but expects it to point to a
# sycl::queue. Keep the call symmetric via DEV_STREAM_PTR in the main
# template.


_HELPERS = r"""
static void die(const char* msg) {
    std::fprintf(stderr, "driver error: %s\n", msg);
    std::exit(2);
}

static void read_bin(const char* path, void* dst, size_t nbytes) {
    FILE* f = std::fopen(path, "rb");
    if (!f) die("cannot open input");
    if (std::fread(dst, 1, nbytes, f) != nbytes) die("short input read");
    std::fclose(f);
}

static void write_bin(const char* path, const void* src, size_t nbytes) {
    FILE* f = std::fopen(path, "wb");
    if (!f) die("cannot open output");
    if (std::fwrite(src, 1, nbytes, f) != nbytes) die("short output write");
    std::fclose(f);
}
"""


_MAIN_TEMPLATE = r"""
int main(int argc, char** argv) {{
    if (argc < 3) die("usage: driver <input_dir> <output_dir> [batch]");
    const char* in_dir  = argv[1];
    const char* out_dir = argv[2];
    const size_t batch = (argc >= 4) ? (size_t)std::atoll(argv[3]) : {default_batch}u;
    const int device_index = (argc >= 5) ? std::atoi(argv[4]) : 0;
    DEV_SET_DEVICE(device_index);

    char path[1024];

    // Before any device allocation: under SYCL, DEV_MALLOC and the copies
    // go through the queue this creates, and a null one segfaults.
    DEV_STREAM_T stream;
    DEV_STREAM_CREATE(stream);

{allocs_host}
{reads}
{allocs_dev}
{h2d}

    {launcher_call};

    DEV_STREAM_SYNC(stream);

{d2h}
{writes}

{frees}
    // After the frees, which under SYCL go through this queue.
    DEV_STREAM_DESTROY(stream);
    return 0;
}}
"""


def emit(generator, backend: str, default_batch: int, scalars=None,
         absent=None) -> str:
    """Return full driver source text for one generated kernel.  `absent`
    says of an output, by alias, which elements leave it out, and of an
    input which need it for nothing."""
    if backend == "cuda":
        preamble = _PREAMBLE_CUDA
    elif backend == "hip":
        preamble = _PREAMBLE_HIP
    elif backend in ("oneapi", "esimd", "acpp", "sycl"):
        # ESIMD's launcher takes the same queue as SPMD SYCL's; only the
        # kernel inside differs.
        preamble = _PREAMBLE_SYCL
    else:
        raise NotImplementedError(f"backend {backend!r} not supported in MVP")

    ops = collect_operands(generator, scalars)

    for op in ops:
        if op.is_scalar:
            continue
        if op.addressing not in ("strided", "none", "pointer_based",
                                 "indexed", "indexed_pointer"):
            raise NotImplementedError(
                f"operand {op.kernel_name} uses {op.addressing!r} addressing; "
                f"harness handles 'strided', 'none', 'pointer_based', "
                f"'indexed', 'indexed_pointer' and 'scalar'"
            )

    # --- per-operand blocks ----------------------------------------------
    allocs_host, reads, allocs_dev, h2d, d2h, writes, frees = [], [], [], [], [], [], []
    if reads_index_list(ops):
        # The launch's index list, as long as the launch, and the cells it
        # names: what an indexed operand's buffer is as long as.
        # Read ahead of every other buffer: their lengths depend on it.
        allocs_host.append(
            "    unsigned* h_elementIndices = (unsigned*)std::malloc("
            "batch * sizeof(unsigned));\n"
            "    if (!h_elementIndices) die(\"host alloc\");")
        allocs_host.append(
            "    std::snprintf(path, sizeof(path), \"%s/in_elementIndices.bin\", "
            "in_dir);\n"
            "    read_bin(path, h_elementIndices, batch * sizeof(unsigned));\n"
            "    size_t cells = 0;\n"
            "    for (size_t i = 0; i < batch; ++i)\n"
            "        if (h_elementIndices[i] + (size_t)1 > cells) "
            "cells = h_elementIndices[i] + (size_t)1;")
        allocs_dev.append(
            "    unsigned* d_elementIndices = nullptr;\n"
            "    DEV_MALLOC(d_elementIndices, batch * sizeof(unsigned));")
        h2d.append("    DEV_MEMCPY_H2D(d_elementIndices, h_elementIndices, "
                   "batch * sizeof(unsigned));")
        frees.append("    DEV_FREE(d_elementIndices);\n"
                     "    std::free(h_elementIndices);")
    for op in ops:
        if op.is_scalar:
            continue       # scalars don't allocate, they're literals at the call site

        elem_bytes = element_bytes(op.ctype)

        # Batch-constant (Addressing.NONE) operands share one storage
        # block across all batch elements — see ptr_manip.py, where the
        # kernel-side pointer skips the ``batchId * volume`` term.
        # The driver therefore allocates a single element's worth of bytes,
        # independent of the batch size.
        #
        # `storage_volume` and not `volume`, which is the same distinction
        # `driver_bench.py` draws and for the same reason: the batch stride
        # the kernel indexes with is `Tensor.storage_volume()`, the
        # *compressed* count for a masked tensor, while `volume` is the dense
        # one.  `runner.py` writes the input file compressed too (it packs
        # through `pack_index`), so sizing the read at the dense volume would
        # ask `read_bin` for more bytes than the file holds, and the driver
        # would die with exit(2) before the kernel is ever launched -- every
        # sparse case failing here while its generated code is correct.
        per_element = op.storage_volume or op.volume
        if op.addressing == "none":
            total_expr = f"(size_t){per_element}u * {elem_bytes}"
        elif (op.addressing in ("strided", "pointer_based") and not op.offset
              and op.stride == per_element == op.room):
            # The bare kinds, as they always were.
            total_expr = f"(size_t){per_element}u * batch * {elem_bytes}"
        else:
            total_expr = f"{device_layout_code(op)} * {elem_bytes}"

        allocs_host.append(
            f"    void* h_{op.kernel_name} = std::malloc({total_expr});\n"
            f"    if (!h_{op.kernel_name}) die(\"host alloc\");"
        )
        # An output's too: what a destination holds before the kernel is part
        # of the result where the kernel adds to it (`add=True`, still only a
        # sink by its direction) and where it writes a part of it alone.
        reads.append(
            f"    std::snprintf(path, sizeof(path), \"%s/in_{op.kernel_name}.bin\", in_dir);\n"
            f"    read_bin(path, h_{op.kernel_name}, {total_expr});"
        )
        allocs_dev.append(
            f"    {op.ctype}* d_{op.kernel_name} = nullptr;\n"
            f"    DEV_MALLOC(d_{op.kernel_name}, {total_expr});"
        )
        if op.addressing == "indexed_pointer":
            # A cell's pointers, `slots` of them; the operand's slot points at
            # the cell's block, and the others are null, so a kernel taking
            # the wrong one faults rather than reading plausible numbers.
            ptr_size = f"(cells * (size_t){op.slots}u * sizeof(void*))"
            block = op.block
            allocs_host.append(
                f"    void** h_p_{op.kernel_name} = (void**)std::malloc({ptr_size});\n"
                f"    if (!h_p_{op.kernel_name}) die(\"host alloc\");")
            base_typestr = f"{op.ctype}" if op.is_sink else f"const {op.ctype}"
            allocs_dev.append(
                f"    {base_typestr}** d_p_{op.kernel_name} = nullptr;\n"
                f"    DEV_MALLOC(d_p_{op.kernel_name}, {ptr_size});")
            h2d.append(
                f"    for (size_t i = 0; i < cells * (size_t){op.slots}u; ++i)"
                f" h_p_{op.kernel_name}[i] = nullptr;\n"
                f"    for (size_t c = 0; c < cells; ++c)"
                f" h_p_{op.kernel_name}[c * (size_t){op.slots}u + {op.slot}u]"
                f" = d_{op.kernel_name} + c * (size_t){block}u;")
            if any((absent or {}).get(op.alias, ())):
                h2d.append(_left_out(op, absent[op.alias]))
            h2d.append(
                f"    DEV_MEMCPY_H2D(d_p_{op.kernel_name}, h_p_{op.kernel_name}, {ptr_size});"
            )
        if op.addressing == "pointer_based":
            ptr_size = "(batch * sizeof(void*))"
            per_element = op.block

            allocs_host.append(
                f"    void** h_p_{op.kernel_name} = (void**)std::malloc({ptr_size});\n"
                f"    if (!h_p_{op.kernel_name}) die(\"host alloc\");"
            )

            base_typestr = f"{op.ctype}" if op.is_sink else f"const {op.ctype}"
            allocs_dev.append(
                f"    {base_typestr}** d_p_{op.kernel_name} = nullptr;\n"
                f"    DEV_MALLOC(d_p_{op.kernel_name}, {ptr_size});"
            )
            # TODO: move to maybe a section of its own?
            #
            # `i * per_element` and not `i`: `d_X` is a `{ctype}*`, so `+ i`
            # advances by one *element* where the kernel indexes by one *batch
            # element*.  Every batch would alias the same storage shifted by
            # one scalar, and a PTR_BASED case could read plausible numbers
            # and still be wrong everywhere but batch 0.  The stride has to be
            # the one the allocation above used, so it is written from the
            # same expression rather than restated.
            h2d.append(
                f"    for (size_t i = 0; i < batch; ++i)"
                f" h_p_{op.kernel_name}[i] = d_{op.kernel_name}"
                f" + i * (size_t){per_element}u;"
            )
            if any((absent or {}).get(op.alias, ())):
                h2d.append(_left_out(op, absent[op.alias]))
            h2d.append(
                f"    DEV_MEMCPY_H2D(d_p_{op.kernel_name}, h_p_{op.kernel_name}, {ptr_size});"
            )
        # SOURCE and SOURCESINK both need H2D (SINK is also copied so the
        # kernel observes a defined initial value when beta != 0).
        h2d.append(
            f"    DEV_MEMCPY_H2D(d_{op.kernel_name}, h_{op.kernel_name}, {total_expr});"
        )
        if op.is_sink:
            d2h.append(
                f"    DEV_MEMCPY_D2H(h_{op.kernel_name}, d_{op.kernel_name}, {total_expr});"
            )
            writes.append(
                f"    std::snprintf(path, sizeof(path), \"%s/out_{op.kernel_name}.bin\", out_dir);\n"
                f"    write_bin(path, h_{op.kernel_name}, {total_expr});"
            )
        frees.append(
            f"    DEV_FREE(d_{op.kernel_name});\n"
            f"    std::free(h_{op.kernel_name});"
        )

    # --- launcher call ---------------------------------------------------
    flag_mode = generator.flag_mode()
    if flag_mode is FlagMode.REQUIRED:
        # An all-ones mask enables every element, so the kernel computes
        # what the reference computes. The alternative — masking some
        # elements off — needs an oracle that knows which, and the point
        # here is the signature, not the masking semantics.
        allocs_host.append(
            "    unsigned* h_flags = (unsigned*)std::malloc(batch * sizeof(unsigned));\n"
            "    if (!h_flags) die(\"host alloc\");\n"
            "    for (size_t i = 0; i < batch; ++i) h_flags[i] = 1u;"
        )
        allocs_dev.append(
            "    unsigned* d_flags = nullptr;\n"
            "    DEV_MALLOC(d_flags, batch * sizeof(unsigned));"
        )
        h2d.append(
            "    DEV_MEMCPY_H2D(d_flags, h_flags, batch * sizeof(unsigned));"
        )
        frees.append("    DEV_FREE(d_flags);\n    std::free(h_flags);")

    launcher_call = launcher_call_expr(generator, ops)

    body = _MAIN_TEMPLATE.format(
        default_batch=default_batch,
        allocs_host="\n".join(allocs_host),
        reads="\n".join(reads) if reads else "    (void)in_dir;",
        allocs_dev="\n".join(allocs_dev),
        h2d="\n".join(h2d),
        launcher_call=launcher_call,
        d2h="\n".join(d2h),
        writes="\n".join(writes) if writes else "    (void)out_dir;",
        frees="\n".join(frees),
    )

    return preamble + "\n#include \"kernels.h\"\n" + _HELPERS + body

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One generated kernel on the host oracle, over the harness's buffers.

What `driver_emit` and a GPU do for a kernel, `tensorforge.reference.
kernel_eval` does for one in the subset it interprets, without either: it is
handed the device buffers of the same operands (`driver_emit.
collect_operands`), in the same layout, under the names the kernel has for
them.  So a case, and its reference, are checked on a machine that has no
GPU, and a test that fails here and not on the device names the oracle.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np

import sycl_oracle                                # beside this package
from tensorforge.common.basic_types import FlagMode
from tensorforge.reference import kernel_eval


class Unread(kernel_eval.Abort):
    """The oracle has no words for something in a SYCL kernel."""


def _blocks(op, length: int, indices):
    """`(name, start, end)` for the parts of an operand's device buffer of
    `length` scalars: the whole of it, or one part per pointer of the kinds
    that reach their data through a table of them (`kernel_eval.PtrTable`)."""
    if op.addressing not in ("pointer_based", "indexed_pointer"):
        return [(op.kernel_name, 0, length)]
    per = op.offset + (op.storage_volume or op.volume)
    # A cell of an indexed table holds `slots` pointers, of which the kernel
    # takes one; the driver leaves the others null.
    entry = ((lambda n: n * op.slots + op.slot)
             if op.addressing == "indexed_pointer" else (lambda n: n))
    return [(f"{op.kernel_name}@{entry(n)}", n * per, (n + 1) * per)
            for n in range(length // per)]


def run(gen, ops, buffers: Dict[str, np.ndarray], batch: int,
        indices: Optional[np.ndarray] = None,
        races: Optional[List] = None, mults: Optional[int] = None,
        limit: int = kernel_eval.LIMIT,
        strays: Optional[List] = None) -> Dict[str, np.ndarray]:
    """The kernel of `gen` over `batch` elements, on one block of its
    launcher's shape: what it leaves in every operand's buffer, by kernel
    name.

    `buffers` are the operands' device buffers before the run, as the driver
    reads them from its files.  `races` collects the accesses of two lanes
    that no barrier orders (`kernel_eval.Races`), and `strays` those outside
    the shared memory that the launcher asks for (`kernel_eval.Stray`).
    `mults` gives the block another number of multiplications than the
    launcher, for a kernel that takes the number from the block it runs in:
    fewer lanes to interpret, over the same elements.  Raises
    `kernel_eval.Abort` where the kernel leaves the oracle's subset, or a
    lane evaluates more than `limit` expressions, and `Unread` where a SYCL
    kernel cannot be put into its words (`sycl_oracle.restated`).
    """
    kernel = gen.get_kernel()
    preset, scalars, parts = {}, {}, []
    for op in ops:
        if op.is_scalar:
            preset[op.kernel_name] = [op.scalar_value]
            continue
        flat = buffers[op.kernel_name]
        for name, start, end in _blocks(op, flat.size, indices):
            preset[name] = flat[start:end].tolist()
            parts.append((op.kernel_name, name, start, end))
        if op.runtime_stride:
            scalars[f"{op.kernel_name}_stride"] = op.stride
        if op.runtime_slot:
            scalars[f"{op.kernel_name}_slot"] = op.slot
    if indices is not None:
        preset["elementIndices"] = [int(i) for i in indices]
    if gen.flag_mode() is FlagMode.REQUIRED:
        # Every element enabled, as the driver's mask has them.
        for name in set(re.findall(r"\bflags\d+\b", kernel)):
            preset[name] = [1] * batch
    lanes, launched = kernel_eval.launch_geometry(gen.get_launcher())
    if "sycl::queue" in kernel:
        try:
            kernel = sycl_oracle.restated(kernel, lanes)
        except kernel_eval.Abort as left:
            raise Unread(*left.args) from left
        # How many lanes a sub-group has stands in this text.
        how = {}
    else:
        how = dict(wave=gen._context.target.hw.vec_unit_length)
    memory = kernel_eval.evaluate_wave(
        kernel, lanes, globals_only=True, preset=preset,
        mults=mults or launched, block=True, elements=batch, races=races,
        scalars=scalars, limit=limit, strays=strays,
        shared=kernel_eval.launch_shared(gen.get_launcher(), kernel, mults),
        **how)
    after = {name: np.array(flat) for name, flat in buffers.items()}
    for buffer, name, start, end in parts:
        after[buffer][start:end] = [memory[name, slot]
                                    for slot in range(end - start)]
    return after

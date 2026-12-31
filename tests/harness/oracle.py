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
from typing import (Callable, Dict, List, Mapping, NamedTuple, Optional,
                    Tuple)

import numpy as np

import sycl_oracle                                # beside this package
from tensorforge.common.basic_types import FlagMode
from tensorforge.reference import kernel_eval

from . import driver_emit


class Unread(kernel_eval.Abort):
    """The oracle has no words for something in a SYCL kernel."""


class Outside(NamedTuple):
    """Cells of an operand that a kernel stored to and that are no element's:
    past the end of its room or ahead of its start, between two that a stride
    keeps apart, of one that the launch has not.  The memory a kernel runs on
    here has no end, and a comparison looks at what the elements have, so no
    number shows such a store; on a device it lands in other data."""
    name: str
    cells: Tuple[int, ...]

    def __str__(self) -> str:
        return (f'{self.name} is stored to at {len(self.cells)} cells that are '
                f'no element\'s, the first {self.cells[0]}')


def _blocks(op, length: int, indices):
    """`(name, start, end)` for the parts of an operand's device buffer of
    `length` scalars: the whole of it, or one part per pointer of the kinds
    that reach their data through a table of them (`kernel_eval.PtrTable`)."""
    if op.addressing not in ("pointer_based", "indexed_pointer"):
        return [(op.kernel_name, 0, length)]
    per = op.block
    # A cell of an indexed table holds `slots` pointers, of which the kernel
    # takes one; the driver leaves the others null.
    entry = ((lambda n: n * op.slots + op.slot)
             if op.addressing == "indexed_pointer" else (lambda n: n))
    return [(f"{op.kernel_name}@{entry(n)}", n * per, (n + 1) * per)
            for n in range(length // per)]


def _outside(ops, buffers, parts, memory, batch, indices) -> List[Outside]:
    """The stores to cells that are no element's, by what `memory` holds after
    a run: another number there than ahead of it.  `parts` says which part of
    which operand's buffer each name of the memory stands for."""
    own = {}
    for op in ops:
        if not op.is_scalar:
            own[op.kernel_name] = cells = np.zeros(
                buffers[op.kernel_name].size, dtype=bool)
            for start in driver_emit.device_layout(op, batch, indices)[1]:
                cells[start:start + op.room] = True
    held = {name: (buffers[op][start:end], own[op][start:end])
            for op, name, start, end in parts}
    # What a cell that nobody wrote reads as.
    unwritten = kernel_eval.Slot()
    found: Dict[str, List[int]] = {}
    for (name, cell), value in memory.items():
        if name.split('@')[0] not in own:
            continue
        before, cells = held.get(name, ((), ()))
        if not 0 <= cell < len(before):
            was = unwritten.read(name, cell)
        elif cells[cell]:
            continue
        else:
            was = before[cell]
        if value != was:
            found.setdefault(name, []).append(cell)
    return [Outside(name, tuple(sorted(cells)))
            for name, cells in found.items()]


def watched(monkeypatch, unwritten: bool = False) -> Dict[str, set]:
    """What the lanes read from here on: the cells of each buffer, by name,
    or those of them that nothing had been written to.  The memory has no
    end, so no number shows a read past one."""
    read, seen = kernel_eval.Slot.read, {}

    def watching(self, base, idx):
        if not unwritten or (base, int(idx)) not in self.data:
            seen.setdefault(base, set()).add(int(idx))
        return read(self, base, idx)
    monkeypatch.setattr(kernel_eval.Slot, 'read', watching)
    return seen


def refused(gen) -> List[str]:
    """What the device refuses of the launch that `gen` asks for: more shared
    memory than a block of it can have, or more threads.  A block has here
    whatever the launcher says, so no number shows it; on the device nothing
    runs."""
    launch, hw = gen.launch_config(), gen._context.target.hw
    asked = ((launch.shared_bytes, hw.max_local_mem_size_per_block,
              'bytes of shared memory'),
             (launch.threads_per_block, hw.max_threads_per_block, 'threads'))
    return [f'the launch asks for {count} {what}, and a block has {most}'
            for count, most, what in asked if count > most]


def run(gen, ops, buffers: Dict[str, np.ndarray], batch: int,
        indices: Optional[np.ndarray] = None,
        races: Optional[List] = None, mults: Optional[int] = None,
        limit: int = kernel_eval.LIMIT,
        strays: Optional[List] = None,
        absent: Optional[Mapping[str, np.ndarray]] = None,
        unneeded: Optional[Mapping[str, np.ndarray]] = None,
        functions: Optional[Mapping[str, Callable]] = None
        ) -> Dict[str, np.ndarray]:
    """The kernel of `gen` over `batch` elements, on one block of its
    launcher's shape: what it leaves in every operand's buffer, by kernel
    name.

    `buffers` are the operands' device buffers before the run, as the driver
    reads them from its files.  `races` collects the accesses of two lanes
    that no barrier orders (`kernel_eval.Races`), and `strays` those outside
    the shared memory that the launcher asks for (`kernel_eval.Stray`), what
    the device refuses of that launch (`refused`), and the stores outside the
    operands' elements (`Outside`).
    `absent` says of an output, by alias, which elements leave it out, and
    `unneeded` of any operand which need it for nothing.
    `functions` are those that the kernel calls and that somebody writes, of
    Python by their names in C++.
    `mults` gives the block another number of multiplications than the
    launcher, for a kernel that takes the number from the block it runs in:
    fewer lanes to interpret, over the same elements.  Raises
    `kernel_eval.Abort` where the kernel leaves the oracle's subset, or a
    lane evaluates more than `limit` expressions, and `Unread` where a SYCL
    kernel cannot be put into its words (`sycl_oracle.restated`).
    """
    kernel = gen.get_kernel()
    preset, parts = {}, []
    scalars = {kernel_eval.python_name(name): function
               for name, function in (functions or {}).items()}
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

    def entries(elements):
        """The elements' entries in the tables of pointers, by kernel
        name."""
        return {op.kernel_name: {
            driver_emit.pointer_entry(op, e, indices)
            for e in np.flatnonzero(elements[op.alias])}
                for op in ops if op.alias in (elements or {})}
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
        nulls=entries(absent), unneeded=entries(unneeded), **how)
    if strays is not None:
        strays += refused(gen)
        strays += _outside(ops, buffers, parts, memory, batch, indices)
    after = {name: np.array(flat) for name, flat in buffers.items()}
    for buffer, name, start, end in parts:
        after[buffer][start:end] = [memory[name, slot]
                                    for slot in range(end - start)]
    return after

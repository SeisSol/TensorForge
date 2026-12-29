# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The tables of numbers a kernel's file holds: the copies of operators it
makes for itself (`generators.operator_copies`) and what an instruction reads
by name (`module_tables`).  How such a table is named and aligned, and which
of a copy's cells hold a number at all."""

from __future__ import annotations

import hashlib

import numpy as np

#: Bytes an operator copy's table is aligned to: what `cudaMalloc` and
#: `hipMalloc` give the buffer it stands in for.
COPY_ALIGN = 256

#: What is derived of a tensor's numbers and box, each kept by it once asked
#: for (`Tensor.nonzero_pattern`, `packing.pack_union`).
DERIVED = ('_nonzero_pattern', '_packings')


def module_table_name(prefix: str, datatype, values) -> str:
    """A name that says which numbers it holds.

    yateto appends every kernel of a file to one translation unit, so a
    name at namespace scope is shared by all of them: two kernels with the
    same numbers then have one definition between them
    (`Generator.module_table_definitions`), and two with different ones do
    not collide."""
    sha = hashlib.new('md5', usedforsecurity=False)
    sha.update(repr((str(datatype), tuple(values))).encode())
    return f'tf_{prefix}_{sha.hexdigest()[:16]}'


def forget_derived(tensor) -> None:
    """Have everything derived of `tensor` derived again (`DERIVED`)."""
    for field in DERIVED:
        setattr(tensor, field, None)


def confine(tensor, order) -> None:
    """Zero the cells of copy `tensor` that `order` leaves without a slot.

    A copy has one reader, and an order over its window says which cells it
    reads; the others are read by nobody, and an order may leave a cell out
    only where the numbers say it is zero (`Tensor.storage_order`).  So the
    numbers say it.  The pattern derived from them is derived again
    (`Tensor.nonzero_pattern`): inside the window it is what it was."""
    kept = {int(c) for c in order if int(c) >= 0}
    box = tuple(int(extent) for extent in tensor.get_actual_shape())
    lower = tuple(int(bound) for bound in tensor.bbox.lower())
    data = np.array(tensor.data, copy=True)
    for cell in range(int(np.prod(box))):
        if cell in kept:
            continue
        local = np.unravel_index(cell, box, order='F')
        data[tuple(lo + c for lo, c in zip(lower, local))] = 0
    tensor.data = data
    forget_derived(tensor)

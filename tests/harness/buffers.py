# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand's device buffer from the numbers of its tensor, and back.

A kernel finds an operand where its address puts it and in the form its build
asked for: packed, split into parts, by a stride or an index list of its own.
Nothing of that shows in the numbers, which are the tensor's either way.  A
device and the host oracle are handed the same buffers.
"""

from __future__ import annotations

import numpy as np

from tensorforge.common.matrix import prepare

from . import driver_emit, layout


def _placed(op) -> bool:
    """Whether the operand's device buffer is not the batch one element
    after another: an indexed kind, a stride or an offset of its own, or room
    behind each element."""
    per = op.storage_volume or op.volume
    if op.is_scalar or op.addressing == "none":
        return False
    return (op.addressing in ("indexed", "indexed_pointer") or op.offset != 0
            or op.room != per
            or (op.addressing == "strided" and op.stride != per))


def _scatter(flat: np.ndarray, op, batch: int, indices) -> np.ndarray:
    """The batch, one element after another, put where the device buffer
    holds each element (`driver_emit.device_layout`).  Elements naming one
    cell hold the same numbers, so which of them lands last is moot.  Beside
    the elements there are numbers as well: a zero there would hide that a
    kernel adds it to a sum."""
    per = op.storage_volume or op.volume
    length, starts = driver_emit.device_layout(op, batch, indices)
    out = np.random.default_rng(length).standard_normal(length).astype(
        flat.dtype)
    for e, start in enumerate(starts):
        out[start:start + per] = flat[e * per:(e + 1) * per]
    return out


def _gather(buffer: np.ndarray, op, batch: int, indices) -> np.ndarray:
    """The inverse of `_scatter`: each element's data, one after another."""
    per = op.storage_volume or op.volume
    _, starts = driver_emit.device_layout(op, batch, indices)
    return np.concatenate([buffer[start:start + per] for start in starts])


def device_buffer(op, view: np.ndarray, dt, batch: int,
                  indices=None) -> np.ndarray:
    """An operand's device buffer for the numbers `view` gives it, `(batch,
    *shape)`, or `(1, *shape)` where the batch shares it: the cells it stores,
    in its storage's order, split into the parts a prepared operand takes,
    each element where the operand's address puts it."""
    if op.pack_index is not None:
        # The kernel addresses this operand compressed, so the buffer it
        # reads is not the dense view a reference works on: it carries the
        # stored cells alone.
        flat = layout.pack(view, np.asarray(op.pack_index), dt)
    else:
        flat = np.concatenate([np.asarray(element).ravel(order="F")
                               for element in view]).astype(
                                   layout.np_dtype(dt), copy=False)
    if op.storage_parts == 2:
        # The same seam, one step further on: `pack` changed which cells the
        # buffer holds, this changes how many scalars each of them takes.
        # Neither shows in the numbers: the tensor is the same matrix either
        # way, and only the kernel's reading of it differs.
        flat = layout.split_tf32(flat, dt, planar=(
            op.storage_volume // 2 if op.storage_planar else 0))
    elif op.storage_parts == prepare.BF16_PARTS:
        # Three: the BF16 terms an emulated F32 product reads prepared
        # (`amd.prepared_order`), planar as the fragment order stores them.
        flat = layout.split_bf16(flat, dt, planar=(
            op.storage_volume // prepare.BF16_PARTS
            if op.storage_planar else 0))
    elif op.storage_parts != 1:
        raise NotImplementedError(
            f"{op.kernel_name}: no host-side preparation for "
            f"storage_parts={op.storage_parts}; the generator asked for a "
            f"form the harness cannot write, which would ship a buffer of "
            f"the right size and the wrong contents")
    if _placed(op):
        # Into the device layout the operand's address states: by its stride
        # and offset, by its entry of the index list.
        flat = _scatter(flat, op, batch, indices)
    return flat


def host_array(op, buffer: np.ndarray, batch: int, indices=None) -> np.ndarray:
    """The inverse for an output: `(batch, *shape)`, or `(1, *shape)` of one
    that the batch shares, zero where the operand stores nothing."""
    if op.addressing == "none":
        batch = 1
    if _placed(op):
        buffer = _gather(buffer, op, batch, indices)
    if op.pack_index is not None:
        return layout.unpack(buffer, np.asarray(op.pack_index), op.shape,
                             batch)
    return layout.view_of(buffer, op.shape, batch)

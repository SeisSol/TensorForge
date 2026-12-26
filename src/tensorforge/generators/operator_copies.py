# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Copies of a batch-constant operator, which the generated file defines: for
the readers on the matrix path (`Options.mma_operator_copies`), and dense ones
of an operator stored sparse (`Options.dense_copies`).

The matrix path reads its A operand best in the order its fragments come in:
stored so, a lane's fragments of a tile are one wide read and the warp's are
adjacent (`nvidia.fragment_order`).  That order is the reader's -- its
window, its tiles -- so an operator read by several operations is offered
none (`MultilinearInstruction._offer_order`), and each matrix product then
stages it through shared memory element by element.  SeisSol's derivative
reads each `kDivMT` once per order, over windows 35 x 54, 20 x 33, 10 x 18
at order 6: every one of them a matrix product with nothing prepared.

Where the description carries the operator's numbers, each such reader gets
a copy of its own (`Residence.MODULE`): a tensor with the operator's shape,
box and values, which the generated file defines as a table and the kernel
reads through an address into it.  It has one reader, so it is offered that
reader's order like any operator read once; the table holds the values in
that order (`Tensor.storage_values`), and the caller never sees it.  The
readers that stay off the matrix path -- the derivative's last orders, whose
contractions are too short -- keep the operator as it is passed, and share
its cache lines as before.

Which readers are the matrix path's is decided here from the descriptions,
by what the path asks of a product (`nvidia.min_depth`, and for the SPMD
lowering's DPAS on Intel `intel_spmd.min_depth`): an A operand on the lead
axis and a contraction, at least that deep.  A copy for a reader that then
does not take the path is a copy nobody needed, read the way the original
would have been -- costing its bytes, never a wrong number.

An operator the caller stores sparse is read from a dense copy where the lanes
run along its rows (`dense_copies`).  Its entries lie one behind the other: a
lane compares its row with every run of a column to find its own, and reads it
behind a branch where the read would leave the storage for another lane.  The
branches keep the reads of one entry apart, so that each column of the result
reads the operator again.  Of the 1,862 warp instructions an element that
SeisSol's elastic `faceDerivatives` issues at order 6, by the generator's own
count, 959 are such comparisons and branches.  In the copy the entry is at the
lane's row, and it is laid out for its readers as any operator is
(`_offer_packing`): 797 instructions are left.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np

from tensorforge.common.basic_types import Addressing, Residence
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.spp import FullSPP


#: The storage fields of a tensor as it is constructed
#: (`generator._STORAGE_FIELDS`).
_UNSTORED = {'storage_order': None, 'packing': None, 'storage_parts': 1,
             'storage_planar': False, 'simt_interleave': None,
             'slot_major': None, 'storage_surface': None,
             'packing_table': None, 'packing_table_param': True,
             'row_blocks': None}
#: What is derived of a tensor's numbers and box, each kept by it once asked
#: for (`Tensor.nonzero_pattern`, `packing.pack_union`).
_DERIVED = ('_nonzero_pattern', '_packings')

#: The cells a dense copy has at most: a table is numbers in the file.  An
#: operator of order 8 over the whole element, 120 x 120.
DENSE_CELLS = 120 * 120


def _views(descr):
    """Every view `descr` reads, its guard's included."""
    out = []
    for name in ('reads', 'condition_reads'):
        reader = getattr(descr, name, None)
        if reader is not None:
            out.extend(reader())
    return out


def _takes_the_matrix_path(descr, view, depth: int) -> bool:
    """Whether `descr` reads `view` as the A operand of a product the matrix
    path may take: its first operand, its first axis the destination's lead
    and its second the contraction, at least `depth` steps of it."""
    ops = getattr(descr, 'ops', None)
    target = getattr(descr, 'target', None)
    if not ops or len(ops) < 2 or ops[0] is not view or not target:
        return False
    # A factor is a third operand without axes (`GemmDescr`'s alpha); a
    # third tensor is a product the path does not take.
    if any(len(getattr(op.tensor, 'shape', ()) or ()) != 0 for op in ops[2:]):
        return False
    axes = target[0]
    if len(axes) != 2 or axes[0] != 0 or axes[1] >= 0:
        return False
    if list(getattr(descr, 'permute', [[0, 1]])[0]) != [0, 1]:
        return False
    box = view.bbox
    return box.upper()[1] - box.lower()[1] >= depth and box.upper()[0] > box.lower()[0]


def _whole(view) -> bool:
    """Whether `view` reads its operator's whole box."""
    box, own = view.tensor.get_bbox(), view.storage_box()
    return (list(box.lower()) == list(own.lower())
            and list(box.upper()) == list(own.upper()))


def _copyable(tensor) -> bool:
    return (getattr(tensor, 'addressing', None) is Addressing.NONE
            and getattr(tensor, 'residence', Residence.MEMORY) is Residence.MEMORY
            and not getattr(tensor, 'is_tmp', False)
            and not getattr(tensor, 'is_variant', False)
            and tensor.has_values()
            and len(tensor.shape) == 2)


def _clone(tensor, number: int):
    """A copy of `tensor` for the generated file, the `number`-th of its
    kernel: stored as a tensor nobody has built for yet, since the original
    may carry what an earlier build of the caller's list made of it."""
    clone = copy.copy(tensor)
    clone.residence = Residence.MODULE
    clone.alias = f'{tensor.alias}@{number}'
    for field, value in _UNSTORED.items():
        setattr(clone, field, value)
    _forget(clone)
    return clone


def _forget(tensor) -> None:
    """Have everything derived of `tensor` derived again (`_DERIVED`)."""
    for field in _DERIVED:
        setattr(tensor, field, None)


def _with_first(descr, tensor):
    """`descr` with its first operand read from `tensor`."""
    ops = list(descr.ops)
    ops[0] = copy.copy(ops[0])
    ops[0].tensor = tensor
    out = copy.copy(descr)
    out.ops = ops
    return out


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
    _forget(tensor)


def copy_operators(descrs: List, depth: int, prepared: bool = False
                   ) -> Tuple[List, List]:
    """`descrs` with each matrix-path reader of a batch-constant operator
    given a copy of it, and the copies.

    Where other operations read the operator too, since then none is offered
    an order.  Where this is its one reader, wherever the order would not be
    offered or not taken: over a window narrower than the operator, which is
    ordered only where the caller asks by name (`_offer_order`), or where
    the caller prepares no operands (`Options.prepare_operands`) and would
    not lay one out.  Ahead of `roll`: a run then forms over the copies, its
    members all ordered alike for its one body, and selected per iteration
    by a table the kernel builds from their bindings.

    One copy per reader, even where two read the same window: a copy read
    twice is offered no order (`_offer_order`), and read in no order the
    matrix path takes whole tiles of its rows, past the end of a table that
    holds the box.  Two copies of one window come out as one table, as two of
    the same numbers do (`Generator._settle_module_operands`).

    So each copy says where it stands among the copies of its operator over
    its window (`copy_reader`): 0 for the first, and for the only one.  A
    path whose reads of such a table would otherwise be the same addresses
    -- the viscoelastic derivative's later steps read the first step's
    `kDivMT` tiles exactly -- tells its readers apart by it, so that the
    compiler does not merge one reader's reads into another's and hold the
    values between them (`intel_spmd._Product._anchor`)."""
    readers: Dict[int, set] = {}
    for n, descr in enumerate(descrs):
        for view in _views(descr):
            tensor = getattr(view, 'tensor', None)
            if tensor is not None:
                readers.setdefault(id(tensor), set()).add(n)
    copies: Dict[int, object] = {}
    windows: Dict[tuple, int] = {}
    out = []
    for n, descr in enumerate(descrs):
        ops = getattr(descr, 'ops', None)
        if not ops:
            out.append(descr)
            continue
        view = ops[0]
        tensor = getattr(view, 'tensor', None)
        alone = len(readers.get(id(tensor), ())) < 2
        if (tensor is None or not _copyable(tensor)
                or (alone and prepared and _whole(view))
                or not _takes_the_matrix_path(descr, view, depth)):
            out.append(descr)
            continue
        clone = _clone(tensor, len(copies))
        # Its place among the copies of this operator over this window, the
        # window in the operator's coordinates (`SubTensor.storage_box`).
        box = view.storage_box() if hasattr(view, 'storage_box') else view.bbox
        window = (id(tensor), tuple(int(x) for x in box.lower()),
                  tuple(int(x) for x in box.upper()))
        clone.copy_reader = windows.get(window, 0)
        windows[window] = clone.copy_reader + 1
        copies[n] = clone
        out.append(_with_first(descr, clone))
    return out, list(copies.values())


def read_ahead(descrs: List) -> List:
    """The operands of which a lane of `descrs` may read ahead of the first
    number.

    A window that begins at a later row leaves lanes ahead of it.  A load of
    theirs alone is held off where it would leave the storage
    (`Symbol._memory_first`).  A product that reads the rows of all lanes at
    once -- a matrix tile, or a broadcast of AMD's by DPP -- reads theirs with
    the others' and uses none of them: the end of the column before, and in
    the first column what lies ahead of the storage.  In front of a caller's
    buffer that is somebody else's number; in front of a table there is
    none."""
    out: Dict[int, object] = {}
    for descr in (op for descr in descrs for op in descr.operations()):
        window = getattr(descr.writes(), 'bbox', None)
        for view in _views(descr):
            tensor = getattr(view, 'tensor', None)
            if tensor is None or window is None or not (
                    len(tensor.shape) and len(window.lower())
                    and len(view.bbox.lower())):
                continue
            if (int(view.storage_box().lower()[0]) - int(window.lower()[0])
                    < int(tensor.get_bbox().lower()[0])):
                out[id(tensor)] = tensor
    return list(out.values())


def _lanes_along_rows(descr) -> bool:
    """Whether `descr` is a product that spreads the rows of its first operand
    over the lanes: the operand's first axis is the destination's first."""
    target = getattr(descr, 'target', None)
    return (bool(target) and len(target[0]) == 2 and target[0][0] == 0
            and list(getattr(descr, 'permute', [[0, 1]])[0]) == [0, 1])


def _entries(tensor) -> np.ndarray:
    """The numbers of an operator stored sparse where it stores them, and zero
    elsewhere, whatever the description has there."""
    numbers = np.zeros_like(tensor.data)
    for cell in np.ndindex(*(int(extent) for extent in tensor.shape)):
        if tensor.spp.is_nz(cell):
            numbers[cell] = tensor.data[cell]
    return numbers


def _window(numbers: np.ndarray, box) -> np.ndarray:
    """Where an operator of these numbers holds an entry in the window
    `box`."""
    return numbers[tuple(slice(int(first), int(last)) for first, last
                         in zip(box.lower(), box.upper()))] != 0


def _gathered(numbers: np.ndarray, box, most: int) -> bool:
    """Whether a product over the window `box` of an operator is expected to
    take its entries from tables of its own, each lane those of its row, and
    not to read the operator (`MultilinearInstruction._ell_plan`): where no
    row has more than `most` of them, and that halves the steps at least.
    Counted for 32 lanes; or where there is no entry at all."""
    held = _window(numbers, box)
    slots = [held[row:row + 32] for row in range(0, len(held), 32)]
    widest = [int(slot.sum(axis=1).max()) for slot in slots]
    return max(widest) <= most and 2 * sum(widest) <= sum(
        int(slot.any(axis=0).sum()) for slot in slots)


def _runs(held: np.ndarray) -> int:
    """In how many runs of rows the entries of a window's columns are stored.
    Reading them as they are stored, a lane compares its row with the ends of
    each run and has a load for each (`Symbol.encode_values`)."""
    begins = held.copy()
    begins[1:] &= ~held[:-1]
    return int(begins.sum())


def dense_copies(descrs: List, number: int = 0, gather: int = 0,
                 runs: float = 0, part: float = 0) -> Tuple[List, List]:
    """`descrs` with every operator stored sparse, of numbers the description
    carries, read from a dense copy where the lanes run along its rows
    (`_lanes_along_rows`), and the copies, counted from `number`.

    One copy for all of those readers, over the box of the rows and columns
    they read, so that it is laid out for them together
    (`MultilinearInstruction._offer_packing`).  Any other reader goes on
    reading the operator as it is stored: a product's second operand is read
    entry by entry, each for all lanes, and a product that gathers the few
    entries of a row does not read the operator (`gather`,
    `Options.ell_gather`: `_gathered`).  Not past `DENSE_CELLS`.  And no copy
    at all where the columns those readers go through are stored in fewer than
    `runs` runs of rows each, in the mean over all of them, or where those
    readers are less than `part` of all operations."""
    windows: Dict[int, list] = {}
    entries: Dict[int, np.ndarray] = {}
    readers = set()
    for descr in descrs:
        view = (getattr(descr, 'ops', None) or [None])[0]
        tensor = getattr(view, 'tensor', None)
        if (tensor is None or not _copyable(tensor) or tensor.is_dense()
                or not _lanes_along_rows(descr)):
            continue
        if id(tensor) not in entries:
            entries[id(tensor)] = _entries(tensor)
        box = view.storage_box()
        if _gathered(entries[id(tensor)], box, gather):
            continue
        readers.add(id(descr))
        windows.setdefault(id(tensor), [tensor]).append(box)
    copies: Dict[int, object] = {}
    found = columns = 0
    for key, (tensor, *boxes) in windows.items():
        lower = [min(int(box.lower()[axis]) for box in boxes) for axis in (0, 1)]
        upper = [max(int(box.upper()[axis]) for box in boxes) for axis in (0, 1)]
        if (upper[0] - lower[0]) * (upper[1] - lower[1]) > DENSE_CELLS:
            continue
        for box in boxes:
            held = _window(entries[key], box)
            found += _runs(held)
            columns += int(held.any(axis=0).sum())
        clone = _clone(tensor, number + len(copies))
        clone.bbox = BoundingBox(lower, upper)
        clone.spp = FullSPP(clone.shape)
        clone.data = entries[key]
        # Laid out for its readers as an operand of the caller's is
        # (`_offer_packing`, `_offer_simt_order`).
        clone.dense_copy = True
        copies[key] = clone
    if found < runs * columns:
        return descrs, []
    out = [_with_first(descr, copies[id(descr.ops[0].tensor)])
           if (id(descr) in readers
               and id(descr.ops[0].tensor) in copies) else descr
           for descr in descrs]
    if part:
        from tensorforge.analysis.cost import list_flops
        reading = [old for old, new in zip(descrs, out) if new is not old]
        whole = [op for descr in descrs for op in descr.operations()]
        if list_flops(reading) < part * list_flops(whole):
            return descrs, []
    return out, list(copies.values())

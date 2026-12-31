# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What two operands have to have in common for one piece of code to stand for
both: everything it reads off a tensor other than which tensor it is.

Asked by what looks for lists of operations that are alike
(`analysis.antiunify`), and by a plan whose phases differ in the operands
alone."""

from dataclasses import dataclass
from typing import Optional, Tuple


def _spp_key(tensor) -> Tuple:
    """A canonical, hashable form of a tensor's sparsity pattern.

    Asked of the pattern rather than of its class: two patterns built by
    different constructors can describe the same set of nonzeros, and for the
    purpose of substituting one tensor for another it is the set that matters
    and not how it was spelled.  The enumeration is over the declared shape,
    which for the operators this is aimed at is a few thousand entries at
    worst and is computed once per tensor.

    Once, because the run search asks for it again in every chunk it builds a
    skeleton of: the key is kept on the tensor for as long as its pattern and
    shape are the ones it was computed from.
    """
    spp, shape = tensor.spp, tuple(tensor.shape)
    cached = getattr(tensor, '_spp_key_cache', None)
    if cached is not None and cached[0] is spp and cached[1] == shape:
        return cached[2]
    if spp is None:
        key = ('full', shape)
    else:
        nz = tuple(spp.entries_in((0,) * len(shape), shape))
        key = ('full', shape) if len(nz) == _prod(shape) else ('nz', nz)
    try:
        tensor._spp_key_cache = (spp, shape, key)
    except AttributeError:        # a tensor that takes no attributes
        pass
    return key


def _prod(shape) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def box_key(box) -> Optional[Tuple]:
    if box is None:
        return None
    return (tuple(box.lower()), tuple(box.upper()))


#: What a `Tensor` states of how its buffer holds the box it is stored over,
#: beside the box: the scalars an element takes, the order of the elements and
#: how a kernel addresses it, what the order leaves out, blocks of rows.
STORAGE_FIELDS = ('storage_parts', 'storage_planar', 'storage_order',
                  'simt_interleave', 'slot_major', 'storage_surface',
                  'packing', 'packing_table', 'packing_table_param',
                  'row_blocks')


@dataclass(frozen=True)
class OperandKey:
    """Everything about an operand except which operand it is.

    Two tensors with equal keys may fill one hole.  The fields are compared
    one at a time when they disagree, so that a near miss can say *which*
    property blocks the merge -- a family that differs only in sparsity is a
    candidate for a common pattern, and a family that differs in addressing is
    not a family at all.

    ``box`` is the window that is read or written, and ``stored`` what the
    buffer holds and how: an address counts from the first cell of that box,
    at the strides of its extents, whatever part of it the window is.
    """

    shape: Tuple[int, ...]
    addressing: object
    datatype: object
    alignment: int
    is_tmp: bool
    spp: Tuple
    box: Optional[Tuple]
    offset: Tuple[int, ...]
    sliced: bool
    stored: Tuple

    FIELDS = ('shape', 'addressing', 'datatype', 'alignment', 'is_tmp',
              'spp', 'box', 'offset', 'sliced', 'stored')

    def first_difference(self, other: 'OperandKey') -> Optional[str]:
        for field in self.FIELDS:
            if getattr(self, field) != getattr(other, field):
                return field
        return None


def operand_key(view) -> OperandKey:
    """The key of a view onto a tensor.

    Both halves are read: the tensor supplies shape, sparsity, addressing,
    type and storage, the view supplies the window.  A view is what a
    descriptor holds, and two descriptors reading different windows of equally
    shaped tensors are not interchangeable even though their tensors are.
    """
    tensor = getattr(view, 'tensor', view)
    held = box_key(getattr(tensor, 'bbox', None))
    box = box_key(getattr(view, 'bbox', None))
    offset = tuple(getattr(view, 'offset', ()) or ())
    return OperandKey(
        shape=tuple(tensor.shape),
        addressing=tensor.addressing,
        datatype=tensor.datatype,
        alignment=getattr(tensor, 'alignment', 0) or 0,
        is_tmp=bool(getattr(tensor, 'is_tmp', False)),
        spp=_spp_key(tensor),
        box=held if box is None else box,
        offset=offset,
        sliced=bool(getattr(view, 'sliced', False)),
        stored=(held, *(getattr(tensor, field, None)
                        for field in STORAGE_FIELDS)),
    )

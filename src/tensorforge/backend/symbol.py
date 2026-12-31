# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import enum
from typing import List, Optional, Union
from copy import deepcopy
import contextlib
from tensorforge.common.matrix.boundingbox import BoundingBox
from functools import lru_cache, reduce
from tensorforge.common.context import Context
from tensorforge.common.basic_types import (Addressing, Datatype,
                                            ElementAddressing)
from tensorforge.common.exceptions import GenerationError, InternalError
from .writer import Writer
from . import elementmask
from tensorforge.backend.pir.core import (BOOL, INDEX, RELAXED, SCALAR_LAYOUT,
                                          Effect, StackedAddress, LaneAxis,
                                          RegisterLayout, ScalarType,
                                          Uniformity, Value)

from tensorforge.common.matrix.spp import BoundingBoxSPP

import numpy as np


def _held_by_address(obj, promised: int, elem: int) -> int:
  """`promised`, as far as an operand's own stride and offset keep it.

  The frontend's alignment is a promise about the base of every element's
  data.  Where the address takes a stride or an offset of the operand's own
  (`ElementAddressing`) and they are numbers, they move that base by what
  they are, and the promise holds only to the largest power of two dividing
  both: a member twelve bytes into a struct is four-byte aligned whatever
  the struct is.  A stride bound at run time is the caller's to keep, as the
  extra offset always was.  The bare kinds are left as they were.

  And so do the steps from one member of a family to the next, where the
  operand is the one each element chooses (`Tensor.selection`), on top of
  what the family's own address takes.
  """
  selection = getattr(obj, 'selection', None)
  steps = [choice.apart for choice in getattr(selection, 'by', ())]
  for each in (obj, getattr(selection, 'family', None)):
    addressing = getattr(each, 'addressing', None)
    if isinstance(addressing, ElementAddressing):
      steps += [addressing.stride, addressing.offset]
  held = promised
  for number in steps:
    if isinstance(number, int) and number:
      size = number * elem
      held = min(held, size & -size)
  return max(elem, held) if steps else promised


#: How the rows a packed operand stores are read (`Options.pack_reads`).
PACK_READS = ('held', 'block', 'vector')


def pack_reads(context: Context) -> str:
  """How this build reads the rows a packed operand stores, one of
  `PACK_READS` (`Options.pack_reads`).  `auto` is `block` but for a build
  that computes with DPAS (`intel_spmd.enabled`), where the few reads the
  tiles leave over are `held`."""
  reads = context.get_user_options().pack_reads
  if reads == 'auto':
    from tensorforge.backend.instructions.compute.primitives import intel_spmd
    return 'held' if intel_spmd.enabled(context) else 'block'
  if reads not in PACK_READS:
    raise GenerationError(
        f'pack_reads={reads!r}: auto or one of {", ".join(PACK_READS)}')
  return reads


class SymbolType(enum.Enum):
  Batch = 1
  Global = 2
  SharedMem = 3
  Register = 4
  Scratch = 5
  Scalar = 6
  Data = 7
  WarpwideSource = 8
  WarpwideAccumulator = 9

def determine_dim_index(term, index, shape, permute):
  divpos = reduce(lambda x,y: shape[x]*shape[y], permute[:index], 1)
  modpos = shape[permute[index]]
  return f'((({term}) / {divpos}) % {modpos})'


def slots_for(lower: int, upper: int, block: int,
              lead_width: int = 1) -> int:
    """Per-lane floats a distributed range `[lower, upper)` occupies.

    The one statement of the rule.  `DataView.get_dim_slots` reads it for
    addressing and the two allocation sites for sizing, which is the property
    that has to hold: a stride and an allocation derived from different
    formulas alias the next dimension onto this one.

    `block` is how many elements of this dimension one round of the lanes
    holds, which is the wave for a single-axis image and is `Symbol.lead_block`
    in general -- not `num_threads`, which is the same number only in the
    single-axis case, and a name that is only true of the case in hand invites
    leaving the width out of this formula.
    """
    span = block * lead_width
    return lead_width * (-(-upper // span) - lower // span)


class DataView:
  def __init__(self, shape: List[int], permute: Union[List[int], None],
               bbox: BoundingBox = None, elem_parts: int = 1, owner=None):
    self.shape = shape
    #: The tensor this is a view onto, where it has one.  Asked rather than
    #: copied whether its parts are planar (`Tensor.storage_planar`): that is
    #: decided with the storage order, when the instruction reading the operand
    #: is emitted, and this view exists long before.
    self._owner = owner
    #: Scalars one logical element of this buffer occupies --- `Tensor.
    #: storage_parts` for a view onto a global tensor, and 1 for a staging
    #: tile, whose elements are whatever was staged into it.
    #:
    #: It belongs on the view and not only on the tensor because a view is
    #: what an address is computed from, and this is the innermost stride:
    #: element `(i0, i1)` of a two-part tensor lives at
    #: `parts * (i0 + e0 * i1)`, with the part index added on top.
    self._elem_parts = elem_parts
    if permute is None:
      permute = [i for i in range(len(shape))]
    if bbox is None:
      bbox = BoundingBox([0] * len(shape), shape)
    self._permute = permute
    self._bbox = bbox

  def _parts(self):
    """Scalars one element takes: the owner's `storage_parts` where the view
    has an owner, and what it was made with where it does not.

    Asked rather than copied, as `part_plane` asks whether they are planar.
    Every view made with an owner is made with the owner's count, so the two
    readings agree when it is made -- and only this one still agrees once an
    order offered later has split the operand (`MultilinearInstruction.
    _offer_order`).  Copied, the second half of a split would read one scalar
    on from the first instead of a plane on.
    """
    o = self._owner
    if o is None:
      return self._elem_parts
    return int(getattr(o, 'storage_parts', self._elem_parts))

  @property
  def elem_parts(self):
    """Scalars per element --- the stride a contiguous axis carries.

    Read it wherever an absolute stride is compared against something rather
    than merely used, since the number that means `adjacent` is this one and
    only sometimes 1.  One where the parts are planar: the elements of one
    part are adjacent then, and the parts are `part_plane` apart.
    """
    return 1 if self.part_plane else self._parts()

  @property
  def part_plane(self):
    """Elements from one part of an element to the next where the parts are
    planar, or 0 where they are adjacent.

    The whole of one part, then the whole of the next, so the distance is the
    number of stored elements -- the storage order's length for an ordered
    operand, which counts its padding slots too.
    """
    o = self._owner
    if o is None or self._parts() == 1 or not getattr(o, 'storage_planar', False):
      return 0
    return int(o.storage_elements())

  def get_bbox(self):
    # `BoundingBox` has no mutating API -- `_lower`/`_upper` are tuples and
    # every operation returns a new box -- so the box is returned as it is; a
    # defensive copy would buy nothing and cost ~700k copies on a single large
    # GEMM.
    return self._bbox

  def rank(self):
    return len(self.shape)

  def get_volume(self):
    # physical extent, i.e. including any staging padding --- see
    # get_dim_strides for why this is `shape` and not the bounding box.
    # In scalars, because that is the unit an allocation is made in: the one
    # caller sizes a shared-memory buffer with it.
    volume = self._parts()
    for s in self.shape:
      volume *= s
    return volume

  def get_dim_size(self, index):
    assert index >= 0 and index < len(self.shape)
    return self._bbox.size(index)

  @staticmethod
  def split_lead_shift(shift: int, num_threads: int, width: int = 1):
    """A slicing shift on the lead axis, as ``(whole slots, lanes)``.

    The two halves are not interchangeable and only one of them is always
    expressible.  Moving by whole slots keeps every element in the lane that
    held it, so it is a change of register index; the remainder moves data
    *between* lanes, which under SPMD is a shuffle and not something an
    address can say -- hence the assertion that guards this.

    When the work-item holds the whole wave there are no lanes to move
    between: the remainder is simply where the vector starts inside the slot
    run, and the address can say it.  Which is the difference the assertion
    tests for, rather than forbidding a remainder outright.
    """
    span = num_threads * width
    return shift // span, (shift % span) // width

  def lead_lanes(self, explicit_simd: bool, num_threads: int) -> int:
    """How many register entries one slot of a lead dimension occupies.

    One in SPMD: the lane is the thread, so a thread's private array holds a
    single entry per slot and the other lanes' entries live in the other
    threads' arrays.  `num_threads` when the work-item holds the whole wave:
    every lane's entry is in *this* array, so a slot is a run of that many.

    On the type this is the same number twice -- the allocation's size and the
    address's stride -- and they have to agree or the next dimension aliases
    onto this one.  The slot-count formula is stated once for that reason (see
    `get_dim_slots`), and so is this: both sides call here.
    """
    return num_threads if explicit_simd else 1

  def get_dim_slots(self, index, block, lead_width=1):
    """Per-thread floats a thread-distributed dimension occupies.

    `w * (ceil(u/(B*w)) - floor(l/(B*w)))`: whole *slots* are rebased away and
    the ragged ends survive as predicates (see LeadLoop.write).  A slot is
    `B*w` elements, of which this lane holds `w`, so the span to divide by and
    the count to multiply back are both the width.

    `B` is the block of this dimension's axis and not the wave.  They are the
    same number for a single-axis image, which is every image in the tree; for
    a rank-two one they are not, and dividing either coordinate by the wave
    has no reading.

    Not `ceil((u-l)/(T*w)) * w` either, as soon as [l,u) straddles a slot
    boundary: for l=31, u=33, T=32, w=1 the two give 2 and 1.

    The width is what makes this a float count.  `ceil(u/T)` is the lane's
    slot count and not its float count, and the two differ whenever `T*w`
    does not divide the extent the way `T` does: at u=12, T=4, w=4 it says 3
    where a four-wide read needs 4.  Consecutive non-lead indices would then
    address overlapping windows -- column 1 starting one register inside
    column 0 -- which is every destination cell wrong on 12, 20, 24, 40 and 48
    and none on 8, 16, 32 and 64, where the two expressions happen to agree.

    Addressing has to agree with allocation, or the next dimension aliases
    onto this one.  Both allocation sites (`MultilinearInstruction._iregs`,
    `MultilinearBuilder._alloc_register_array`) call here rather than
    restating it: two copies would have to be found and changed together, and
    finding only one is how a formula stays wrong.
    """
    assert index >= 0 and index < len(self.shape)
    return slots_for(self._bbox.lower()[index], self._bbox.upper()[index],
                     block, lead_width)

  def get_dim_strides(self, mask=[]):
    """Strides of the buffer this view describes.

    `shape` is the *physical extent* --- the stride basis --- and `bbox` is the
    live coordinate range inside it, with address 0 at `bbox.lower()`.  The two
    are not interchangeable: a shared-memory staging buffer is padded against
    bank conflicts and for alignment (GlbToShrLoader._get_bounding_box_dense
    builds `dst_shape` from `_next_size()`), so its extent is strictly larger
    than its bounding box and the padding has to show up in the strides.

    For a global tensor the extent *is* the bounding box, since memory spans
    `upper - lower`.  That is established where the view is constructed
    (Tensor.get_actual_shape), not here.
    """
    # TODO: permute? Yes or no? Also, unify SPPs.
    #
    # `current` starts at the part count rather than at one: where a tensor is
    # stored prepared, consecutive logical elements are that many scalars
    # apart, and every stride above them scales with it.  One for everything
    # else, which is every buffer that is not a prepared global operand.
    #
    # Planar parts are the exception: an element's parts are not neighbors
    # there, so the elements are, and the parts are `part_plane` further on.
    strides = []
    current = 1 if self.part_plane else self._parts()
    for i, size in enumerate(self.shape):
      if i not in mask:
        strides += [current]
        current *= size
    return strides

  def get_dim_offsets(self, mask=[], bbox=False):
    # TODO: permute? Yes or no? Also, unify SPPs.
    offsets = []
    for i, start in enumerate(self.get_bbox().lower()):
      if i not in mask:
        offsets += [start]
    return offsets

  def get_dimension_addressing(self, lead_dim, nonlead_dim):
    return [determine_dim_index(lead_dim, i, self.shape, self._permute) for i in range(self._lead_dim_len)] + [f'k{i}' for i in range(len(self._permute) - self._lead_dim_len)]
    # + [determine_dim_index(nonlead_dim, i, self.shape, self._permute[self._lead_dim_len:]) for i in range(len(self._permute) - self._lead_dim_len)]

  def get_address(self, lead_dim, nonlead_dim):
    index = self.get_dimension_addressing(lead_dim, nonlead_dim)
    addr = '0'
    for i, s in reversed(zip(index[1:], self.shape[:-1])):
      addr = f'{s} * ({i} + {addr})'
    addr = f'{index[0]} + {addr}'
    if self._offset:
      addr = f'{self._offset} + {addr}'
    return addr

  def __str__(self):
    parts = f', parts: {self._parts()}' if self._parts() != 1 else ''
    return f'shape: {self.shape}, permute: {self._permute}{parts}'

class Immediate:
  def __init__(self, value, fptype: Datatype):
    self._value = value
    self._type = fptype

  def is_thread_dependent(self):
    return False

  def write_nonlead(self):
    return self._type.literal(self._value)

  def write(self, context: Context):
    return self._type.literal(self._value)

  def nonlead(self):
    return self._value

  def lead(self):
    return self._value

  def build(self, writer, context: Context):
    return self._value

  def build_nonlead(self, writer, context: Context):
    return self._value

class Variable:
  # `value` is the IR value the name came from.  Carrying it is what lets the
  # address arithmetic keep a def-use edge to the loop induction variable --
  # without it a passed-through name looks like a constant to LICM, which
  # would happily hoist a loop-dependent address out of its loop.
  def __init__(self, name, fptype: Datatype, value=None):
    self._name = name
    self._type = fptype
    self._value = value

  def is_thread_dependent(self):
    return False

  def write_nonlead(self):
    return self._name

  def write(self, context: Context):
    return self._name

  def build(self, writer, context: Context):
    return self._name if self._value is None else self._value

  def build_nonlead(self, writer, context: Context):
    return self.build(writer, context)

def _linear_addr(context: Context, index, vec, limit=None) -> str:
  """Where this work-item's run of a linearized image begins.

  Under SPMD a linear image is spread over the lanes, so lane `t` starts at
  `t * vec` and the term belongs in the address.  Asked of the lexic rather
  than spelled `threadIdx.x`, which would be right only by accident, on the
  backends that happen to spell the lane that way.

  Under an explicit vector there is no lane to ask about: the work-item holds
  the whole run and the distribution has moved into the type of the value
  being loaded, which is a `simd<T, span * vec>` whose width `_lane_span`
  recorded when the image was filled.  Leaving the term in would produce
  `s0 + item.get_local_id(0) * 1` -- an index into a work-group coordinate
  that the ESIMD emitter refuses everywhere it can see it, and here cannot,
  because the address is text by the time it arrives.

  `limit` is how many elements the image has, where the run may not fill a
  whole one -- the tail of a flat fill, where fewer than `threads` elements
  are left and the lanes above them have nothing to read.  Those lanes then
  read the last element instead of the one past it.  A duplicate and not a
  zero, because the clamp answers a question about the *buffer*: nothing
  consumes those lanes -- the reader emits one broadcast per nonzero and so
  stops at the last one -- while reading past the operand is a fault at the
  last element of the batch, where there is no neighbor to land in.

  Clamped in the index and not by predicating the load.  Both are correct;
  the index keeps the read unconditional, so it stays in the straight line
  of the fill and shares its one `s_waitcnt`, where a guarded load is its
  own basic block with its own wait.
  """
  lexic = context.target.lexic
  if context.target.explicit_simd:
    return f'{index}'
  lane = f'{lexic.thread_idx_x} * {vec}'
  if limit is None or index + vec > limit:
    return f'{index} + {lane}'
  span = limit - index
  return f'{index} + (({lane}) < {span} ? ({lane}) : {span} - {vec})'


@lru_cache(maxsize=None, typed=True)
def _one_axis(block: int, stride: int) -> RegisterLayout:
  """The layout of one dimension spread over the lanes.  One object for all
  that ask: a body names a handful of them, in every access it makes.  Apart
  for numpy's integers, which a comment spells in their own way."""
  return RegisterLayout((LaneAxis(block, stride),))


class LeadIndex:
  """An index into a dimension that is spread across the lanes of a wave.

  ``idx = ((tid / stride) % block) + nonlead * block`` -- so `block` and
  `stride` describe the *distribution* (which lane holds what) and `nonlead`
  picks the slot within a lane.  Two `LeadIndex` with the same block/stride
  address the same register image at possibly different offsets; two with
  different block/stride do not, and moving between them is a shuffle.

  That distinction is what `layout()` hands out, and it is the only reason
  this class is comparable: a pass that wants to know whether two values may
  be treated as one needs to ask, and without it asking would mean
  re-deriving the answer from a generated string.
  """

  # TODO: make nonlead a variable
  def __init__(self, nonlead, block, stride, value=None, width=1,
               offset=0, valid=None, pad=False, first=0, vaddr=None,
               present=None, unstored=False):
    self._nonlead = nonlead
    #: A boolean value saying, per lane, whether this element is there at
    #: all, or None when every lane's is.
    #:
    #: The third of the three fields that hold an access to a share of the
    #: lanes, and the one a pair of bounds cannot express: `valid` and
    #: `first` cut a contiguous range, and a bitset packing leaves out rows
    #: *inside* its range.  `_valid_access` ands all three into the one
    #: predicate the read carries.
    self._present = present
    #: Whether `valid`, `first` and `present` hold the access off lanes
    #: whose rows the buffer does not store (`Symbol._packed_index`), rather
    #: than only off lanes past the data.
    #:
    #: The zero those lanes read is then the operand's own number, at a row
    #: it keeps no slot for, and the lane's result is stored -- while the
    #: address the lane forms is the slot of a neighboring column, which
    #: holds something else.  So a read that is unconditional elsewhere may
    #: not stand in for this one (`pir.passes._may_stand_in`).  `valid` says
    #: that by itself: past a full-lane tail a product goes by the zero as
    #: well (`Symbol._valid_access`).  Before a window's head it is padding,
    #: and any finite number would do.
    self._unstored = bool(unstored)
    #: This axis's element address outright, as a value, or None where it is
    #: `lane + nonlead * block` as usual.
    #:
    #: Not a shift: the lane term is *inside* it, which is the whole reason
    #: it cannot be one.  A bitset packing stores the non-zeros alone, so the
    #: slot of a row is a population count of the lane's own row
    #: (`Symbol._bitset_index`) -- an arbitrary gather, not an offset on a
    #: regular one -- and adding a lane to it would address `2 * lane`
    #: elements in.
    #:
    #: What survives is the *layout*: the block and the stride still say
    #: which lane holds which element of the dimension, and every consumer
    #: reads that from `layout()`, which this does not touch.  That is why
    #: this is a field on a lead index rather than an index of its own.
    #: `_offset` still applies on top, and the slot view refuses, since
    #: dividing an address into slots is what only a constant allows.
    self._vaddr = vaddr
    #: The lanes past `valid` land on the destination's padding and may be
    #: written -- with zeros (`Symbol.store`).  See `StoreRegToGlb._pad_writable`.
    self._pad = bool(pad) and valid is not None
    #: Lanes, from the base, that hold data -- None for all of them.  Set by
    #: a full-lane tail (`LeadLoop.full_lane`): the arithmetic runs on
    #: `block` lanes and only a memory access is held to `valid`.
    self._valid = valid
    #: Lanes, from the base, that hold no data: the head of a window that
    #: starts inside a block and is read a block at a time -- the matrix
    #: paths' lead-indexed operand, whose contraction starts `kx` elements
    #: in.  A memory access is held off them as it is held to `valid`
    #: (`Symbol._valid_access`).  The element before a window is not the
    #: operand's, and before a buffer's first element there may be nothing:
    #: `s[-1]` in shared memory stops the kernel on an A100.
    self._first = first
    self._block = block
    self._stride = stride
    self._value = value
    #: A slicing shift, in *elements*.
    #:
    #: Carried here rather than by a `VarOffset` around the index -- 649 of
    #: the 661 slicing offsets in the corpus fall on a `LeadIndex` -- and a
    #: wrapper is the wrong place for it, not only because it is nearly always
    #: this one case.  The offset's unit depends on which view of the index
    #: you take: `write`/`build` answer in elements,
    #: `write_nonlead`/`build_nonlead` answer in *slots*, and converting
    #: between them needs `block` and `width`, which only this class has.  A
    #: wrapper adding an element count to a slot index gets `2 + 32` where the
    #: answer is `4`.
    #:
    #: `unwrap_lead` hands the raw element shift to its caller, which is what
    #: the register paths convert.  Moving that conversion in here is
    #: the next step and the one that makes an ESIMD base offset expressible:
    #: a shift that is not a whole number of slots moves data between lanes,
    #: which is a shuffle in SPMD and simply a different vector base when the
    #: work-item holds the wave.
    self._offset = offset
    #: How many *adjacent* elements this lane holds at this index.  With
    #: `width > 1` the map above scales uniformly:
    #:
    #:     idx = width * (((tid / stride) % block) + nonlead * block) + c
    #:
    #: with `c` in `[0, width)` naming a component *inside the value* rather
    #: than a position in the address -- the whole vector is one access.
    #:
    #: This is what turns the per-lane element set from strided into
    #: adjacent.  At `width == 1` a lane holds `lane, lane + block,
    #: lane + 2*block, ...`, which are `block` apart and cannot be one wide
    #: access however the base is aligned; at `width == 2` it holds
    #: `2*lane, 2*lane+1` and then the pair `2*block` further on.  Cyclic
    #: becomes blocked-by-`width`, and that is all the width changes --
    #: `layout()` is the same, because *which lane holds what share* is
    #: `LaneAxis(block, stride)` either way; the width lives on the value's
    #: `ScalarType.length`, where `LaneAxis` says packing belongs.
    self._width = width
    if width < 1:
      raise InternalError(f'lead width must be >= 1, got {width}')

  def layout(self) -> RegisterLayout:
    """The one-axis register layout this index addresses.

    Deliberately drops `nonlead` and `value`: those say *which* element, not
    *how the dimension is distributed*.
    """
    return _one_axis(self._block, self._stride)

  def same_layout(self, other) -> bool:
    """Do the two indices address the same distribution?

    An index that is not a `LeadIndex` is not distributed at all, so it only
    matches a degenerate (`block == 1`) lead index.
    """
    if isinstance(other, LeadIndex):
      return self.layout() == other.layout()
    return self._block == 1

  @property
  def width(self) -> int:
    return self._width

  @property
  def valid(self):
    return self._valid

  @property
  def present(self):
    return self._present

  @property
  def unstored(self) -> bool:
    return self._unstored

  @property
  def pad(self) -> bool:
    return self._pad

  @property
  def first(self) -> int:
    return self._first

  def _key(self):
    return (self._nonlead, self._block, self._stride, self._value,
            self._width, self._offset, self._valid, self._pad, self._first,
            None if self._vaddr is None else getattr(self._vaddr, 'id',
                                                     self._vaddr),
            None if self._present is None else getattr(self._present, 'id',
                                                       self._present))

  def __eq__(self, other):
    # Structural, including `nonlead`: this is value equality of the *index*,
    # which is a stronger statement than `same_layout`.
    return isinstance(other, LeadIndex) and self._key() == other._key()

  def __ne__(self, other):
    return not self.__eq__(other)

  def __hash__(self):
    return hash(self._key())

  def __repr__(self):
    tail = '' if self._value is None else f', value={self._value!r}'
    wide = '' if self._width == 1 else f', width={self._width}'
    off = '' if self._offset == 0 else f', offset={self._offset}'
    ok = '' if self._valid is None else f', valid={self._valid}'
    ok += ', pad' if self._pad else ''
    ok += f', first={self._first}' if self._first else ''
    ok += f', vaddr={self._vaddr!r}' if self._vaddr is not None else ''
    ok += ', present' if self._present is not None else ''
    ok += ', unstored' if self._unstored else ''
    return (f'LeadIndex({self._nonlead!r}, block={self._block}, '
            f'stride={self._stride}{tail}{wide}{off}{ok})')

  def is_thread_dependent(self):
    return True

  def write_nonlead(self):
    return f'{self._nonlead}'

  def write(self, context: Context):
    if self._block > 1:
      inner = (f'(({context.target.lexic.thread_idx_x} / '
               f'{self._stride}) % {self._block}) + '
               f'{self._nonlead} * {self._block}')
      out = inner if self._width == 1 else f'({inner}) * {self._width}'
    elif self._block == 1:
      out = (f'{self._nonlead}' if self._width == 1
             else f'{self._nonlead} * {self._width}')
    else:
      return None
    if self._vaddr is not None:
      # Spelled as text the address would be a variable name, and this
      # returns a string nobody can bind one in.  `build` has the writer and
      # is the path a packed read takes.
      return None
    # Elements, so the shift goes on as it stands.  The slot view below
    # deliberately does not apply it: there it would need dividing, and the
    # register paths do that themselves off `unwrap_lead`.
    return out if self._offset == 0 else f'({out} + {self._offset})'

  def offset(self):
    return self._offset

  def with_offset(self, offset):
    return LeadIndex(self._nonlead, self._block, self._stride, self._value,
                     self._width, offset, self._valid, self._pad, self._first,
                     self._vaddr, self._present, self._unstored)

  def nonlead(self):
    return self._nonlead

  def lead(self):
    return self._nonlead * self._block * self._width

  def build_nonlead(self, writer, context: Context):
    """The slot, in the units the *register* address is counted in.

    Floats, not vectors.  A register-resident lead dimension addresses
    `r[slot]` directly -- the lane term is implicit in "each lane has its own
    array" -- so at width `w` one slot covers `w` consecutive floats and the
    next one starts `w` further on.  Returning the bare slot number would put
    slot 1 at float 1, overlapping the second half of slot 0.

    The difference is invisible wherever a lane has at most one slot, which
    is every operator in the corpus once the lane count is chosen for the
    width: `slot` and `slot * w` are both 0.  It shows at the first operator
    whose lead dimension is longer than `threads * w` -- 120 over 32 lanes is
    the first, and it is an ordinary order-5 shape.
    """
    if self._vaddr is not None:
      raise InternalError(
          'a computed address has no slot view: dividing it by the block is '
          'what only a constant allows, and a register array is addressed in '
          'slots')
    nl = self._nonlead if self._value is None else self._value
    if self._width == 1:
      return nl
    if isinstance(nl, (int, np.integer)):
      return int(nl) * self._width
    return writer.op('mul', INDEX, nl, self._width, hint='vslot')

  def elements(self):
    """The elements the lanes are at, as `(first, past the last)`, or None
    where a loop runs over the slots and the number is only known in it.

    Slot and shift together.  A slice of an operand starts where its shift
    says, and a tail block that was made a shorter vector is slot 0 shifted
    to where it starts (`LeadLoop._narrow`): the slot by itself names other
    rows than the lanes read.
    """
    if (self._vaddr is not None or self._value is not None
            or not isinstance(self._nonlead, (int, np.integer))):
      return None
    wide = self._block * self._width
    first = int(self._nonlead) * wide + self._offset
    return first, first + wide

  def build(self, writer, context: Context):
    """The element an access at this index starts at.

    Not the row a lane is at, which is `row`: the two are one number under
    SPMD only.
    """
    if self._vaddr is not None:
      # Already the element, lane and all; only the slicing offset is left.
      return self._shift(writer, self._vaddr)
    # The lane's share of this dimension, asked of the builder rather than
    # spelled out here.  Written inline, `(tid/stride) % block` would be the
    # SPMD answer written down as though it were the only one there is.  It
    # is not: an explicitly vectorized lowering holds the whole dimension in
    # one register and contributes nothing to the address, and the
    # difference belongs where the model is known.
    return self._element(writer, 'lane_offset')

  def row(self, writer, context: Context):
    """The element of the dimension each lane is at, to compare with.

    Under SPMD the number `build` gives.  Under an explicit vector the lanes
    are one work-item's register, `build` gives the first lane's element, and
    a comparison with it answers for every lane what holds for the first.
    This is a vector there, one element a lane, and a comparison with it a
    mask.
    """
    if self._vaddr is not None:
      raise InternalError(
          'a computed address says where a lane\'s element is stored, not '
          'which element it is')
    return self._element(writer, 'lane_index')

  def _element(self, writer, lanes: str):
    """The slot's elements with the lanes' part of it, `lanes` being the
    builder's method that answers for that part."""
    # The *raw* slot, not `build_nonlead`'s.  The two are different views of
    # the same number and scaling is what separates them: `build_nonlead`
    # answers in register floats, where a slot spans `width` of them, while
    # this answers in elements and applies the width once to the whole
    # address below.  Taking the scaled one here would apply it twice --
    # `(lane + slot*width*block) * width` instead of `(lane + slot*block) *
    # width`.
    #
    # Invisible at one slot per lane, which is every arrangement the width
    # alone produces, because `slot` is 0 and both readings agree.  It
    # appears the moment a lane holds two, which is exactly what register
    # blocking does -- the destination would be written at eight of sixteen
    # rows per column and one column too far.
    nl = self._nonlead if self._value is None else self._value
    if self._block > 1:
      lane = getattr(writer, lanes)(self._block, self._stride, hint='lane')
      addr = writer.op('add', INDEX, lane,
                       writer.op('mul', INDEX, nl, self._block, hint='lead'),
                       hint='lead')
      # The scaling is on the *whole* index, not on the lane term alone: a
      # lane's share starts `width` elements after its neighbor's, and the
      # next slot starts `width * block` after this one.  Scaling only the
      # lane would interleave the slots into each other's lanes.
      if self._width > 1:
        addr = writer.op('mul', INDEX, addr, self._width, hint='vlead')
      return self._shift(writer, addr)
    if self._width > 1:
      return self._shift(writer, writer.op('mul', INDEX, nl, self._width,
                                           hint='vlead'))
    return self._shift(writer, nl)

  def _shift(self, writer, addr):
    """Apply the slicing offset to the *element* view.

    Only here.  `build_nonlead` answers in slots, where the same number would
    have to be divided by `block * width` first -- and the register callers do
    that themselves off `unwrap_lead`, because only they know whether a
    remainder is a shuffle they cannot express.
    """
    if self._offset == 0:
      return addr
    return writer.op('add', INDEX, addr, self._offset, hint='off')

class VarOffset:
  """A plain index plus a constant.

  Never a `LeadIndex` -- that combination lives in `LeadIndex._offset`, and
  the reason is a unit mismatch this class cannot resolve: the offset counts
  elements, `write_nonlead` answers in slots, and converting between the two
  needs `block` and `width`, which are the lead index's and not the wrapper's.
  Around a lead index, `write_nonlead` would return `2 + 32` where the answer
  is `4`.  The assertion keeps that from happening, and `add_offset` folds
  instead of wrapping.
  """

  def __init__(self, variable, offset):
    if isinstance(variable, LeadIndex):
      raise InternalError(
          'a lead index carries its own offset; wrapping one in a VarOffset '
          'puts an element count where a slot index is expected. Use '
          'add_offset(), which folds.')
    self.variable = variable
    self.offset = offset

  def is_thread_dependent(self):
    return self.variable.is_thread_dependent()

  def write_nonlead(self):
    # No unit conversion needed: the wrapped index is never distributed, so
    # its slot view and its element view are the same number.
    return f'({self.variable.write_nonlead()} + {self.offset})'

  def write(self, context: Context):
    return f'({self.variable.write(context)} + {self.offset})'

  def build(self, writer, context: Context):
    return writer.op('add', INDEX, self.variable.build(writer, context),
                     self.offset, hint='off')

  def build_nonlead(self, writer, context: Context):
    return writer.op('add', INDEX,
                     self.variable.build_nonlead(writer, context),
                     self.offset, hint='off')

def add_offset(x, offset):
  if offset == 0:
    return x
  elif isinstance(x, (float, int, np.int64)):
    return x + offset
  elif isinstance(x, Immediate):
    return Immediate(x._value + offset, x._type)
  elif isinstance(x, VecIndex):
    # Folded in as well, and for the opposite reason to `LeadIndex`: the
    # shift is already in element units here, so it goes straight through --
    # but wrapping would hide the `VecIndex` from `vec_width_of` and the
    # access would quietly load one element where it meant to load `width`.
    return VecIndex(add_offset(x.value, offset), x.width)
  elif isinstance(x, LeadIndex):
    # Folded in, not wrapped.  See `LeadIndex._offset`: a wrapper cannot
    # convert the shift between the element view and the slot view, because
    # the conversion needs `block` and `width`.
    return x.with_offset(x.offset() + offset)
  elif isinstance(x, VarOffset):
    return VarOffset(x.variable, x.offset + offset)
  else:
    return VarOffset(x, offset)

def index_key(x):
  """What the accesses of a nest go by in a value `x` of one of its loops, to
  know the same one again (`pir.repeats`), or None where that is not known.

  A number of the generator's own and the same number as an `Immediate` are
  two: the first names one element of a distributed dimension
  (`LeadLoop._peel`), and is read from the lane that holds it.
  """
  if isinstance(x, Immediate):
    return x._value
  if isinstance(x, LeadIndex):
    return x._key() + (x._unstored,)
  if isinstance(x, (int, np.integer)):
    return (int(x),)
  if isinstance(x, Variable):
    return 'loop', x._name, x._value
  return None

def layout_of(index, num_threads=None):
  """The register layout a loaded value ends up with, from its index list.

  A load is where a distribution enters the IR: the index expression already
  says which lane holds what, and `LeadIndex.layout()` returns it.
  Everything downstream is either derived from one of these or produced by an
  explicit relayout, so a load that stays untracked leaves its whole consumer
  chain untracked.

  Several distributed dimensions give a multi-axis layout, in dimension
  order -- a fused operator can put four lanes on each entry of dimension 0
  and run dimension 1 alongside, so lane `l` holds `(l % 4, l // 4)`.  That is
  `LaneAxis(4, 1)` beside `LaneAxis(16, 4)`, and the two together are a
  bijection: `holders` returns one lane.

  The result is only handed out when the axes `tiles()` the wave.  Axes that
  do not tile describe something this function has not established -- partial
  replication, an unusual nesting order -- and `None`, meaning *unknown*, is
  the safe answer: it only ever stops a pass from acting, whereas a guess can
  make it act wrongly.
  """
  leads = [unwrap_lead(i) for i in index]
  leads = [x[0] for x in leads if x is not None]
  if not leads:
    # Thread-independent: every lane computes the same address, so every lane
    # loads the same element.  That is *replicated*, which is a layout ---
    # `None` would say *unknown*, the strictly weaker claim, on every load of
    # a scalar or a broadcast operand.  The distinction is invisible to the
    # SPMD emitter (both spell the value `float x`) and load-bearing for an
    # explicitly vectorized one, where replicated is `T` and unknown is a
    # value that cannot be given a type at all.
    return SCALAR_LAYOUT
  if len(leads) == 1:
    return leads[0].layout()
  if num_threads is None:
    return None
  layout = RegisterLayout(tuple(l.layout().axis(0) for l in leads))
  return layout if layout.tiles(num_threads) else None


class VecIndex:
  """A plain index that additionally reads `width` consecutive elements.

  `LeadIndex` carries a width too, but the two are not the same thing and
  cannot be merged.  A lead index names a *distributed* axis, so its width
  scales the whole address -- lane `l` starts `width` elements after lane
  `l-1`.  This one names an ordinary axis, usually the reduction, where the
  index already *is* the element offset and the vector simply continues from
  it; scaling would skip `width - 1` elements out of every `width`.

  Only ever valid on an operand's contiguous axis.  `B[k,n] .. B[k+V-1,n]`
  are adjacent because `k` is `B`'s leading dimension; the same index on `A`,
  whose contiguous axis is `m`, names values `ldA` apart and no load fetches
  them together.
  """

  def __init__(self, value, width: int):
    if width < 1:
      raise InternalError(f'vector width must be >= 1, got {width}')
    self._value = value
    self._width = width

  @property
  def width(self) -> int:
    return self._width

  @property
  def value(self):
    return self._value

  def __eq__(self, other):
    return (isinstance(other, VecIndex) and self._value == other._value
            and self._width == other._width)

  def __hash__(self):
    return hash((VecIndex, self._value, self._width))

  def __repr__(self):
    return f'VecIndex({self._value!r}, width={self._width})'

  def is_thread_dependent(self):
    return getattr(self._value, 'is_thread_dependent', lambda: False)()

  def build(self, writer, context: Context):
    # No scaling: see the class docstring.
    v = self._value
    return v.build(writer, context) if hasattr(v, 'build') else v

  def build_nonlead(self, writer, context: Context):
    return self.build(writer, context)

  def write(self, context: Context):
    v = self._value
    return v.write(context) if hasattr(v, 'write') else str(v)


def vec_width_of(index) -> int:
  """The width a non-distributed axis of this access carries."""
  for idx in index:
    inner = idx
    while hasattr(inner, 'inner'):
      inner = inner.inner
    if isinstance(inner, VecIndex):
      return inner.width
  return 1


def _cuts_kept_lanes(head, tail, first, valid, block) -> bool:
  """Does a packed column's run, lanes `[head, tail)` of a slot, leave out a
  lane the read's own window keeps -- `[first, valid)`, all `block` where
  neither is set?

  Then the predicate the run adds holds the access off a row the window
  computes, and the zero that lane reads is the operand's number
  (`LeadIndex.unstored`).  Off a lane the window does not keep, it is the
  zero the window's own predicate gives, which counts past a tail and is
  padding before a head (`Symbol._valid_access`).
  """
  kept_from = first or 0
  kept_to = block if valid is None else valid
  return kept_from < kept_to and (head > kept_from or tail < kept_to)


def lead_width_of(index) -> int:
  """The per-lane width the lead index of this access carries.

  One number for the whole access: the lead dimension is the only one that
  is distributed, so at most one index in the list can be wide, and an access
  whose lead index is a plain integer -- a broadcast, a sliced constant -- is
  scalar however wide its neighbors are.
  """
  for idx in index:
    lead = unwrap_lead(idx)
    if lead is not None:
      return lead[0].width
  return 1


def unwrap_lead(index):
  """Peel `VarOffset` wrappers and report the accumulated shift.

  Returns `(lead_index, shift)` when a `LeadIndex` sits underneath, else
  `None`: the lead index unshifted, and the shift in elements.  On a lead
  index the shift is the index's own -- `add_offset` folds a slicing offset
  into a `LeadIndex` rather than wrapping it, since `VarOffset` refuses one.
  A global or shared-memory symbol needs none of this: its address is built
  from the full index expression, where the shift is just another constant in
  the sum.

  Registers distribute the lead dimension across lanes --- element `s` lives
  in lane `s % T`, slot `s // T`.  A shift of `q*T` moves whole blocks and so
  is a change of slot with the lane untouched; a remainder would move data
  between lanes, which is a shuffle and not something an address can express.
  Hence the shift has to be split off here and divided by `T` before it is
  applied to the block index, and only multiples of `T` are representable.
  """
  shift = 0
  while isinstance(index, VarOffset):
    shift += index.offset
    index = index.variable
  if isinstance(index, LeadIndex):
    # `(index, shift in elements)`, the shift usually coming off the index
    # itself rather than off a wrapper.  The index handed back is the one
    # *without* it applied, because the register callers convert the shift to
    # slots and would otherwise count it twice.
    own = index.offset()
    return index.with_offset(0) if own else index, shift + own
  return None


def _spreads(index) -> bool:
  """Whether `index` spreads its dimension over the lanes: a lead index with
  more than one distinct element per run of lanes, shifted or not."""
  lead = unwrap_lead(index)
  return lead is not None and lead[0].layout().is_distributed

class LeadLoop:
  """Loop over a thread-distributed dimension, with guards for the ragged ends.

  `neutral`, when given, is the value a masked-out lane may contribute instead
  of being guarded --- so that if-conversion can drop the guard rather than
  merely predicate what is inside it.  It is a property of the whole
  consumer chain, not of a single operator: for `sum(prod(...))` it is 0,
  because 0 absorbs the product *and* is the sum's neutral.  Where no such
  value exists (a `max` of products, say), it stays None and the guard has to
  survive.
  """

  def __init__(self, name, start, end, threads, stride, unroll=False,
               neutral=None, width=1, full_lane=False, pad=False,
               straddle=False, exact_head=False):
    self.start = start
    #: At a width above one, `full_lane` also covers the lane whose vector
    #: straddles the end (`Options.lead_straddle`): the caller checked that its
    #: extra components may be computed.  Without it a full-lane tail stays
    #: width one, as it always was.
    self.straddle = straddle
    #: The loop's accesses are writes to memory, which a head lane straddling
    #: `start` must not make for the components before it: they would land
    #: before the window -- before the buffer, where it starts there.  Such a
    #: head is peeled, its components written one each by the lane that owns
    #: them, and the vectors start at the next whole one.
    self.exact_head = exact_head
    #: The lanes past the end are the destination's padding and may be
    #: written whole (`StoreRegToGlb._pad_writable`), not only computed on.
    self.pad = pad
    #: The ragged end computes on every lane instead of fewer (see
    #: `Options.full_lane_tails`).  The caller's to grant: only it knows
    #: whether the lanes past the end are padding or another slice's rows.
    self.full_lane = full_lane
    self.end = end
    self.unroll = unroll
    self.threads = threads
    self.var = name
    self.stride = stride
    self.neutral = neutral
    #: Elements each lane holds adjacently at one slot -- see `LeadIndex`.
    #: One slot then covers `threads * width` elements instead of `threads`.
    self.width = width

  def _lead(self, context: Context, writer):
    """Which element of the distributed dimension this lane is at.

    This is where the first thread-dependent value enters the IR: it is the
    one non-uniform source, so everything derived from it is marked
    non-uniform and the barrier-in-divergent-region check becomes live.

    Written out here, `(tid / stride) % threads` would be the SPMD answer,
    and it is only *an* answer: the explicitly vectorized lowering holds every
    element of the dimension in one register and returns all `threads`
    indices at once, which makes the guard below a mask instead of a branch.
    Asking the builder is what lets the two differ without this function
    knowing which one it is talking to.
    """
    return writer.lane_index(self.threads, self.stride, hint='lead')

  #: Execution sizes the hardware encodes, largest first.
  #:
  #: `Exec_size` is a three-bit field: 1, 2, 4, 8, 16, 32 and nothing else
  #: (`documentation/visa/instructions/MOV.md`).  An operation on a vector of
  #: any other length is issued as several -- a 24-wide one as 16 + 8 -- while
  #: the same 24 channels of a 32-wide instruction are one issue with the
  #: other eight masked off, the mask being bits [7..4] of the same field and
  #: therefore free.
  EXEC_SIZES = (32, 16, 8, 4, 2, 1)

  @classmethod
  def issues(cls, width: int) -> int:
    """How many instructions an operation on `width` elements is issued as."""
    count, left = 0, width
    for size in cls.EXEC_SIZES:
      while left >= size:
        count += 1
        left -= size
    return count

  def _narrow_possible(self, writer) -> bool:
    """Whether this lowering can replace a guard with a narrower vector."""
    return bool(getattr(writer, '_explicit_simd', lambda: False)())

  def _narrow(self, writer, slot, lo, hi, elem_lo, elem_hi):
    """A guarded block as a shorter vector, or None to keep the guard.

    A guard on the lead axis is a *ragged edge*: the dimension is 12 elements
    wide, the wave is 16, and lanes 12..15 are masked off.  In SPMD that mask
    is unavoidable -- the wave is 16 threads whatever the operand looks like.
    Explicitly vectorized, the vector width is a compile-time choice, so the
    honest answer is a 12-wide vector and no mask at all.

    `lo`/`hi` are lane bounds and `elem_lo`/`elem_hi` the element range the
    block actually covers.  Both are passed rather than re-derived: the three
    call sites (a single-slot block, a wave-unaligned head, a ragged tail)
    each intersect the range differently, and one derivation here would get
    two of the three wrong.

    Returns `(extent in lanes, base offset in elements)`.  The slot goes into
    the offset, so the index is always slot zero -- `nonlead * block` stops
    being the right base as soon as `block` is the narrowed extent rather than
    the slot stride, and folding the slot in removes that trap instead of
    documenting it.
    """
    if not self._narrow_possible(writer):
      return None
    if hi is None:
      hi = self.threads
    base = lo or 0
    if hi <= base or (hi - base) >= self.threads and slot == 0 and base == 0:
      return None
    if (hi - base) * self.width != elem_hi - elem_lo:
      # The lane bounds are *ceilings* (see `_lane_hi`): at a ragged end one
      # lane holds a vector half inside the box, and the guard is what stops
      # its extra component from being stored.  Narrowing removes the guard,
      # so it may only be done where there is no such lane -- where the vector
      # extent covers the range exactly.
      #
      # Never true on the current corpus, because narrowing only meets
      # `width == 1` today.  It is a precondition and not an observation: the
      # width policy is free to offer a width that does not divide, and then
      # the two features would silently agree to store past the box.
      return None
    # Neither bound is a mask.  A lower one is a vector that *starts* later,
    # an upper one is a vector that stops earlier, and a later slot is a
    # vector that starts a whole slot run in.  All three are a base offset in
    # elements, which `LeadIndex` carries -- and which `split_lead_shift` can
    # put into a register address, since the leftover lanes have a run to sit
    # in.
    return hi - base, elem_lo

  def _full(self, lo) -> bool:
    """Is this a tail the caller let compute on every lane?

    At a lead width above one only where the caller checked that the
    straddling lane may compute its whole vector (`Options.lead_straddle`):
    then `valid` counts that lane in and nothing is peeled (`_full_hi`)."""
    return self.full_lane and not lo and (self.width == 1 or self.straddle)

  def _full_hi(self, tail):
    """The lanes a full-lane tail holds data in: every lane whose vector
    reaches into the window, the straddling one included."""
    return -(-tail // self.width)

  def _full_head(self, lo) -> bool:
    """The same for a head: every lane computes, and `LeadIndex.first` keeps
    the memory accesses off the lanes before the window, the way `valid`
    keeps them off the lanes past its end.

    A head is the more expensive of the two to narrow.  A ragged tail loses
    the lanes it does not use; a head loses those *and* leaves the rest based
    at an element the vector cannot address -- 31 of 32 lanes, reading from
    element 1 -- so the block arrives through a shuffle instead of a load.
    Narrowed, `elastic-o6s:volume` under the explicit vector spends 114 of
    them, and they make up its register moves: 7479 of 23964 instructions,
    against 1814 of 9169 with the head run whole."""
    return self.full_lane and lo is not None and self.width == 1

  def _widened(self, narrowed, lo):
    """`(extent, base, valid)` for a narrowed block -- or, on a full-lane
    tail, the whole wave with `valid` the lanes that hold data.  24 channels
    of a 32-wide instruction are one issue; a 24-wide vector is two."""
    extent, base = narrowed
    if self._full(lo):
      return self.threads, base, extent
    return extent, base, None

  def _lane_lo(self, offset):
    """The first lane whose vector reaches element `offset`.

    Floor, so the lane whose vector *straddles* the bound is included and
    computes one component from outside the box.  See `_lane_hi` for why that
    is the right direction.
    """
    return offset // self.width

  def _peel(self, inner, first, offset):
    """Emit the leftover components as plain element indices.

    `first` is the element the last whole vector ended at.  Each leftover is
    handed to `inner` as an integer, which is a *fixed* element of a
    distributed dimension -- `Symbol.load` broadcasts it from the lane that
    owns it and `Symbol.store` guards the write to that lane, both of which
    serve sliced constants as well.  So the tail is scalar FMAs on that
    machinery rather than a component mask on a new one, and there are at
    most `width - 1` of them per lead loop.
    """
    for c in range(self._peeled(offset)):
      inner([first + c])

  def _peeled(self, offset):
    """The `offset % width` components that no whole vector covers.

    Returned as *element* indices, so the caller can hand them to `inner` as
    plain integers: a fixed element of a distributed dimension is exactly
    what `Symbol.load`'s broadcast path and `Symbol.store`'s
    one-lane-owns-it guard already handle, and reusing them costs at most
    `width - 1` scalar operations at the end of a lead loop.

    Peeling rather than over-computing.  Letting the straddling lane carry a
    component from outside the box would rely on nothing reading it back --
    true for the destination, whose own guard is at element granularity, and
    true only by accident for the *source*, whose read leaves the operand
    window whenever the window is sized for the exact extent.  A scalar tail
    has neither problem and costs one FMA.
    """
    return offset % self.width

  def _lane_hi(self, offset):
    """One past the last lane whose vector lies wholly below element `offset`.

    Floor, not ceiling: the straddling lane is excluded here and its valid
    components come back as `_peeled`.

    That is deliberate, and it rests on two conditions the width policy
    checks rather than this loop:

    * the extra component is never *stored*.  It lands in an accumulator
      slot that the destination's own guard -- which is at element
      granularity -- does not write.  What it holds is arithmetic on data
      from outside the box, and that is only contained because nothing reads
      it back.
    * the operand window covers the rounded-up extent, so the read that
      produces it stays inside the tile.  Reading `ceil(extent / (threads *
      width)) * threads * width` elements from a window sized for `extent`
      would leave the buffer, which is a correctness problem rather than a
      wasted lane.

    """
    return offset // self.width

  def _guard(self, writer, lead, lo, hi):
    """`lead >= lo && lead < hi`, with either bound optional."""
    cond = None
    if lo is not None:
      cond = writer.op('ge', BOOL, lead, lo, hint='g')
    if hi is not None:
      upper = writer.op('lt', BOOL, lead, hi, hint='g')
      cond = upper if cond is None else writer.op('and', BOOL, cond, upper,
                                                  hint='g')
    # How many of the lanes run what is inside, for the emitter's flop
    # count: a guarded tail does its arithmetic on the lanes the bounds
    # admit, and a counter that charged the whole wave for it would report
    # arithmetic no thread performs.  Stated here because this is where the
    # bounds are numbers; by the time the condition is an SSA value, what it
    # means is gone.
    attrs = (('lanes_active', ((hi if hi is not None else self.threads)
                               - (lo or 0), self.threads)),)
    if self.neutral is not None:
      attrs += (('neutral', self.neutral),)
    return writer.if_(cond, attrs=attrs)

  def write(self, context: Context, writer: Writer, inner):
    if self.exact_head and self.width > 1 and self.start % self.width:
      head = min(self.end, -(-self.start // self.width) * self.width)
      for element in range(self.start, head):
        inner([element])
      if head >= self.end:
        return
      start, self.start = self.start, head
      try:
        self._write(context, writer, inner)
      finally:
        self.start = start
      return
    self._write(context, writer, inner)

  def _write(self, context: Context, writer: Writer, inner):
    # A slot is `threads * width` elements wide, so every division that turns
    # an element range into a slot range takes the product.
    span = self.threads * self.width
    actualstart = self.start // span
    realstart = (self.start + span - 1) // span
    realend = (self.end) // span
    actualend = (self.end + span - 1) // span

    # Eager in SPMD, on demand where a guard may be narrowed away.
    #
    # Every branch below uses the lane index in SPMD, so building it up front
    # costs nothing and keeps the value numbering stable -- deferring it would
    # renumber 83 snapshot files for no change in meaning.
    # Under narrowing it can go unused, and then it must not be built: a
    # `rawexpr` is opaque text, so `dce` cannot know it is free of effects and
    # leaves a `simd<int, 16>` in the output that nothing reads.
    _lead_cache = ([] if self._narrow_possible(writer)
                   else [self._lead(context, writer)])

    def lead():
      if not _lead_cache:
        _lead_cache.append(self._lead(context, writer))
      return _lead_cache[0]
    tail = self.end - realend * span

    if actualstart >= actualend:
      pass
    if actualstart == realend:
      startIdx = self.start - actualstart * span
      lo = self._lane_lo(startIdx) if startIdx > 0 else None
      hi = self._lane_hi(tail)
      # one slot, and the range is the loop's own
      if self._full_head(lo):
        # both ends at once: `first` holds the accesses off the lanes before
        # the window, `valid` off the ones past it.
        inner([LeadIndex(actualstart, self.threads, self.stride,
                         width=self.width, first=lo,
                         valid=hi if hi > 0 else None, pad=self.pad)])
        narrowed = None
      else:
        narrowed = self._narrow(writer, actualstart, lo, hi,
                                self.start, self.end)
      if self._full_head(lo):
        pass                      # oben erledigt
      elif narrowed is not None:
        extent, base, valid = self._widened(narrowed, lo)
        inner([LeadIndex(0, extent, self.stride, width=self.width,
                         offset=base, valid=valid,
                         pad=self.pad and valid is not None)])
      elif self._full(lo) and self._full_hi(tail) > 0:
        # SPMD: no guard around the block.  Its memory accesses hold
        # themselves to `valid` (`Symbol._valid_access`), and a straddling
        # lane computes its whole vector, so nothing is left to peel.
        inner([LeadIndex(actualstart, self.threads, self.stride,
                         width=self.width, valid=self._full_hi(tail),
                         pad=self.pad)])
        hi = None
      elif hi > 0 or lo is not None:
        index = LeadIndex(actualstart, self.threads, self.stride,
                          width=self.width)
        with self._guard(writer, lead(), lo, hi):
          inner([index])
      if hi is not None:
        self._peel(inner, actualstart * span + hi * self.width, tail)
    else:
      if self.start % span != 0:
        # the guard compares against a *lane*, so the bound has to be the
        # in-block remainder.  Without the `* self.threads` it would be right
        # only while actualstart == 0, i.e. start < threads; for start=37,
        # threads=32 it would read `lead >= 36` and drop the head block.
        lo = self._lane_lo(self.start - actualstart * span)
        # The head block of a wave-unaligned range, and the same shape as the
        # ragged tail seen from the other end: a vector that starts later
        # rather than one that stops earlier.  `DataView.split_lead_shift`
        # is what makes it addressable -- the leftover lanes are a
        # displacement inside the slot run, which exists only when the run is
        # longer than one entry.
        if self._full_head(lo):
          inner([LeadIndex(actualstart, self.threads, self.stride,
                           width=self.width, first=lo)])
        else:
          narrowed = self._narrow(writer, actualstart, lo, None,
                                  self.start, (actualstart + 1) * span)
          if narrowed is not None:
            extent, base, valid = self._widened(narrowed, lo)
            inner([LeadIndex(0, extent, self.stride,
                             width=self.width, offset=base, valid=valid,
                             pad=self.pad and valid is not None)])
          else:
            index = LeadIndex(actualstart, self.threads, self.stride,
                              width=self.width)
            with self._guard(writer, lead(), lo, None):
              inner([index])
      if self.unroll:
        for value in range(realstart, realend):
          inner([LeadIndex(value, self.threads, self.stride,
                           width=self.width)])
      elif realstart < realend:
        loop = writer.for_(realstart, realend, 1, unroll=True, hint=self.var)
        with loop:
          inner([LeadIndex(str(loop.induction), self.threads, self.stride,
                           loop.induction, width=self.width)])
      if self.end % span != 0:
        hi = self._lane_hi(tail)
        if self.width > 1 and self._full(None):
          # A straddling lane computes its whole vector: `valid` counts it in,
          # and no component is left to peel.
          inner([LeadIndex(actualend - 1, self.threads, self.stride,
                           width=self.width, valid=self._full_hi(tail),
                           pad=self.pad)])
        else:
          if hi > 0:
            # the tail block starts at its slot boundary and stops at `end`
            narrowed = self._narrow(writer, actualend - 1, None, hi,
                                    (actualend - 1) * span, self.end)
            if narrowed is not None:
              extent, base, valid = self._widened(narrowed, None)
              inner([LeadIndex(0, extent, self.stride, width=self.width,
                               offset=base, valid=valid,
                           pad=self.pad and valid is not None)])
            elif self._full(None):
              inner([LeadIndex(actualend - 1, self.threads, self.stride,
                               width=self.width, valid=hi,
                           pad=self.pad)])
            else:
              index = LeadIndex(actualend - 1, self.threads, self.stride,
                                width=self.width)
              with self._guard(writer, lead(), None, hi):
                inner([index])
          self._peel(inner, realend * span + hi * self.width, tail)

class Loop:
  def __init__(self, name, start, end, step=1, unroll=False, pragma=True):
    self.start = start
    self.end = end
    self.step = step
    self.unroll = unroll
    self.var = name
    #: For a real loop (`unroll=False`): the pragma it carries -- `True` for
    #: the bare `#pragma unroll`, or a count.  A rolled reduction wants a
    #: count, since the bare pragma lets the compiler unroll a loop with a
    #: known trip count all the way back.
    self.pragma = pragma

  def write(self, context: Context, writer: Writer, inner):
    if self.unroll:
      for value in range(self.start, self.end, self.step):
        inner([Immediate(value, Datatype.I32)])
    elif self.start < self.end:
      # a real `for` region instead of a text block.
      # The body stays raw for now -- `inner` interpolates the induction
      # variable into strings -- but the loop itself is a node the passes can
      # reason about, and every loader and store that goes through
      # `write_loops` gets it.
      loop = writer.for_(self.start, self.end, self.step,
                         unroll=self.pragma, hint=self.var)
      with loop:
        inner([Variable(str(loop.induction), Datatype.I32, loop.induction)])


def _explicit_simd_writer(writer) -> bool:
  """Whether this body is lowered as an explicit vector."""
  return bool(getattr(writer, '_explicit_simd', lambda: False)())


def write_loops(context: Context, writer: Writer, loops: List[Loop], inner):
  def write_loops_inner(context: Context, writer: Writer, loops: List[Loop], inner, varlist):
    if len(loops) == 0:
      inner(varlist)
    else:
      inner_next = lambda v: write_loops_inner(context, writer, loops[1:], inner, varlist + v)
      loops[0].write(context, writer, inner_next)
  write_loops_inner(context, writer, loops, inner, [])

def _operands(variable, addrs):
  # the stored value first: it is what `{0}` refers to
  out = [variable] if not isinstance(variable, (str, int, float, type(None))) else []
  return tuple(out + [a for a in addrs if not isinstance(a, (int, str))])


class Symbol:
  def __init__(self,
               name: str,
               stype: SymbolType,
               obj):
    self.name = name
    self.stype = stype
    self.obj = obj
    self.data_view: Union[DataView, None] = None
    self.datatype: Union[Datatype, None] = None
    self.num_threads = None
    #: Which axis of this symbol is spread across the lanes.
    #:
    #: Read by `load` and `store` for `Register` and `Scratch` symbols, and by
    #: `GlbToShrLoader` when it writes a register image; for the other symbol
    #: types nothing consults it, since the lane axis of a global or shared
    #: tensor is whatever the reading instruction chooses to distribute.
    #:
    #: The default is a guess, and every site that creates a register image
    #: overrides it -- `multilinear_builder` for both the staged operands and
    #: the destination accumulator.  The compute instructions read it from
    #: here rather than keeping their own copy.
    #:
    #: None for a tensor without axes: there is no axis to spread.
    self.lead_dims = [] if getattr(obj, 'rank0', False) else [0]
    #: How many adjacent lead-dimension elements one lane of this symbol's
    #: image holds.  A property of the *image*, not of whoever is walking it:
    #: every loop over it and every fixed-element access has to resolve
    #: positions the same way, and one of them using the cyclic rule while the
    #: rest use the blocked one breaks each in its own way -- the store
    #: reading back what the compute wrote, `build` double-scaling a slot, a
    #: peeled tail element asking the wrong lane for its value.
    self.lead_width = 1
    #: Whether this is a merged run's stand-in whose members the block copies
    #: into its shared memory a trip at a time (`stage_members`, `pir.shards`):
    #: bound and read as global memory, and read from shared memory once the
    #: shards have moved its loads -- which is what a reader choosing how to
    #: share a read between multiplications has to go by.
    self.streamed = False
    #: How this symbol's register image is distributed across the wave, when
    #: that is known.  Set by whoever fills it -- `store_linear` is the only
    #: filler that does so today -- and reported by `load_linear`, so that a
    #: reader does not have to restate a fact about a write it cannot see.
    #: `None` is *unknown*, never *not distributed*.
    self.layout = None
    #: The runs `store_linear` filled this register image with, `(start,
    #: width)` each, when it holds packed storage flat across the lanes rather
    #: than a box -- the one fact `_linear_image_load` needs to find an entry.
    self.linear_runs = None
    #: The axes this image's distributed dimensions are spread over, one per
    #: entry of `lead_dims`, or `None` for the default -- one axis, the whole
    #: wave, cyclic.
    #:
    #: The hook a producer needs and the only thing `lead_dims` cannot say.
    #: A chained matrix product leaves its accumulator on two axes -- the row
    #: in the high lane bits and the column pair in the low ones -- and a
    #: consumer that takes it as an operand has to read it in exactly that
    #: distribution or it computes a different matrix, exactly.  Positions
    #: alone do not distinguish those two axes from any other pair, which is
    #: why the layout and not the position list is what a reader asks.
    self.lead_axes = None
    #: The PIR value for this buffer, and the builder that made it.
    #:
    #: A value belongs to the body it was built into.  A loop body is one
    #: body, so most buffers are allocated and used inside one, the value
    #: reaches its consumers and the C++ name is redundant; a buffer that
    #: outlives the body -- the shared arena, or a tile shared between two
    #: batch loops -- is allocated in one builder and read in another, and
    #: there the value is meaningless and the name is all there is.  Holding
    #: the builder alongside the value is what tells those two cases apart,
    #: rather than assuming the common one and emitting a dangling id in the
    #: rare one.
    self._pir_buffer = None
    #: The same for an operand that *is* a number rather than addressing one.
    #:
    #: Kept apart from the buffer on purpose.  A buffer is what `load` and
    #: `store` index -- `name[addr]` -- and a scalar passed by value has no
    #: address to index; a scalar that varies per element is a buffer of one
    #: number and belongs on the other field, where the addressing is.  One
    #: field for both would make the reader guess which kind it holds.
    self._pir_scalar = None
    #: The pointers of a stacked operand, one per element of the stack
    #: (`Options.stack_elements`), with the builder that made them and the
    #: type they are declared as: `(owner, values, pointer type)`.  Kept
    #: apart from the buffer, which stays unset for such an operand: an
    #: access that names the buffer would read the first element for every
    #: one, so it finds none and fails where it stands instead
    #: (`stacked_binding`).
    self._pir_stack = None
    self._users = []

  def set_pir_buffer(self, builder, value) -> None:
    """This operand is reached through `value` in `builder`'s body.

    Recorded on the *builder*, under the name the buffer is declared as.
    An operand has more than one symbol -- a view of it, a slice of it, the
    binding itself -- and kept here it would be found by whichever one
    happened to be handed the value: 84 of the corpus's staging transfers
    fell back to raw text because the symbol that asked was not the symbol
    that was told.  The name is what the generated code already uses as a
    buffer's identity, so two symbols sharing it share the storage.
    """
    bind = getattr(builder, 'bind_buffer', None)
    if bind is not None:
      bind(self.name, value)
    else:
      # A plain `Writer` has no bodies and no values; nothing to record.
      self._pir_buffer = None

  def stack(self) -> int:
    """How many elements of the batch this operand holds side by side on
    its last axis (`stacking.factor`), where it is the binding of one in
    global memory; 1 otherwise -- an image in shared memory or the registers
    holds the stack as an axis like any other."""
    if self.stype != SymbolType.Global:
      return 1
    return int(getattr(self.obj, 'stack', 1) or 1)

  def _row_blocks(self, index, writer=None):
    """`(rows, columns)` where this is the binding of a tensor stored in
    blocks of rows (`Tensor.row_blocks`) and `index` an access to it, or
    None.  An access is one element: a vector of rows may reach into the
    next block, and a stack's elements are no blocks of one matrix -- the
    lead width (`lanes._lead_alignment`) and the stack (`stacking`) say
    so ahead, and this is where an access that came anyway stops.  So does
    one of the lanes' rows under an explicit vector, which is one access
    of the whole vector (`IRBuilder.lane_offset`): its rows are not one run
    where a block ends among them."""
    if self.stype not in (SymbolType.Global, SymbolType.Batch):
      return None
    blocks = getattr(self.obj, 'row_blocks', None)
    if blocks is None:
      return None
    if (self.stack() > 1 or len(index) != 2 or lead_width_of(index) != 1
            or vec_width_of(index) != 1
            or (_explicit_simd_writer(writer)
                and any(_spreads(i) for i in index))):
      raise GenerationError(
          f'{self.name}: stored in blocks of rows, it is accessed one '
          f'element of one lane at a time, not as {index}')
    return blocks

  def set_pir_stack(self, builder, values, pointer_type: str,
                    names) -> None:
    self._pir_stack = (self._builder_uid(builder), tuple(values), pointer_type)
    self._stack_choices = {}
    #: What the text spells each pointer by: the name it is declared as.
    self._stack_names = {v.id: n for v, n in zip(values, names)}

  def stacked_spelling(self, binding) -> str:
    """The name a pointer of the stack (`stacked_binding`) is declared as,
    for an access spelled as text."""
    return self._stack_names[binding.id]

  def pir_stack(self, builder):
    """The pointers of the stack's elements, if they belong to the body
    currently being built."""
    if self._pir_stack is None:
      return None
    owner, values, _ = self._pir_stack
    uid = self._builder_uid(builder)
    return values if uid is not None and owner == uid else None

  def stacked_binding(self, builder, element):
    """The pointer an access to element `element` of the stack goes through.

    A constant element is its pointer.  An element only the run time knows
    -- the stack's axis walked by a loop -- selects among them, once per
    body and element value: two accesses of one element share the choice.
    """
    values = self.pir_stack(builder)
    if values is None:
      raise InternalError(
          f'{self.name}: element {element} of a stack is accessed in a body '
          f'that binds no pointers for the stack')
    if isinstance(element, (int, np.integer)):
      return values[int(element)]
    key = (self._builder_uid(builder), getattr(element, 'id', element))
    chosen = self._stack_choices.get(key)
    if chosen is not None:
      return chosen
    from tensorforge.backend.pir.core import Effect
    # `e == 0 ? p0 : e == 1 ? p1 : ...`, the last one taken for any other.
    chain = ' : '.join([f'{{0}} == {e} ? {{{e + 1}}}'
                        for e in range(len(values) - 1)]
                       + [f'{{{len(values)}}}'])
    name = f'{self.name}_se{len(self._stack_choices)}'
    # Recorded against what the pointers are recorded against, the operand:
    # a window that claimed an identity of its own would let a write through
    # one pointer reorder past a read through the choice.
    chosen = builder.decl_expr(
        f'{self._pir_stack[2]} {name}', chain, values[0].type,
        builder.alias_root(values[0]), args=(element, *values), hint=name,
        extern=name, kind=Effect.READ)
    self._stack_choices[key] = chosen
    self._stack_names[chosen.id] = name
    return chosen

  def set_pir_scalar(self, builder, value) -> None:
    self._pir_scalar = (self._builder_uid(builder), value)

  def pir_scalar(self, builder):
    """The bound number, if it belongs to the body currently being built."""
    if self._pir_scalar is None:
      return None
    owner, value = self._pir_scalar
    uid = self._builder_uid(builder)
    return value if uid is not None and owner == uid else None

  @staticmethod
  def _builder_uid(builder):
    """A token that is never handed to a second builder.

    `id()` is not one.  A body that has been finished and collected frees its
    address, and the next builder can be given the same address -- so a
    buffer declared in the pre-loop preload would be recognized as belonging
    to the batch loop's body, and its reads emitted against a value whose
    declaration is in another scope.  That compiles to a name that does not
    exist, which the corpus renders happily and only the syntax check catches.
    """
    return getattr(builder, 'uid', None)

  def pir_buffer(self, builder):
    """The value, if it belongs to the body currently being built.

    The body answers, which is what makes the answer right: a value lives
    in one SSA graph, and a builder that did not declare this buffer has no
    entry for it.  That is the same guarantee the owner token gave, without
    a token to keep in step.
    """
    bound = getattr(builder, 'bound_buffer', None)
    return bound(self.name) if bound is not None else None

  def _lead_stride(self, index):
    """How far apart, in scalars, this buffer stores a lane's adjacent rows
    -- the stride of the axis a wide lead index sits on -- or None where they
    are adjacent: no wide lead index, no memory, or the axis is the innermost
    one, whose stride is the element's own parts.  A `width`-wide access at a
    lead index reads `width` adjacent elements, which are the lane's rows only
    then."""
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem) or self.data_view is None:
      return None
    for p, entry in enumerate(index):
      if isinstance(entry, LeadIndex) and entry.width > 1:
        strides = self.data_view.get_dim_strides()
        if p >= len(strides):
          return None
        stride = int(strides[p])
        return None if stride == max(1, self.data_view._parts()) else stride
    return None

  def _lane_spacing(self, writer, index) -> int:
    """How many elements lie from one lane's element to the next lane's,
    where the address of an access does not say it: under an explicit vector.

    A thread's address has its lane in it, times the stride of the dimension
    the lead index stands at like any other index.  An explicit vector is one
    access of one work-item, at lane 0's address (`IRBuilder.lane_offset`),
    so the stride is in no operand of it, and an access that keeps quiet
    about it moves consecutive elements.  Those are the lanes' only where
    their dimension is the buffer's innermost one: column `k` of `A[k, j]`
    with `j` on the lanes would be read as the next rows of column 0.

    One in a register image, which has the lanes side by side whatever its
    dimensions (`build_address`), and where nothing is spread."""
    if (not _explicit_simd_writer(writer) or self.data_view is None
        or self.stype not in (SymbolType.Global, SymbolType.Batch,
                              SymbolType.SharedMem)):
      return 1
    strides = self.data_view.get_dim_strides()
    return sum(int(strides[p]) for p, entry in enumerate(index)
               if _spreads(entry)) or 1

  def _lanes_inside(self, index) -> Optional[int]:
    """How many lanes, from the first, are at an element of this operand:
    None where all are, and where only a loop knows which elements they are
    at."""
    box = self.data_view.get_bbox()
    for p, entry in enumerate(index):
      if _spreads(entry):
        lead, shift = unwrap_lead(entry)
        held = lead.with_offset(shift).elements()
        if held is not None and held[1] > box.upper()[p]:
          return max(0, box.upper()[p] - held[0])
    return None

  def swizzled(self, builder, width: int = 1) -> bool:
    """Would this buffer's permutation refuse a `width`-wide access?

    Asked by a caller that has a choice, so that it can make the other one.
    The permutation is otherwise invisible -- `PirBuilder._swizzled` applies
    it in the single place every access passes through -- and being invisible
    is what makes it safe to switch on for a tile that already works.  A wide
    access is the one thing it is not compatible with, and a caller weighing
    one asks here rather than finding out from a fault.
    """
    buf = self.pir_buffer(builder)
    swz = getattr(getattr(buf, 'type', None), 'swizzle', None)
    return swz is not None and not swz.admits(width)

  def _interleaved_load(self, writer, context: Context, index, nontemp,
                        first: int = 0):
    """One row of an operand stored in the SIMT interleave, or `None`.

    `Tensor.simt_interleave` says where lane `l`'s rows sit: slot `s` of
    column `k` at `k*ld + (s//group)*group*T + group*l + s%group`.  The slot's
    whole group is read as one aligned vector and the row taken out of it,
    so the `group` slots of one lane name the same load and `load_cse` keeps
    one.  Aligned by construction: the host packs the buffer, the group is
    16 bytes and every term is a multiple of it.

    The index is the tensor's: storage counts from the box's corner, so a
    slicing shift and the box's start are subtracted -- whole slots on the
    rows, any number of columns.  A ragged last slot reads the order's
    padding, which is zero and stored: the vector never leaves the buffer.
    The lanes past a full-lane tail's `valid` read that as well, or the rows
    the operand has there, zeros or not: whoever writes the result further
    than the window keeps them out (`MultilinearInstruction._numbers_past`).

    A window's head (`first`, the lanes before the window's first row) reads
    rows of the same column that are not the window's.  The vector is read
    whole for them too -- its other slots are the lane's own rows, and the
    other reads of the group share it -- and the slot taken out of it is set
    to zero on those lanes, which is what the padding gives a tail.

    `None` for an index this cannot address -- a runtime slot, a shift or a
    box start inside a slot, a lead index of another width or distribution --
    and the caller then reads the logical address, which is wrong for a packed
    buffer; the offer is made only where these do not arise
    (`MultilinearInstruction._reads_interleavable`), and this refuses loudly
    rather than guessing if one does.
    """
    threads, group, ld = self.obj.simt_interleave
    if len(index) != 2:
      raise InternalError(f'{self.name}: an interleaved operand is a matrix')
    lead = unwrap_lead(index[0])
    if lead is None:
      raise InternalError(f'{self.name}: interleaved rows need a lead index')
    li, shift = lead
    slot = li.nonlead() if li._value is None else li._value
    if isinstance(slot, Immediate):
      slot = slot._value
    lower = [int(x) for x in self.data_view.get_dim_offsets()]
    if (shift % threads or lower[0] % threads or li.width != 1
            or li._block != threads
            or not isinstance(slot, (int, np.integer))):
      raise InternalError(
          f'{self.name}: interleaved rows at {li!r} with shift {shift} in a '
          f'box from {lower}; the packing assumes whole slots of a width-1 '
          f'lead over {threads} lanes')
    slot = int(slot) + (shift - lower[0]) // threads
    k = index[1]
    if isinstance(k, str):
      raise InternalError(f'{self.name}: interleaved column named as text')
    k = k if isinstance(k, (int, np.integer)) else k.build(writer, context)
    def arith(name, a, b):
      if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int({'add': a + b, 'mul': a * b}[name])
      if name == 'add' and isinstance(b, (int, np.integer)) and b == 0:
        return a
      return writer.op(name, INDEX, a, b, hint='a')
    k = arith('add', k, -lower[1])
    lane = writer.lane_offset(threads, li._stride, hint='lane')
    addr = arith('add', arith('mul', k, ld),
                 arith('add', arith('mul', lane, group),
                       (slot // group) * group * threads))
    from tensorforge.backend.pir.core import ScalarType
    vec = writer.load(self, addr,
                      type_=ScalarType(self.get_fptype(), group), hint='data',
                      align=group * self.get_fptype().size(),
                      layout=layout_of(index, self.num_threads),
                      nontemporal=nontemp)
    value = writer.extract(vec, slot % group, hint='p')
    if not first:
      return value
    at = writer.lane_index(threads, li._stride, hint='lead')
    inside = writer.op('ge', BOOL, at, first, hint='g')
    return writer.op('select', ScalarType(self.get_fptype()), inside, value,
                     0.0, hint='p')

  def _slot_major_index(self, writer, context: Context, index):
    """A read of a slot-major operand (`Tensor.slot_major`), as the index of
    the lane vector it is in storage.

    Row `s*T + l` of column `k` sits at `(s*depth + k)*T + l` -- which is lead
    index `s*depth + k` over the same `T` lanes, in a first dimension of
    stride one, with zero in the second.  Handed back in that form, the read
    takes the ordinary path: the lane term, the parts (planar, a plane apart),
    a tail's `valid`, the layout claim.  And an image of the operand in shared
    memory is its storage copied verbatim (`GlbToShrLoader._verbatim`), so it
    is addressed the same way.

    A slicing shift of whole slots is a change of slot and folds in, and so
    does a box whose rows start on a slot boundary.  Anything else would move
    rows between lanes, and the order has no address for a lane vector that
    starts inside a slot -- the offer is made only where that cannot arise
    (`MultilinearInstruction._slot_major_fits`), and this refuses loudly
    rather than read the wrong rows if it does.
    """
    threads, depth = self.obj.slot_major
    if len(index) != 2:
      raise InternalError(f'{self.name}: a slot-major operand is a matrix')
    lead = unwrap_lead(index[0])
    if lead is None:
      raise InternalError(f'{self.name}: slot-major rows need a lead index')
    li, shift = lead
    lower = [int(x) for x in self.data_view.get_dim_offsets()]
    if (li.width != 1 or li._block != threads or li._stride != 1
            or shift % threads or lower[0] % threads):
      raise InternalError(
          f'{self.name}: slot-major rows at {li!r} with shift {shift} in a box '
          f'from {lower}; the order holds whole slots of a width-1 lead over '
          f'{threads} lanes')
    if self.data_view.get_dim_strides()[0] != 1:
      raise InternalError(
          f'{self.name}: a slot-major view has rows of stride one; this one '
          f'is {self.data_view}')
    slot = li.nonlead() if li._value is None else li._value
    if isinstance(slot, Immediate):
      slot = slot._value
    if isinstance(slot, str):
      raise InternalError(f'{self.name}: slot-major slot named as text')
    k = index[1]
    if isinstance(k, Immediate):
      k = k._value
    if isinstance(k, str):
      raise InternalError(f'{self.name}: slot-major column named as text')
    k = k if isinstance(k, (int, np.integer)) else k.build(writer, context)
    def arith(name, a, b):
      if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int({'add': a + b, 'mul': a * b}[name])
      if name == 'add' and isinstance(b, (int, np.integer)) and b == 0:
        return a
      return writer.op(name, INDEX, a, b, hint='a')
    # Storage counts from the box's corner: slot `slot + (shift - lower0)/T`
    # of the stored ones, column `k - lower1`.  The view subtracts the corner
    # from whatever index it is handed, so the one handed back carries it:
    # `lower0 / T` slots more on the lead, and `lower1` as the column, which
    # the view takes back to zero.
    stored = arith('add', slot, (shift - lower[0]) // threads)
    run = arith('add', arith('mul', stored, depth), arith('add', k, -lower[1]))
    run = arith('add', run, lower[0] // threads)
    if isinstance(run, (int, np.integer)):
      lead_index = LeadIndex(int(run), threads, 1, valid=li.valid, pad=li.pad)
    else:
      lead_index = LeadIndex(0, threads, 1, value=run, valid=li.valid,
                             pad=li.pad)
    return [lead_index, lower[1]]

  def _packed_index(self, writer, context, index):
    """A read of a packed operand (`Tensor.packing`), as the slot it is in
    storage and the lanes that slot exists for.

    The packing stores column `c` as the run of rows `[start_c, start_c +
    len_c)`, beginning at slot `off_c`, so box cell `(r, c)` is at
    `off_c + r - start_c`: the row plus a constant, which is a change of the
    lead index's slicing offset and nothing else.  The constant absorbs the
    box's lower corner on every axis, so what comes back is the lead index
    alone, with the remaining axes handed back *at* their corner and
    contributing zero.

    A vector read changes none of that arithmetic.  At width `w` a lane
    holds rows `w*l ..` rather than row `l`, and `w` consecutive rows are
    `w` consecutive slots whatever the packing -- so the offset is the same
    expression and only the lane bounds divide by `w`.  What it does need is
    that the runs are whole granules of `w` (`Packing.granule`): a lane
    whose rows straddle an end would have to be masked inside its own
    vector, and the predicate is per lane.

    A *divisor* of the granule, not the granule itself.  The lead loop peels
    the components no whole vector covers, so a ragged extent's last body
    reads one row to a lane where the earlier ones read four; the run ends
    are still multiples of four and therefore of one, so the narrower read
    is served by the same packing and its bounds simply divide by less.

    The rows a column does not hold have no slot.  Their lanes read the
    neighbouring column's numbers, which are not zero, so the access is held
    off them -- `first` below the run, `valid` above it, the two fields a
    full-lane tail already uses and `_valid_access` already lowers to a
    predicate with a zero default.  That is what makes this form smaller than
    the box rather than merely differently shaped, and it is why
    `_memory_first` must not drop the head here as it does for a window.

    A `bits` packing shares everything above the address itself: the run
    bounds, the column, the lane the row belongs to.  Where it differs -- the
    slot is a population count of the row and not the row plus a constant,
    so the lane term does not survive into an offset -- `_bitset_index`
    takes over.

    Refuses loudly rather than read the wrong slot.  The offer is made only
    where none of this can arise (`MultilinearInstruction._offer_packing`),
    so reaching a refusal means the two disagree, which is worth stopping
    for.
    """
    packing = self.obj.packing
    view = self.data_view
    if view is None:
      raise InternalError(f'{self.name}: a packed read needs a view')
    lower = [int(x) for x in view.get_dim_offsets()]
    strides = [int(x) for x in view.get_dim_strides()]
    if len(index) != len(lower):
      raise InternalError(
          f'{self.name}: a packed read indexes {len(index)} of '
          f'{len(lower)} axes')
    if strides[0] != 1 or view.elem_parts != 1 or view.part_plane:
      raise InternalError(
          f'{self.name}: a packed operand has rows of stride one and one '
          f'scalar per element; this one is {view}')
    lead = unwrap_lead(index[0])
    row = None
    if lead is None:
      # A row every lane reads alike, at a number: what a lead loop at a
      # width leaves of a ragged extent to a body of its own (`_packed_row`).
      row, shifted = index[0], 0
      while isinstance(row, VarOffset):
        shifted += row.offset
        row = row.variable
      if isinstance(row, Immediate):
        row = row._value
      if not isinstance(row, (int, np.integer)):
        raise InternalError(
            f'{self.name}: packed rows need a lead index or a number, not '
            f'{index[0]!r}')
      row = int(row) + shifted
    else:
      li, shift = lead
      grain = int(packing.granule)
      wide = int(li.width)
      if li._value is not None or wide < 1 or grain % wide:
        raise InternalError(
            f'{self.name}: a packing at granule {grain} is read a divisor of '
            f'{grain} rows to a lane at a named slot; this read is {li!r}')
      base = li.nonlead()
      if not isinstance(base, (int, np.integer)):
        raise InternalError(
            f'{self.name}: a packed read needs its slot as a number, not '
            f'{base!r}')
      block = li._block
    # The column, as the packing numbers them: the non-lead axes flattened in
    # F-order over the box, which is the unit `Packing` is built in.
    column, extent, computed = 0, 1, None
    sizes = [int(x) for x in view.shape]
    for d in range(1, len(index)):
      value = index[d]
      shifted = 0
      while isinstance(value, VarOffset):
        shifted += value.offset
        value = value.variable
      if isinstance(value, Immediate):
        value = value._value
      if isinstance(value, LeadIndex):
        raise InternalError(
            f'{self.name}: a packed operand splits its rows over the lanes, '
            f'not its columns')
      if not isinstance(value, (int, np.integer)):
        # A rolled reduction hands its column over as a loop variable, and
        # then there is no per-column number to fold into the address.  A
        # uniform packing needs none: every column starts at the same row
        # and is the same length, so the slot is `span * c + r - start` --
        # affine in the column, and the predicate does not mention it at
        # all.  Anything else needs its numbers at run time, which is what
        # `Tensor.packing_table` is; without one there is nothing to read.
        #
        # One computed axis, whichever route: two would be a product of
        # loop variables, and the column a table is indexed by is a single
        # number.
        if computed is not None or not (packing.uniform
                                        or self.obj.packing_table):
          raise InternalError(
              f'{self.name}: a {packing.kind} packing is read at a column '
              f'the kernel computes; that needs a uniform packing or a '
              f'column table, and axis {d} is {value!r}')
        term = value.build(writer, context) if hasattr(value, 'build') else value
        if shifted - lower[d]:
          term = writer.op('add', INDEX, term, shifted - lower[d], hint='c')
        if extent != 1:
          term = writer.op('mul', INDEX, term, extent, hint='c')
        computed = term
        extent *= sizes[d]
        continue
      column += (int(value) + shifted - lower[d]) * extent
      extent *= sizes[d]
    if computed is None and not 0 <= column < packing.columns:
      raise InternalError(
          f'{self.name}: packed column {column} of {packing.columns}')
    if row is not None:
      return self._packed_row(index, packing, column, computed, row, lower)
    if computed is not None:
      if packing.uniform:
        return self._uniform_packed_index(writer, index, packing, computed,
                                          column, li, shift, lower)
      return self._tabled_packed_index(writer, index, packing, computed,
                                       column, li, shift, lower)
    start = packing.starts[column]
    length = packing.lengths[column]
    # Lane `l` of this read holds box rows `origin + grain*l ..` -- and the
    # run it has to fall inside is a whole number of granules, so each
    # lane's rows are all in or all out and the two lane bounds say which.
    # They can only say that while the window itself starts on a granule;
    # otherwise a lane straddles an end and no per-lane predicate expresses
    # it, which is why this refuses rather than round.
    origin = wide * block * int(base) + shift - lower[0]
    if wide > 1 and origin % wide:
      raise InternalError(
          f'{self.name}: a read at width {wide} starts at row {origin}, '
          f'inside a lane\'s own run of rows')
    head = min(max(-(-(start - origin) // wide), 0), block)
    tail = min(max(-(-(start + length - origin) // wide), 0), block)
    whole = (packing.granule % (block * wide) == 0
             and (head, tail) == (0, block))
    if whole and (li.valid is None or self._zero_rows(
        index, lower[0] + origin + wide * li.valid,
        lower[0] + origin + wide * block)):
      # The lanes' slots are all this column's, and those past the window
      # hold zeros: the operand's own, or what its run is rounded out with.
      return [LeadIndex(base, block, li._stride, width=wide,
                        offset=shift + packing.offsets[column] - start)] + [
                            lower[d] for d in range(1, len(index))]
    unstored = _cuts_kept_lanes(head, tail, li.first, li.valid, block)
    if li.first and not whole:
      head = max(head, li.first)
    if li.valid is not None:
      tail = min(tail, li.valid)
    valid = None if tail >= block else tail
    first = 0 if head <= 0 else head
    if packing.kind == 'bits':
      # The run bounds are implied by the bitset and are left out: `present`
      # is false on every lane outside the run as well as on the holes
      # inside it, so adding them would be two comparisons saying what the
      # third already says.  A full-lane tail's own `valid` is not implied
      # and stays.
      return self._bitset_index(writer, index, packing, column, block,
                                li._stride, origin, li.valid, li.first,
                                lower)
    lead_index = LeadIndex(base, block, li._stride, width=wide,
                           offset=shift + packing.offsets[column] - start,
                           valid=valid, pad=False, first=first,
                           unstored=unstored)
    return [lead_index] + [lower[d] for d in range(1, len(index))]

  def _grouped_load(self, writer, context, index, nontemp):
    """The rows a lane reads of a column stored in whole blocks of the lanes,
    several of them side by side (`Packing.groups`), or None where the column
    has none there.

    What `_interleaved_load` is to an operand stored whole: the lane's rows of
    a group in one aligned vector, which the other reads of the group share.
    Every lane reads, those outside the window numbers of the same column if
    it has any there: the multiplication keeps them out of what it computes
    (`MultilinearInstruction._numbers_past`)."""
    from tensorforge.backend.pir.core import ScalarType
    packing = self.obj.packing
    lower = [int(x) for x in self.data_view.get_dim_offsets()]
    lead = unwrap_lead(index[0])
    column = self._named_column(index)
    base = None if lead is None else lead[0].nonlead()
    if (column is None or lead is None or lead[0]._value is not None
            or lead[0].width != 1 or lead[0]._block != packing.granule
            or not isinstance(base, (int, np.integer))):
      raise InternalError(
          f'{self.name}: rows stored side by side are read at a named slot '
          f'and column, one a lane over {packing.granule} lanes, not at '
          f'{index!r}')
    li, shift = lead
    lanes, size = li._block, self.get_fptype().size()
    row = lanes * int(base) + shift - lower[0]
    at = row - packing.starts[column]
    if not 0 <= at < packing.lengths[column]:
      return None
    if at % lanes:
      raise InternalError(
          f'{self.name}: lane 0 reads row {row} of the box, inside a block '
          f'of the lanes')
    step, many = at // lanes, packing.groups[column]
    addr = writer.lane_offset(lanes, li._stride, hint='lane')
    if many > 1:
      addr = writer.op('mul', INDEX, addr, many, hint='a')
    behind = packing.offsets[column] + step // many * many * lanes
    if behind:
      addr = writer.op('add', INDEX, addr, behind, hint='a')
    value = writer.load(self, addr,
                        type_=(ScalarType(self.get_fptype(), many) if many > 1
                               else ScalarType(self.get_fptype())),
                        hint='data', align=many * size if many > 1 else None,
                        layout=layout_of(index, self.num_threads),
                        nontemporal=nontemp)
    if many > 1:
      value = writer.extract(value, step % many, hint='p')
    return value

  def _named_column(self, index):
    """The packing's number of the column `index` names (`Packing`), or None
    where the kernel computes it."""
    column, extent = 0, 1
    lower = [int(x) for x in self.data_view.get_dim_offsets()]
    for d, size in enumerate(self.data_view.shape):
      if not d:
        continue
      value, shifted = index[d], 0
      while isinstance(value, VarOffset):
        shifted += value.offset
        value = value.variable
      if isinstance(value, Immediate):
        value = value._value
      if not isinstance(value, (int, np.integer)):
        return None
      column += (int(value) + shifted - lower[d]) * extent
      extent *= int(size)
    return column

  def _zero_rows(self, index, low: int, high: int) -> bool:
    """Whether this operand's own numbers are zero in the rows `[low, high)`
    of the column `index` names, those past its box among them; of a merged
    run's operand, those of every member."""
    members = self._stored_as()
    if not members or not all(m.has_values() for m in members):
      return False
    column = []
    for value in index[1:]:
      shifted = 0
      while isinstance(value, VarOffset):
        shifted += value.offset
        value = value.variable
      if isinstance(value, Immediate):
        value = value._value
      if not isinstance(value, (int, np.integer)):
        return False
      column.append(int(value) + shifted)
    low = max(low, int(self.obj.bbox.lower()[0]))
    high = min(high, int(self.obj.bbox.upper()[0]))
    return not any(m.nonzero_pattern.is_nz((row, *column))
                   for m in members for row in range(low, high))

  def _stored_as(self):
    """The tensors a read of this symbol may find in memory: its own, or one
    of those a merged run's stand-in stands for."""
    if getattr(self.obj, 'is_variant', False):
      return tuple(getattr(self.obj, 'variant_members', ()))
    return (self.obj,)

  def _whole_index(self, context, index):
    """`index`, held off no lane past the window where a dense operand of the
    batch's has the room for all of them (`Options.pack_reads`): those lanes
    read rows of the same column that hold zeros, as the predicate would have
    given them.  Lanes ahead of the window stay held off."""
    lead = unwrap_lead(index[0]) if index else None
    if (lead is None or lead[0].valid is None
            or pack_reads(context) == 'held'
            or self.stype not in (SymbolType.Global, SymbolType.Batch)
            or not self.obj.of_the_batch()
            or not self.obj.is_dense()
            or any(m.storage_order is not None for m in self._stored_as())
            or self.data_view.get_dim_strides()[0] != 1):
      return index
    li, shift = lead
    base, wide = li.nonlead(), li.width
    if li._value is not None or not isinstance(base, (int, np.integer)):
      return index
    low = wide * li._block * int(base) + shift
    high = low + wide * li._block
    if (high > int(self.obj.bbox.upper()[0])
            or not self._zero_rows(index, low + wide * li.valid, high)):
      return index
    return [LeadIndex(base, li._block, li._stride, width=wide, offset=shift,
                      first=li.first), *index[1:]]

  def _packed_row(self, index, packing, column, computed, row, lower):
    """A read of a packed operand at a row every lane takes alike.

    A lead loop at width `w` (`Options.lead_vectorize`) over a window whose
    rows are no multiple of `w` reads the rows no whole vector covers in a
    body of their own, at a number rather than a lane: SeisSol's `volume`
    at order 6 reads row 53 of `kDivM` so.  The slot is `off_c + r - start_c`
    as for a lane, a number here as well, handed back in the coordinates of
    the view as the lead index is.  A row the column does not hold has no
    slot: the number there is zero, and so is the read -- None, which is
    what `load` hands its callers for a factor with no data.
    """
    if computed is not None:
      raise InternalError(
          f'{self.name}: a packed read at row {row} needs its column as a '
          f'number, not {computed!r}')
    if packing.kind == 'bits':
      # The slot is a population count of the column's rows below `row`,
      # which the bitset holds and this does not read.
      raise InternalError(
          f'{self.name}: a bits packing is read at row {row}, which needs '
          f'its population count')
    start = packing.starts[column]
    if not start <= row - lower[0] < start + packing.lengths[column]:
      return None
    return ([row + packing.offsets[column] - start]
            + [lower[d] for d in range(1, len(index))])

  def _uniform_packed_index(self, writer, index, packing, computed, column,
                            li, shift, lower):
    """A packed read whose column the kernel computes rather than knows.

    What a rolled reduction leaves: the column arrives as a loop variable,
    so the per-column numbers cannot be immediates.  A *uniform* packing
    has none to fold -- every column starts at the same row and runs the
    same length, and its slot offset is `span * c` -- so the address is
    `span*c + r - start` and the lane bounds do not mention the column at
    all.  `Packing.uniform` is that condition, and the caller has checked
    it; `runs` with unequal columns and `bits` are refused there, because
    for them the slot is not affine in the column and the pair would have
    to be read from a table this does not have.

    The address is handed over computed (`LeadIndex._vaddr`), as a bitset
    read's is, since the lane term and the column term are one sum and
    neither is an integer.  What that costs is the alignment claim: a wide
    access over a computed address proves nothing, although `span` is a
    whole number of granules and the product would be provable.  Legal, and
    one step short.
    """
    wide = int(li.width)
    block = li._block
    start, span = packing.starts[0], packing.lengths[0]
    if column:
      computed = writer.op('add', INDEX, computed, int(column), hint='c')
    base = li.nonlead()
    origin = wide * block * int(base) + shift - lower[0]
    if wide > 1 and origin % wide:
      raise InternalError(
          f'{self.name}: a read at width {wide} starts at row {origin}, '
          f'inside a lane\'s own run of rows')
    head = min(max(-(-(start - origin) // wide), 0), block)
    tail = min(max(-(-(start + span - origin) // wide), 0), block)
    unstored = _cuts_kept_lanes(head, tail, li.first, li.valid, block)
    if li.first:
      head = max(head, li.first)
    if li.valid is not None:
      tail = min(tail, li.valid)
    # The row this lane holds, in the box, and the column's slot base on
    # top of it.  `offset` keeps what is still an integer.
    row = writer.lane_offset(block, li._stride, hint='lane')
    if wide > 1:
      row = writer.op('mul', INDEX, row, wide, hint='row')
    if block * int(base):
      row = writer.op('add', INDEX, row, wide * block * int(base), hint='row')
    addr = writer.op('add', INDEX, row,
                     writer.op('mul', INDEX, computed, span, hint='c'),
                     hint='slot')
    lead_index = LeadIndex(0, block, li._stride, width=wide, vaddr=addr,
                           offset=shift - start,
                           valid=None if tail >= block else tail,
                           pad=False, first=0 if head <= 0 else head,
                           unstored=unstored)
    return [lead_index] + [lower[d] for d in range(1, len(index))]

  def _tabled_packed_index(self, writer, index, packing, computed, column,
                           li, shift, lower):
    """A packed read whose column the kernel computes and whose packing is
    not affine in it.

    What a rolled reduction leaves where `_uniform_packed_index` does not
    apply: the columns disagree, so the slot base and the run bounds are a
    set of numbers per column, and the one the read wants is picked by a
    loop variable.  They cannot be immediates for the same reason the
    address cannot be a constant.

    So they are read from a table (`Packing.columns_table`), by name: this
    spells `tab[i]` and `Options.pack_tables` decides what `tab` is.  Where
    the kernel's arguments have room it is one of them
    (`KernelParam.numbers`) -- one copy for the grid, read-only, indexed by
    a value every lane agrees on, which is the constant bank on NVIDIA and
    a scalar load into an SGPR on AMD.  Where they do not, it is a
    namespace-scope array in the generated file
    (`Lexic.module_constant`), read the same way out of the module.  Not a
    *local* array either way, whose index the compiler cannot fold and
    which therefore lands in per-thread memory.

    Three numbers for a run -- `start`, `offset`, `stop` -- and the address
    is `offset + r - start`, the same expression the constant-column form
    folds into the lead index's offset, with two of its terms now values.
    Two for a bitset -- `offset` and the word -- and the address is the
    population count the word gives, as `_bitset_index` computes it.

    The predicate is the other half, and the reason the run bounds are in
    the table at all: with `start` a value the lane bounds cannot be
    integers, so what held the access off the rows a column does not hold
    becomes a comparison -- `start <= r < stop`, per lane, which is exactly
    what `LeadIndex._present` lowers.  A bitset's is the bit, as ever.

    Whole granules again (`Packing.granule`), so a lane's rows are all in
    the run or all out and the comparison on its first row answers for the
    rest.
    """
    wide = int(li.width)
    block = li._block
    base = li.nonlead()
    origin = wide * block * int(base) + shift - lower[0]
    if wide > 1 and origin % wide:
      raise InternalError(
          f'{self.name}: a read at width {wide} starts at row {origin}, '
          f"inside a lane's own run of rows")
    if li._present is not None:
      raise InternalError(
          f'{self.name}: a tabled packed read carries the whole predicate '
          f'and this one arrives with {li._present!r}')
    if column:
      computed = writer.op('add', INDEX, computed, int(column), hint='c')
    table = self.obj.packing_table
    step = int(packing.table_stride)
    slot = (computed if step == 1
            else writer.op('mul', INDEX, computed, step, hint='c'))

    def entry(i: int, hint: str):
      at = slot if not i else writer.op('add', INDEX, slot, i, hint='c')
      return writer.rawexpr(f'{table}[{{0}}]', at, type_=INDEX, pure=True,
                            movable=True, hint=hint)

    # Two rows, and the difference is the whole of what the caller's `term`
    # does.  `slot_row` is what goes into the address, without the window's
    # own shift and without the view's lower corner, because `term`
    # subtracts that corner from this axis and `_uniform_packed_index`
    # leaves the room for it in exactly the same way.  `row` is the box row
    # the packing is indexed by, which is what the run bounds and the bit
    # are about.  They differ by a constant, so this is one add and only
    # where the window is shifted at all.
    slot_row = writer.lane_offset(block, li._stride, hint='lane')
    if wide > 1:
      slot_row = writer.op('mul', INDEX, slot_row, wide, hint='row')
    if wide * block * int(base):
      slot_row = writer.op('add', INDEX, slot_row, wide * block * int(base),
                           hint='row')
    delta = int(origin) - wide * block * int(base)
    row = (slot_row if not delta
           else writer.op('add', INDEX, slot_row, delta, hint='row'))
    if packing.kind == 'bits':
      highest = int(origin) + wide * (block - 1)
      if not 0 <= int(origin) or highest > 31:
        raise InternalError(
            f'{self.name}: a bitset read reaches row {highest}, past the 31 '
            f'a 32-bit word holds')
      off, word = entry(0, 'off'), entry(1, 'word')
      mask = writer.op('sub', INDEX,
                       writer.op('shl', INDEX, 1, row, hint='bit'), 1,
                       hint='bit')
      rank = writer.op('popcount', INDEX,
                       writer.op('bitand', INDEX, word, mask, hint='bit'),
                       hint='rank')
      held = writer.op('ne', BOOL,
                       writer.op('bitand', INDEX,
                                 writer.op('shr', INDEX, word, row,
                                           hint='bit'),
                                 1, hint='bit'),
                       0, hint='g')
      # A count, as in `_bitset_index`: nothing of the lower corner belongs
      # in it, so the corner the caller subtracts is added back.
      addr = writer.op('add', INDEX, rank, off, hint='slot')
      shift_back = lower[0]
    else:
      start, off, stop = (entry(0, 'start'), entry(1, 'off'),
                          entry(2, 'stop'))
      held = writer.op('and', BOOL,
                       writer.op('ge', BOOL, row, start, hint='g'),
                       writer.op('lt', BOOL, row, stop, hint='g'),
                       hint='g')
      # `slot_row + off - start`, and the window's shift less the lower
      # corner is what `offset` and the caller's subtraction add back.
      addr = writer.op('sub', INDEX,
                       writer.op('add', INDEX, slot_row, off, hint='slot'),
                       start, hint='slot')
      shift_back = shift
    # The run or the bit comes from the table, so which lanes it holds off
    # is not known here; every one of them may be a row with no slot.
    lead_index = LeadIndex(0, block, li._stride, width=wide, vaddr=addr,
                           offset=shift_back, valid=li.valid, pad=False,
                           first=int(li.first or 0), present=held,
                           unstored=True)
    return [lead_index] + [lower[d] for d in range(1, len(index))]

  def _bitset_index(self, writer, index, packing, column, block, stride,
                    origin, valid, first, lower):
    """The same, where only the non-zeros are stored.

    Column `c` holds the rows its word names, in order, from slot `off_c`, so
    the slot of row `r` is `off_c` plus the ones below `r`:
    `popcount(word_c & ((1 << r) - 1))`.  That is a count and not a sum, so
    the lane term does not survive into a constant and the address has to be
    given outright (`LeadIndex._vaddr`); the block and the stride are
    untouched, because which lane holds which row has not changed -- only
    where the row is in memory.

    Six integer operations a read, and every one of them loop-invariant: the
    row is the lane plus a slot the batch does not enter into, so `licm`
    lifts the lot out of the batch loop and leaves one set per column and
    slot -- ten for `kDivM`, against the 150 cells its bitset leaves out.

    `present` is the other half, and the one thing a pair of lane bounds
    cannot say: a row inside the column's span may still be absent.  So the
    bounds are dropped here and this carries the whole predicate.

    Everything is counted in `int32_t`, which bounds the form: the shift is
    undefined at 32, so the rows a lane slot reaches have to fit in one word.
    `_offer_packing` checks it, and this refuses rather than emit a shift
    the standard says nothing about.
    """
    word = packing.words[column]
    builder = writer
    if not hasattr(builder, 'op') or not hasattr(builder, 'lane_offset'):
      raise InternalError(
          f'{self.name}: a bitset read is built, not spelled; this one is '
          f'written by {type(builder).__name__}')
    highest = int(origin) + block - 1
    if not 0 <= int(origin) or highest > 31:
      raise InternalError(
          f'{self.name}: a bitset read reaches row {highest}, past the 31 a '
          f'32-bit word holds')
    row = builder.lane_offset(block, stride, hint='lane')
    if origin:
      row = builder.op('add', INDEX, row, int(origin), hint='row')
    below = builder.op('shl', INDEX, 1, row, hint='bit')
    mask = builder.op('sub', INDEX, below, 1, hint='bit')
    kept = builder.op('bitand', INDEX, int(word), mask, hint='bit')
    rank = builder.op('popcount', INDEX, kept, hint='rank')
    # The bit itself, from the same row: `(word >> r) & 1`, which needs no
    # second mask and shares the row with the count above.
    bit = builder.op('bitand', INDEX,
                     builder.op('shr', INDEX, int(word), row, hint='bit'),
                     1, hint='bit')
    held = builder.op('ne', BOOL, bit, 0, hint='g')
    # `lower[0]` is added back because the caller's `term` subtracts it from
    # every axis, and this axis is a *count*: the slot of row `r` is
    # `off_c + popcount(..)` outright, with nothing of the view's lower
    # corner in it -- that corner is already inside `origin`, which is where
    # the row came from.  `_uniform_packed_index` keeps it out of the
    # address instead and lets the subtraction stand, which is the same
    # arithmetic from the other side; here there is no term to keep it out
    # of.
    # `present` holds the access off the rows the word leaves out, rows the
    # window may well keep: their zero is the operand's number (`unstored`).
    lead_index = LeadIndex(0, block, stride,
                           offset=int(packing.offsets[column]) + lower[0],
                           vaddr=rank, valid=valid, pad=False,
                           first=int(first or 0), present=held,
                           unstored=True)
    return [lead_index] + [lower[d] for d in range(1, len(index))]

  def _wide_claim(self, index, width: int, part=0):
    """The alignment a `width`-wide access at `index` can prove, or `RELAXED`.

    The address is `sum_d (i_d - lower_d) * stride_d`, plus `part`, and the
    access is aligned where the base is and every term is a multiple of
    `width` -- all of which is known here as integers, which is why no
    attribute in the IR has to carry it: the claim travels on the load, and
    `verify` checks it against the width.

    * the lead term: `LeadIndex.build` gives element `(lane + nonlead *
      block) * w + shift`, so at the access's own width the first part is a
      multiple and only `(shift - lower) * stride` is left to check;
    * a plain index: any value, provided its stride is a multiple -- or a
      constant, whose term is simply computed;
    * a `VecIndex`, the reduction's contiguous run: only with a constant base.

    Global, batch and shared memory only.  A register array is private memory
    with nothing but element alignment (`_linear_claim` says why), and a base
    the frontend promised nothing about is `elem` from `linear_align_bytes`,
    which fails the first test.  Anything unproven stays `RELAXED`: legal at
    any base, and split by the compiler where it cannot see the rest.
    """
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem):
      return RELAXED
    need = width * self.get_fptype().size()
    if self.linear_align_bytes() < need:
      return RELAXED
    if not isinstance(part, (int, np.integer)) or part % width:
      return RELAXED
    view = self.data_view
    if view is None:
      return RELAXED
    strides, lowers = view.get_dim_strides(), view.get_dim_offsets()
    if len(index) != len(strides):
      return RELAXED

    def constant(x):
      if isinstance(x, (int, np.integer)):
        return int(x)
      if isinstance(x, Immediate):
        return int(x._value)
      if isinstance(x, VarOffset):
        inner = constant(x.variable)
        return None if inner is None else inner + x.offset
      return None

    for idx, stride, lower in zip(index, strides, lowers):
      lead = unwrap_lead(idx)
      if lead is not None:
        li, shift = lead
        if li._vaddr is not None:
          # A computed address is a number this cannot see, so nothing about
          # it is provable; a wide access over it would claim an alignment it
          # has no argument for.
          return RELAXED
        if li.width == width:
          if ((shift - lower) * stride) % width:
            return RELAXED
          continue
      inner, shift = idx, 0
      while isinstance(inner, VarOffset):
        shift += inner.offset
        inner = inner.variable
      if isinstance(inner, VecIndex):
        base = constant(inner.value)
        if base is None or ((base + shift - lower) * stride) % width:
          return RELAXED
        continue
      if stride % width == 0:
        continue
      value = constant(idx)
      if value is None or ((value - lower) * stride) % width:
        return RELAXED
    return need

  def _linear_claim(self, index, vec: int):
    """The alignment this linearized access can prove, in bytes.

    `None` for a scalar access: there is no cast, so there is nothing to
    prove, and the verifier only asks of wide ones.  For a wide one the
    answer combines the two facts that make the cast legal -- how far the
    base is aligned, and how far into it the hop starts.

    The offset term is the one that is easy to forget.  A 16-byte aligned
    base does not make `&buf[i]` 16-byte aligned for every `i`; the hop
    offsets `plan_hops` produces are multiples of `threads * width`, which
    carries it, but a caller that picked an offset by hand would not, and
    this is where that shows up rather than at runtime.
    """
    if vec == 1:
      return None
    elem = self.get_fptype().size()
    base = self.linear_align_bytes()
    if self.stype == SymbolType.Register:
      # `RELAXED`, not a number.  A private address cannot be made to name a
      # contiguous 16 bytes -- AMDGPU interleaves the lanes at dword
      # granularity -- so there is no alignment to prove here and demanding
      # one would only force an `alignas` that pads the scratch frame without
      # buying a wide transfer.  The access is spelled with the relaxed
      # vector type instead, which is well-defined at element alignment.
      return RELAXED
    # `index + threadIdx.x * vec`: the lane term is a multiple of `vec` by
    # construction, so only the base offset can break the alignment.
    off = index if isinstance(index, int) else None
    if off is None:
      # A symbolic offset proves nothing.  Answering the element size makes
      # `verify` reject any wide access built on one, which is the intent:
      # the width was chosen somewhere that could not see the offset.
      return elem
    if off == 0:
      return base
    byte_off = off * elem
    return min(base, byte_off & -byte_off)   # largest power of two dividing it

  def linear_align_bytes(self) -> int:
    """How far the base of a linearized access is *provably* aligned, in bytes.

    Provably.  An answer of `elem.size()` is not "4-byte aligned", it is "no
    promise beyond the element", and `widths_for` turns both into the same
    permission: width 1 only.  That asymmetry is deliberate and is the same
    one `lane_span` makes by raising instead of returning 1 -- an unproven
    alignment and a natural one are the same number and opposite facts, and
    the reinterpret cast a wide access needs must not be reachable by
    defaulting.

    Where the promises come from:

    * **Global/Data**: whatever the frontend attached.  `yateto.py` sets 16
      when the memory layout reports an aligned stride, 0 otherwise, and 0
      has to mean unknown rather than "unaligned" -- a batched tensor's base
      moves by the batch stride, so a promise about element 0 of matrix 0 is
      only a promise about every matrix if the stride carries it, which is
      exactly what `alignedStride()` reports.
    * **SharedMem/Scratch**: 16, and not by assumption -- the allocator
      starts every buffer in either arena on 16 bytes for this reason
      (`pir.allocate.SHARED_ALIGN_BYTES`), so the property holds however the
      windows were requested.
    * **Register**: the element size, and that is not a limitation to work
      around.  A register array is in the private address space, which
      AMDGPU interleaves per lane at dword granularity, so no alignment of a
      private address makes a wide access contiguous -- and in the case that
      matters the array is promoted and has no address.  A wide *register*
      access is therefore spelled with the relaxed vector type instead of
      demanding an alignment, and the width is decided by the other end.
    """
    elem = self.get_fptype().size()
    if self.stype in (SymbolType.SharedMem, SymbolType.Scratch):
      return max(elem, 16)
    if self.stype in (SymbolType.Global, SymbolType.Data, SymbolType.Batch):
      promised = max(elem, getattr(self.obj, 'alignment', 0) or 0)
      return _held_by_address(self.obj, promised, elem)
    return elem

  def start_align_bytes(self) -> int:
    """How far the first number of each element of a tensor in global memory
    is provably aligned, in bytes: as far as each of its columns
    (`linear_align_bytes`), or as far as the layout says an element starts
    (`Tensor.start_alignment`, `Tensor.padded`)."""
    elem = self.get_fptype().size()
    start = (max(getattr(self.obj, 'start_alignment', 0) or 0,
                 getattr(self.obj, 'padded', 0))
             if self.stype is SymbolType.Global else 0)
    return max(self.linear_align_bytes(),
               _held_by_address(self.obj, start, elem) if start else 0)

  def clone(self):
    cloned = Symbol(self.name, self.stype, self.obj)
    cloned.data_view = deepcopy(self.data_view)
    cloned.datatype = self.datatype
    cloned.layout = self.layout
    cloned.linear_runs = self.linear_runs
    cloned._users = [user for user in self._users]
    cloned.lead_dims = [ld for ld in self.lead_dims]
    cloned.lead_axes = self.lead_axes
    return cloned

  def get_fptype(self):
    """Resolve this symbol's floating-point type.

    .. deprecated::
        Callers should pass an explicit :class:`Datatype` through their
        own context rather than reaching into the symbol. This wrapper
        will be removed once the backend's instruction templates have
        been threaded with explicit dtype arguments.

    Resolution order is ``self.datatype`` first, then the underlying
    tensor object's ``datatype``. A missing datatype raises a
    descriptive error — that case almost always means a synthetic
    operand (e.g. the scalar constructed inside ``GemmDescr.__init__``
    for ``alpha != 1``) was built without a ``datatype=`` keyword.
    """
    if self.datatype is not None:
      return self.datatype
    if self.obj is not None and getattr(self.obj, 'datatype', None) is not None:
      return self.obj.datatype
    obj_descr = repr(self.obj) if self.obj is not None else 'None'
    raise GenerationError(
        f"Symbol {self.name!r} has no datatype set. "
        f"Underlying object: {obj_descr}. "
        f"Either pass datatype= when constructing the Tensor or set "
        f"Symbol.datatype explicitly before code generation."
    )

  def address(self):
    if self.stype == SymbolType.Scalar:
      return f'&{self.name}'
    else:
      return f'{self.name}'

  def build_address(self, writer, context: Context, index, shift=None):
    """The address as IR values instead of a string.

    Same arithmetic as `access_address` --- sum of `(index - offset) * stride`
    --- but as nodes, so `fold` removes the `- 0` and `* 1` terms the string
    path writes out, CSE shares subexpressions between the loads of one body,
    and LICM can lift the loop-invariant part.

    `shift`, a run-time addend, joins the terms that vary before the constant
    ones: `(lane + shift) + 56 * k` is one base for every step of a run and an
    immediate offset each, where `(lane + 56 * k) + shift` is a base per step.
    LLVM does not reassociate the second into the first -- with it,
    local_flux at b = 80 on gfx942 computes a 64-bit address for each of its
    global loads.
    """
    # Bound here, under a name of its own: the register branch below unpacks
    # the *slicing* shift into `shift`, and reading the parameter after it
    # would add that as a second addend -- `r0[k - 16]` in
    # `bbox_shared_lower`.
    addend = shift
    def arith(name, a, b, py):
      # fold right here when both sides are numbers: an address that is fully
      # static should be a literal in the generated source, not a temporary
      # that `fold` collapses and `pin` then has to keep alive
      if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(py(a, b))
      return writer.op(name, INDEX, a, b, hint='a')

    def term(var, offset, stride, lead=False):
      v = (var if isinstance(var, (str, int, float, np.int64))
           else (var.build_nonlead(writer, context) if lead
                 else var.build(writer, context)))
      # a slicing offset can push the subtracted constant negative; emitting
      # `x - -3` is legal C but pointless, so pick the operator to match
      if offset > 0:
        v = arith('sub', v, offset, lambda x, y: x - y)
      elif offset < 0:
        v = arith('add', v, -offset, lambda x, y: x + y)
      if stride != 1:
        v = arith('mul', v, stride, lambda x, y: x * y)
      return v

    element = None
    if self.stype in (SymbolType.Global, SymbolType.Batch, SymbolType.SharedMem):
      triples = list(zip(index, self.data_view.get_dim_offsets(),
                         self.data_view.get_dim_strides()))
      if self.stack() > 1:
        # The stack's index picks the element's pointer, and is not part of
        # the address in its memory (`StackedAddress`).
        var, off, _ = triples.pop()
        element = term(var, off, 1)
      blocks = self._row_blocks(index, writer)
      if blocks is None:
        parts = [term(var, off, st) for var, off, st in triples]
      else:
        # Row `r` of column `c` in its block of rows (`Tensor.row_blocks`):
        # `r mod rows + rows c + rows columns (r div rows)`, the three terms
        # of `r + height c`, the first and the last both of `r` -- the
        # remainder as `r - rows (r div rows)`, of the one quotient.  As
        # `r % rows` beside it, ptxas (CUDA 12.4, sm_90a) held SeisSol's
        # face traces at 185 registers where this form takes 144 (o6, F32),
        # and spilled 388 bytes where this one spills none (o6, F64).
        rows, columns = blocks
        (r, r_off, _), (c, c_off, _) = triples
        r, c = term(r, r_off, 1), term(c, c_off, 1)
        block = arith('div', r, rows, lambda x, y: x // y)
        parts = [arith('sub', r, arith('mul', block, rows, lambda x, y: x * y),
                       lambda x, y: x - y),
                 arith('mul', c, rows, lambda x, y: x * y),
                 arith('mul', block, rows * columns, lambda x, y: x * y)]
    elif self.stype in (SymbolType.Register, SymbolType.Scratch):
      parts = []
      stride = 1
      offsets = self.data_view.get_dim_offsets()
      simd = _explicit_simd_writer(writer)
      # What a cell of the image is: one number in a thread's own array, and
      # every lane's under an explicit vector, side by side.  Side by side
      # whichever dimension lies on the lanes: an access is a run of the image,
      # and behind the rows of another dimension the lanes' numbers would lie
      # that many apart.
      cell = (self.data_view.lead_lanes(simd, self.num_threads)
              if self.lead_dims else 1)
      for i in range(self.data_view.rank()):
        lead = unwrap_lead(index[i])
        if lead is not None:
          lead_index, shift = lead
          self._check_lanes(i, lead_index, simd)
          block = self.lead_block(i)
          slot_shift, lane_shift = DataView.split_lead_shift(
              shift, block, lead_index.width)
          assert simd or lane_shift == 0, (
              f'{self.name}: lead-dimension slicing offset {shift} is not a '
              f'multiple of {block}; only whole thread-blocks can '
              f'be applied to a register-resident operand')
          # address = index - lower + shift, and on the lead dimension the
          # first two live in units of whole slots.  So does the shift, except
          # for the lanes it leaves over -- those are a displacement *within*
          # the cell, which only exists where a cell is more than one entry
          # long.
          parts.append(term(lead_index,
                            offsets[i] // block - slot_shift,
                            stride * cell, lead=True))
          if lane_shift:
            if lane_shift + lead_index._block > block and stride > 1:
              raise InternalError(
                  f'{self.name}: {lead_index._block} lanes from lane '
                  f'{lane_shift} on end in the next cell of dimension {i}, '
                  f'and {stride} cells of the dimensions ahead of it lie '
                  f'between the two')
            parts.append(lane_shift)
          stride *= self.data_view.get_dim_slots(i, block, self.lead_width)
        elif simd and i in self.lead_dims:
          # One element of the distributed dimension by its number, which a
          # loop counts: what a sum over the lanes is stored to, an element
          # after the other (`ReductionInstruction._image_axis`).  It lies in
          # its slot's cell, at its lane's place there.
          #
          # A number of the generator's own only arises from a peeled tail,
          # and an explicit vector peels none: it takes a shorter vector
          # (`LeadLoop._narrow`).
          if isinstance(index[i], (int, np.integer, Immediate)):
            raise InternalError(
                f'{self.name}: one element of dimension {i} by itself, which '
                f'an explicit vector holds with the other lanes\'')
          block = self.lead_block(i)
          first = offsets[i] // block
          if stride == 1:
            # Where one cell follows the other that is the number itself.
            parts.append(term(index[i], first * block, 1, lead=True))
          else:
            number = term(index[i], 0, 1, lead=True)
            slot = arith('sub', arith('div', number, block,
                                      lambda x, y: x // y),
                         first, lambda x, y: x - y)
            parts += [arith('mul', slot, stride * cell, lambda x, y: x * y),
                      arith('rem', number, block, lambda x, y: x % y)]
          stride *= self.data_view.get_dim_slots(i, block, self.lead_width)
        elif (i in self.lead_dims
              and isinstance(index[i], (int, np.integer))):
          # A *fixed element* of the distributed dimension, which
          # `unwrap_lead` does not recognize -- it looks for a `LeadIndex`,
          # and this is a bare integer.  The branch below would treat the
          # index as an ordinary coordinate and take it as the register
          # address unchanged: a store to element 34 of a 35-row operand
          # would write `r[34]` into an array with eight floats per lane.
          #
          # A fixed lead element only arises from a peeled tail.  `load`
          # resolves it the same way and this is its other half, so a peeled
          # element is written and read at the same place.
          #
          # No guard: each lane has its own array, so the lanes that do not
          # own the element write their own copy and nothing reads it back --
          # the owner is picked by the `readlane` on the way out.
          w = self.lead_width
          block = self.lead_block(i)
          slot = (int(index[i]) // w) // block
          parts.append(term(w * slot + int(index[i]) % w,
                            offsets[i] // block, stride, lead=True))
          stride *= self.data_view.get_dim_slots(i, block, self.lead_width)
        else:
          parts.append(term(index[i], offsets[i], stride * cell, lead=True))
          stride *= self.data_view.get_dim_size(i)
    else:
      raise NotImplementedError('Not supposed to be called')

    if addend is not None:
      parts = ([p for p in parts if not isinstance(p, (int, np.integer))]
               + [addend]
               + [p for p in parts if isinstance(p, (int, np.integer))])
    total = parts[0] if parts else 0
    for p in parts[1:]:
      total = arith('add', total, p, lambda x, y: x + y)
    if element is not None:
      return StackedAddress(total, element)
    return total

  def address_value(self, writer, context: Context,
                    index: List[Union[str, int, Immediate, Variable, LeadIndex]],
                    shift=None):
    """The address as an operand, not as a name inside a string.

    `access_address` pins its result, because the name is interpolated into
    raw text that the IR cannot see into: unpinned, folding would rewrite the
    value the text still refers to by name.  An address handed to `Op.LOAD` or
    `Op.STORE` is a real operand, so the pin is not only unnecessary, it is
    the thing standing between the address arithmetic and every pass that
    could improve it --- the same `i * 18 + j` recomputed at sixteen loads
    stays sixteen computations while it is pinned.

    `shift` is a run-time addend, in elements (`load`'s).
    """
    return self.build_address(writer, context, index, shift=shift)

  def access_address(self, context: Context, index: List[Union[str, int, Immediate, Variable, LeadIndex]], writer=None, out=None):
    if self.stack() > 1:
      # An address alone does not reach an element of a stack: the pointer
      # it goes through depends on the element (`access`, `StackedAddress`).
      raise InternalError(
          f'{self.name}: the address into a stacked operand asked for alone')
    if writer is not None:
      # the result's name goes into raw text, so pin it against DCE and folding
      v = writer.pin(self.build_address(writer, context, index))
      if out is not None:
        out.append(v)
      return str(v)
    if self.stype == SymbolType.Global or self.stype == SymbolType.Batch or self.stype == SymbolType.SharedMem:
      writevar = lambda var: f'{var}' if isinstance(var, (str, int, float, np.int64)) else var.write(context)
      # lead_dim + nonlead_dim
      # TODO: really ref self.obj.bbox.lower() here?
      # self.obj.bbox.lower()
      writeOffset = lambda i,var,offset,stride: f"({writevar(var)} - {offset}) * {stride}"
      blocks = self._row_blocks(index)
      if blocks is not None:
        # `build_address`'s three terms (`Tensor.row_blocks`).
        rows, columns = blocks
        r, c = (f'({writevar(var)} - {offset})' for var, offset in
                zip(index, self.data_view.get_dim_offsets()))
        return (f'{r} - {r} / {rows} * {rows} + {c} * {rows} + '
                f'{r} / {rows} * {rows * columns}')
      dimstr = " + ".join(writeOffset(i,var,offset,stride) for i, (var, offset, stride) in enumerate(zip(index, self.data_view.get_dim_offsets(), self.data_view.get_dim_strides())))
      return dimstr if len(dimstr) > 0 else "0"
    if self.stype == SymbolType.Register or self.stype == SymbolType.Scratch:
      writevar = lambda var: f'{var}' if isinstance(var, (str, int, float, np.int64)) else var.write_nonlead()
      def writeOffset(var, offset, stride):
        if offset > 0:
          return f"({writevar(var)} - {offset}) * {stride}"
        elif offset < 0:
          return f"({writevar(var)} + {-offset}) * {stride}"
        return f"({writevar(var)}) * {stride}"
      terms = []
      stride = 1
      offsets = self.data_view.get_dim_offsets()
      for i in range(self.data_view.rank()):
        lead = unwrap_lead(index[i])
        if lead is not None:
          lead_index, shift = lead
          self._check_lanes(i, lead_index)
          block = self.lead_block(i)
          # Unconditional here, unlike the structured path above: this is the
          # SPMD spelling, where a lane is a thread and a sub-slot shift is a
          # shuffle.  An explicitly vectorized kernel does not reach it.
          assert shift % block == 0, (
              f'{self.name}: lead-dimension slicing offset {shift} is not a '
              f'multiple of {block}; only whole thread-blocks can '
              f'be applied to a register-resident operand')
          terms.append(writeOffset(lead_index,
                                   offsets[i] // block - shift // block,
                                   stride))
          stride *= self.data_view.get_dim_slots(i, block, self.lead_width)
        elif (i in self.lead_dims
              and isinstance(index[i], (int, np.integer))):
          # A *fixed element* of the distributed dimension.  The branch below
          # would treat the index as an ordinary coordinate and take it as the
          # register address unchanged -- so a store to element 34 of a 35-row
          # operand would write `r[34]` into an array with eight floats per
          # lane.
          #
          # A fixed lead element only arises from a peeled tail.  The
          # resolution is the one `load` uses for the same case, and it lives
          # here so both go through it: the element first divides by the
          # blocking, then distributes, and the remainder picks the component
          # inside the lane's vector.
          #
          # No guard.  Each lane has its own array, so the lanes that do not
          # own the element write their own copy and nothing reads it back --
          # the owner is selected by the `readlane` on the way out.
          w = self.lead_width
          block = self.lead_block(i)
          slot = (int(index[i]) // w) // block
          comp = int(index[i]) % w
          terms.append(writeOffset(w * slot + comp,
                                   offsets[i] // block, stride))
          stride *= self.data_view.get_dim_slots(i, block, self.lead_width)
        else:
          terms.append(writeOffset(index[i], offsets[i], stride))
          stride *= self.data_view.get_dim_size(i)
      dimstr = " + ".join(terms)
      return dimstr if len(dimstr) > 0 else "0"
    raise NotImplementedError('Not supposed to be called')

  def access(self, context: Context, index: List[Union[str, int, Immediate, Variable, LeadIndex]], writer=None, out=None):
    name = self.name
    if self.stack() > 1:
      # Through the pointer of the element the stack's index names, which the
      # text names; the statement takes it as an operand, so that it is
      # ordered behind the pointer's definition.
      if writer is None:
        raise InternalError(f'{self.name}: a stacked operand addressed as text '
                            f'outside a body')
      at = self.build_address(writer, context, index)
      binding = self.stacked_binding(writer, at.element)
      address = writer.pin(at.address) if not isinstance(
          at.address, (int, np.integer)) else at.address
      if out is not None:
        out.append(binding)
        if not isinstance(address, (int, np.integer)):
          out.append(address)
      return f'{self.stacked_spelling(binding)}[{address}]'
    if self.stype == SymbolType.Global or self.stype == SymbolType.Batch or self.stype == SymbolType.SharedMem or self.stype == SymbolType.Register or self.stype == SymbolType.Scratch:
      return f'{name}[{self.access_address(context, index, writer, out)}]'
    if self.stype == SymbolType.Scalar:
      return f'{name}'
    if self.stype == SymbolType.Data:
      return self.get_fptype().literal(self.obj.value(index))

  def _lead_rows(self, lead, end) -> range:
    """The rows the lanes are at for the lead index `lead`, of a dimension
    that ends at `end`: `LeadIndex.elements`, by the tensor's own count.

    A slot that a loop counts names none before the loop runs, and stands for
    every one at once: from the first to the one that reaches `end`.
    """
    held = lead.elements()
    if held is not None:
      return range(*held)
    wide = lead._block * lead._width
    shift = lead.offset()
    return range(shift, shift + -(-(end - shift) // wide) * wide)

  def _data_end(self, lead, end) -> int:
    """The row behind the last one that a read at the lead index `lead` finds
    data in, of a dimension that ends at `end`.

    Past the data a read of memory is held off the lanes (`LeadIndex.valid`),
    and they have zeros.  One that goes by the rows its operand has numbers
    in has to leave out those behind the data itself: `T[0:5] = B X` reads no
    cell of a `B` of eight rows in the last three.
    """
    if lead.valid is None:
      return end
    held = lead.elements()
    if held is None:
      raise InternalError(
          f'{self.name}: {lead.valid} of the lanes read data at a slot a loop '
          f'counts, and which rows these are is asked for as the cells are '
          f'picked')
    return min(end, held[0] + lead.valid * lead.width)

  def _encode_lead_values(self, runIdx, writer, context: Context, index, leadidx):
    """Numbers in the code along the lead index: one per lane, chosen by it.

    Every other index is a number by now; the lead index is not -- it is the
    lane's.  The entry at `runIdx` as it stands is row 0's, and reading that
    would give every lane row 0's number.  So each row that has a number is a
    literal, and the lane whose row it is selects it; a row with none, or a
    zero, leaves the lane at zero.  Selects, not a branch: the condition
    differs across the lanes.
    """
    fp = ScalarType(self.get_fptype())
    lead = index[leadidx]
    offset = self.data_view.get_dim_offsets()[leadidx]
    end = self._data_end(lead,
                         offset + self.data_view.get_dim_size(leadidx))
    idxvar = writer.op('sub', INDEX, lead.row(writer, context), offset,
                       hint='idx')
    # the box's rows that are a lane's, as the sparse runs below bound them
    lanes = self._lead_rows(lead, end)
    wrote = None
    for i in range(max(offset, lanes.start), min(end, lanes.stop)):
      runIdx[leadidx] = i
      value = self.obj.value(runIdx)
      if value is None or value == 0:
        continue
      cond = writer.op('eq', BOOL, idxvar, i - offset, hint='cond')
      other = (wrote if wrote is not None else writer.const(0.0, fp))
      wrote = writer.op('select', fp, cond, writer.const(value, fp), other,
                        hint='masked')
    runIdx[leadidx] = 0
    return wrote

  @staticmethod
  def _lanes_in_rows(writer, context: Context, lead, offset, first, end):
    """Which lanes are at a row from `first` up to `end`, both counted from
    the view's first row `offset`: by the row each lane is at, not by the one
    the address starts at (`LeadIndex.row`)."""
    at = writer.op('sub', INDEX, lead.row(writer, context), offset,
                   hint='idx')
    cond1 = writer.op('ge', BOOL, at, first)
    cond2 = writer.op('lt', BOOL, at, end)
    return writer.op('and', BOOL, cond1, cond2, hint='cond')

  @staticmethod
  def _trips(x, writer) -> Optional[range]:
    """The entries of its dimension that the index `x` is at, one trip of its
    loop after the other; None where nothing says what the loop counts."""
    if isinstance(x, Immediate):
      x = x._value
    if isinstance(x, (int, np.integer)):
      return range(int(x), int(x) + 1)
    if isinstance(x, VarOffset):
      trips = Symbol._trips(x.variable, writer)
      return trips and range(trips.start + x.offset, trips.stop + x.offset,
                             trips.step)
    if isinstance(x, Variable) and x._value is not None:
      return writer.counted.get(x._value.id)
    return None

  def _window(self, index, leadidx, writer, rows: range):
    """The box that a read at `index` goes through, `rows` of the dimension
    on the lanes, as its corners; None where that is not known, or reaches
    past what this symbol holds of the tensor."""
    window = [rows if d == leadidx else self._trips(x, writer)
              for d, x in enumerate(index)]
    box = self.data_view.get_bbox()
    if any(not w or w.step < 1 or w[0] < l or w[-1] >= u
           for w, l, u in zip(window, box.lower(), box.upper())):
      return None
    return [w[0] for w in window], [w[-1] + 1 for w in window]

  def _data_rows(self, lead, leadidx) -> range:
    """The rows that a read at the lead index `lead` finds data in, of the
    dimension `leadidx`, by the tensor's own count (`_data_end`)."""
    first = self.data_view.get_dim_offsets()[leadidx]
    return range(first, self._data_end(
        lead, first + self.data_view.get_dim_size(leadidx)))

  def _runs(self, writer, lead, leadidx, lower, upper):
    """The runs of rows that a sparse tensor stores of a box
    (`SparsityPattern.runs_in`).  Where a lane, or the vector that all of
    them are, takes several rows by one read, they lie side by side."""
    return self.obj.spp.runs_in(
        lower, upper, leadidx,
        apart=lead.width == 1 and not _explicit_simd_writer(writer))

  def _read_runs(self, writer, context: Context, index, leadidx, box, runs):
    """What a sparse tensor holds at `index`, whose entry `leadidx` lies on
    the lanes: a load for each of the `runs` of rows that are stored of the
    `box` the index goes through, its lower and its upper corner.  None where
    it stores none."""
    # The pattern is asked in the tensor's own rows, which is what the
    # index counts as well.  The runs, and the bounds they are held
    # against, count from the box's first row, `offset`.
    lead = index[leadidx]
    rows = self._data_rows(lead, leadidx)
    offset = rows.start
    # The lead dimension's own index, not an address: what follows
    # compares it against plain dimension bounds -- the run's `rngS`
    # and `rngE`, and the lane block's `bndS` and `bndE` -- so it has
    # to be counted in elements of that dimension.  `build_address`
    # answers a different question, over the whole index tuple and
    # with each term already scaled by its stride.
    strindex = lead.build(writer, context)
    if not runs:
      return None
    # The layout of what these loads produce is the layout of the
    # lead index, so it is asked of the index tuple.  The address is
    # derived from it and carries no layout of its own.
    idxvar = writer.op('sub', INDEX, strindex, offset, hint='idx')

    # What follows sorts the runs into those that cover the lane
    # block, those that clip it and those that miss it, against the
    # block's bounds.  A slot that is a loop induction variable has
    # none until the loop runs, so the bounds are those of every
    # slot at once: a run then clips, and is chosen per lane by its
    # condition at run time, which is exact for any slot.
    held = lead.elements()
    lanes = self._lead_rows(lead, rows.stop)
    bndS, bndE = lanes.start - offset, lanes.stop - offset
    fp = ScalarType(self.get_fptype())
    layout = layout_of(index, self.num_threads)
    wrote = None
    for run in runs:
      rngS, rngE = run.first - offset, run.end - offset
      # The entry of row `offset` in the run's own terms, and from there one
      # sum for each row and each trip of the loops.
      step = run.steps[leadidx]
      others = [(x, s, l, u - 1) for d, (x, s, l, u)
                in enumerate(zip(index, run.steps, *box)) if d != leadidx and s]
      start = run.place - rngS * step
      at = idxvar if step == 1 else writer.op('mul', INDEX, idxvar, step,
                                              hint='a')
      validx = writer.op('add', INDEX,
                         start - sum(s * l for _, s, l, _ in others), at)
      for x, s, _, _ in others:
        x = x.build(writer, context)
        validx = writer.op('add', INDEX, validx, x if s == 1 else
                           writer.op('mul', INDEX, x, s, hint='a'), hint='a')

      if rngS <= bndS and rngE >= bndE:
        assert wrote is None
        wrote = writer.load(self, validx, type_=fp, hint='data',
                            layout=layout)
      elif rngE > bndS and rngS < bndE:
        # A run that only clips the lane block is a choice per lane,
        # and how it is spelled decides what it costs.  An if/else
        # branches, and on a band operand that comes to 144 more
        # branches than the dense build of the same shape, all inside
        # the inner loop.  A select is a ternary, which predicates.
        #
        # The price is that the load is issued on every lane, so it
        # has to be in bounds even where its value is discarded.
        # Where it is runs over `idx` across the whole block and over
        # the trips of the loops, and the ends of that are known here:
        # when they stay inside the stored region nothing more is
        # needed, and when they do not the branch is what keeps the
        # read legal.
        ends = [(step * bndS, step * (bndE - 1))] + [
            (0, s * (u - l)) for _, s, l, u in others]
        lo, hi = (start + sum(f(e) for e in ends) for f in (min, max))
        # a register image has a size and no storage; one of neither
        # takes the branch
        volume = (self.obj.storage_volume()
                  if hasattr(self.obj, 'storage_volume')
                  else getattr(self.obj, 'size', None))
        if volume is not None and 0 <= lo and hi < volume:
          cond = self._lanes_in_rows(writer, context, lead, offset,
                                     rngS, rngE)
          local_load = writer.load(self, validx, type_=fp, hint='data',
                                   layout=layout)
          other = wrote if wrote is not None else writer.const(0.0, fp)
          wrote = writer.op('select', fp, cond, local_load, other,
                            hint='masked')
        elif getattr(writer, '_explicit_simd', lambda: False)():
          # The lanes are one vector there and the condition is a mask,
          # on which nothing branches.  The vector is read as far as the
          # run goes, zeros elsewhere, as at the ends of a window
          # (`_valid_access`): the lanes of the run are known here.
          if held is None:
            raise GenerationError(
                f'{self.name}: rows {rngS} to {rngE - 1} are stored in '
                f'one run and would be read a block at a time, in a '
                f'loop over the blocks, past the end of what is '
                f'stored. The explicit vector has no read for that.')
          local_load = writer.load(self, validx, type_=fp, hint='data',
                                   head=max(rngS - bndS, 0),
                                   valid=min(rngE - bndS, lead._block),
                                   layout=layout)
          if wrote is not None:
            cond = self._lanes_in_rows(writer, context, lead, offset,
                                       rngS, rngE)
            local_load = writer.op('select', fp, cond, local_load, wrote,
                                   hint='masked')
          wrote = local_load
        elif context.get_user_options().split_predicated_load:
          # No branch where the target's compiler breaks one
          # (`Options.split_predicated_load`).  Every lane reads, the
          # ones outside the run the first number of the storage, and
          # what they take instead counts: the zero the operand has in
          # their row, or what an earlier run gave them.
          cond = self._lanes_in_rows(writer, context, lead, offset,
                                     rngS, rngE)
          local_load = writer.load(self, validx, type_=fp, hint='data',
                                   layout=layout, predicate=cond,
                                   unstored=True)
          wrote = (local_load if wrote is None
                   else writer.op('select', fp, cond, local_load, wrote,
                                  hint='masked'))
        else:
          cond = self._lanes_in_rows(writer, context, lead, offset,
                                     rngS, rngE)
          sel = writer.if_else(cond, (fp,))
          with sel.then():
            sel.yield_(writer.load(self, validx, type_=fp, hint='data',
                                   layout=layout))
          with sel.otherwise():
            sel.yield_(writer.const(0.0, fp) if wrote is None else wrote)
          wrote = sel.result
    return wrote

  def encode_values(self, pos, runIdx, writer, context: Context, index: List[Union[str, int, Immediate, Variable, LeadIndex]], nontemp, leadidx):
    wrote = None
    if pos == 0 and leadidx is not None and self.stype != SymbolType.Data:
      # Where all that the loops around this read go through is stored at
      # places one address reaches, that is read and no entry is picked.
      box = self._window(index, leadidx, writer,
                         self._data_rows(index[leadidx], leadidx))
      runs = box and self._runs(writer, index[leadidx], leadidx, *box)
      if runs is not None:
        return self._read_runs(writer, context, index, leadidx, box, runs)
    if pos == len(index):
      if self.stype == SymbolType.Data and leadidx is not None:
        wrote = self._encode_lead_values(runIdx, writer, context, index,
                                         leadidx)
      elif self.stype == SymbolType.Data:
        # constant value (data) load

        value = self.obj.value(runIdx)
        if value is not None:
          wrote = writer.const(value, ScalarType(self.get_fptype()))
          # writer(f'{variable} = {self.get_fptype().literal(value)};')
      else:
        # TODO: unite with access_address
        if leadidx is None:
          # scalar load

          value = self.obj.linear_index(runIdx)
          if value is not None:
            # No lead index: one entry at a constant address, the same in
            # every lane -- replicated, which is what `layout_of` answers for
            # a thread-independent index.  `None` would say *unknown*, and the
            # ESIMD emitter cannot type an unknown value.
            wrote = writer.load(self, value,
                             type_=ScalarType(self.get_fptype()), hint='data',
                             layout=SCALAR_LAYOUT)
            # writer.access_stmt(f'{variable} = {self.name}[{value}];', self, Effect.READ)
        else:
          # SIMD block-aligned sparsity
          lower, rows = list(runIdx), self._data_rows(index[leadidx], leadidx)
          upper = [x + 1 for x in runIdx]
          lower[leadidx], upper[leadidx] = rows.start, rows.stop
          wrote = self._read_runs(
              writer, context, index, leadidx, (lower, upper),
              self._runs(writer, index[leadidx], leadidx, lower, upper))
    else:
      if isinstance(index[pos], (int, np.int32, np.int64)):
        runIdx[pos] = index[pos]
        wrote = self.encode_values(pos + 1, runIdx, writer, context, index, nontemp, leadidx)
      elif isinstance(index[pos], Immediate):
        runIdx[pos] = index[pos]._value
        wrote = self.encode_values(pos + 1, runIdx, writer, context, index, nontemp, leadidx)
      elif pos == leadidx:
        wrote = self.encode_values(pos + 1, runIdx, writer, context, index, nontemp, leadidx)
      else:
        # unroll one dimension (speculatively), over the box's entries of it
        offset = self.data_view.get_dim_offsets()[pos]
        for i in range(self.data_view.get_dim_size(pos)):
          runIdx[pos] = offset + i

          with writer.speculative() as spec:
            if isinstance(index[pos], (str, int, float, np.int64)):
              idxvar = index[pos] - offset
            else:
              # This dimension's own index, compared against its own range --
              # not the address of the lead index, which is a different
              # dimension and not a list to form an address from.
              strindex = index[pos].build(writer, context)
              idxvar = writer.op('sub', INDEX, strindex, offset, hint='idx')
            cond = writer.op('eq', BOOL, idxvar, i, hint='cond')

            if (isinstance(index[pos], LeadIndex)
                and not _explicit_simd_writer(writer)
                and context.get_user_options().split_predicated_load):
              # One of two dimensions on the lanes (`Options.lead_split`): the
              # condition is a lane's own, and so no branch, as for a run.
              # What is read here is at a number, which every lane may read.
              fp = ScalarType(self.get_fptype())
              wrote_here = self.encode_values(pos + 1, runIdx, writer, context, index, nontemp, leadidx)
              if wrote_here is None:
                spec.discard()
              else:
                chosen = writer.op('select', fp, cond, wrote_here,
                                   (wrote if wrote is not None
                                    else writer.const(0.0, fp)),
                                   hint='masked')
            else:
              # The condition is this dimension's index, the same on every lane,
              # so a branch is right; what comes out of it is spread the way the
              # load in it is, and the explicitly vectorized emitter needs to be
              # told so to declare it.
              sel = writer.if_else(cond, (ScalarType(self.get_fptype()),),
                                   layouts=(layout_of(index, self.num_threads),))

              with sel.then():
                wrote_here = self.encode_values(pos + 1, runIdx, writer, context, index, nontemp, leadidx)
                if wrote_here is None:
                  spec.discard()
                  sel.yield_(writer.const(0.0, ScalarType(self.get_fptype())))
                else:
                  sel.yield_(wrote_here)
              with sel.otherwise():
                if wrote is None:
                  sel.yield_(writer.const(0.0, ScalarType(self.get_fptype())))
                else:
                  sel.yield_(wrote)
              chosen = sel.result

          if wrote_here is not None:
            wrote = chosen

    return wrote

  def _linear_read_layout(self, index, vec, threads):
    """The distribution of a linear run as it is read.

    What the fill recorded (`_record_linear_layout`), where this image was
    filled here.  A global operand was not: it is read straight into a
    register image, and the read leaves the very distribution the fill then
    records for its destination -- lane `t` holds `index + t * vec` onward,
    `LaneAxis(threads, 1)` -- so the loader, which knows `threads`, passes it,
    and the claim is made under the same condition as the fill's.  A copy in
    shared memory is read the same way, by the lanes of a multiplication,
    whichever lanes filled it: the whole block's for a constant of the batch.

    `None` for a global read would cost precision under SPMD and be an
    IRError under ESIMD: a declaration cannot be written without the
    distribution (`damageCellIntegral` at k_roll 4, 16 lanes, lead_vectorize).
    """
    if (threads is None
        or self.stype not in (SymbolType.Global, SymbolType.SharedMem)
        or not isinstance(index, int) or index % (threads * vec) != 0):
      return self.layout
    from tensorforge.backend.pir.core import LaneAxis, RegisterLayout
    return RegisterLayout((LaneAxis(threads, 1),))

  def load_linear(self, writer, context: Context, variable, index, vec = 1,
                  threads=None, limit=None):
    addrs = []
    if self.stype == SymbolType.Register:
      addr = index // self.num_threads
    else:
      addr = _linear_addr(context, index, vec, limit)
    access = f'{self.name}[{addr}]'

    if variable is None:
      # Structured: the consumer takes the value rather than a name it
      # allocated beforehand.  Same seam as `load`, and the reason is the
      # same -- an operand handed to a vendor intrinsic has to have a
      # definition point, or the def-use edge to this read does not exist.
      buf = self.pir_buffer(writer)
      if buf is not None and hasattr(writer, 'load'):
        # Addressed rather than named, the pair to `store_linear`.  Two
        # structured mechanisms serve here: `load_expr` wraps a string in a
        # value so the def-use edge exists, and `load` makes the buffer an
        # operand so the *access* is known too.  The second subsumes the
        # first wherever the buffer is a value in this body.
        #
        # `addr` rather than a formula rebuilt here: the *register* address,
        # `index // self.num_threads`, is wrong for the shared symbols this
        # branch takes too, whose `num_threads` is None.  One address,
        # computed once, for whichever branch runs.
        #
        # The layout claim is carried across unchanged: it is recorded by
        # the fill in `_record_linear_layout` and only reported here, since
        # neither address has a lane term to derive one from.
        #
        # The width rides on the *type* rather than on a second parameter.
        # `ScalarType.length` is where a lane holding several consecutive
        # elements lives (`LaneAxis` says so in as many words: packing is a
        # vector type over the slot dimension, not a lane axis), and the
        # ESIMD emitter reads it -- `span * (length or 1)` is its `simd<>`
        # width.  So the vectorized path needs no state of its own, only the
        # type and an emitter that spells the access for it.
        from tensorforge.backend.pir.core import ScalarType
        ltype = (ScalarType(self.get_fptype()) if vec == 1
                 else ScalarType(self.get_fptype(), vec))
        return writer.load(buf, addr, type_=ltype, hint='lin',
                           layout=self._linear_read_layout(index, vec,
                                                           threads),
                           align=self._linear_claim(index, vec))
      from tensorforge.backend.pir.core import ScalarType
      type_ = (ScalarType(self.get_fptype()) if vec == 1
               else ScalarType(self.get_fptype(), vec))
      text = (access if vec == 1
              else f'*(tensorforge::VectorT<{self.get_fptype()}, {vec}>*)&{access}')
      # Whatever the fill recorded, or the loader's run for a global operand:
      # this read cannot see the distribution, so it reports rather than
      # derives.
      return writer.load_expr(text, type_, self, hint='lin',
                              layout=self._linear_read_layout(index, vec,
                                                              threads))

    if vec == 1:
      writer.access_stmt(f'{self.get_fptype()} {variable} = {access};', self, Effect.READ, args=_operands(variable, addrs))
    else:
      writer(f'tensorforge::VectorT<{self.get_fptype()}, {vec}> {variable} = *(tensorforge::VectorT<{self.get_fptype()}, {vec}>*)&{access};')
    return None

  def _linear_image_load(self, writer, context: Context, index):
    """One entry of a register image `store_linear` filled from packed storage.

    Each run `(i, g)` of the fill put entries `i + t*g` to `i + t*g + g - 1`
    into lane `t`, from slot `i // T` on.  So entry `p` of the pattern has one
    owner and one slot, and every lane takes it from there by a broadcast.
    Read by the pattern's index as if it were the slot, `gemm_sparse_band_B`
    under SYCL would read up to `r1[45]` of a 16-entry image; read as a box,
    it would broadcast rows the fill never put there.

    Fixed entries, and one dimension spread over a few blocks of lanes
    (`_linear_per_block`), only: an entry chosen per lane would have its slot
    chosen per lane too, and a register array is not indexed by a lane's
    value.
    """
    spread = [dim for dim, idx in enumerate(index)
              if unwrap_lead(idx) is not None]
    if len(spread) == 1:
      return self._linear_per_block(writer, context, index, spread[0])
    from tensorforge.backend.pir.core import ScalarType
    fp = ScalarType(self.get_fptype())
    coords = []
    for idx in index:
      if isinstance(idx, Immediate):
        idx = idx._value
      if not isinstance(idx, (int, np.integer)):
        raise GenerationError(
            f'{self.name}: a register image filled from packed storage is '
            f'read one fixed entry at a time, and {idx!r} is not one')
      coords.append(int(idx))
    p = self.obj.linear_index(tuple(coords))
    if p is None:
      # A structural zero is no read at all, as for packed memory in
      # `encode_values`: the caller leaves the product out.  A zero constant
      # would keep it, as `a * 0.0f`, in every cell outside the band.
      return None
    threads = self.num_threads
    for start, width in self.linear_runs:
      if start <= p < start + threads * width:
        slot = start // threads + (p - start) % width
        lane = (p - start) // width
        break
    else:
      raise InternalError(
          f'{self.name}: entry {p} lies in none of the runs its fill wrote')
    value = writer.load(self, slot, type_=fp, hint='data', layout=self.layout)
    text = context.target.lexic.broadcast('{0}', lane, threads)
    return writer.rawexpr(text, value, type_=fp, hint='bc', pure=True,
                          movable=True, crosslane=True)

  def _linear_per_block(self, writer, context: Context, index, dim):
    """`_linear_image_load` of a read that spreads `dim` over a few blocks of
    lanes, each lane of a block wanting the same entry: the second axis of a
    two-level lead (`Options.lead_split`, PVC's default).

    One fixed entry a block, each broadcast from the lane that holds it, and
    a lane takes its own block's by a select -- what `_broadcast_per_block`
    does with a box image, a branch of `load` the flat image does not reach.
    A block whose entry the pattern does not store, or that lies past the
    image, takes zero; where no block's is stored the read is none at all,
    as for a fixed entry, and the caller leaves the product out.  SeisSol's
    Bernstein derivative reads its `star` so on PVC -- a flat image of an
    element operand stored sparse, carrying the split's second axis -- and
    the read was refused.  More than four blocks, a width, a slot or an
    address a lane picks stay refused.
    """
    li, shift = unwrap_lead(index[dim])
    if (not isinstance(li._nonlead, (int, np.integer)) or li.width != 1
        or li._block > 4 or li._vaddr is not None):
      # Worded as the fixed read's refusal, which it was until the blocks
      # were taken: a kernel refused for another index is refused as before.
      raise GenerationError(
          f'{self.name}: a register image filled from packed storage is '
          f'read one fixed entry at a time, and {index[dim]!r} is not one')
    box = self.data_view.get_bbox()
    values = []
    for c in range(li._block):
      element = int(li._nonlead) * li._block + c + shift
      fixed = list(index)
      fixed[dim] = element
      values.append(self._linear_image_load(writer, context, fixed)
                    if box.lower()[dim] <= element < box.upper()[dim]
                    else None)
    held = [v for v in values if v is not None]
    if not held:
      return None
    from tensorforge.backend.pir.core import BOOL
    zero = writer.const(0.0, held[0].type)
    lane = writer.lane_index(li._block, li._stride, hint='blk')
    out = values[0] if values[0] is not None else zero
    for c in range(1, li._block):
      mine = values[c] if values[c] is not None else zero
      at = writer.op('eq', BOOL, lane, c, hint='own')
      out = writer.op('select', held[0].type, at, mine, out, hint='rows')
    return out

  def _note_layout(self, layout, writer=None):
    """Record how this symbol's image is distributed, or give up knowing.

    Shared by the fill paths, so two of them cannot record different claims
    about the same shape in different words.  Two fills that disagree leave it
    unknown: a silent overwrite would hand the second one's claim to consumers
    of the first, and unknown is the safe answer.

    The claim is registered for undo, because it belongs to the fill that
    makes it true -- a speculative attempt that gets discarded emitted no
    fill.  One noted already is not noted again: a nest stores into its image
    once a step, and says so once.
    """
    if layout is None or layout == self.layout:
      return
    if writer is not None and hasattr(writer, 'on_rollback'):
      previous = self.layout
      writer.on_rollback(lambda: setattr(self, 'layout', previous))
    if self.layout is not None and self.layout != layout:
      self.layout = None
      return
    self.layout = layout

  def _record_linear_layout(self, index, vec, threads=None, writer=None):
    """Note the distribution a linearized fill leaves behind.

    `GlbToRegLoader` stages a flat run: it reads `glb[i + threadIdx.x * g]`
    into a temporary and stores that temporary at `reg[i // num_threads]`,
    with `i` stepping by `num_threads * g`.  So register slot `s` holds
    element `s * num_threads + t` on lane `t` --- which is `LaneAxis(threads,
    1)`, the same map `LeadIndex` writes as
    `((tid / stride) % block) + slot * block` with `block = num_threads` and
    `stride = 1`.

    The claim is recorded *here*, where the write that makes it true is
    emitted, rather than re-derived in `load_linear` from the read.  The read
    is `reg[i // num_threads]` and carries no lane term at all: nothing about
    the distribution is recoverable from it, so a reader stating one would be
    restating a fact owned by another file --- which is how a layout claim
    goes wrong.

    Only for registers, and only for the shape the loader actually emits.
    Anything else leaves `layout` alone, which keeps it `None`, which means
    unknown.
    """
    from tensorforge.backend.pir.core import LaneAxis, RegisterLayout
    # `threads` from the fill when the symbol cannot say.  A register image
    # knows its own lane count; a shared one does not -- `num_threads` is None
    # there, because a shared buffer is not owned by one multiplication.  The
    # loader that writes the run does know, and it is the only party that
    # does, so it passes it.
    #
    # Without this the claim would be absent for shared images, and `None`
    # means unknown: every consumer would have to fail closed.  Invisible
    # under SPMD, where an unknown distribution costs only precision -- and
    # fatal under an explicit vector, where a declaration cannot be written
    # without one: 24 values in `accumulate_chain` alone.
    threads = threads if threads is not None else self.num_threads
    if self.stype not in (SymbolType.Register, SymbolType.SharedMem):
      return
    if threads is None:
      return
    if not isinstance(index, int) or index % (threads * vec) != 0:
      # A fill that does not start on a slot boundary distributes something
      # this function has not established.
      return
    layout = RegisterLayout((LaneAxis(threads, 1),))
    # The claim belongs to the fill that makes it true, so a speculative fill
    # that gets discarded has to take it back.  Without this the second
    # attempt sees a symbol the first did not, and the same case generates two
    # different kernels.
    if writer is not None and hasattr(writer, 'on_rollback'):
      previous = self.layout
      writer.on_rollback(lambda: setattr(self, 'layout', previous))
    if self.layout is not None and self.layout != layout:
      # Two fills disagreeing about the same register image is a defect, and
      # a silent overwrite would hand the second one's claim to consumers of
      # the first.  Unknown is the safe answer.
      self.layout = None
      return
    self.layout = layout

  def store_linear(self, writer, context: Context, variable, index, vec = 1,
                   threads=None):
    name = self.name
    addrs = []
    self._record_linear_layout(index, vec, threads, writer)
    if self.stype == SymbolType.Register:
      if _explicit_simd_writer(writer):
        raise InternalError(
            f'{name}: packed entries laid over the lanes\' own arrays, and an '
            f'explicit vector has one array for all of them')
      addr = index // self.num_threads
      # Where this run's entries land, for a reader that asks by entry: a
      # speculative fill that is discarded takes its run with it.
      if writer is not None and hasattr(writer, 'on_rollback'):
        previous = self.linear_runs
        writer.on_rollback(lambda: setattr(self, 'linear_runs', previous))
      self.linear_runs = list(self.linear_runs or []) + [(int(index), int(vec))]
    else:
      addr = _linear_addr(context, index, vec)
    access = f'{name}[{addr}]'

    buf = self.pir_buffer(writer)
    if buf is not None and hasattr(writer, 'store'):
      # Structured: the buffer is an operand, so the write declares what
      # it touches by construction instead of by a hand-passed alias
      # base.  The emitted text is the same as the unstructured spelling's
      # while the allocation carries its `extern` name; it stops being the
      # same once the name is dropped, which is the point.
      #
      # Wide writes included: spelled as a cast into a raw string, the one
      # access that moves the most bytes would be outside every pass's view.
      # The width is on the stored value's type, so the emitter spells the
      # cast and the buffer stays an operand.
      writer.store(buf, variable, addr,
                   align=self._linear_claim(index, vec))
    elif vec != 1:
      # Unstructured fallback: a buffer this body holds no value of.
      convert = f'*(tensorforge::VectorT<{self.get_fptype()}, {vec}>*)&'
      writer.access_stmt(f'{convert}{access} = {convert}{variable};', self, Effect.WRITE, args=_operands(variable, addrs))
    elif not isinstance(variable, (str, int, float)):
      # The value came from a structured read, so it has no C++ name yet
      # and may never get one -- the emitter decides whether to inline it
      # into this very statement.  Formatting it in at build time would
      # take that decision away and print a name that was never declared.
      writer.access_stmt(f'{access} = {{0}};', self, Effect.WRITE,
                         args=(variable,), fmt=True)
    else:
      writer.access_stmt(f'{access} = {variable};', self, Effect.WRITE, args=_operands(variable, addrs))

  def register_layout(self):
    """How this image is distributed, as the layout a consumer compares.

    Derived from the declaration -- `lead_dims`, `lead_axes` and
    `num_threads` -- and deliberately not from `self.layout`, which is a
    different fact: that one is what a filler recorded *after* writing, for a
    reader that cannot see the write.  This is what the image is, stated
    before anyone reads it, which is what a consumer needs in order to say
    whether it can take it at all.

    The default is one axis over the whole wave, cyclic, which is what every
    image in the tree is and what `lead_dims` alone means.  A producer that
    leaves its result on something else says so in `lead_axes`, and then this
    is the statement every reader takes it from rather than each deriving a
    distribution from a position.

    `None` where the axes do not tile the wave: the lanes then hold copies,
    an element has no one owner, and an address that names a single lane
    would name one of several arbitrarily.  `RegisterLayout.tiles` is what
    decides it, because the same `LaneAxis(16, 4)` is a replication alone and
    a bijection beside a `LaneAxis(4, 1)` -- the rest of the layout is what
    settles which, and no per-axis rule can.
    """
    if self.stype not in (SymbolType.Register, SymbolType.Scratch):
      return None
    axes = self.lead_axes
    if axes is None:
      if len(self.lead_dims) != 1:
        return None
      axes = (LaneAxis(self.num_threads, 1),)
    if len(axes) != len(self.lead_dims):
      return None
    layout = RegisterLayout(tuple(axes))
    if layout.tiles(self.num_threads):
      return layout
    # Replicated rather than unknown: each run of `block_span` lanes holds a
    # whole copy, which is a distribution like any other and is what lets a
    # multiplication span several sub-groups -- the broadcast then reads a
    # lane of its *own* group (`reading_lane`).  What replication does not
    # give is a single owner, and that is `owning_lane`'s answer to make: it
    # returns None where the holders are more than one, so a store still
    # refuses to guard itself to a lane that is one of several.
    span = layout.block_span()
    return layout if span and self.num_threads % span == 0 else None

  def lead_block(self, dim: int) -> int:
    """How many elements of dimension `dim` one round of the lanes holds.

    The number every register address divides a distributed coordinate by,
    and the number a distributed extent is allocated in units of.  Those two
    have to be the same number or the next dimension aliases onto this one,
    which is why `slots_for` is the one statement of the rule -- this is the
    same argument one level up, about *which* number the rule is given.

    The wave, for the single-axis image every symbol in the tree is.  The
    axis's block for one whose producer said otherwise, which is the whole of
    the generalization: `LaneAxis(8, 4)` beside `LaneAxis(4, 1)` puts eight
    rows and four columns in one round of a 32-lane wave, and dividing either
    coordinate by 32 has no reading at all.

    Asked about a dimension that lies on the lanes.  No address asks about
    another one: a lead index on a dimension outside `lead_dims` is refused
    before (`_check_lanes`).  The answer for one is the wave, as it is for an
    image whose axes nobody stated, and not the 1 that would make a lead
    index there look like a number of the program.
    """
    if dim not in self.lead_dims:
      return self.num_threads
    layout = self.register_layout()
    if layout is None:
      return self.num_threads
    return layout.axis(self.lead_dims.index(dim)).block

  def lane_axis(self, dim: int) -> Optional[LaneAxis]:
    """The lanes this register image spreads dimension `dim` over.  None for
    a dimension each lane holds the whole of, and for every one of an image
    whose lanes nobody stated (`register_layout`)."""
    layout = self.register_layout() if dim in self.lead_dims else None
    return (None if layout is None
            else layout.axis(self.lead_dims.index(dim)))

  def _check_lanes(self, dim: int, lead_index, simd: bool = False) -> None:
    """Refuse the address of a register that `lead_index` takes in other
    lanes than the image holds dimension `dim` in.

    The two are decided apart: the lanes of an image by the builder that
    stages it, the lanes a dimension is walked over by the instruction that
    reads or writes it.  And an address does not show whether they agree --
    it is the slot alone, the lane being implicit -- so where they do not,
    every lane would take some element of the image, and the kernel would
    compute wrong numbers without a word: with all of a tensor's columns in
    each lane, say, and a read as if each lane held its own
    (`Options.lead_split`).
    """
    if self._in_lanes(dim, lead_index, simd):
      return
    held = self.lane_axis(dim)
    where = (f'on lanes {held!r}' if held is not None
             else 'on lanes nobody stated' if dim in self.lead_dims
             else 'whole in every lane')
    raise InternalError(
        f'{self.name}: dimension {dim} is addressed on lanes '
        f'{lead_index.layout().axis(0)!r} and the register image holds it '
        f'{where}; an address picks a slot of the lane, not a lane')

  def _in_lanes(self, dim: int, lead_index, simd: bool = False) -> bool:
    """Whether `lead_index` takes dimension `dim` in the lanes this register
    image holds it in: over the same blocks at the same stride.

    An explicit vector (`simd`) may also take fewer lanes than the image has,
    a ragged edge computed on a narrower vector (`LeadLoop._narrow`).
    """
    held, wanted = self.lane_axis(dim), lead_index.layout().axis(0)
    if held is None:
      return False
    return wanted == held or (simd and wanted.stride == held.stride
                              and wanted.block <= held.block)

  def owning_lane(self, index):
    """Which lane holds a fixed element of the distributed dimension.

    `None` when the question does not arise: a symbol that is not
    register-resident, a lead index that is still distributed, or an index
    this cannot resolve to a number.

    One function because three callers need the same answer.  `load` computes
    it to broadcast the element; `store` computes it to guard the write to the
    lane that holds it; and `StoreRegToGlb` needs it to decide whether either
    is required at all.  Derived separately, the store's answer can drift --
    `threadIdx.x == 32` in a 32-lane wave -- and one function removes that
    rather than fixing it case by case.

    Asked of the layout rather than computed here.  `holders` is the same map
    executable, and it answers at any rank -- which arithmetic on one axis
    cannot: dividing one axis by the wave has no reading when there are two,
    and returning `None` there would be the shape of a restriction rather
    than a fact about the element.  The width is divided out first, because a
    packing is a property of the register and not of the distribution: an
    axis says which lane, and a lane holding `lead_width` neighbors does not
    change which.
    """
    layout = self.register_layout()
    if layout is None:
      return None
    holders = self._holders(index, layout)
    return holders[0] if len(holders) == 1 else None

  def reading_lane(self, index):
    """Which lane a reader takes a fixed element from.

    The same question as `owning_lane` for an image that tiles the wave, and
    a different one for a replicated image: every run of `block_span` lanes
    holds a copy, so there is no single owner -- and a reader does not need
    one.  It needs a lane that holds the element *within its own run*, which
    is the first holder; the broadcast then wraps the index at the run's
    width, so each group reads its own copy and nothing crosses.

    Kept apart from `owning_lane` because the two answers differ exactly
    where it matters: a store has to reach every copy or none, so it still
    gets `None` and stays unguarded-by-lane, while a read gets a lane.
    """
    layout = self.register_layout()
    if layout is None:
      return None
    holders = self._holders(index, layout)
    if not holders:
      return None
    span = layout.block_span()
    if len(holders) * span != self.num_threads and len(holders) != 1:
      # Not the replication pattern: more holders than the copies account
      # for, so which one to read is not decided by this rule.
      return None
    return holders[0]

  def _exchanged_axis(self, index):
    """The distributed dimension of a two-level image (`Options.lead_split`)
    that `index` names a fixed element of, while every other one is the
    reading lane's own: `(dimension, element, block, stride)`, or None where
    the read is not of that kind.

    That is a contraction over the split axis -- or a loop over it that is
    not the lead loop -- and the element sits at the same slot of the lane
    whose block coordinate is `element % block`: this lane's or, at two
    blocks, the one `stride` lanes over (`_exchanged`).
    """
    layout = self.register_layout()
    if layout is None:
      return None
    fixed, own = [], 0
    for n, dim in enumerate(self.lead_dims):
      idx = index[dim]
      if isinstance(idx, Immediate):
        idx = idx._value
      axis = layout.axis(n)
      if isinstance(idx, (int, np.integer)):
        fixed.append((dim, int(idx), axis.block, axis.stride))
        continue
      lead = unwrap_lead(idx)
      if lead is None:
        return None
      lead_index, lead_shift = lead
      self._check_lanes(dim, lead_index)
      if lead_shift % axis.block:
        # Whole rounds of the blocks are another slot of the same lane, a part
        # of one is another lane.
        raise InternalError(
            f'{self.name}: dimension {dim} is read {lead_shift} elements '
            f'further on, in other lanes than the ones the register image '
            f'holds it in: {axis!r}')
      own += 1
    if len(fixed) != 1 or not own:
      return None
    if fixed[0][2] != 2:
      raise InternalError(
          f'{self.name}: a fixed element of an axis in {fixed[0][2]} blocks; '
          f'the exchange reads two')
    return fixed[0]

  def _broadcast_per_block(self, writer, context, index, dim, nontemp):
    """A broadcast read that spreads `dim` over a few lanes: the second axis
    of a two-level lead (`Options.lead_split`), where every lane wants the
    row of its own block.  One broadcast per block, each from the lane that
    holds the row -- one lane for all of them where `dim` lies within its
    registers, a lane each where the image has `dim` on the lanes -- and a
    select by the lane's block, in place of a read of memory per lane.  None
    where `dim` is not spread that way, or by more than four blocks."""
    lead = unwrap_lead(index[dim])
    if lead is None:
      return None
    li, shift = lead
    if (not isinstance(li._nonlead, (int, np.integer)) or li.width != 1
        or li._block > 4 or li._vaddr is not None):
      return None
    box = self.data_view.get_bbox()
    values = []
    for c in range(li._block):
      element = int(li._nonlead) * li._block + c + shift
      if not box.lower()[dim] <= element < box.upper()[dim]:
        # Past the image: a row this block holds nothing of.
        values.append(None)
        continue
      fixed = list(index)
      fixed[dim] = element
      values.append(self.load(writer, context, None, fixed, nontemp))
    held = [v for v in values if v is not None]
    if not held:
      return None
    zero = writer.const(0.0, held[0].type)
    from tensorforge.backend.pir.core import BOOL
    lane = writer.lane_index(li._block, li._stride, hint='blk')
    out = values[0] if values[0] is not None else zero
    for c in range(1, li._block):
      mine = values[c] if values[c] is not None else zero
      at = writer.op('eq', BOOL, lane, c, hint='own')
      out = writer.op('select', held[0].type, at, mine, out, hint='rows')
    return out

  def _exchanged(self, writer, context, mine, owner, block, stride):
    """`mine`, this lane's value at the slot, where the lane's own block is
    `owner`, and its partner's otherwise -- the lane `stride` over, which
    holds the other block at the same slot (`_exchanged_axis`)."""
    from tensorforge.backend.pir.core import BOOL
    text = context.target.lexic.exchange_xor('{0}', stride)
    if text is None:
      raise InternalError(
          f'{self.name}: a two-level image read across its blocks, and the '
          f'target has no exchange')
    other = writer.rawexpr(text, mine, type_=mine.type, hint='x', pure=True,
                           movable=False, crosslane=True)
    lane = writer.lane_index(block, stride, hint='blk')
    here = writer.op('eq', BOOL, lane, owner, hint='own')
    return writer.op('select', mine.type, here, mine, other, hint='xc')

  def _holders(self, index, layout):
    """The lanes holding a fixed element, or `()` where the question does not
    resolve -- shared by `owning_lane` and `reading_lane` so the two cannot
    derive it differently."""
    if self.lead_width > 1 and len(self.lead_dims) > 1:
      return ()
    coords = []
    for position, dim in enumerate(self.lead_dims):
      idx = index[dim]
      if unwrap_lead(idx) is not None:
        return ()
      if isinstance(idx, Immediate):
        idx = idx._value
      if not isinstance(idx, (int, np.integer)):
        return ()
      coords.append(int(idx) // self.lead_width if position == 0 else int(idx))
    return layout.holders(tuple(coords), self.num_threads)

  def _memory_valid(self, index):
    """How many lanes a full-lane tail may touch here, or None for all.

    Memory only: a register image has the padding lanes the arithmetic runs
    on, which is what the caller checked before granting the tail
    (`LeadLoop.full_lane`), while global and shared memory past the data
    belong to someone else.
    """
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem):
      return None
    for i in index:
      lead = unwrap_lead(i)
      if lead is not None and lead[0].valid is not None:
        return lead[0].valid
    return None

  def _memory_present(self, index):
    """The per-lane presence predicate of a memory access, or None.

    `_memory_valid`'s sibling for the one thing a pair of bounds cannot say:
    a bitset packing leaves out rows inside its own span, so which lanes hold
    an element is a boolean and not a count.  Memory only, for the same
    reason: a register image has every lane's slot.
    """
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem):
      return None
    for i in index:
      lead = unwrap_lead(i)
      if lead is not None and lead[0].present is not None:
        return lead[0].present
    return None

  def _memory_first(self, index):
    """How many lanes, from the base, a window's head holds a memory access
    off (`LeadIndex.first`), or 0.

    Memory only, as for `_memory_valid`: a register image holds those lanes
    like any others.  And only where the head may reach before the buffer.
    Where lane 0's element is a known number and not negative, the lanes
    before the window read the buffer's own elements -- the previous
    column's, which nothing here uses -- and the read stays whole, so that
    the one of that column at the same place still serves both.
    """
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem):
      return 0
    first = 0
    for i in index:
      lead = unwrap_lead(i)
      if lead is not None and lead[0].first:
        first = lead[0].first
        break
    if not first:
      return 0
    if getattr(self.obj, 'packing', None) is not None:
      # Not a window head here but a row the packing does not store, and the
      # element before it is the previous column's number rather than a
      # neighbouring row's.  Reading it whole would multiply by that number
      # where the operand is zero, so the head stays whatever the address
      # happens to be.
      return first
    origin = self._lane_origin(index)
    return 0 if origin is not None and origin >= 0 else first

  def cell_lanes(self, index, shift=None):
    """Which lane is at which cell of this buffer in an access at `index`:
    an axis for every dimension the lanes share (`pir.core.CellAxis`), or
    None where the index does not say.

    Of the memory the lanes share.  A tensor the kernel writes in global
    memory and reads again passes from lane to lane where the two accesses
    do not agree whose a row is -- a slice that starts 16 rows further on, a
    row every lane reads -- and then needs a barrier in between
    (`pir.barriers`).  Through shared memory the lanes hand values to each
    other, and a read of it is taken for another lane's whatever it says; but
    two stores that do not agree, with nothing that reads in between, need
    one as well, there and in global memory.

    Counted in the tensor's own rows, from the first the buffer holds: the
    accesses of one tensor agree on how it is stored, packed or in another
    order, and in its rows it reads the same for each.  `shift`, an addend
    known when the kernel runs, leaves the rows unknown."""
    view = self.data_view
    if (self.stype not in (SymbolType.Global, SymbolType.Batch,
                           SymbolType.SharedMem)
        or shift is not None or view is None):
      return None
    from tensorforge.backend.pir.core import CellAxis
    axes = []
    for dim, (at, step, lower) in enumerate(zip(
        index, view.get_dim_strides(), view.get_dim_offsets())):
      lead = unwrap_lead(at)
      if lead is None:
        continue
      li, moved = lead
      if li._vaddr is not None:
        return None
      if li._block > 1:
        axes.append(CellAxis(dim, int(step), li._block, li._stride, li.width,
                             int(moved - lower) % (li._block * li.width)))
    return tuple(axes)

  def _lane_origin(self, index):
    """The element lane 0 of `index` reads, where every term is a number:
    `sum_d (i_d - lower_d) * stride_d`, as `_wide_claim` has it."""
    view = self.data_view
    if view is None:
      return None
    strides, lowers = view.get_dim_strides(), view.get_dim_offsets()
    if len(index) != len(strides):
      return None
    total = 0
    for idx, stride, lower in zip(index, strides, lowers):
      lead = unwrap_lead(idx)
      if lead is not None:
        li, shift = lead
        if (not isinstance(li.nonlead(), (int, np.integer))
                or li._vaddr is not None):
          return None
        pos = li.lead() + shift
      else:
        shift = 0
        while isinstance(idx, VarOffset):
          shift += idx.offset
          idx = idx.variable
        if isinstance(idx, Immediate):
          idx = idx._value
        if not isinstance(idx, (int, np.integer)):
          return None
        pos = int(idx) + shift
      if not isinstance(pos, (int, np.integer)):
        return None
      total += (pos - lower) * stride
    return total

  def _valid_access(self, writer, index, valid, ltype=None, first=0,
                    read=False):
    """How an access holds itself to a full-lane tail's `valid` lanes, and
    off a window head's `first` ones.

    As the `valid` attribute where the lowering spells a narrower transfer
    (ESIMD: a 24-wide read into a zeroed 32-wide vector, a 24-wide write out
    of it), and as a predicate on the lane elsewhere -- a read then folds to
    `lane < valid ? p[i] : 0`, and a write keeps its branch.  Zero, not
    merely defined, so that the padding lanes' arithmetic stays finite.
    The head is `lane >= first` in the same predicate, and the `head`
    attribute where the lowering spells a narrower transfer: a read of the
    lanes from `first` on into a zeroed vector.

    A `read` whose zero counts says so as well (`unstored`), which
    `load_cse` has to know before it lets an unguarded read of the same
    place stand in.  Held off rows its packed buffer does not store, the
    zero is the operand's number.  And past a tail a product goes by it:
    the epilogue writes no guard where every factor is zero there, and a
    temporary says that it is (`MultilinearInstruction._zero_past`), as a
    staged image does.  Before a window's head it is padding.  The
    attributes of the narrower transfer already keep the two apart.
    """
    present = self._memory_present(index)
    if valid is None and not first and present is None:
      return {}
    if getattr(writer, '_explicit_simd', lambda: False)():
      if present is not None:
        raise InternalError(
            f'{self.name}: a bitset packing holds the access off lanes '
            f'inside the transfer, which a narrower one cannot say')
      held = {'valid': valid} if valid is not None else {}
      return {**held, 'head': first} if first else held
    lead = None
    for i in index:
      unwrapped = unwrap_lead(i)
      if unwrapped is not None and (unwrapped[0].valid is not None
                                    or unwrapped[0].first
                                    or unwrapped[0].present is not None):
        lead = unwrapped[0]
        break
    lane = writer.lane_index(lead._block, lead._stride, hint='lead')
    # No `other`: a folded read's default is the type's zero, spelled at the
    # use.  A constant value here would be declared wherever the builder first
    # made it, and a pass that moves the read ahead of that (the wrap pass
    # does) would leave it naming a variable that is never declared.
    held = None
    if first:
      held = writer.op('ge', BOOL, lane, first, hint='g')
    if valid is not None:
      below = writer.op('lt', BOOL, lane, valid, hint='g')
      held = below if held is None else writer.op('and', BOOL, held, below,
                                                  hint='g')
    if present is not None:
      held = present if held is None else writer.op('and', BOOL, held,
                                                    present, hint='g')
    if read and (valid is not None or lead.unstored):
      return {'predicate': held, 'unstored': True}
    return {'predicate': held}

  def _memory_pad(self, index):
    """The full-lane lead index whose padding lanes this memory access may
    write, or None."""
    if self.stype not in (SymbolType.Global, SymbolType.Batch,
                          SymbolType.SharedMem):
      return None
    for i in index:
      lead = unwrap_lead(i)
      if lead is not None and lead[0].valid is not None and lead[0].pad:
        return lead[0]
    return None

  def _read_layout(self, index, *moved):
    """How what is read at `index` is spread over the lanes.  The index says
    it (`layout_of`), but for a lane that adds something of its own to the
    address (`moved`): the same place in every lane is then none, and where
    each of them reads nobody has said."""
    layout = layout_of(index, self.num_threads)
    if (layout is not None and not layout.is_distributed
        and any(isinstance(x, Value) and x.uniformity <= Uniformity.LANE
                for x in moved)):
      return None
    return layout

  def load(self, writer, context: Context, variable, index: List[Union[str, int, Immediate, Variable, LeadIndex]], nontemp, broadcast: bool = True, part: int = 0, parts: int = 1, shift=None, away=None):
    # `shift` is a run-time addend on the element address -- a value, where
    # `part` is a constant one.  Only a memory read has an address to add it
    # to: a register image is indexed by constants, and a sparse operand's
    # next element is not a fixed distance further on.  `away` is one as
    # well, behind the permutation of the buffer's cells: how far on another
    # multiplication's copy of the operand is.
    if (shift is not None or away is not None) and (
        variable is not None or parts > 1
        or self.stype not in (SymbolType.SharedMem, SymbolType.Batch,
                              SymbolType.Global)
        or not self.obj.is_dense()
        or getattr(self.obj, 'storage_order', None) is not None
        or getattr(self.obj, 'simt_interleave', None) is not None
        or getattr(self.obj, 'slot_major', None) is not None):
      raise InternalError(
          f'{self.name}: a shifted read needs a dense operand in memory, in '
          f'its logical order, read as a value')
    if (self.stype == SymbolType.Scalar and variable is None
        and hasattr(writer, 'rawexpr')):
      # A factor passed by value, read as `ScalarContractionInstruction` reads
      # one: the number its binding published, where the binding belongs to
      # the body being built.
      #
      # Read as a bare name it is a value with no operands, which `licm` takes
      # for loop-invariant -- rightly for a kernel parameter and wrongly for a
      # merged run's stand-in, whose name the loop's own table binds. Hoisted
      # out, the read would leave the scope the name is declared in: the
      # multilinear epilogue of SeisSol's damage step reads two stand-ins that
      # way, and the kernel would not compile once the run is merged.
      # Only where there is one: a name bound around this body is read by
      # name, since a value standing for it carries no distribution across the
      # lanes and the ESIMD lowering needs one.
      bound = self.pir_scalar(writer)
      if bound is not None:
        return bound

    if (variable is None and self.stype == SymbolType.Register
        and len(self.lead_dims) > 1 and hasattr(writer, 'rawexpr')):
      # A two-level image read at the reading lane's own row of one axis and
      # a fixed element of the other (`Options.lead_split`): the element is
      # in this lane's registers or in its partner's, at the same slot.
      mixed = self._exchanged_axis(index)
      if mixed is not None:
        dim, element, block, stride = mixed
        local = list(index)
        local[dim] = LeadIndex(element // block, block, stride)
        mine = self.load(writer, context, None, local, nontemp, broadcast,
                         part, parts, shift)
        if mine is None:
          return None
        return self._exchanged(writer, context, mine, element % block,
                               block, stride)

    addrs = []
    # A register image of a sparse operand keeps the pattern, but not its
    # storage: it is laid out densely over the box, in slots
    # (`TemporaryManager` sizes it from the box), and holds zero wherever the
    # pattern has nothing, because the load that filled it wrote every slot.
    # Read by the pattern's storage index it would be read past its end --
    # `C_ab = A_a` over a sparse `A`, yateto's `sparse_layouts`: row 3 would
    # read `r0[1]` of a one-entry image, a different number on every target.
    packed = (not self.obj.is_dense()
              and not isinstance(self.obj.spp, BoundingBoxSPP))
    if (packed and self.stype == SymbolType.Register and self.linear_runs):
      # The other kind of register image: packed storage laid flat across
      # the lanes by `store_linear`, neither the box nor the pattern's order.
      if variable is not None or parts > 1 or part or shift is not None:
        raise InternalError(
            f'{self.name}: a register image filled from packed storage is '
            f'read one entry at a time, as a value')
      return self._linear_image_load(writer, context, index)
    sparse = packed and self.stype not in (SymbolType.Register,
                                           SymbolType.Scratch)
    if self.stype == SymbolType.Data or sparse:
      if variable is None:
        leadidx = None
        for i, idx in enumerate(index):
          if isinstance(idx, LeadIndex):
            if leadidx is None:
              leadidx = idx
            else:
              leadidx = None
              break
        leadidxidx = index.index(leadidx) if leadidx is not None else None
        return self.encode_values(0, [0] * len(index), writer, context,
                                index, nontemp, leadidxidx)
      writer(f'{self.get_fptype()} {variable} = {self.get_fptype().literal(0)};')

      # treat the lead index last for better sparsity handling
      leadidx = None
      for i,idx in enumerate(index):
        if isinstance(idx, LeadIndex):
          if leadidx is None:
            leadidx = idx
          else:
            leadidx = None
            break

      if leadidx is not None:
        leadidxidx = index.index(leadidx)
      else:
        leadidxidx = None
      assert False
      return self.encode_values(0, [0] * len(index), writer, context, index, nontemp, leadidxidx)
    else:
      # Whether this read is a lane broadcast, and at which index, resolved
      # *before* any address is built.
      #
      # Both halves of that matter.  `self.access()` pins its result -- the
      # name is meant to be spliced into raw text -- and a pinned value
      # survives DCE whether or not any text ends up referring to it, so
      # building one for a load that then takes the structured path leaves a
      # second, identical address chain with nothing reading it.  And the
      # broadcast needs its own index: it reads slot `lane // num_threads` and
      # selects lane `lane % num_threads`, which is not the index the caller
      # passed.
      bc_lane, bc_index = None, None
      if self.stype == SymbolType.Register or self.stype == SymbolType.Scratch:
        if len(self.lead_dims) > 1 and self.register_layout() is None:
          # A rank-two image is refused only where it does not state its
          # axes; requiring `len(self.lead_dims) == 1` would refuse the ones
          # that do as well.  Letting an unstated one through would address
          # both dimensions by the wave and alias them onto each other.
          raise InternalError(
              f'{self.name}: {len(self.lead_dims)} distributed dimensions and '
              f'no axes stating how they share the lanes')
        first = index[self.lead_dims[0]] if self.lead_dims else None
        if (len(self.lead_dims) == 1 and isinstance(first, Variable)
                and not first.is_thread_dependent()):
          # A thread-independent *variable*: the lane is a runtime value and
          # the read index is the caller's, unchanged.  Kept to one axis
          # because with two there are two runtime coordinates and no
          # statement of how they combine into a lane -- and inventing one
          # here would be a guess in the one branch where nothing is checkable.
          bc_lane, bc_index = first.write_nonlead(), list(index)
        else:
          # Which lane owns a fixed element, and where in its registers it
          # sits.  Asked of `owning_lane` rather than recomputed: it is the
          # same question the store asks to guard its write and `StoreRegToGlb`
          # asks to decide whether either is needed, and its docstring names
          # this as one of the three callers.  It also answers at any rank.
          #
          # `None` covers everything this branch does not resolve: an index
          # still distributed, one that resolves to no number, and a
          # distribution the symbol cannot state.
          bc_lane = self.reading_lane(index)
          # Still distributed, but over other lanes than the image's: an
          # operand without the destination's lead whose columns a two-level
          # lead walks in blocks, `b[j]` of `A[i] * b[j]`.  Its elements are
          # read as any other operand's of that kind, each broadcast from the
          # lane that holds it.
          moved = [dim for dim in self.lead_dims if _spreads(index[dim])
                   and not self._in_lanes(dim, unwrap_lead(index[dim])[0],
                                          _explicit_simd_writer(writer))]
          if len(moved) == 1 and variable is None:
            rows = self._broadcast_per_block(writer, context, index,
                                             moved[0], nontemp)
            if rows is not None:
              return rows
          # One lane holds the element, and a broadcast hands it to every
          # lane.  A read that also spreads another dimension over the lanes
          # wants a different element in each -- all of them in the owner's
          # registers, out of reach of one broadcast, which would deliver the
          # same number everywhere.  The image has that dimension in the wrong
          # place; it is the staging's to put it on the lanes.
          spread = ([dim for dim, value in enumerate(index)
                     if dim not in self.lead_dims and _spreads(value)]
                    if bc_lane is not None else [])
          if spread and len(spread) == 1 and variable is None:
            rows = self._broadcast_per_block(writer, context, index,
                                             spread[0], nontemp)
            if rows is not None:
              return rows
          if spread:
            raise InternalError(
                f'{self.name}: the element is held by lane {bc_lane}, and the '
                f'read spreads dimension {spread[0]} over the lanes, which '
                f'the image holds within each lane')
          if bc_lane is not None:
            # The register float, resolved here rather than carried as a
            # width: this access reads *one* element, so it has to stay
            # scalar.  Handing over a width-`w` index would make the load
            # vector-typed and the value would be the lane's whole pair --
            # which the generated code would then assign to a scalar slot, a
            # type error the C++ compiler catches and the snapshot tests do
            # not.
            #
            # `w * slot + component`, pre-scaled, so `build_nonlead` returns
            # it unchanged, and one per distributed dimension -- each in its
            # own block, because that is the number the address divides by.
            # At `lead_width == 1` this is the cyclic rule; wider, a lane
            # holds `w` adjacent elements, so the element first divides by the
            # width and only then distributes.
            #
            # This is the resolution a peeled tail element goes through -- the
            # loop hands it over as a plain integer -- so getting it from the
            # symbol rather than from the caller is what makes the two agree
            # without the peel having to know anything.
            bc_index = list(index)
            w = self.lead_width
            for dim in self.lead_dims:
              value = index[dim]
              if isinstance(value, Immediate):
                value = value._value
              value = int(value)
              # One width for every axis, which is safe rather than sloppy:
              # `owning_lane` refuses a packed image with more than one axis,
              # so anything reaching here at rank two has width 1 and the two
              # readings coincide.  A branch on the position would be a branch
              # whose sides can never differ.
              axis = self.lane_axis(dim)
              bc_index[dim] = LeadIndex(
                  w * ((value // w) // axis.block) + value % w, axis.block,
                  axis.stride)
          elif any(unwrap_lead(index[dim]) is None for dim in self.lead_dims):
            # A fixed element, and no one lane to take it from.  Its slot
            # alone would be read by every lane from its own registers.
            raise InternalError(
                f'{self.name}: {index!r} names an element of a dimension the '
                f'image has on the lanes, and none of them is known to hold '
                f'it')
      read_index = bc_index if bc_index is not None else index

      # Before anything reads a predicate off the index: the packing is what
      # *puts* one there, and `_memory_valid`/`_memory_first` below would
      # otherwise answer about the read as it was written rather than as it
      # is addressed.  Only where the buffer holds the packed slots -- global
      # memory, and an image copied verbatim from it; a loader that
      # re-expanded the operand by coordinate wrote the whole box.
      if (getattr(self.obj, 'packing', None) is not None
              and (self.stype in (SymbolType.Global, SymbolType.Batch)
                   or (self.stype is SymbolType.SharedMem
                       and getattr(self, 'verbatim', False)))):
        if self.obj.packing.groups is not None:
          if (variable is not None or bc_index is not None or parts != 1
                  or part or shift is not None):
            raise InternalError(
                f'{self.name}: rows stored side by side are read as values, '
                f'one a lane')
          return self._grouped_load(writer, context, read_index,
                                    nontemp and self.stype
                                    is not SymbolType.SharedMem)
        read_index = self._packed_index(writer, context, read_index)
        if read_index is None:
          # A row the packing does not store (`_packed_row`): zero.
          return None
      elif variable is None and bc_index is None and parts == 1:
        read_index = self._whole_index(context, read_index)

      if variable is None and self.stype in (
              SymbolType.Register, SymbolType.Scratch, SymbolType.SharedMem,
              SymbolType.Batch, SymbolType.Global):
        # The dereference itself, with the address as an operand rather than
        # as a name spliced into a string.  Everything the string spelling
        # declares -- the symbol it reads, the effect, the layout -- is
        # declared here too; what it cannot say is that `base` and the address
        # are *operands*, so a pass can neither see the def-use edge to the
        # address nor recognize two reads of the same place.
        #
        # A Scalar stays on the text path below: it is not a subscripted
        # access at all -- `access` returns the bare name -- so `Op.LOAD`
        # would invent a `[0]` that never existed.
        #
        # `RELAXED` rather than a byte count, for every space and not only
        # for registers.  A shared window *is* 16-byte aligned and the
        # address *is* a multiple of the width, but a sliced operand adds a
        # constant that this call cannot see the divisibility of, and a
        # claim that is wrong is worse than one that is weak.  The relaxed
        # type is legal at any base; tightening it needs the constant part
        # of the address modeled, which is its own step.
        #
        # At most one of the two widths is ever greater than one for a given
        # symbol: the lead width lives on the distributed axis and the vector
        # width on the contiguous one, and no operand has the same axis in
        # both roles.  `A` is wide in `m`, `B` in `k`.
        from tensorforge.backend.pir.core import ScalarType
        w = max(lead_width_of(read_index), vec_width_of(read_index))
        ltype = (ScalarType(self.get_fptype()) if w == 1
                 else ScalarType(self.get_fptype(), w))
        # `part` selects among the scalars one logical element occupies where
        # the operand is stored prepared -- the hi and lo halves of a split,
        # say.  It is an addend on the address and nothing else: the strides
        # already scale with `DataView._elem_parts`, so element `(i0, i1)`
        # begins at `parts * (i0 + e0 * i1)` and the parts follow it.
        #
        # Here rather than in the caller because the caller would otherwise
        # have to rebuild the width, the layout claim and the broadcast
        # decision below to reach the same load -- twenty-five lines of a
        # second opinion about questions this function already answers.  What
        # the caller decides is *which* part; what that means for the access
        # is one addend.
        valid = self._memory_valid(read_index)
        first = self._memory_first(read_index)
        if (valid is not None or first) and parts > 1:
          raise InternalError(
              f'{self.name}: a full-lane tail or a window head reached a '
              f'split read')
        # A full-lane tail (`valid`) takes the interleave too: its lanes past
        # the data read the order's padding, inside the buffer.  So does the
        # section's verbatim copy of the operand in shared memory, which holds
        # the storage as the host laid it out (`verbatim`).
        #
        # `valid` is deliberately *not* a reason to decline, and was until
        # 2025-10-15.  Declining does not fall back to something slower, it
        # falls back to something wrong: the logical address of a buffer the
        # host wrote in another order.  With `prepare_operands` on,
        # `known_zero_rows` read its ragged last slot at `lane + 32` of a
        # 40-row column in a buffer that is 64 wide and interleaved -- three
        # corpus kernels off by a factor of 80, under an option that is off
        # by default and so never ran here.  The padding those lanes reach
        # is stored and is zero, which is the whole reason the tail needs no
        # predicate; `_interleaved_load` says so in its own docstring.
        in_order = (self.stype in (SymbolType.Global, SymbolType.Batch)
                    or (self.stype is SymbolType.SharedMem
                        and getattr(self, 'verbatim', False)))
        # The other half: a window's head reads the lanes *before* it, and
        # those are another row of the same column rather than padding, so no
        # stored zero stands in for them.  Read at the logical address it
        # would be the failure above; read through the interleave, the lanes
        # take their rows like any other and the head's are set to zero
        # behind the read (`_interleaved_load`), which keeps the one vector
        # the other slots of the lane share.
        if (bc_lane is None and w == 1 and not part and parts == 1
                and shift is None
                and getattr(self.obj, 'simt_interleave', None) is not None
                and in_order):
          interleaved = self._interleaved_load(
              writer, context, read_index,
              nontemp and self.stype is not SymbolType.SharedMem, first)
          if interleaved is not None:
            return interleaved
        if (bc_lane is None
                and getattr(self.obj, 'slot_major', None) is not None
                and self.stype in (SymbolType.Global, SymbolType.Batch,
                                   SymbolType.SharedMem)):
          # Rewritten rather than handled: from here on this is an ordinary
          # read of a run, and the parts, the tail's `valid` and the layout
          # claim below are the same questions as for any read.
          read_index = self._slot_major_index(writer, context, read_index)
        cells = self.cell_lanes(index, shift)
        layout = self._read_layout(read_index, shift, away)
        spacing = self._lane_spacing(writer, read_index)
        if spacing != 1:
          if parts > 1 or w > 1:
            raise InternalError(
                f'{self.name}: {max(parts, w)} numbers a lane, and the lanes '
                f'{spacing} elements apart, which is no one access')
          if valid is None:
            # The matrix paths read a full vector, past the operand's last row
            # as well.  Side by side those are the next few elements; here
            # every one of them is `spacing` further off.
            valid = self._lanes_inside(read_index)
        addr = self.address_value(writer, context, read_index, shift=shift)
        # Planar parts are `plane` elements apart instead of adjacent: the
        # addend scales, and reading every part is one access per part -- each
        # as wide as the index asks, which is the point of storing them so.
        plane = self.data_view.part_plane if self.data_view is not None else 0
        if part:
            addr = writer.op('add', INDEX, addr, part * plane if plane else part,
                             hint='a')
        if parts > 1 and plane:
            return tuple(
                writer.load(self, addr if p == 0 else writer.op(
                                'add', INDEX, addr, p * plane, hint='a'),
                            type_=ltype, hint='data',
                            align=(None if w == 1
                                   else self._wide_claim(read_index, w, p * plane)),
                            layout=layout, nontemporal=nontemp, cells=cells)
                for p in range(parts))
        if parts > 1:
            # Every part of one element in a single access.  They are
            # adjacent -- the part index is the innermost stride -- so this is
            # one 8- or 16-byte read where the caller would otherwise issue
            # `parts` of them, and the alignment follows from the layout:
            # element `e` begins at `parts * e`, which for two 4-byte parts is
            # always 8-byte aligned.
            #
            # Adjacency alone is not enough.  Emitted as separate scalar
            # reads, ptxas merges the *shared* pair (2269 -> 477 LDS plus 896
            # LDS.64) and leaves the *global* one alone at 1809 LDG.E against
            # 905 for the single-part kernel, whether or not the two reads
            # are neighbors in the instruction stream.  So the width is
            # stated rather than hoped for.
            #
            # And the alignment with it, which is the difference between a
            # wide access and a wide *name* for two narrow ones: asked with
            # `RELAXED` this is still 1809 `LDG.E`, because a compiler may not
            # widen a load it has been told is only element-aligned.
            #
            # Two of the three terms of that claim are structural.  Every
            # stride is a multiple of `parts` -- `get_dim_strides` starts at
            # `_elem_parts` and only multiplies -- so every address this
            # builds is too; and `part` must be zero here, since a caller
            # asking for all the parts cannot also be selecting one, which the
            # assertion states rather than assumes.  The third term is the
            # base, and it is *not* structural: a global comes from the
            # allocator and is aligned past any width this asks for, while a
            # register or scratch array is an array of `T` with nothing but
            # element alignment, and a shared window is offset by a running
            # allocator.  So the claim is made exactly where it holds and the
            # weaker one everywhere else -- a wide access that is merely
            # correct, rather than a fast one that is undefined.
            assert part == 0, \
                'a wide read of every part cannot also select one'
            from tensorforge.backend.pir.core import ScalarType
            based = self.stype in (SymbolType.Global, SymbolType.Batch)
            wide = writer.load(self, addr,
                               type_=ScalarType(self.get_fptype(), parts),
                               hint='data', align=None if based else RELAXED,
                               layout=layout, nontemporal=nontemp, cells=cells)
            return tuple(writer.extract(wide, i, hint='p')
                         for i in range(parts))
        apart = self._lead_stride(read_index) if w > 1 else None
        if apart is not None:
          # A lane's `w` rows are not adjacent here: the lead axis is not this
          # buffer's contiguous one -- a transposed operand read in place,
          # `kDivMT` in SeisSol's derivative -- so they are `apart` elements
          # from each other, and one wide access at the first would read the
          # next elements of the contiguous axis instead (every second row of
          # the product wrong at width two).  One read each, packed.
          from tensorforge.backend.pir.core import ScalarType
          one = ScalarType(self.get_fptype())
          comps = [writer.load(self, addr if c == 0 else writer.op(
                                   'add', INDEX, addr, c * apart, hint='a'),
                               type_=one, hint='data', layout=layout,
                               nontemporal=nontemp, cells=cells,
                               shift=away,
                               **self._valid_access(writer, read_index, valid,
                                                    one, first, read=True))
                   for c in range(w)]
          value = writer.pack(ltype, *comps, hint='data')
        else:
          value = writer.load(self, addr,
                              type_=ltype, hint='data',
                              align=(None if w == 1
                                     else self._wide_claim(read_index, w,
                                                           part * plane if plane
                                                           else part)),
                              layout=layout, nontemporal=nontemp, cells=cells,
                              shift=away,
                              spacing=spacing,
                              **self._valid_access(writer, read_index, valid, ltype,
                                                   first, read=True))
        if bc_lane is None or not broadcast:
          # `broadcast=False` keeps the register index and drops the
          # cross-lane read of it.  The caller is then saying it will use the
          # value only in the lane that owns it -- which is what a store
          # guarded to that lane does, and for which the shuffle is pure
          # waste.  The index is unchanged either way: `bc_index` is where the
          # element sits in the owning lane's registers, and that lane reading
          # its own is the same number the broadcast would have handed out.
          return value
        # A broadcast is a load *wrapped* in a vendor intrinsic, and the two
        # are split: spelled whole, the buffer would be named inside a string,
        # which keeps the name alive for every register tile a contraction
        # reads from a single lane.  Split, the load is an ordinary structured
        # read and only the intrinsic is text -- with the value as its
        # operand, so the buffer needs no name.
        #
        # It also lets four broadcasts of four different lanes of one tile
        # share the read they all perform, which they could not inside a
        # string.
        #
        # `pure` and `movable`: reading one lane of a register image has no
        # effect and the same operands give the same result, so the emitter
        # may inline it into the use.
        # The lanes the image's map runs over before it repeats, not the
        # multiplication's width: they differ where the image is replicated,
        # and it is that span which says whether a broadcast can stay inside
        # one sub-group.  The *span*, not one axis' block -- a rank-two image
        # spreads a row over one axis and a column over the other, and either
        # block alone is a fraction of the lanes it takes to hold both.
        layout = self.register_layout()
        span = layout.block_span() if layout is not None else None
        if span == 1:
          # Every lane holds the whole image already -- a scalar, or one
          # replicated once per lane -- so there is nothing to read from
          # another lane, and the vector spelling does not even apply: the
          # value is a `float` rather than a `simd`, and
          # `mixed_red_scalar_then_ew` would come out as
          # `float v56_bc = v55_data.select<1, 1>(0);`, which no compiler
          # accepts.  The same answer the guarded path above gives, for the
          # same reason: the owning lane is this one.
          return value
        if _explicit_simd_writer(writer):
          # The lanes are the elements of this work-item's own vector.
          return writer.lane_broadcast(value, bc_lane,
                                       span or self.num_threads)
        text = context.target.lexic.broadcast(
            '{0}', bc_lane, span or self.num_threads)
        return writer.rawexpr(text, value, type_=ltype, hint='bc',
                              pure=True, movable=True, crosslane=True)

      if (self._memory_valid(read_index) is not None
              or self._memory_first(read_index)) and not (
          variable is not None and bc_lane is None):
        raise InternalError(
            f'{self.name}: a full-lane tail or a window head reached a text '
            f'read, which cannot hold itself to the lanes that hold data')
      if bc_lane is not None and _explicit_simd_writer(writer):
        raise InternalError(
            f'{self.name}: what lane {bc_lane} holds as text; it is an '
            f'element of a vector, and only a value of the body is one '
            f'(`IRBuilder.lane_broadcast`)')
      pre_access = self.access(context, read_index, writer, addrs)
      if bc_lane is not None:
        access = context.target.lexic.broadcast(
            pre_access, bc_lane, self.num_threads)
      else:
        access = pre_access
      if variable is None:
        from tensorforge.backend.pir.core import ScalarType
        return writer.load_expr(
            access, ScalarType(self.get_fptype()), self,
            args=_operands(variable, addrs),
            hint='data', layout=layout_of(index, self.num_threads))
      # A named load is still a load.  The one reason for the text path would
      # be that the consumer needs a particular identifier, and `extern`
      # supplies that, so the address goes in as an operand instead of a
      # string.  What the string form can declare is the symbol and the
      # effect; what it cannot is *which address*, and that is what aliasing,
      # liveness and a swizzled buffer all read.
      #
      # A broadcast stays on the text path here: the value form above
      # splits it into a load and a wrapper, which needs a value to wrap, and
      # a named load has to produce the name itself.
      if (bc_lane is None and self.stype in (
              SymbolType.Register, SymbolType.Scratch, SymbolType.SharedMem,
              SymbolType.Batch, SymbolType.Global)):
        from tensorforge.backend.pir.core import ScalarType
        w = max(lead_width_of(index), vec_width_of(index))
        ltype = (ScalarType(self.get_fptype()) if w == 1
                 else ScalarType(self.get_fptype(), w))
        writer.load(self, self.address_value(writer, context, index),
                    type_=ltype, hint='data',
                    align=None if w == 1 else RELAXED,
                    layout=layout_of(index, self.num_threads),
                    nontemporal=nontemp, extern=str(variable),
                    cells=self.cell_lanes(index),
                    spacing=self._lane_spacing(writer, index),
                    **self._valid_access(writer, index,
                                         self._memory_valid(index), ltype,
                                         self._memory_first(index)))
        return True
      if self.stype == SymbolType.Global:
        # The hint goes on the read and the broadcast goes around it.  Only a
        # broadcast reaches here -- the structured path above takes every
        # other global load -- so `access` is already `__shfl_sync(mask, ...,
        # lane)`, and a cache hint on *that* would be asking for the address
        # of an intrinsic's return value.  `pre_access` is the read the hint
        # is about, and re-wrapping it after keeps the exchange where it was.
        lex = context.target.lexic
        length = max(lead_width_of(index), vec_width_of(index))
        if not context.target.nontemporal(self.get_fptype(), length):
          nontemp = False
        loaded = lex.glb_load(pre_access, datatype=self.get_fptype(),
                              length=length, nontemporal=nontemp)
        if bc_lane is not None:
          loaded = lex.broadcast(loaded, bc_lane, self.num_threads)
        writer(f'{self.get_fptype()} {variable} = {loaded};', self, Effect.READ, args=_operands(variable, addrs))
      else:
        writer.access_stmt(f'{self.get_fptype()} {variable} = {access};', self, Effect.READ, args=_operands(variable, addrs))
      return True

  def load_or_zero(self, writer, context: Context, index, nontemp):
    """`load` for one who fills an image: a number for every cell.

    `load` answers None where this operand stores nothing for any lane -- a
    sparse one in a lane block its pattern leaves empty, a packed one in a row
    it keeps no slot for -- and the number there is zero.  A product leaves
    such a step out.  An image has a cell for it, which is read later like
    every other.
    """
    value = self.load(writer, context, None, index, nontemp)
    if value is None:
      value = writer.const(0.0, ScalarType(self.get_fptype()))
    return value

  def promise_zero(self, writer, context, index, where) -> None:
    """Say that the element at `index` of this register image holds a zero
    in the lanes where `where` holds (`IRBuilder.promise_zero`).  Emits
    nothing."""
    if self.stype not in (SymbolType.Register, SymbolType.Scratch):
      raise InternalError(f'{self.name}: a zero promised outside registers')
    writer.promise_zero(self, self.address_value(writer, context, index),
                        predicate=where)

  def store(self, writer, context, variable, index: List[Union[str, int, Immediate, Variable, LeadIndex]], nontemp):
    addrs = []
    assert self.stype != SymbolType.Data

    from tensorforge.backend.pir.core import Value as _Value
    lead = index[self.lead_dims[0]] if len(self.lead_dims) == 1 else None
    if (lead is None and len(self.lead_dims) > 1
        and self.register_layout() is not None
        and all(unwrap_lead(index[d]) is not None for d in self.lead_dims)):
      # A two-level image (`Options.lead_split`), every axis at the lane's
      # own element: an address `build_address` resolves like any other.
      # As text, the store would name the whole array, and no pass could
      # take a later read of it from the register that holds the value
      # (`pir.forward`) -- the image would go through shared memory.
      lead = index[self.lead_dims[0]]
    # A sliced store qualifies as well: its slicing offset sits in the
    # `LeadIndex` itself (`add_offset` folds it), so its address is an operand
    # here rather than a pinned name on the text path.
    structured = (isinstance(variable, _Value)
                  and lead is not None and unwrap_lead(lead) is not None
                  and self.stype in (SymbolType.Register, SymbolType.Scratch,
                                     SymbolType.Global, SymbolType.SharedMem))

    if structured and self.stype in (SymbolType.SharedMem,
                                    SymbolType.Register):
      # The third fill path.  A shared image is filled linearly by the loader
      # (`store_linear`), in bulk by the transfer, or -- here -- one element at
      # a time by a compute instruction writing an intermediate out of its
      # registers.  Each records how the image ends up distributed; without
      # this, an image written this way would read back as unknown.
      #
      # Derivable, unlike the linear paths: the index carries a `LeadIndex`,
      # which is exactly the distribution, so this reports what `layout_of`
      # already computes rather than restating it.
      self._note_layout(layout_of(index, self.num_threads), writer)

    # Decided *before* the text address is built, not after.  `self.access()`
    # emits the address as IR ops and the last of them carries `escapes`, so
    # it survives DCE whether or not anything reads it -- building one for a
    # store that then takes the structured path leaves a second, identical
    # address chain in the output next to the one `address_value` produces.
    mask_name = (elementmask.active()[1]
                 if self.stype == SymbolType.Global else None)
    if self.stack() > 1:
      mask_name = self._stack_mask(context, index)

    # One fixed element of a register dimension -- the peeled last row of an
    # odd extent at a lead width of two -- written by the lane that owns it.
    # Structured like the rest: `build_address` resolves a fixed element to
    # its slot.  As text, the array would be named in a raw statement, which
    # the register model has to take as the whole array live for the whole
    # body: `local_flux` at 35 rows and width two would read 2312 B for
    # ptxas's 213 registers, 2160 B of it arrays counted whole for one element
    # each.
    #
    # A value *without axes* qualifies for the same reason: it has no lead
    # dimension to resolve because it has no dimensions, it sits in slot
    # zero of every lane, and `address_value` says so.  Having nothing to
    # resolve is not the same as having something unresolvable.  That is
    # what a cross-lane reduction writes, and it wrote it as text --
    # `r1[0] = reduction<..>(..)`, beside a structured read of the same
    # buffer two lines down.
    named = (not structured
             and self.stype in (SymbolType.Register, SymbolType.Scratch)
             and (isinstance(lead, (int, np.integer))
                  or (not self.lead_dims and not index
                      # Not under an explicit vector.  There a structured
                      # store lowers to `simd<>::copy_to`, and the value
                      # without axes is a *scalar* -- the result of a
                      # horizontal fold, `hmax`, which has no such method.
                      # It renders and does not compile, which only
                      # `test_wrapped_syntax` catches.
                      and not _explicit_simd_writer(writer)))
             and isinstance(variable, _Value) and hasattr(writer, 'store'))
    # A value without axes in shared memory, for the same reason: it sits in
    # element zero of its buffer, and every lane writes it there -- no lane
    # owns an element of an image without a distributed axis.  Written as
    # text, the store would name its buffer and say nothing more: no pass
    # could see what it writes, or where, so no read of the buffer could
    # take the value from the register it is in (`pir.forward`), and a
    # second store of the same value would stay beside the first.
    axisless = (not structured and not named
                and self.stype == SymbolType.SharedMem
                and not self.lead_dims and not index
                and not _explicit_simd_writer(writer)
                and isinstance(variable, _Value) and hasattr(writer, 'store'))

    if not structured and self._memory_valid(index) is not None:
      raise InternalError(
          f'{self.name}: a full-lane tail reached a text store, which cannot '
          f'hold itself to the lanes that hold data')
    if _explicit_simd_writer(writer) and (
        self._lane_spacing(writer, index) != 1
        or not structured and any(_spreads(entry) for entry in index)):
      raise InternalError(
          f'{self.name}: a store of every lane\'s element, which an explicit '
          f'vector writes as one run from the first one on')
    if not structured and not named and not axisless:
      access = self.access(context, index, writer, addrs)
      fmt = not isinstance(variable, (str, int, float))
      var = '{0}' if fmt else variable
      if self.stype == SymbolType.Global:
        length = lead_width_of(index)
        if not context.target.nontemporal(self.get_fptype(), length):
          nontemp = False
        assign = context.target.lexic.glb_store(
            access, var, datatype=self.get_fptype(), length=length,
            nontemporal=nontemp)
      else:
        assign = f'{access} = {var};'

    guard = (writer.If(mask_name, guard='element') if mask_name is not None
             else contextlib.nullcontext())

    if structured:
      # The symmetric case to the structured load: the destination address and
      # the stored value are operands, not names inside a string.  A pass can
      # see that this write and a later read touch the same place, and the
      # address arithmetic is foldable instead of pinned behind a name the
      # text refers to.
      #
      # Global takes this path with Register and Scratch: `Op.STORE` carries
      # the nontemporal hint and the emitter asks the lexic, where resolving it
      # into a finished statement with `lexic.glb_store` at this call site
      # would leave nothing structured to emit.
      #
      # A non-Value variable stays on the text path: it is a literal, and
      # the spelling a literal gets is the emitter's to decide; routing it
      # here would change `0` into `0.0f` or the reverse for reasons unrelated
      # to the store.  An accumulation is a plain store here too: whether it
      # becomes an atomic add is the body's question (`pir.atomics`).
      # The width comes off the *stored value*, as it does in the emitter:
      # the buffer is typed by its element and would narrow every wide write
      # to its first component.  `RELAXED` for the same reason as in `load`.
      wide = getattr(getattr(variable, 'type', None), 'length', None)
      padded = self._memory_pad(index)
      if padded is not None:
        # The tail written whole: its lanes past `valid` are the tensor's
        # padding, which the caller may overwrite -- with zeros, so that
        # nothing a later kernel multiplies by a zero-padded operator can
        # carry a NaN out of it.  One select, where the narrow write would be
        # two messages (16 + 8) or a branch.
        lane = writer.lane_index(padded._block, padded._stride, hint='lead')
        inside = writer.op('lt', BOOL, lane, padded.valid, hint='g')
        variable = writer.op('select', variable.type, inside, variable, 0.0,
                             hint='pad')
      # Every lane stores at its own element, a zero or a number read for all
      # of them included.
      held = unwrap_lead(lead)[0]
      variable = writer.lane_spread(variable, held._block, held._stride)
      with guard:
        writer.store(self, variable,
                     self.address_value(writer, context, index),
                     align=None if wide is None else RELAXED,
                     # the kind of hint, not only whether there is one
                     # (`hints.cache_hint`): `bool` would make every one `cg`
                     nontemporal=nontemp or False,
                     cells=self.cell_lanes(index),
                     **({} if padded is not None else
                        self._valid_access(writer, index,
                                           self._memory_valid(index))))
    elif axisless:
      writer.store(self, variable, self.address_value(writer, context, index))
    elif (self.stype in (SymbolType.Register, SymbolType.Scratch)
          and not isinstance(lead, LeadIndex)):
      # One named element of a dimension that lives in the registers, so
      # exactly one lane holds it and the others must not write.
      #
      # *Which* lane is the question to get right.  The thread index and the
      # element index are the same number only at `lead_width == 1`: compared
      # directly, at width 2 a peeled element 32 would give
      # `threadIdx.x == 32` in a 32-lane wave -- a lane that does not exist,
      # so the accumulator for that element would never be written and the
      # store's `readlane` of it would read whatever the guarded main block
      # had left there.  One wrong element per column, always the last, on
      # every odd extent.
      #
      # The owning lane is `(element // width) % threads`, which is exactly
      # what `Symbol.load` computes for `bc_lane` when it broadcasts the same
      # element.  Taken from the symbol rather than derived here so the two
      # cannot drift: a store that guards a different lane than the load
      # broadcasts from is the same defect in the other direction.
      #
      # Deliberately *not* extended to Global alongside the branch above.
      # Global memory is shared: every lane addresses it directly, so no lane
      # owns an element and this guard would be answering a question global
      # memory does not ask.  What global *does* need is that exactly one lane
      # writes -- a different requirement, which `StoreRegToGlb` settles
      # where the source and the destination are both in scope.
      owner = self.owning_lane(index)
      # No lane owns an element of an image without a distributed axis: a
      # value without axes is the same on every lane, and each lane writes
      # its own copy.  Guarding it on `owner` would write
      # `threadIdx.x == None`.
      conds = []
      if owner is not None:
        conds.append(f'{context.target.lexic.thread_idx_x} == {owner}')
      if mask_name is not None:
        conds.append(mask_name)

      def emit():
        if named:
          wide = getattr(getattr(variable, 'type', None), 'length', None)
          writer.store(self, variable,
                       self.address_value(writer, context, index),
                       align=None if wide is None else RELAXED)
        else:
          writer.access_stmt(assign, self, Effect.WRITE, args=_operands(variable, addrs), fmt=fmt)

      if conds:
        with writer.If(' && '.join(conds)):
          emit()
      else:
        emit()
    else:
      # Text the lexic finished: nothing structured to attach a predicate to,
      # so the mask is the block it runs in.
      with guard:
        writer.access_stmt(assign, self, Effect.WRITE, args=_operands(variable, addrs), fmt=fmt)

  def _stack_mask(self, context, index) -> str:
    """The mask a write of a stacked operand runs under: its element's
    (`elementmask.stacked`), the one the stack's index names."""
    _, names = elementmask.stack_masks()
    if names is None:
      raise InternalError(f'{self.name}: a stacked operand written outside '
                          f'the trip of a stack')
    var = index[-1]
    lower = self.data_view.get_dim_offsets()[-1]
    if isinstance(var, (int, np.integer)):
      return names[int(var) - lower]
    text = var if isinstance(var, str) else var.write(context)
    if lower:
      text = f'({text} - {lower})'
    return '(' + ' : '.join([f'{text} == {e} ? {name}'
                             for e, name in enumerate(names[:-1])]
                            + [names[-1]]) + ')'

  def add_user(self, user):
    self._users.append(user)

  def replace_user(self, old, new) -> bool:
    """Swap a user in place, keeping its position in the list.

    Position matters: the first user declares the buffer's window and sizes it
    (`Generator._declare_buffers`).  A pass that rewrites an instruction by
    appending its replacement leaves the *replaced* one first, so the window
    is sized from a stale object -- observably, a rotating buffer sized for
    one stage and then overlapping its neighbor.
    """
    for i, user in enumerate(self._users):
      if user is old:
        self._users[i] = new
        return True
    return False

  def get_user_list(self):
    # set by instructions
    return self._users

  def get_first_user(self):
    return self._users[0]

  def get_last_user(self):
    return self._users[-1]

  def __str__(self):
    return f'name: {self.name}, type: {self.stype}, lead: {self.lead_dims}'

  def __repr__(self):
    return self.__str__()

class SymbolView:
  def __init__(self, symbol, view = None, offset = None):
    self.symbol = symbol
    self.bbox = view
    if view is None:
      self.bbox = symbol.data_view.get_bbox()
    self.offset = offset or ([0] * self.bbox.rank())

  def __str__(self):
    return f'{self.symbol} {self.bbox}'

  def __repr__(self):
    return self.__str__()


def passed_by_value(symbol) -> bool:
  """Whether the kernel takes this operand's numbers rather than its address.

  Either the caller passes them (`Residence.ARGUMENT`), or the generator took
  them from the description (`argument_constants`) -- which it decides per
  kernel, so that is the symbol's `embedded` and not the tensor's, which
  several kernels may share.
  """
  return (getattr(symbol, 'embedded', None) is not None
          or bool(getattr(getattr(symbol, 'obj', None), 'passed_by_value',
                          False)))

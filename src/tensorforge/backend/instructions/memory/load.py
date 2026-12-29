# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from typing import List, Union
import math
import numpy as np
from tensorforge.common.basic_types import Addressing
from tensorforge.common.matrix.tensor import Tensor
from . import AbstractShrMemWrite, MemoryInstruction
from tensorforge.backend.symbol import RELAXED, Symbol, SymbolType, DataView, write_loops, LeadLoop, Loop, add_offset
from tensorforge.common.exceptions import InternalError
from tensorforge.backend.writer import Writer
from tensorforge.backend.pir.core import BOOL, INDEX, Value
from tensorforge.common.context import Context
from tensorforge.backend.data_types import RegMemObject
from . import element_blocks
from .hints import cache_hint, readers


def _hint_allowed(loader) -> bool:
  """Whether a load from global memory may take the cache hint.

  Never where the source is batch-constant (`Addressing.NONE`): whatever
  reads it here, every other element reads it again -- a block's image of an
  operator is made by every block, and a merged run's staged member
  (`stage_members`) by every block on every trip -- and it is the data the
  hint is there to keep in the caches.  Streamed, those copies cost SeisSol's
  order-6 `localFluxAll` 6 % in double precision on gfx942, and a dense
  56 x 56 volume operator 8 %.

  Elsewhere where it is the only user of its source, or all of its users
  copy the same of it (`_copies`): operations that each stage what they read
  stage one box of an operand they share, and the pseudo-IR reads a later
  copy from the registers of the first where their lanes agree
  (`pir.forward`).  With `Options.hint_outputs` also where it is the only
  *reader*, or the readers copy the same: the read of a `+=` destination,
  whose other users only write it.

  And only from global memory.  The loader reads shared memory into
  registers too -- a merged run's rotated slot, reached through its table
  (`GetElementPtrBuilder.build`), is a binding named `glb_` and typed
  `SharedMem` -- and a hint spells a global access: `__ldcg` read the slot's
  shared address as a global one, and seissol60's viscoelastic derivative
  family faulted on it at order 6 on sm_120 and sm_90.
  """
  src = loader._src
  if src.stype not in (SymbolType.Global, SymbolType.Batch):
    return False
  if getattr(src.obj, 'addressing', None) == Addressing.NONE:
    return False
  users = src.get_user_list()
  if len(users) == 1 or _copies(users, loader):
    return True
  if not loader._context.get_user_options().hint_outputs:
    return False
  mine = readers(src)
  return (len(mine) == 1 and mine[0] is loader) or _copies(mine, loader)


def _copies(users, loader) -> bool:
  """Whether every one of `users` copies what `loader` copies of their
  source: the same box into registers, or the whole of it into shared memory
  in the same order."""
  mine = _copied(loader)
  return mine is not None and all(_copied(u) == mine for u in users)


def _copied(user):
  """What a loader copies of its source, or None for a user that is no
  loader."""
  if isinstance(user, GlbToRegLoader):
    return ('registers', list(user._bbox.lower()), list(user._bbox.upper()),
            list(user._offset), bool(user._linearize))
  if isinstance(user, GlbToShrLoader):
    return ('shared', user._permute, user._alignment)
  return None


def _tensor_tile(length, read_shape):
  """The tile one run of `length` elements is to the tensor data mover
  (`GlbToShrLoader._write_tensor`): rows of the operand's leading extent
  where that divides the run, one row of all of it otherwise -- each extent
  within the sixteen bits the descriptor holds it in -- and None where
  neither fits.  Its rows lie as far apart as they are long, so any such
  tile is the run."""
  from tensorforge.backend.pir.engines import TDM_TILE_LIMIT
  lead = read_shape[0] if read_shape else length
  if (lead and length % lead == 0 and lead <= TDM_TILE_LIMIT
      and length // lead <= TDM_TILE_LIMIT):
    return (length // lead, lead)
  if 0 < length <= TDM_TILE_LIMIT:
    return (1, length)
  return None


# to find a number coprime to the number of shared memory banks
def _find_next_coprime(number, conumber):
  for i in range(number, number + conumber):
    if math.gcd(i, conumber) == 1:
      return i

from . import vectorize


def _keeps_rows(width: int, linscale) -> bool:
  """Whether accesses `width` elements wide keep every row of a padded image
  whole.

  `linscale` is the rows' length in the operand and in the image, or None
  for an image that has the operand's rows.  A linear transfer counts in
  elements of the operand, and each access takes its address in the image
  from its first element: the rest of it follows that one.  So an access
  over the end of a row puts the first elements of the next row into the
  pad, where nothing reads them, and leaves their places in the image
  unwritten.  Accesses start on whole widths, so a row of whole widths ends
  where one ends; an image row of whole widths starts every access where an
  access that wide may start.
  """
  return linscale is None or (linscale[0] % width == 0
                              and linscale[1] % width == 0)


class LoadInstruction:
  pass

class GlbToShrLoader(AbstractShrMemWrite, LoadInstruction):
  _transfer = True

  def __init__(self, **kwargs):
    super(GlbToShrLoader, self).__init__(kwargs['context'])
    self._dest = kwargs['dest']
    self._src = kwargs['src']
    self._shr_mem = kwargs['shr_mem']
    self._num_threads = kwargs['num_threads']
    #: Set again by `set_threadconfig_pre`, which is where a blockwide
    #: transfer widens `_num_threads` to the block and this one does not
    #: follow.  Initialized here so that a transfer nobody reconfigures still
    #: answers the question.
    self._lanes = kwargs['num_threads']
    #: A shared image is not blocked -- the compute path reads it by element,
    #: not by lane -- so this stays 1 unless a caller says otherwise.
    self._lead_width = kwargs.get('lead_width', 1)
    self._permute: None = kwargs['permute']
    self._manual_unroll_threshold = 4
    self._no_memcpy = kwargs['no_memcpy'] if 'no_memcpy' in kwargs else False

    if 'max_load_offset' in kwargs:
      self._max_load_offset = kwargs['max_load_offset']
    else:
      self._max_load_offset = self._num_threads

    if 'blockwide' in kwargs:
      self._blockwide = kwargs['blockwide']
    else:
      self._blockwide = False

    if 'alignment' in kwargs:
      self._alignment = kwargs['alignment']
    else:
      self._alignment = 1
    if self._explicit_simd():
      # The image keeps the operand's rows here.  A transfer under an
      # explicit vector is a vector over all the lanes, read from one address
      # and written to one -- the tail's as well (`_write_tail_vector`) --
      # and a padded row holds it whole only where the row is a whole number
      # of those vectors long (`_keeps_rows`).  An image written out of
      # registers (`StoreRegToShr`) goes element by element and is padded
      # all the same.
      self._alignment = 1

    #: Copy the operand's storage scalar for scalar, as the host laid it out
    #: -- parts, their planes and any storage order included -- rather than
    #: its logical elements.  For the section prologue's preloaded operators:
    #: the image in shared memory is read with the same view as the buffer in
    #: global memory, so it has to be the same bytes.
    self._verbatim = kwargs.get('verbatim', False)

    self._check()
    self._lid_dim: Union[int, None] = None
    self._align_shm_volume: Union[int, None] = None
    self._tensor: Tensor = self._src.obj

    self._dest.add_user(self)
    self._src.add_user(self)
    self._shr_mem.add_user(self)
    self._is_ready: bool = False

    #: Whether the transfer is a `copy.async` where it can be one.  Where it
    #: cannot -- a source that is not a value of the body it is issued in --
    #: it moves its bytes with ordinary loads.
    self._use_cuda_memcpy = (self._context.target.async_staging(
                                 self._context.get_user_options(),
                                 self._num_threads,
                                 self._dest.get_fptype().size())
                             and not self._no_memcpy)
    #: tokens issued by this transfer, for the `LoadWait` that retires them
    self._tokens = []
    self._token_owner = None
    self._issued_structured = False
    #: did this transfer actually put something in flight?  `_use_cuda_memcpy`
    #: is a static choice; the reordering path ignores it and moves the data
    #: synchronously, so the flag alone cannot tell a wait what to do.
    self._issued_async = False

    if self._permute is None:
      self._permute = [i for i in range(len(self._src.obj.shape))]

    #: Whether the copy walks the operand's box cell by cell, each cell to its
    #: own place in the image, instead of copying its storage as it lies.
    #: Never for a compressed operand: its image holds the stored entries in
    #: memory's order, because that is where its readers look for them -- the
    #: pattern says where an entry is in the one as in the other
    #: (`Symbol.load`) -- whichever axis they transpose.
    self._needs_reorder = (
        self._tensor.is_dense()
        and self._permute != [i for i in range(len(self._src.obj.shape))])

    self._get_bounding_box_dense()

  def set_threadconfig_pre(self, num_threads, mults):
    #: Lanes one work-item covers, as opposed to `_num_threads`, which is how
    #: many the whole team covers.  The two coincide except for a blockwide
    #: transfer, where the team is the block and the work-item is still one
    #: multiplication's worth -- and under an explicit vector that difference
    #: decides the width of the register the transfer moves through.
    self._lanes = num_threads
    if self._blockwide:
      self._num_threads = num_threads * mults

  def _hop_granularities(self):
    """Elements per hop this transfer will try, widest first.

    The widths `_write_datatransfer` walks, named once so that the permutation
    can ask the same question the transfer answers.

    Bounded by what is *proved* about the source address, not by what is
    likely: `cp.async` needs both ends naturally aligned to the width it
    moves, and `Symbol.linear_align_bytes` is the promise the frontend
    attached -- 16 where the layout reports an aligned stride, the element
    size where it reports nothing.  An unproved alignment and a natural one
    are the same number and opposite facts, so the element size means width 1,
    and the whole transfer drops to it rather than only its tail.  Where a
    load and a store move the bytes and the target can write a wide access
    that is legal at element alignment, an unproved source keeps the width and
    is written that way instead (`_hop_claim`).

    The destination is 16-byte aligned by construction (the allocator starts
    every buffer in either arena on 16 bytes, `pir.allocate`), so it
    constrains nothing here.  Its *permutation*
    does, and that is asked at the access -- see `_swizzle_cap`.
    """
    elem = self._dest.get_fptype().size()
    # Also where the target cannot write a wide access that is legal at
    # element alignment (`Target.relaxed_vectors`): a `sycl::vec` read from a
    # pointer-based operand that is only element-aligned is undefined, and on
    # a CPU device it is an aligned vector load that faults.
    proven = (self._use_cuda_memcpy
              or not self._context.target.relaxed_vectors)
    limit = min(16, self._src.linear_align_bytes()) if proven else 16
    sizes = self._context.target.copy_async_sizes()
    if self._use_cuda_memcpy and sizes:
      # And by the widest copy the target moves a lane at once: sixteen
      # bytes of `cp.async`, four of AMD's LDS-DMA as TF issues it
      # (`Target.copy_async_sizes`) -- a wider hop would take every copy of
      # the body back to loads and stores (`Emitter._decide_async`).  A
      # device without the copy has none, and lowers them all that way.
      limit = min(limit, max(sizes))
    return [m for m in [4, 2, 1] if m * elem <= limit]

  def _swizzle_cap(self, writer) -> int:
    """The widest access the destination's permutation admits, in elements.

    A permuted window moves *granules*, and an access wider than one granule
    would be permuted by its first element only -- which is what
    `PirBuilder._check_width` refuses.  So the transfer narrows instead: a
    16-byte load is worth having and a wrong one is not.

    Usually no constraint at all, because `_swizzle` grants a granule at least
    as wide as `transfer_granule()` or declines to permute.  Asked even so:
    the window may carry a permutation this transfer did not choose -- the
    matrix path sets one on its own tiles -- and the invariant then holds only
    by nobody having tried.
    """
    buf = self._destination_buffer(writer) if writer is not None else None
    swz = getattr(getattr(buf, 'type', None), 'swizzle', None)
    if swz is None:
      return 16
    return max(1, swz.granule) if swz.width > 1 else 16

  def transfer_granule(self) -> int:
    """See `AbstractShrMemWrite.transfer_granule`: the widest hop, which is
    what a permutation of the destination has to keep whole."""
    return max(self._hop_granularities())

  def _next_size(self, size):
    return _find_next_coprime(size, self._context.target.hw.shmem_banks)

  def _explicit_simd(self) -> bool:
    return self._context.target.explicit_simd

  def _lane_span(self) -> int:
    """How many elements of one hop a single work-item carries.

    Under SPMD the answer is one: a thread moves `increment` elements and the
    team moves `_num_threads` of those. Under an explicit vector the work-item
    *is* the wave, so it carries `_lanes` granules at once and the transfer's
    register is that much wider -- which is a fact about the declaration and
    therefore has to be stated, not left in the address.
    """
    return self._lanes if self._explicit_simd() else self._num_threads

  def _linear_idx(self):
    """Where this work-item's share of a linear transfer begins.

    Under SPMD that is the thread's own index, and the lane term rides in the
    address.  Under an explicit vector there is no lane index to ask for --
    `EsimdEmitter._thread_idx('x')` refuses the question, since one work-item
    holds the whole vector -- so the share of a per-multiplication transfer
    begins at zero and the distribution has moved into the type.

    A blockwide transfer keeps a term, because the team really is several
    work-items: work-item `y` owns lanes `[y * lanes, (y + 1) * lanes)`, and
    those are contiguous granules, so its share begins at `y * lanes`.

    This is text rather than a PIR value, and that is why it has to be said
    here: the transfer is built by the macro layer and never passes the
    emitter that would refuse `item.get_local_id(0)`.  It would reach the
    generated kernel as an ordinary subscript instead -- an address that is
    wrong and compiles.
    """
    lexic = self._context.target.lexic
    if self._explicit_simd():
      if self._blockwide:
        return f'({lexic.thread_idx_y} * {self._lanes})'
      return '0'
    if self._blockwide:
      # The thread's own number in the block, so the *hardware* axes: where a
      # multiplication spans waves the lane is derived from them
      # (`Generator._lane_mapping`) and numbers the lanes of one
      # multiplication, which several threads of the block share.
      tid_x = getattr(lexic, 'raw_thread_idx_x', lexic.thread_idx_x)
      tid_y = getattr(lexic, 'raw_thread_idx_y', lexic.thread_idx_y)
      dim_x = getattr(lexic, 'raw_block_dim_x', lexic.block_dim_x)
      return f'({tid_x} + {tid_y} * {dim_x})'
    else:
      return f'{lexic.thread_idx_x}'

  def _sum(self, writer, *terms):
    """`terms` added, as a value, with the constants folded on the way."""
    const = sum(t for t in terms if isinstance(t, (int, np.integer)))
    out = None
    for t in terms:
      if isinstance(t, (int, np.integer)):
        continue
      out = t if out is None else writer.op('add', INDEX, out, t, hint='a')
    if out is None:
      return int(const)
    return out if not const else writer.op('add', INDEX, out, int(const),
                                           hint='a')

  def _hop_offset(self, writer, increment, step):
    """Where this work-item's share of hop `step` begins, as a value.

    `increment * linear_idx + step * num_threads`: the lane's own granule
    within the hop, plus the hops the team has already moved.  `None` where
    `_linear_index_value` has none, and the caller keeps the text.
    """
    lane = self._linear_index_value(writer)
    if lane is None:
      return None
    terms = [writer.op('mul', INDEX, lane, increment, hint='h')
             if increment != 1 else lane]
    if isinstance(step, (int, np.integer)):
      terms.append(int(step) * self._num_threads)
    else:
      terms.append(writer.op('mul', INDEX, step, self._num_threads, hint='h'))
    return self._sum(writer, *terms)

  def _linscaled(self, writer, offset, linscale):
    """`(x / read) * dst + x % read`, as values -- the padded-row rescale of
    the destination index (`linscale`), which is text everywhere else."""
    if linscale is None:
      return offset
    read, dst = linscale
    rows = writer.op('div', INDEX, offset, read, hint='row')
    return writer.op('add', INDEX,
                     writer.op('mul', INDEX, rows, dst, hint='row'),
                     writer.op('rem', INDEX, offset, read, hint='col'),
                     hint='a')

  def _source_address_value(self, writer, index):
    """`_source_address` as an operand rather than a pinned name."""
    if self._src.stack() != 1:
      return None
    return self._src.address_value(writer, self._context, index)

  def _linear_index_value(self, writer):
    """`_linear_idx` as a value, or `None` where there is no value for it.

    The guards of a ragged transfer compare against this, and a guard
    spelled as text is an `Op.RAWBLOCK`: unmovable by construction, so
    `schedule.touches` answers `None` for it *and for every region holding
    it*, and nothing may be reordered across the hop it wraps.  119 of the
    corpus's remaining opaque nodes are these four comparisons.

    `None` for the block-wide spelling, which reads the *raw* hardware axes
    and the block dimension -- `thread_id` gives the logical ones, which
    differ wherever a multiplication spans waves, and there is no value for
    the other two yet.  The caller keeps the text there rather than
    comparing against a different number.
    """
    if not hasattr(writer, 'if_'):
      return None
    if self._explicit_simd():
      # Text there.  One work-item holds the whole vector, so the index is
      # the constant zero -- and a constant has no lane distribution, which
      # is exactly what the explicitly vectorized lowering requires of every
      # value it types ("no tracked distribution and cannot be given an
      # ESIMD type").  The guard is a compile-time truth there anyway.
      return None
    if self._blockwide:
      # `raw_tid_x + raw_tid_y * blockDim.x`, with the block extent as the
      # number it is: the launch is `threads_per_mult / mults_per_block`
      # along `x`, and both are settled before this transfer is built.
      # Checked against the launch the generator goes on to emit, over the
      # whole case corpus: 57 of 57 agree.  (`self._num_threads` is the
      # block-wide team here, not the lanes of one multiplication -- taking
      # it for the extent is wrong by a factor of eight to sixteen, and
      # wrong in a way that compiles.)
      mults = self._shr_mem.obj.get_mults_per_block()
      if not mults or self._num_threads % mults:
        return None
      block_x = self._num_threads // mults
      return writer.op('add', INDEX, writer.thread_id('x', raw=True),
                       writer.op('mul', INDEX,
                                 writer.thread_id('y', raw=True), block_x,
                                 hint='row'),
                       hint='lin')
    return writer.thread_id('x')

  def _lane_guard(self, writer, op: str, bound: int):
    """`_linear_idx() <op> bound` as a region, structured where it can be."""
    value = self._linear_index_value(writer)
    if value is None:
      text = {'lt': '<', 'eq': '=='}[op]
      return writer.If(f'{self._linear_idx()} {text} {bound}')
    return writer.if_(writer.op(op, BOOL, value, bound, hint='g'))

  def _get_bounding_box_dense(self):
    # The parts belong to the *global* tensor: the staging tile below is
    # built from what was copied into it, so its elements are single
    # scalars whatever the source was stored as.
    self._src.data_view = DataView(shape=self._tensor.get_actual_shape(),
                                   permute=None,
                                   bbox=self._tensor.get_bbox(),
                                   elem_parts=self._tensor.storage_parts,
                                   owner=self._tensor)

    src_real_shape = self._tensor.bbox.sizes()
    if self._verbatim:
      # One contiguous run of `storage_volume` scalars.  Counted in elements,
      # as the other branches do, the copy would stop at the first part of a
      # two-part operand: 3136 of 6272 scalars for a split 56x56, and the
      # kernel would multiply by whatever the arena holds behind them.
      volume = self._tensor.storage_volume()
      shape = list(self._tensor.get_actual_shape())
      self._dest.data_view = DataView(shape=shape, permute=None,
                                      bbox=self._tensor.get_bbox(),
                                      elem_parts=self._tensor.storage_parts,
                                      owner=self._tensor)
      self._shm_volume = volume
      self._read_shape = shape
      self._dst_shape = shape
      self._loop_indices = []
      self._loadsize = volume
      return
    dst_bbox = self._tensor.get_bbox() # BoundingBox([0] * len(self._tensor.shape), src_real_shape)
    dst_shape = []
    read_shape = []
    loop_indices = []
    offset = 0
    loadsize = 1
    need_transpose = True

    if self._tensor.is_dense():

      # TODO: remove distinction between tensor shape and real shape
      for i in range(len(src_real_shape)):
        # offset += self._tensor.shape[i] - src_real_shape[i]
        if offset <= self._max_load_offset:
          readshape = src_real_shape[i] # self._tensor.shape[i]
        else:
          readshape = src_real_shape[i]
          loop_indices += [i]
        if self._permute[i] == 0: # TODO: not ideal
          need_transpose = False
        if need_transpose:
          dstshape = self._next_size(readshape)
        else:
          dstshape = readshape

        # TODO: move somewhere else?
        if i == 0:
          dstshape = ((dstshape + self._alignment - 1) // self._alignment) * self._alignment

        dst_shape += [dstshape]
        read_shape += [readshape]
        if len(loop_indices) <= 1:
          loadsize *= readshape

      # cap the first loop index, we're still contiguous there
      if len(loop_indices) > 0:
        loop_indices = loop_indices[1:]
    else:
      loadsize = self._tensor.memory()
      read_shape = list(src_real_shape)
      dst_shape = list(src_real_shape)

    self._dest.data_view = DataView(shape=dst_shape,
                                    permute=None,
                                    bbox=dst_bbox)

    self._read_shape = read_shape
    self._dst_shape = dst_shape

    self._loop_indices = loop_indices
    self._loadsize = loadsize
    self._shm_volume = self._filled()

  def _filled(self) -> int:
    """How far the copy writes into its image, in elements, which is the room
    the image is given.

    The image's own shape where its cells are written each at its place --
    walked one by one, run by run, or in rows with a pad behind them -- and
    the length of the one run otherwise: the box as it lies, or the stored
    entries of a compressed operand, which are fewer than its box has cells.
    Read off what `gen_code_inner` goes by, so that the room follows a change
    of the copy.
    """
    if (self._needs_reorder or self._loop_indices
        or self._dst_shape != self._read_shape):
      return self._dest.data_view.get_volume()
    return self._loadsize

  def gen_code_inner(self, writer: Writer) -> None:
    allow_nontemporal = cache_hint(self._context, _hint_allowed(self))
    if self._verbatim and self._tensor.storage_volume() != self._loadsize:
      # The storage was decided after the image was sized -- an order offered
      # at emission, say -- and the reservation made for it is the old size.
      # Copying the new one would run into the next operator's image.
      raise InternalError(
          f'{self._dest.name}: {self._tensor.alias} occupies '
          f'{self._tensor.storage_volume()} scalars now, and its image in '
          f'shared memory was reserved for {self._loadsize}')


    if self._needs_reorder:
      src_bbox = self._src.data_view.get_bbox()
      loops = []
      # Same width as the compute instruction that reads this image, for the
      # same reason as in `store.py`: the register array is blocked by it, and
      # filling it cyclically while the compute reads it blocked puts most
      # entries in the wrong place without any diagnostic.
      loops += [LeadLoop('i0', src_bbox.lower()[0], src_bbox.upper()[0],
                         self._num_threads, 1, width=self._lead_width)]
      for i in range(1, src_bbox.rank()):
        loops += [Loop(f'i{i}', src_bbox.lower()[i], src_bbox.upper()[i], 1)]

      def inner(indices):
        value = self._src.load_or_zero(writer, self._context, indices, allow_nontemporal)
        self._dest.store(writer, self._context, value, indices, False)

      # The reordering path moves the data with ordinary loads and stores.
      # Nothing is in flight when it returns, so nothing may be waited for.
      self._issued_async = False
      write_loops(self._context, writer, loops, inner)
    else:
      structured_issue = self._use_cuda_memcpy and self._structured_copy(writer)
      # Nothing is in flight unless the structured route carried it, and a
      # wait for a transfer that never issued is a wait that never retires.
      self._issued_async = structured_issue
      if structured_issue:
        self._tokens = []
        self._token_owner = getattr(writer, 'uid', None)
        self._issued_structured = True

      loops = [writer.For(f'int32_t i{i} = 0; i{i} < {self._dest.data_view.shape[i]}; ++i{i}', True) for i in self._loop_indices]

      for loop in loops:
        loop.__enter__()

      index = list(self._dest.data_view.get_dim_offsets())
      for li in self._loop_indices:
        index[li] = f'i{li}'

      linscale = None
      if len(self._dst_shape) > 0 and self._dst_shape[0] != self._read_shape[0]:
        linscale = (self._read_shape[0], self._dst_shape[0])

      k = self._src.stack()
      if k > 1:
        # A stacked operand is an element's memory per element of the stack,
        # each behind a pointer of its own (`Symbol.stacked_binding`): one
        # transfer each, the image's last index naming the element.
        if self._loop_indices and self._loop_indices[-1] == len(index) - 1:
          raise InternalError(f'{self._dest.name}: the stack of '
                              f'{self._src.name} walked by a loop')
        for e in range(k):
          self._write_datatransfer(writer, 0, 0, index[:-1] + [e],
                                   self._loadsize // k, allow_nontemporal,
                                   linscale)
      elif not (structured_issue
                and (self._write_bulk(writer, index, linscale)
                     or self._write_tensor(writer, index, linscale))):
        self._write_datatransfer(writer, 0, 0, index, self._loadsize,
                                 allow_nontemporal, linscale)

      for loop in loops[::-1]:
        loop.__exit__(None, None, None)

  def _write_bulk(self, writer, index, linscale) -> bool:
    """The whole window as one bulk copy (`Options.bulk_copies`), where it
    can be one; False where the transfer keeps `cp.async`.

    Where it can: the target has the tensor memory accelerator
    (`Target.bulk_copy_path`), and the transfer is one multiplication's, in a
    section's body -- whose prologue is where the barrier the copy completes
    on is armed (`IRBuilder.bulk_channel`).  And the window is one run, as
    the copy moves it: no reordering, no rows of its own, no padded rows,
    no permutation; a multiple of sixteen bytes, from a source the operand
    proves sixteen-byte aligned (`Symbol.linear_align_bytes`), into a window
    the allocator starts on sixteen bytes (`pir.allocate`).  The first
    thread of the multiplication issues it and every thread waits for it.
    """
    if not getattr(self._context.get_user_options(), 'bulk_copies', False):
      return False
    if self._src.stack() > 1:
      return False
    if not self._context.target.bulk_copy_path() or self._explicit_simd():
      return False
    if (self._blockwide or self._loop_indices or self._needs_reorder
        or linscale is not None):
      return False
    if not self._shared_body or not hasattr(writer, 'copy_bulk'):
      return False
    elem = self._dest.get_fptype().size()
    if (self._loadsize * elem) % 16 or self._src.linear_align_bytes() < 16:
      return False
    if self._swizzle_cap(writer) != 16:
      return False
    # Behind the arming, the multiplication's own barrier, spelled as every
    # other barrier of the multiplication is: a named one does not exist for
    # every width (`Target.sync_mult`).
    from ..sync_block import SyncThreads
    barrier = writer.bulk_channel(
        self._dest.name, leader=f'{self._linear_idx()} == 0',
        participants=SyncThreads(self._context,
                                 self._num_threads).participants(),
        threads=self._num_threads)
    if barrier is None:
      return False
    # The claim a copy of the same bytes in hops leaves on the image.
    self._dest._record_linear_layout(0, 1, self._lane_span(), writer)
    dest_access_index = self._dest.access_address(self._context, index, writer)
    src_access_index = self._src.access_address(self._context, index, writer)
    self._tokens.append(writer.copy_bulk(
        self._destination_buffer(writer), self._src.pir_buffer(writer),
        barrier=barrier, dst_index=(f'0 + {dest_access_index}',),
        src_index=(f'0 + {src_access_index}',), elems=self._loadsize))
    return True

  def _write_tensor(self, writer, index, linscale) -> bool:
    """The whole window as one tile of gfx1250's tensor data mover
    (`Options.amd_tensor_copies`), where it can be one; False where the
    transfer keeps its copies a lane.

    Where it can: the target has the tensor data mover
    (`Target.tensor_copies`), and the transfer is in a section's body, whose
    descriptors are made behind every pass that moves a copy (`pir.tensors`).
    The window is one run, as the copy moves it: no reordering, no rows of
    its own, no padded rows, no permutation, one binding for its source, of
    elements whose size the descriptor spells.  It is an operator the block
    preloads (`_blockwide`), for the block's lanes, a whole number of waves:
    the block's first wave issues the copy, and the descriptor is that
    wave's (`IRBuilder.copy_tensor`).  A multiplication's own window keeps
    its copies a lane: the tensor copies of a body are all for the same
    lanes, since a wave counts only the ones it issues
    (`Emitter._tdm_refusal`).  The run is a tile of rows of the operand's
    leading extent where that divides it, and one row otherwise
    (`_tensor_tile`).
    """
    if not getattr(self._context.get_user_options(), 'amd_tensor_copies',
                   False):
      return False
    target = self._context.target
    if not target.tensor_copies() or self._explicit_simd():
      return False
    if (self._src.stack() > 1 or self._loop_indices or self._needs_reorder
        or linscale is not None):
      return False
    if not self._shared_body or not hasattr(writer, 'copy_tensor'):
      return False
    if self._swizzle_cap(writer) != 16:
      return False
    from tensorforge.backend.pir.engines import TDM_ELEMENT_BYTES
    if self._dest.get_fptype().size() not in TDM_ELEMENT_BYTES:
      return False
    if not self._blockwide:
      return False
    threads = self._num_threads
    if threads % target.hw.vec_unit_length:
      return False
    lane = self._linear_index_value(writer)
    tile = _tensor_tile(self._loadsize, self._read_shape)
    if lane is None or tile is None:
      return False
    # The claim a copy of the same bytes in hops leaves on the image.
    self._dest._record_linear_layout(0, 1, self._lane_span(), writer)
    dest_access_index = self._dest.access_address(self._context, index, writer)
    src_access_index = self._src.access_address(self._context, index, writer)
    self._tokens.append(writer.copy_tensor(
        self._destination_buffer(writer), self._src.pir_buffer(writer),
        shape=tile, pitch=tile[1], threads=threads, team='block', lane=lane,
        dst_index=(f'0 + {dest_access_index}',),
        src_index=(f'0 + {src_access_index}',)))
    return True

  def _bypass_covering(self, writer, src_offset, length, linscale=None) -> int:
    """Elements per access if this whole run can take the L1-bypassing form.

    Width is not only a count of accesses here.  On sm_120 the 16-byte
    `cp.async` lowers to `cp.async.cg` and `LDGSTS.E.BYPASS.128`, while the
    4- and 8-byte ones lower to `cp.async.ca` and fill L1 on the way -- so a
    staging transfer that ends in narrower accesses evicts the working set of
    every other read in the kernel, which for a kernel already at its L1
    datapath is the expensive half.  The zero-filling variant keeps the bypass
    (`LDGSTS.E.BYPASS.128.ZFILL`), which is what lets a ragged run stay on it
    instead of finishing in two narrower passes and a scalar tail.  Measured
    from the PTX and SASS this toolchain emits, not from the documentation.

    Zero -- keep the stepping -- unless all of it holds:

    * the asynchronous path is available at all, and this transfer takes it;
    * the widest admissible access is exactly sixteen bytes (`_hop_granularities`
      proves the source alignment, `_swizzle_cap` the destination's permutation)
      and the run starts on that boundary;
    * the run is the only one, so the elements the last access zero-fills are
      past the data rather than in the next row of it -- a padded row would do
      as well, and `stage_row_bytes` is how one gets asked for;
    * a sixteen-byte access keeps every row of a padded image whole
      (`_keeps_rows`);
    * the window has room for them, which `align_shr_mem` gives by rounding a
      stage up to the vector unit.
    """
    if not (self._use_cuda_memcpy and self._structured_copy(writer)):
      return 0
    if self._explicit_simd() or self._loop_indices or self._needs_reorder:
      return 0
    if not self._context.get_user_options().align_shr_mem:
      return 0
    elem = self._dest.get_fptype().size()
    width = min(max(self._hop_granularities()), self._swizzle_cap(writer))
    if width * elem != 16 or src_offset % width:
      return 0
    if not _keeps_rows(width, linscale):
      return 0
    if length % width and self._context.target.lexic.copy_async('d', 's', 16, 4) is None:
      # The last access covers part of an element group, which only the
      # zero-filling form can do, and this target has none.
      #
      # Reachable, though a strided operand cannot show it: there the run *is*
      # the storage volume, which is the batch stride, so a stride that is a
      # multiple of sixteen bytes and a run that is not a multiple of four
      # elements are the same number twice.  `Addressing.PTR_BASED` has no
      # stride at all -- every element names its own buffer -- so the promise
      # is about those buffers and says nothing about the length.  45 elements
      # behind pointers is then a run that not only ends ragged but, at 16
      # lanes, never reaches one whole sixteen-byte round: without the fill it
      # goes to L1 in its entirety.
      return 0
    if self.stage_size() < length + width:
      return 0
    return width

  def _write_datatransfer(self, writer, src_offset, dst_offset, index, length, nontemporal, linscale=None):
    pos = 0

    granularities = self._hop_granularities()

    wide = self._bypass_covering(writer, src_offset, length, linscale)
    if wide:
      # Every access sixteen bytes, so every access bypasses L1.  The whole
      # rounds first, then the one partial round: the lanes that still have a
      # full access, and then the single lane whose access straddles the end,
      # which zero-fills the rest.  Two guards where the stepping has two
      # narrower passes and a scalar tail -- and the point is not that there
      # are fewer of them.
      pos = (length // (self._num_threads * wide)) * wide
      self._write_hop(writer, src_offset, dst_offset, index, 0, pos, wide,
                      nontemporal, linscale)
      rest = length - pos * self._num_threads
      if rest:
        whole, part = divmod(rest, wide)
        if whole:
          with self._lane_guard(writer, 'lt', whole):
            self._write_hop(writer, src_offset, dst_offset, index, pos,
                            pos + wide, wide, nontemporal, linscale)
        if part:
          # The one lane whose access straddles the end: `part` elements of
          # source and the rest zeroed, in an access that is still sixteen
          # bytes and still bypasses L1.
          with self._lane_guard(writer, 'eq', whole):
            self._write_hop(writer, src_offset, dst_offset, index, pos,
                            pos + wide, wide, nontemporal, linscale,
                            zfill=wide - part)
      return

    cap = self._swizzle_cap(writer)
    for vecsize in granularities:
      if (vecsize <= cap and src_offset % vecsize == 0
          and _keeps_rows(vecsize, linscale)):
        num_hops = ((length - pos * self._num_threads) // (self._num_threads * vecsize)) * vecsize
        self._write_hop(writer, src_offset, dst_offset, index, pos, pos + num_hops, vecsize, nontemporal, linscale)
        pos += num_hops
    rest = length % self._num_threads
    if rest > 0:
      if self._explicit_simd():
        self._write_tail_vector(writer, src_offset, dst_offset, index, pos,
                                rest, nontemporal, linscale)
      else:
        # The tail: `length % num_threads` elements, moved by the lanes below
        # `rest`.  A guard block, not the copy's own predicate, and not for
        # want of support: `copy_async` takes one, but it has to be a Value
        # and `_linear_idx()` is text.  The block costs nothing here -- a
        # token has no C++ representation, so nothing is scoped inside it that
        # the wait needs to name.  With the linear index as a Value, the guard
        # would be the copy's predicate instead.
        with self._lane_guard(writer, 'lt', rest):
          self._write_hop(writer, src_offset, dst_offset, index, pos, pos+1, 1, nontemporal, linscale)

  def _write_tail_vector(self, writer, src_offset, dst_offset, index, pos,
                         rest, nontemporal, linscale):
    """The tail, as narrower transfers rather than as a guard on the lane.

    `if (linear_idx < rest)` is a statement about which lanes take part, and
    under an explicit vector there is no lane to make it about: the condition
    is a scalar, so the branch is taken whole or not at all and the transfer
    inside it moves the full register width -- `num_threads` elements where
    `rest` were meant, over the top of whatever follows the tile.

    What the guard says instead is that the transfer is `rest` elements wide,
    and a width is something this lowering can spell.  So the tail becomes one
    transfer per participating work-item, each of a *compile-time* width:
    work-item `j` carries `min(lanes, rest - j * lanes)` granules beginning at
    `j * lanes`.  A runtime-varying width would not be expressible, which is
    why the split is over work-items and not over a bound.

    Per multiplication there is only ever one work-item, so the common case is
    a single transfer of `rest` and no guard at all.  Blockwide -- which is
    `preload_globals`, once per block in the prologue -- is where more than one
    chunk appears, and the guard on `y` there is a scalar branch on a scalar
    value, which is the kind this model does have.
    """
    lexic = self._context.target.lexic
    lanes = self._lanes
    for j in range((rest + lanes - 1) // lanes):
      width = min(lanes, rest - j * lanes)
      # No separate base: under the guard `y == j` the blockwide
      # `_linear_idx()` is `j * lanes` already, and per multiplication it is
      # zero and `j` is only ever zero.  So the address the hop builds is the
      # one this chunk wants, and only its *width* has to be narrowed.
      if self._blockwide:
        # The multiplication's own index, which `thread_id` answers as a
        # value: `y` is not the lane, so the raw-axis caveat of
        # `_linear_index_value` does not apply here.
        guard = (writer.if_(writer.op('eq', BOOL, writer.thread_id('y'), j,
                                      hint='g'))
                 if hasattr(writer, 'if_') and not self._explicit_simd()
                 else writer.If(f'{lexic.thread_idx_y} == {j}'))
        with guard:
          self._write_hop(writer, src_offset, dst_offset, index, pos, pos + 1,
                          1, nontemporal, linscale, lanes=width)
      else:
        self._write_hop(writer, src_offset, dst_offset, index, pos, pos + 1,
                        1, nontemporal, linscale, lanes=width)

  @staticmethod
  def _hop_claim(symbol, offset, width):
    """What an access `width` elements wide into `symbol` at `offset`, and at
    the whole widths a hop adds to it, proves about its address: a byte count
    of at least the access, or `RELAXED`, which spells it with the vector type
    that needs no more than the element -- and `None` for one element, which
    is not a vector at all.

    The base is what `Symbol.linear_align_bytes` promises, and the lane and
    hop terms of the index are multiples of `width` by construction, so only
    `offset` can take from it (`Symbol._linear_claim`).  Nor does a row of a
    padded image: an access keeps one whole, and the image's rows are whole
    widths (`_keeps_rows`).  Without a promise -- an operand the frontend says
    nothing about -- the width stands and the spelling is what changes: a
    transfer only the cast held back would read its operand an element at a
    time.
    """
    if width == 1:
      return None
    claim = symbol._linear_claim(offset, width)
    if claim == RELAXED or claim < width * symbol.get_fptype().size():
      return RELAXED
    return claim

  def _write_hop(self, writer, src_offset, dst_offset, index, start, end,
                 increment, nontemporal, linscale, lanes=None, zfill=0):
    """`lanes` narrows the transfer's own register without touching the claim
    the fill leaves on the image.

    Two different statements, and not one number.  The register is what
    this work-item moves in one go; the claim is how the *image* is spread
    once the fill is done, which every later read of it reports.  A tail chunk
    narrows the first and must not touch the second -- two fills recording
    different claims about one image leave it unknown, and unknown is a
    declaration the explicit-vector lowering cannot write.
    """
    span = self._lane_span() if lanes is None else lanes
    if end > start:
      src_buf = self._source_buffer(writer, index)
      # The name the text spells the source by: an element of a stack goes
      # by its pointer's.
      src_name = (self._src.name if self._src.stack() == 1
                  else self._src.stacked_spelling(src_buf))
      if increment > 1:
        vectortype = self._context.target.lexic.get_fptype(self._dest.get_fptype(), increment)
        typeprefix = f'*({vectortype}*)&'
      else:
        typeprefix = ''

      # Not gated on `_use_cuda_memcpy`: gated, every non-NVIDIA transfer
      # would write the window as raw text -- `s0[...] = glb_load(...)` with
      # the address built by `access_address`, never passing through `store`.
      # Two consequences, and the second is the one that matters: nothing
      # could see what the transfer touches, and a permuted window would be
      # read through `load` and written around it -- the reads applying the
      # swizzle and the writes not.
      structured = self._structured_copy(writer)
      if structured and self._use_cuda_memcpy:
        # One `copy.async` per hop, carrying the hop's extent.  The vector
        # width stops being a cast on both sides of an assignment and becomes
        # `elems`, which is what the emitter needs anyway to check the
        # transfer size against `Target.copy_async_sizes`.
        # The same claim the synchronous branch below records.  A `copy.async`
        # distributes its destination exactly as a load-and-store pair does --
        # the engine moves the bytes, not the mapping -- so leaving it unsaid
        # here would make the answer depend on which transfer the target
        # happens to use.
        self._dest._record_linear_layout(dst_offset, increment,
                                         self._lane_span(), writer)
        dst_buf = self._destination_buffer(writer)
        def write_load(lhs, rhs, _d=dst_buf, _s=src_buf, _n=increment,
                       _z=zfill):
          self._tokens.append(writer.copy_async(
              _d, _s, dst_index=(lhs,), src_index=(rhs,), elems=_n,
              zfill=_z, threads=self._lanes))
      elif structured:
        # No async engine, so the transfer is a load and a store, spelled in
        # a way every pass can read.
        from tensorforge.backend.pir.core import (LaneAxis, RegisterLayout,
                                                   ScalarType)
        fpt = self._dest.get_fptype()
        # A staging transfer is lane-linear: `contiguous_index` is
        # `increment * linear_idx() + ...`, so lane `t` carries granule `t`,
        # and `increment` is a vector width rather than a lane stride.  The
        # ESIMD lowering needs this said -- an SPMD backend can leave the
        # distribution in the index expression, a vector one cannot.
        xfer_layout = RegisterLayout((LaneAxis(span, 1),))
        # Said on the *destination* as well, not only on the value in flight.
        # A later read of this image is `load_linear`, whose address has no
        # lane term at all -- it reports what the fill recorded and can derive
        # nothing.  Stating the claim only on the loaded value would leave the
        # symbol unknown, so every consumer of the staged image would have to
        # fail closed: invisible under SPMD, where unknown costs precision, and
        # fatal under an explicit vector, where a declaration cannot be written
        # without a distribution.
        #
        # Same call `store_linear` makes for the other fill path, so the two
        # cannot record different claims about the same shape.
        self._dest._record_linear_layout(dst_offset, increment,
                                         self._lane_span(), writer)
        dst_buf = self._dest.pir_buffer(writer)
        # What each end proves for an access this wide (`_hop_claim`).
        src_claim = self._hop_claim(self._src, src_offset, increment)
        dst_claim = self._hop_claim(self._dest, dst_offset, increment)
        def write_load(lhs, rhs, _d=dst_buf, _s=src_buf, _n=increment,
                       _t=fpt, _nt=nontemporal, _l=xfer_layout,
                       _sa=src_claim, _da=dst_claim):
          ltype = ScalarType(_t) if _n == 1 else ScalarType(_t, _n)
          value = writer.load(_s, rhs, type_=ltype, hint='ld',
                              nontemporal=_nt, layout=_l, align=_sa)
          writer.store(_d, value, lhs, align=_da)
      else:
        # `increment`, not 1: above a width of one both sides of this
        # assignment are `*(VectorT<T, N>*)&...`, so the value the hint would
        # attach to is a vector and the lexic has to be told which.
        def write_load(lhs, rhs, _t=self._dest.get_fptype(), _n=increment,
                       _nt=nontemporal):
          if not self._context.target.nontemporal(_t, _n):
            _nt = False
          writer(f'{lhs} = {self._context.target.lexic.glb_load(rhs, datatype=_t, length=_n, nontemporal=_nt)};')

      # The destination's rows are longer than the source's -- padded, so
      # that a row starts where a wide access may start.  A linear transfer
      # counts in *source* elements, so element `i` of the copy belongs at
      # `(i / read) * dst + i % read` in the image: the row number scaled up,
      # the position inside the row kept.
      #
      # Only on the destination.  Applying it to both sides is the same
      # rescaling of an address whose rows are still `read` long, which reads
      # the source at the padded stride and copies the wrong elements -- one
      # `k9` GEMM at `stage_row_bytes` 16 would come out with a checksum off
      # in the fourth digit, and every value in it a real number from the
      # wrong place, which is the failure that does not look like one.
      if linscale is None:
        indexwrapper = lambda x: x
      else:
        indexwrapper = lambda x: f'((({x}) / {linscale[0]}) * {linscale[1]} + (({x}) % {linscale[0]}))'

      # AMD's LDS-DMA writes one destination only, the lane past a base its
      # wave shares, and the emitter checks every copy for it -- which takes
      # an address of values (`engines.lane_linear`), so a short transfer
      # takes the counted loop there too rather than a line of text.
      dma = (self._use_cuda_memcpy
             and self._context.target.hw.vendor == 'amd')
      if (end - start) / increment > self._manual_unroll_threshold or dma:
        # A counted loop rather than a line of text, where every term of
        # both addresses is a value.  The text form is an `Op.RAWBLOCK`:
        # unmovable by construction, so `schedule.touches` answers `None`
        # for it *and for every region holding it*, and nothing may be
        # reordered across the hops it wraps -- 134 of the corpus's
        # remaining opaque nodes are these heads.  What is inside them is
        # the transfer, which is the one thing a pipeline wants to move.
        # Every term of both addresses has to be a value for this; the
        # explicitly vectorized lowering has no lane index to offer and a
        # stacked source no single binding, and those keep the text.
        counted = (structured and hasattr(writer, 'for_')
                   and self._linear_index_value(writer) is not None
                   and self._source_address_value(writer, index) is not None)
        if counted:
          loop = writer.for_(start, end, increment, unroll=True, hint='i')
          with loop:
            offset = self._hop_offset(writer, increment, loop.induction)
            dst_base = self._dest.address_value(writer, self._context, index)
            src_base = self._source_address_value(writer, index)
            write_load(self._sum(writer, dst_offset, dst_base,
                                 self._linscaled(writer, offset, linscale)),
                       self._sum(writer, src_offset, src_base, offset))
        else:
         with writer.For(f'int32_t i = {start}; i < {end}; i += {increment}', True):
          linear = f'{increment} * {self._linear_idx()} + i * {self._num_threads}'
          dst_index, src_index = indexwrapper(linear), linear
          dest_access_index = self._dest.access_address(self._context, index, writer)
          src_access_index = self._source_address(writer, index)
          if structured:
            write_load(f'{dst_offset} + {dest_access_index} + {dst_index}',
                       f'{src_offset} + {src_access_index} + {src_index}')
          else:
            lhs = f'{typeprefix}{self._dest.name}[{dst_offset} + {dest_access_index} + {dst_index}]'
            rhs = f'{typeprefix}{src_name}[{src_offset} + {src_access_index} + {src_index}]'
            write_load(lhs, rhs)
      else:
        # load using manual loop unrolling
        for counter in range(start, end, increment):
          linear = f'{increment} * {self._linear_idx()} + {counter * self._num_threads}'
          dst_index, src_index = indexwrapper(linear), linear
          dest_access_index = self._dest.access_address(self._context, index, writer)
          src_access_index = self._source_address(writer, index)
          if structured:
            write_load(f'{dst_offset} + {dest_access_index} + {dst_index}',
                       f'{src_offset} + {src_access_index} + {src_index}')
          else:
            lhs = f'{typeprefix}{self._dest.name}[{dst_offset} + {dest_access_index} + {dst_index}]'
            rhs = f'{typeprefix}{src_name}[{src_offset} + {src_access_index} + {src_index}]'
            write_load(lhs, rhs)

  def tokens_for(self, writer):
    """The tokens this transfer issued, if they belong to the body at hand.

    Same guard as `Symbol.pir_buffer`, and for the same reason: a token is a
    value of one body, and a wait emitted into another body than the one its
    transfer was issued in cannot name it.
    """
    owner = getattr(writer, 'uid', None)
    if owner is None or owner != self._token_owner:
      return []
    return list(self._tokens)

  def _structured_copy(self, writer) -> bool:
    """Can this transfer be a `copy.async` rather than a line of text?

    Only where both ends are values in *this* body.
    """
    if not hasattr(writer, 'copy_async'):
      return False
    if self._src.stack() > 1:
      if self._src.pir_stack(writer) is None:
        return False
    elif self._src.pir_buffer(writer) is None:
      return False
    return self._destination_buffer(writer) is not None

  def _source_buffer(self, writer, index):
    """What a hop reads at `index` through: the operand's binding, or for
    an element of a stack that element's pointer
    (`Symbol.stacked_binding`)."""
    if self._src.stack() == 1:
      return self._src.pir_buffer(writer)
    at = self._src.build_address(writer, self._context, index)
    return self._src.stacked_binding(writer, at.element)

  def _source_address(self, writer, index) -> str:
    """The address a hop reads at `index`, as text, as the hops splice it:
    into the operand, or for an element of a stack into the element's
    memory."""
    if self._src.stack() == 1:
      return self._src.access_address(self._context, index, writer)
    address = self._src.build_address(writer, self._context, index).address
    if not isinstance(address, (int, np.integer)):
      address = writer.pin(address)
    return str(address)

  # `_swizzle` needs `_structured_copy`'s answer before this body has bound
  # anything, and cannot have it: the question is asked from inside
  # `writer.alloc`, the call that binds the destination, so at that moment
  # neither end is bound and the answer is no for every transfer in the corpus
  # -- and the same transfer says yes three times afterwards.  That ordering,
  # not anything about the copies, is why 92 of the 94 unpermuted windows are
  # unpermuted, and 63 of them would take a real swizzle (47 of those `xor32`).
  #
  # Predicting the answer instead does not work: `Addressing.NONE` is not the
  # discriminator, and a rolled or pipelined transfer is emitted in a body its
  # pointer bindings do not reach.  Guessing yes there would be caught rather
  # than shipped -- `_check_swizzles_are_total` refuses such a body -- but
  # caught is not fixed.  The fix is to decide the permutation once the body
  # exists, which means applying it where the address is *emitted* rather than
  # where it is built; `pir.banks` is written against exactly that point.

  def _destination_buffer(self, writer):
    """The value this transfer fills."""
    return self._dest.pir_buffer(writer)

  def get_src(self) -> Symbol:
    return self._src

  def get_dest(self) -> Symbol:
    return self._dest

  def _check(self) -> None:
    #if self._src.stype != SymbolType.Global:
    #  raise InternalError('shr-load: `src` operand is not in global mem.')

    if not isinstance(self._src.obj, Tensor):
      raise InternalError(f'shr-load: `src` operand is not a tensor, instead: {self._src.obj}')

    if self._dest.stype != SymbolType.SharedMem:
      raise InternalError('shr-load: `dest` operand is not in shr. mem.')

    if not isinstance(self._dest.obj, Tensor):
      raise InternalError(f'shr-load: `dest` operand is not a tensor, instead: {self._dest.obj}')

  def get_headers(self) -> List[str]:
    # The structured route lowers to the `__pipeline_*` primitives, whose
    # header carries no architecture floor -- on NVIDIA.  AMD's copy is a
    # builtin of the compiler's (`HipLexic.copy_async`).
    nvidia = self._context.target.hw.vendor == 'nvidia'
    return ['cuda_pipeline.h'] if self._use_cuda_memcpy and nvidia else []

  def __str__(self):
    return f'{self._dest.name} = load{{g>s}}({self._src.name}[{", ".join(str(p) for p in self._permute)}])'


#: The NEO revisions whose IGC miscompiles a lane-guarded write of a window
#: (`GlbToRegLoader._fresh_window`), where `Options.unguard_window_loads`
#: `auto` writes it unguarded: 39758, compute-runtime 26.35 with IGC 2.41.5
#: (SeisSol's order-3 and order-5 F32 `volume`, jobs 560225-560239), and
#: 39395, IGC 2.40.13 (the elastic order-5 `fsgKernel`'s DPAS build, 1024 of
#: 1024 elements wrong with the window loads guarded and right without, SNG2
#: 569382).
UNGUARD_REVISIONS = ('39758', '39395')


def _unguard_window_loads(opts) -> bool:
  """`Options.unguard_window_loads`, `auto` answered by the `ocloc` on PATH:
  an IGC that miscompiles the guarded write (`UNGUARD_REVISIONS`)."""
  asked = getattr(opts, 'unguard_window_loads', 'auto')
  if asked != 'auto':
    return bool(asked)
  from tensorforge.toolchain import intel_neo_revision
  revision = intel_neo_revision()
  return revision is not None and revision.split('.')[0] in UNGUARD_REVISIONS


class GlbToRegLoader(MemoryInstruction, LoadInstruction):
  _transfer = True

  def __init__(self,
               context: Context,
               src: Symbol,
               dest: Symbol,
               num_threads: int,
               linearize: bool,
               lead_width: int = 1,
               src_bbox=None,
               src_offset=None):
    super(GlbToRegLoader, self).__init__(context)

    if dest.stype != SymbolType.Register:
      raise InternalError('store: operand `dest` is not in reg mem')

    if not isinstance(dest.obj, RegMemObject):
      raise InternalError(f'store: operand `dest` is registers, instead: {type(dest.obj)}')

    # Shared memory as well: an operand a shared buffer holds, staged into
    # the registers of the operation that reads it
    # (`MultilinearBuilder._make_load_op`).
    if src.stype not in (SymbolType.Global, SymbolType.SharedMem):
      raise InternalError('store: operand `src` is neither in global nor in '
                          'shared memory.')

    if not isinstance(src.obj, Tensor):
      raise InternalError('store: operand `src` is not a matrix')

    src.add_user(self)
    dest.add_user(self)

    # `src_bbox` is the region to load, in *logical* coordinates; `src_offset`
    # is the logical->storage shift of the operand this load stages.  Registers
    # dispatch on `isinstance(index, LeadIndex)` (Symbol.build_address), so an
    # offset cannot ride along as a VarOffset the way it can for a global or
    # shared-memory operand --- it would land in the non-lead branch and pick up
    # both the wrong divisor and the wrong stride.  It is therefore consumed
    # here: read at `x + offset`, write at `x`, and the register image is in
    # logical coordinates from then on.
    self._bbox = src_bbox if src_bbox is not None else src.obj.get_bbox()
    self._offset = list(src_offset) if src_offset is not None else [0] * self._bbox.rank()

    dest.data_view = DataView(shape=src.obj.shape,
                              permute=None,
                              bbox=self._bbox)

    # if dest.data_view.get_dim_size(0) > src.data_view.get_dim_size(0):
    #   raise InternalError('store: `src` and `dest` do not match in size aling dim `0`')

    self._dest: Symbol = dest
    self._src: Symbol = src#.clone()
    self._num_threads: int = num_threads
    #: The register image this loader fills is blocked by this; see
    #: `gen_code_inner`.
    self._lead_width: int = lead_width
    self._is_ready: bool = True
    self._linearize = linearize

  def gen_code_inner(self, writer: Writer) -> None:
    writer.new_line()

    allow_nontemporal = cache_hint(self._context, _hint_allowed(self))

    src_bbox = self._bbox

    if self._linearize:
      # a flat run over spp.count_nz() cannot express a sub-slice
      assert all(o == 0 for o in self._offset), \
          (f'{self._src.name}: linearized register load cannot apply slicing '
           f'offset {self._offset}')
      # TODO: box better?
      total_size = self._src.obj.spp.count_nz()

      # The width comes from the *source*, and only from the source.  The
      # minimum over both ends would quietly disable the whole path: the
      # destination is a register array in the private address space, where
      # AMDGPU interleaves the lanes at dword granularity, so no alignment of
      # a private address names a contiguous 16 bytes and asking that end to
      # prove one can only ever answer "4".  The register side is spelled with
      # the relaxed vector type instead -- legal at any alignment, split by
      # the compiler if the array survives to be addressed at all, and free
      # when it is promoted, which is the case that matters.
      #
      # So what is being decided here is the width of the *global* read, which
      # is the access with a real hardware alignment requirement.
      elem = self._src.get_fptype().size()
      widths = vectorize.widths_for(elem, self._src.linear_align_bytes())
      hops, tail = vectorize.plan_hops(total_size, self._num_threads, widths)

      for i, g in hops:
        # The staged value is passed on as a value rather than through a C++
        # name.  A named temporary needs a declaration, and `flatten_scopes`
        # keeps any region whose raw text declares a name: an opaque block
        # head, across which the async scheduler drops its state and nothing
        # reorders.
        staged = self._src.load_linear(writer, self._context, None, i, g,
                                       threads=self._num_threads)
        self._dest.store_linear(writer, self._context, staged, i, g,
                                threads=self._num_threads)

      if tail:
        # Fewer than `num_threads` elements, so some lanes have nothing to
        # read -- 23 of 32 lanes for a 9-element operand.  They read the last
        # element instead of the one past it (`limit`), because at the last
        # matrix of the batch there is no neighboring matrix to land in and
        # the read faults.  Their registers are not consumed: the reader
        # emits one broadcast per nonzero of the operand and so stops at the
        # last lane that holds one, which
        # `tests/lowering/test_sparse_layout.py` states as a test over the
        # emitted DPP patterns.
        self._dest.store_linear(
            writer, self._context,
            self._src.load_linear(writer, self._context, None,
                                  total_size - tail, 1,
                                  threads=self._num_threads,
                                  limit=total_size),
            total_size - tail, 1, threads=self._num_threads)

    else:
      # The lane axis is whichever dimension the destination declares, not
      # dimension 0: a transposed operand carries the lead index elsewhere, and
      # writing the image with the lane on dimension 0 while every reader
      # addresses it through `lead_dims` puts the two out of step.
      lead_pos = self._dest.lead_dims[0]
      # Every axis the image states, each with its own block and lane stride
      # (a two-level lead, `Options.lead_split`); the one-axis image is the
      # first axis alone at stride 1.
      axes = {lead_pos: (self._dest.lead_block(lead_pos), 1)}
      layout = self._dest.register_layout()
      if len(self._dest.lead_dims) > 1 and layout is not None:
        axes = {dim: (layout.axis(n).block, layout.axis(n).stride)
                for n, dim in enumerate(self._dest.lead_dims)}
      loops = []
      for i in range(src_bbox.rank()):
        if i in axes:
          # The destination's block, not the multiplication's lane count.
          # They are the same for an image spread over every lane, and differ
          # for a replicated one -- and it is the block `LeadIndex` divides
          # by (`idx = ((tid / stride) % block) + nonlead * block`), so
          # filling with the wider number writes each lane a different element
          # of an image whose readers expect every run of `block` lanes to
          # hold the same ones.
          block, stride = axes[i]
          loops += [LeadLoop(f'i{i}', src_bbox.lower()[i], src_bbox.upper()[i],
                             block, stride,
                             width=self._lead_width if i == lead_pos else 1,
                             full_lane=(self._full_lane_tail(i)
                                        if i == lead_pos else False))]
        else:
          loops += [Loop(f'i{i}', src_bbox.lower()[i], src_bbox.upper()[i], 1)]

      def inner(indices):
        # logical index in on the register side, storage index out on the
        # global side --- add_offset folds the (usual) zero away
        value = self._src.load_or_zero(
            writer, self._context,
            [add_offset(x, self._offset[i]) for i, x in enumerate(indices)],
            allow_nontemporal)
        self._dest.store(writer, self._context, value, indices, False)

      # A hint the target cannot spell is no hint: SYCL has none, and its
      # reads are plain with or without one (`Target.nontemporal`).
      hinted = bool(allow_nontemporal) and self._context.target.nontemporal(
          self._src.get_fptype())
      found = (element_blocks.active(self._context, self)
               if not hinted else None)
      if (found is not None and self.element_surface() is not None
          and self._block_loops(writer, found, loops, inner)):
        return
      write_loops(self._context, writer, loops, inner)

  def element_surface(self):
    """The element surface this transfer reads by 2D blocks where the body
    asks for them (`Options.sycl_element_blocks`), or None: an operand of
    the element with one (`element_blocks.surface`) read into an image of
    sixteen lanes a slot, its rows on the lanes -- the multiplication's, one
    element a sub-group -- one element a lane, its columns in registers,
    with at least one slot inside the operand's columns."""
    if (self._linearize or not element_blocks.wanted(self._context)
        or element_blocks.target_refusal(self._context) is not None):
      return None
    found = element_blocks.surface(self._src)
    if found is None or self._dest.lead_dims != [0]:
      return None
    if (len(self._dest.lead_dims) != 1 or self._lead_width != 1
        or self._num_threads != element_blocks.LANES
        or self._dest.lead_block(0) != element_blocks.LANES):
      return None
    layout = self._dest.register_layout()
    if layout is not None and len(getattr(layout, 'axes', ())) > 1:
      return None
    bbox = self._bbox
    if bbox.rank() != 2:
      return None
    lo, hi = bbox.lower()[0], bbox.upper()[0]
    first = self._offset[0]
    span = element_blocks.LANES
    slots = range(lo // span, -(-hi // span))
    if not any(element_blocks.slots_inside(found, first, s)
               or element_blocks.overlap_shift(found, first, s) is not None
               for s in slots):
      return None
    if not (0 <= bbox.lower()[1] + self._offset[1]
            and bbox.upper()[1] + self._offset[1] <= found.columns):
      return None
    return found

  def _block_loops(self, writer, found, loops, inner) -> bool:
    """`loops` with the element's slots read by 2D blocks: the slot's
    columns in messages of eight (`element_blocks.chunks`), the image
    written from them as today's reads would write it.

    Over the same lead loop, so that every guard and every full-lane tail
    is the one today's reads get: the register side is not touched, only
    where a value comes from.  A block is one message of the whole
    sub-group, so none stands under a guard: the slots a guard holds --
    a ragged head or tail -- are read up front, ahead of the loop, and a
    slot of the loop inside it, which no guard holds.  A slot whose 16 rows
    leave the operand's columns -- the last of a leading dimension that is
    no multiple of 16 -- is read as today.  The lanes past a full-lane
    tail's `valid` or before a head's `first` get the zero the predicated
    read gives them (`Symbol._valid_access`).

    A slot whose 16 rows leave the operand's columns -- the last of a
    leading dimension that is no multiple of 16 -- is read as the block
    that ends with the column, 16 rows inside it, and each column's value
    rotated down the sub-group by the rows it starts before the slot
    (`element_blocks.overlap_shift`, `Lexic.sub_group_shift`): two messages
    and nine rotations for SeisSol's rows 48-55 of 56, where today's reads
    took nine.  The lanes the rotation leaves past the column are padding,
    and the guard of today's read zeroes them as before.

    A value the read holds to its lanes by a select (`_fresh_window`'s
    form, `Options.unguard_window_loads`) selects over an element read
    into a variable first, on every lane: spelled inline, `g ? (v_eblk[3])
    : 0.0f`, the element is a call the front end makes in the select's
    true arm alone, and the select a branch -- the guarded register write
    the option exists to avoid, which IGC 2.41.5 computes wrong.  pvcport
    J8: the bench layout's order-7 neighbor flux lost two terms of one
    cell in every element under two of its block forms, the ninth
    column's chain of the last slot, sunk into that branch, reading its
    broadcasts out of a register the other arm had zeroed.

    False, and nothing built, where the bound buffer is not in this body."""
    from tensorforge.backend.pir import block_reads
    from tensorforge.backend.pir.core import ScalarType
    base = self._src.pir_buffer(writer)
    if base is None or not hasattr(writer, 'lane_index'):
      return False
    lead, cols = loops
    span = element_blocks.LANES
    first_row, first_col = self._offset[0], self._offset[1]
    c_lo, c_hi = cols.start, cols.end
    pieces = element_blocks.chunks(c_lo, c_hi)
    elem = self._src.get_fptype()

    def read(x):
      return [block_reads.load_block2d(
          writer, base, x, q + first_col, rows=rows, cols=span,
          width=found.pitch, height=found.columns, pitch=found.pitch,
          element=True, hint='eblk') for q, rows in pieces]

    def column(blocks, q, materialize=False):
      for (start, rows), block in zip(pieces, blocks):
        if start <= q < start + rows:
          return block if rows == 1 else writer.extract(
              block, q - start, materialize=materialize)
      raise ValueError(q)

    start, end = lead.start, lead.end
    loop_lo, loop_hi = -(-start // span), end // span
    static = sorted(set(range(start // span, -(-end // span)))
                    - (set() if lead.unroll else set(range(loop_lo, loop_hi))))
    up_front = {}
    rotate = {}
    lexic = self._context.target.lexic
    for s in static:
      if element_blocks.slots_inside(found, first_row, s):
        up_front[s] = read(s * span + first_row)
        continue
      shift = element_blocks.overlap_shift(found, first_row, s)
      if shift is not None and lexic.sub_group_shift('{0}', shift) is not None:
        up_front[s] = read(found.rows - span)
        rotate[s] = shift
    in_loop = (loop_lo < loop_hi and not lead.unroll
               and element_blocks.slots_inside(found, first_row, loop_lo)
               and element_blocks.slots_inside(found, first_row,
                                               loop_hi - 1))

    def slot_level(v):
      index = v[0]
      slot = index._nonlead
      if isinstance(slot, (int, np.integer)):
        blocks = up_front.get(int(slot))
      elif in_loop and isinstance(index._value, Value):
        x = writer.op('mul', INDEX, index._value, span, hint='eslot')
        if first_row:
          x = writer.op('add', INDEX, x, first_row, hint='eslot')
        blocks = read(x)
      else:
        blocks = None
      if blocks is None:
        cols_loop = Loop(cols.var, c_lo, c_hi, cols.step)
        cols_loop.write(self._context, writer, lambda w: inner(v + w))
        return

      shift = rotate.get(int(slot)) if isinstance(
          slot, (int, np.integer)) else None

      def at(w):
        indices = v + w
        held = self._src._valid_access(writer,
                                       [add_offset(x, self._offset[i])
                                        for i, x in enumerate(indices)],
                                       getattr(index, 'valid', None),
                                       first=getattr(index, 'first', 0) or 0,
                                       read=True).get('predicate')
        # Held by a select, the element in a variable of its own: inline,
        # the front end reads it in the select's true arm alone, a branch
        # (the docstring).  A rotation's operand is a call's argument.
        value = column(blocks, int(w[0]._value),
                       materialize=held is not None and not shift)
        if shift:
          value = writer.rawexpr(lexic.sub_group_shift('{0}', shift), value,
                                 type_=ScalarType(elem), hint='erot',
                                 pure=True, crosslane=True)
        if held is not None:
          value = writer.op('select', ScalarType(elem), held, value,
                            writer.const(0), hint='edata')
        self._dest.store(writer, self._context, value, indices, False)

      Loop(cols.var, c_lo, c_hi, cols.step, unroll=True).write(
          self._context, writer, at)

    lead.write(self._context, writer, slot_level)
    return True

  def _full_lane_tail(self, i) -> bool:
    """May the ragged end of lead dimension `i` load on every lane?

    Only where the lanes past the end are no rows of the tensor at all: where
    the transfer reads the tensor's whole box along `i`, from its first row.
    The lanes past the end of the box in its last slot are then the image
    rounded up to whole slots, which no reader takes as data, and their loads
    hold themselves to the lanes that have data (`Symbol._valid_access`):
    `lane < valid ? p[i] : 0` instead of a branch around the block, with
    zeros in the padding.  A window of the box -- a slice, one shifted off the
    first row -- has other rows of the tensor beside it in the same slots,
    which a resident image may hold, and keeps its guard.  At one element a
    lane only (`LeadLoop`), and where the option allows it
    (`Options.full_lane_tails`).
    """
    opts = self._context.get_user_options()
    if not getattr(opts, 'full_lane_tails', False) or self._lead_width != 1:
      return False
    box = self._src.obj.get_bbox()
    window = (self._bbox.lower()[i], self._bbox.upper()[i])
    if window == (0, box.upper()[i]) and box.lower()[i] == 0:
      return not self._branch_tail(i, box)
    return self._fresh_window(i, window)

  def _branch_tail(self, i, box) -> bool:
    """Whether the tail of a transfer that reads the whole box along `i`
    stays under a branch on the lane after all (`Options.register_tails`),
    as a window of a padded column is read, instead of a select in every
    load: under `branch` wherever the select would stand, under `auto` on
    NVIDIA where the box fits one slot of the lanes -- the image's one round
    of them (`Symbol.lead_block`).  SeisSol's order-4 `neighboringFlux[0]`
    took 17 to 30 registers more in the select form with unpadded columns,
    and a block an SM.  The lanes past the rows keep the zeros the image is
    declared with (`zero_past`).  The explicit vector keeps the select: a
    branch is a narrower vector there."""
    from tensorforge.common.options import register_tails_mode
    mode = register_tails_mode(
        getattr(self._context.get_user_options(), 'register_tails', 'select'))
    if mode == 'select' or getattr(self._context.target, 'explicit_simd',
                                   False):
      return False
    if mode == 'branch':
      return True
    hw = self._context.target.hw
    return (str(hw.vendor).lower() == 'nvidia'
            and box.upper()[i] - box.lower()[i] <= self._dest.lead_block(i))

  def _fresh_window(self, i, window) -> bool:
    """A window into an image of its own, where lane guards are lowered to
    selects (`convert_lane_guards`, SPMD only).

    The multiplication's own image (`MultilinearBuilder`) is declared zero
    and spans exactly the window (`zero_past`), so no other row of the tensor
    sits in its slots: the load, held to the window's lanes on both sides
    (`lane >= 1 && lane < 8 ? p[i] : 0`), writes the lanes beside it the zero
    they hold already, and the guard around the store says nothing.  It is
    not harmless there.  IGC 2.41.5, optimizing, computes SeisSol's order-3
    and order-5 F32 `volume` wrong on the Max 1550 around the guarded writes
    of these loads -- `if (lane < 4) r0[i] = v;` for `I`'s rows 0..3, read
    against `star` broadcast from lanes 0..8, and `if (lane >= 1 && lane <
    8) r4[i] = v;` for `Q`'s rows 1..7 -- and right with the writes made
    unconditional (job 560225); a select in their place (`r0[i] = g ? v :
    r0[i]`) is the same miscompile (job 560236), and the first window alone
    is not enough (job 560239).
    """
    # Single precision only.  The miscompile showed in F32 (orders 3 and 5)
    # and never in F64, where the unguarded form costs IGC registers instead:
    # order-4 F64 `volume` spilled 3328 B against 448 and ran 2.2x slower,
    # 1.069x geomean over SeisSol's elastic kernels with both (job 560278).
    # And only for the IGCs that miscompile it (`Options.unguard_window_loads`,
    # `UNGUARD_REVISIONS`): in F32 too the form costs 22 to 29 % of `volume`
    # under 2.41.5 and 2.42.6 alike.  2.42.6 computes the guarded one right;
    # 2.40.13 computes this volume right but not the elastic order-5
    # `fsgKernel`'s guarded windows in its DPAS build (SNG2 569382), and
    # shares a register across a lane branch's arms there in other shapes as
    # well (569217; `intel_spmd.GATE_REVISION`).
    from tensorforge.common.basic_types import Datatype
    if self._context.fp_type is not Datatype.F32:
      return False
    opts = self._context.get_user_options()
    if (not getattr(opts, 'convert_lane_guards', False)
        or getattr(self._context.target, 'explicit_simd', False)):
      return False
    if not _unguard_window_loads(opts):
      return False
    if not getattr(self._dest, 'zero_past', False):
      return False
    image = self._dest.data_view.get_bbox()
    return (image.lower()[i], image.upper()[i]) == window

  def __str__(self) -> str:
    return f'{self._dest.name} = load{{g>r}}({self._src.name});'

class LoadWait(MemoryInstruction, LoadInstruction):
  def __init__(self, instr):
    super(LoadWait, self).__init__(instr._context)
    self._instr = instr
    self._is_ready = True

  # A wait completes the awaited transfer, so from a data-flow point of view
  # it *is* the write.  Consumers must therefore be ordered after the wait,
  # not after the issuing load.  Once async/wait carries a real token this
  # becomes a use of that token instead.
  def awaited(self):
    return self._instr

  def defs(self):
    return self._instr.defs()

  def uses(self):
    # ...but the destination buffer is occupied from the moment the copy is
    # *issued*: the DMA writes into it while it is in flight.  Reported as a
    # def alone, the wait would read as the start of the buffer's value, and
    # whatever follows the issue would see nothing holding the buffer until
    # it.  Naming it here as well keeps the buffer used from the issue on,
    # while `defs` keeps ordering consumers after us.  It is also why the
    # wait defines nothing whole (`Generator._declare_buffers`): the value
    # starts at the issue.
    return self._instr.defs()

  def gen_ir(self, sink) -> None:
    # Nothing in flight, nothing written: neither a wait nor the comment
    # naming one.  A transfer into registers puts nothing in flight, and
    # neither does one that took the reordering path and moved its data with
    # plain loads and stores.  `_issued_async` records what the transfer did;
    # `_use_cuda_memcpy` is only what it was allowed to do.
    if isinstance(self._instr, GlbToShrLoader) and self._instr._issued_async:
      super().gen_ir(sink)

  def gen_code_inner(self, writer: Writer) -> None:
    tokens = self._instr.tokens_for(writer)
    if not tokens and self._instr._issued_structured:
      # The transfer issued structurally but into a different body, so its
      # tokens are not nameable here.  Draining is correct and merely waits
      # longer; returning without a wait would read the copy in flight.
      writer.wait()
      return
    if tokens:
      # One wait for the whole transfer.  `schedule_async` derives the count
      # from the last of them and retires the rest, so the hops need no wait
      # of their own.
      writer.wait(tokens[-1], *tokens[:-1])

  def __str__(self) -> str:
    return f'wait({self._instr});'

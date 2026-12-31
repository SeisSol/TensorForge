# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from typing import Dict, Optional, Tuple
from tensorforge.common.basic_types import Addressing, work_type
from tensorforge.backend.pir.core import base_elem
from tensorforge.backend.symbol import Symbol, SymbolType, SymbolView
from tensorforge.backend.instructions.allocate import RegisterAlloc
from tensorforge.backend.instructions.memory.load import GlbToShrLoader, GlbToRegLoader
from tensorforge.backend.instructions.memory.store import StoreRegToGlb, StoreRegToShr
from tensorforge.backend.instructions.sync_block import SyncThreads
from tensorforge.backend.instructions.compute.promise import PromisedZeros
from tensorforge.backend.instructions.compute.multilinear import MultilinearInstruction
from tensorforge.common.matrix.tensor import Tensor
from tensorforge.common.exceptions import InternalError, GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.backend.instructions.builders.operation_builder import OperationBuilder
from tensorforge.backend.instructions.builders.staged import StagedCopy
from tensorforge.backend.instructions.abstract_instruction import _explicit_simd
from tensorforge.backend.placement import (Placement,
                                           choose_operand_placement,
                                           legal_operand_placements)
from tensorforge.common.operation import AddOperator, MulOperator


def _contracts(descr) -> bool:
  """Whether `descr` sums over an axis: an operand axis the destination
  does not carry (a negative `target` entry).  An operation that does not is
  a stream -- every source number read once into the one output number it
  adds to."""
  for axes in getattr(descr, 'target', None) or ():
    if any(t is not None and t < 0 for t in axes or ()):
      return True
  return False


class MultilinearBuilder(OperationBuilder):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    #: What this hardware prefers among the placements that are legal.  Only
    #: preferences: nothing here can make a correct kernel incorrect, and the
    #: legality half is asked separately at each decision.  An accumulation
    #: is built onto what its destination holds, whatever the hardware
    #: prefers: whether it reaches memory as an atomic add is the body's to
    #: decide once it knows who reads the sum (`pir.atomics`).
    self._policy = self._context.target.prefs.placement
    #: The copies the build in progress staged, by the name of the symbol
    #: they are copies of: what reads the same tensor again within the build
    #: finds them here (`_resolve_reuse`, `_get_target_symbol`).
    self._staged: Dict[str, StagedCopy] = {}

  def _placement_policy(self):
    """The hardware's placement preferences (`Target.prefs.placement`), and
    on NVIDIA where `Options.stage_operands` asks -- every multiplication,
    or one narrower than the warp -- the sources staged in shared memory
    instead of loaded into registers: the copy moves sixteen bytes a lane,
    asynchronously, where a register load moves one number, and the reads
    come from shared memory after it."""
    from dataclasses import replace
    policy = self._context.target.prefs.placement
    hw = self._context.target.hw
    wave = max(1, getattr(hw, 'vec_unit_length', 32) or 32)
    asked = getattr(self._context.get_user_options(), 'stage_operands', 'off')
    if str(hw.vendor).lower() != 'nvidia' or asked in ('off', '', None, False):
      return policy
    if asked == 'narrow' and not (self._num_threads
                                  and self._num_threads < wave):
      return policy
    if asked == 'stream' and _contracts(self._descr):
      return policy
    return replace(policy, preload_operands_into_registers=False,
                   preload_operands_into_shared=True)

  def _stages_alone(self, i) -> bool:
    """Whether operand `i` is one `Options.stage_operands` may copy into
    shared memory: a tensor no operation of this section writes, and no
    other one reads -- for a merged run's stand-in, none of its members.

    Written in the section, the copy would read numbers other lanes stored:
    it moves sixteen bytes a lane where the store moved one number, and
    nothing orders the stores ahead of it.  Read again, the next reader
    would find the copy: staging rebinds the tensor to it in the scope, and
    a merged run's table selects it among global members and reads it
    through a binding typed global -- `__ldcg` on a shared address, which
    gave the anelastic derivative wrong numbers."""
    tensor = getattr(self._descr.ops[i], 'tensor', None)
    return (tensor is not None
            and self._plan.dest_union(tensor) is None
            and self._plan.readers(tensor) <= 1)

  def _reads_shared(self, i) -> bool:
    """Whether the target's matrix path reads operand `i` where an earlier
    operation stored it in shared memory (`MatrixPaths.reads_shared`).

    Asked of the shape the operation will be planned from, as far as the
    builder knows it before the operation exists: the second operand of a
    two-operand product, the lanes and the lead width, the type it is
    computed in, whether the first operand is the same for every element.
    A path the plan then does not take reads the operand in place as well,
    as the DPP chain and the nest can.
    """
    # A product of a matrix whose rows are the destination's and one whose
    # rows are the contraction (`MultilinearInstruction._b_shard_readable`).
    if (i != 1 or len(self._ops) != 2
            or [list(t) for t in self._descr.target] != [[0, -1], [-1, 1]]):
      return False
    from tensorforge.backend.instructions.compute.paths import matrix_paths
    from tensorforge.backend.instructions.compute.strategy import (
        ComputeShape, lead_layout)
    module = matrix_paths(self._context.target)
    if module is None or not self._num_threads:
      return False
    a = getattr(self._ops[0].symbol, 'obj', None)
    b = getattr(self._ops[1].symbol, 'obj', None)
    shape = ComputeShape(
        threads=self._num_threads, accumulator=self._work_type(),
        sparse=b is not None and not b.is_dense(),
        explicit_simd=_explicit_simd(self._context),
        lead_layout=lead_layout(self._num_threads,
                                getattr(self, '_lead_width', 1)),
        a_uniform=getattr(a, 'addressing', None) is Addressing.NONE,
        b_shared=True)
    return module.reads_shared(shape, self._context)

  def _k_width(self, descr) -> int:
    """How many reduction steps one body should cover for this operator.

    Decided per operator rather than per section, unlike the lead width: the
    reduction does not touch the register image that the descriptors of a
    section share, so one operator taking a wider group does not constrain
    its neighbors.
    """
    width = self._context.get_user_options().k_width
    return max(1, width)

  def resolve_operands(self, descr):
    """Stage every operand where this operation wants to read it.

    Not the base's answer: a contraction stages its operands -- into
    registers, into shared memory, or not at all -- where its placement says,
    and an operand of a tensor it staged already reads that copy where it
    serves.
    """
    self._staged = {}
    self._descr = descr
    self._policy = self._placement_policy()
    self._dest_obj = descr.dest
    self._ops = [self.view_of(op) for op in descr.ops]

    self._add = descr.add
    # yateto states `add` as a bool today; the array form is meant to say which
    # of the destination's indices the tensor being added carries.  Accumulating
    # onto fewer indices than the destination has is a broadcast accumulation,
    # and `prev` here is the destination read back --- at the destination's full
    # rank --- so there is nothing to index it with along a missing one.  Take
    # the array when it agrees with the destination and refuse when it does not,
    # rather than reading somewhere else and calling it an answer.
    add_dims = getattr(descr, 'add_dims', None)
    if add_dims is not None and set(add_dims) != set(range(self._dest_obj.bbox.rank())):
      raise GenerationError(
          f'accumulating onto indices {sorted(add_dims)} of a rank-'
          f'{self._dest_obj.bbox.rank()} destination is a broadcast '
          f'accumulation, which is not implemented')

    self._mem_regions = [None] * len(self._ops)
    # per operand: which of its dimensions is spread across lanes
    self._lead_pos = [0] * len(self._ops)
    # where the lead loop runs, decided ahead of the operands, which are
    # staged in the lanes it reads them in
    self._theta = None
    self._theta = self._lead_origin_shift()

    for i in range(len(self._ops)):
        self._make_load_op(i)
    self._insert_sync_block()
    return self._mem_regions

  def alloc_destination(self, descr, operands):
    """The accumulator, in the shifted origin the lead loop runs in.

    An accumulation stages what it adds onto here (`_get_target_symbol`).
    A load of it into registers goes out behind the product, right ahead
    of the epilogue that adds it (`_make_compute`), with the declaration of
    the registers it fills: the product reads it nowhere, and its registers
    are free while the product runs.  A load into shared memory stays
    where it is: the barrier behind the operands orders it ahead of the
    epilogue's reads.
    """
    self._bias_loads = []
    if self._add:
      mark = len(self._instructions)
      self._get_target_symbol(ahead=self._output_ahead())
      staged = self._instructions[mark:]
      if (any(isinstance(x, GlbToRegLoader) for x in staged)
          and all(isinstance(x, (GlbToRegLoader, RegisterAlloc))
                  for x in staged)):
        self._bias_loads = staged
        del self._instructions[mark:]
    mark = len(self._instructions)
    self._temp_regs = self._alloc_register_array()
    #: What a chain would take out with the product (`dchain.Companions`).
    self._result_alloc = tuple(self._instructions[mark:])
    self._companions = None
    return self._temp_regs

  def emit_compute(self, descr, operands, dest) -> None:
    self._make_compute()
    self._insert_sync_block()

  def record_result(self, descr, dest) -> None:
    self._make_store()
    self._insert_sync_block()

  # TODO: check if we always can allow a direct global memory load
  def _make_load_op(self, i):
    has_lead_dim = 0 in self._descr.target[i]
    transpose = self._descr.permute[i] != [j for j in range(len(self._descr.target[i]))]

    # Which operand dimension a register image spreads across lanes: the one
    # its readers ask for lane by lane.  With another dimension on the lanes,
    # such a read finds every element it wants in the registers of one lane,
    # and no broadcast can hand each lane a different one of them.
    #
    # Where the operand carries the destination's lead index, that is the
    # dimension, and everything downstream of the staging assumes it:
    # `_stage_shift` puts the operand's rows in the lanes of the destination's
    # rows along `target[i].index(0)`, and
    # `MultilinearInstruction._check_offsets` checks the slicing remainder
    # there.  Where it does not, the readers differ.  The loop nest reads
    # fixed elements and broadcasts each from the lane that holds it, which
    # works whichever dimension is on the lanes.  The matrix paths read
    # `B(k, j)` from lane `k`, along the first contraction index (`k0`, target
    # `-1`), so that one goes on the lanes: an operand stored with it on
    # another dimension -- `Tinv(j, q)` contracted over `q`, a `B^T` -- is
    # then read in place by both.  A compressed operand keeps dimension 0,
    # since its flat fill assigns lanes by storage element and the sparse
    # accessor reads it that way (`linearize` below).
    symbol = self._ops[i].symbol
    dense = symbol.obj is None or symbol.obj.is_dense()
    target = self._descr.target[i]
    if has_lead_dim:
      lead_pos = target.index(0)
    elif -1 in target and dense:
      lead_pos = target.index(-1)
    else:
      lead_pos = 0
    self._lead_pos[i] = lead_pos

    # Whether this operand's lane axis is where a reader expects it.  A
    # legality fact and nothing else: it does not change with the vendor, and
    # the staging shift and the choice of loader both key on it even where the
    # hardware can read the operand in place anyway.
    lane_axis_needs_moving = transpose or not has_lead_dim

    # A number of the element's own is read where the products take it: a
    # tensor without an axis, or one entry of a tensor (a view over no axis).
    number = isinstance(symbol.obj, Tensor) and (
        len(symbol.obj.shape) == 0 or self._ops[i].bbox.rank() == 0)
    addressable = not (
        symbol.stype in (SymbolType.Scalar, SymbolType.Data) or number
        or self._of_the_batch(symbol))
    image_bytes, budget = (self._register_image_cost(i, lead_pos)
                           if addressable else (None, None))
    window = 1
    for size in self._ops[i].bbox.sizes():
      window *= size
    # What `Options.stage_operands` stages is an operand this operation alone
    # reads and nothing in the section writes (`_stages_alone`); any other
    # is placed as the hardware prefers.
    policy = self._policy
    if (policy is not self._context.target.prefs.placement
            and not self._stages_alone(i)):
      policy = self._context.target.prefs.placement
    legal = legal_operand_placements(addressable=addressable,
                                     transposed=transpose,
                                     carries_lead_dim=has_lead_dim,
                                     policy=policy,
                                     single_element=window == 1)
    placement = choose_operand_placement(
        legal, policy, image_bytes=image_bytes, register_budget=budget)
    # A temporary a shared buffer holds that this operation reads by
    # broadcast -- it carries none of the destination's lead index, so all
    # lanes take the same element of it at a time -- is read there, where
    # `Options.shared_operands_in_place` asks: one load hands every lane the
    # element, and no register image of it is held to broadcast from.
    # SeisSol's `volume` holds `I x star(d)` so, ahead of the product with
    # `kDivM(d)`.
    if (getattr(self._context.get_user_options(),
                'shared_operands_in_place', False)
            and self._ops[i].symbol.stype == SymbolType.SharedMem
            and not has_lead_dim and not transpose
            and Placement.IN_PLACE in legal):
      placement = Placement.IN_PLACE

    # An operand an earlier operation of the section stored in shared memory,
    # where the matrix path reads it across the multiplications sharing a
    # wave: read where it is, since a register image is one multiplication's
    # (`MatrixPaths.reads_shared`).
    if (placement is Placement.REGISTER
            and self._ops[i].symbol.stype == SymbolType.SharedMem
            and self._reads_shared(i)):
      placement = Placement.IN_PLACE

    name = self._ops[i].symbol.name

    # A copy staged for an earlier operand of the same tensor spreads
    # whichever dimension *that* operand needed across lanes, and holds its
    # rows in the lanes *that* operand read them in.  Reusing it for an
    # operand with a different lane axis -- the same tensor used once plainly
    # and once transposed -- is a cross-lane transpose, and for one whose
    # rows this operation computes in other lanes -- rows `8..16` of an image
    # read for rows `0..8` of the destination -- a cross-lane move; an
    # address expresses neither (`_image_serves`).  Memory still holds the
    # value, so the copy is dropped and the ordinary path stages it again in
    # the orientation and the lanes this operand wants.
    staged = self._staged.get(name)
    if staged is not None and not self._image_serves(i, staged, lead_pos):
      del self._staged[name]

    # A register image staged in the tensor's own coordinates -- a transposed
    # operand, which `_stage_shift` leaves unshifted -- holds the operand's
    # row `n + offset` in that row's lane, and the lead loop computes the
    # destination's row `n` in the lane of `n + theta`.  Where the two differ
    # by part of a round of the lanes, the image would hold every row one
    # lane group off; the copy through shared memory takes any offset.
    if (placement is Placement.REGISTER and has_lead_dim and transpose
            and not self._in_loop_lanes(i, [])):
      placement = Placement.SHARED

    # The linearized load packs the operand flat --- storage element `f` goes
    # to lane `f % T`, slot `f // T`.  With the lane axis elsewhere the flat
    # packing and the per-dimension addressing describe different images, so
    # take the dimension-wise loader instead; it is correct for any lane axis.
    #
    # `is_dense` is the other half.  Flat packing makes the first dimension
    # the lane axis only when the first extent is a multiple of the lane count
    # -- at 16 elements over 32 lanes it does not -- and the reader,
    # `MultilinearInstruction._second_operand_is_sparse`, which picks the
    # accessor, decides the same question.  Two answers to one question, on
    # different grounds, would leave register slots nobody writes.
    #
    # So the flat fill is for compressed operands and no others: their cells
    # have no dimension-wise address in the first place, which is why the flat
    # map is the right one there and the only one there.  Both sides read the
    # same predicate.  Note this says *which map*, not how wide it is walked
    # -- a vectorized fill stays available under either.
    linearize = self._filled_flat(i, lead_pos)

    # The map puts an entry into the array of one lane.  An explicit vector
    # has one array for all lanes, and what it would put there is an operand
    # of one entry (`single_element`), which each of them takes: it is read
    # where it lies.
    if (linearize and placement is Placement.REGISTER
            and _explicit_simd(self._context)):
      placement = Placement.IN_PLACE

    if name in self._staged and self._resolve_reuse(i, name):
      copy = self._staged[name]
      if (placement is Placement.SHARED
              and copy.image.stype != SymbolType.SharedMem):
        # A copy in registers, where this operand is read from shared
        # memory: staged there from memory, which still holds the value.
        del self._staged[name]
      else:
        self._ops[i].symbol = copy.image

    if (self._ops[i].symbol.stype in (SymbolType.Scalar, SymbolType.Data)
            or number):
      self._mem_regions[i] = self._ops[i]
    else:

      if self._ops[i].symbol.stype == SymbolType.Global:
        own = not self._of_the_batch(self._ops[i].symbol)
        if placement is Placement.SHARED and own:
          shift = self._stage_shift(i, absorb_lead=False)
          staged, load_op = self._make_loader_and_symbol(self._stage_view(i, shift), is_transpose=self._descr.permute[i])
          self._mem_regions[i] = self._staged_region(i, staged, shift)
          self._instructions.append(load_op)
        else:
          if placement is Placement.REGISTER and own:
            # only register-preload dense matrices for now
            shift = self._stage_shift(i, absorb_lead=not lane_axis_needs_moving)
            staged, load_op = self._make_loader_and_symbol_reg(
                self._stage_view(i, shift), linearize=linearize,
                lead_pos=lead_pos,
                carries_lead=0 in self._descr.target[i],
                second=self._second_axis(i, lead_pos))
            self._mem_regions[i] = self._staged_region(i, staged, shift)
            self._staged[self._ops[i].symbol.name] = StagedCopy(
                self._mem_regions[i].symbol,
                self._mem_regions[i].symbol.data_view.get_bbox(), list(shift),
                flat=linearize)
            self._instructions.append(load_op)
          elif placement is Placement.SHARED and own:
            # only register-preload dense matrices for now
            shift = self._stage_shift(i, absorb_lead=False)
            staged, load_op = self._make_loader_and_symbol(self._stage_view(i, shift), None)
            self._mem_regions[i] = self._staged_region(i, staged, shift)
            self._staged[self._ops[i].symbol.name] = StagedCopy(
                self._mem_regions[i].symbol,
                self._mem_regions[i].symbol.data_view.get_bbox(), list(shift))
            self._instructions.append(load_op)
          else:
            # Note: operand will reside in glb. mem for gemm operation
            self._mem_regions[i] = self._ops[i]

      elif (self._ops[i].symbol.stype == SymbolType.SharedMem
            and placement is Placement.REGISTER):
        # Staged into this operation's registers, as a global operand is.
        # The operation that computed it stored it here, and only a load
        # into registers lets the pseudo-IR take that round trip back
        # (`pir.forward`).
        shift = self._stage_shift(i, absorb_lead=not lane_axis_needs_moving)
        staged, load_op = self._make_loader_and_symbol_reg(
            self._stage_view(i, shift), linearize=linearize,
            lead_pos=lead_pos,
            carries_lead=0 in self._descr.target[i],
            second=self._second_axis(i, lead_pos))
        self._mem_regions[i] = self._staged_region(i, staged, shift)
        self._instructions.append(load_op)
      elif self._ops[i].symbol.stype == SymbolType.SharedMem or self._ops[i].symbol.stype == SymbolType.Register:
        # An operand that already sits in shared memory or in registers is
        # read where it is: a copy this build staged, which `_image_serves`
        # above found to serve, or a buffer its placement reads in place.
        self._mem_regions[i] = self._ops[i]
      else:
        raise InternalError(f'gemm-builder: op{i} ({self._ops[i].symbol.name}) must be either in shr or glb mem, given: {self._ops[i].symbol.stype}')

  @staticmethod
  def _of_the_batch(symbol) -> bool:
    """Whether an operand is read where it lies because the batch shares it
    (`Tensor.of_the_batch`)."""
    return isinstance(symbol.obj, Tensor) and symbol.obj.of_the_batch()

  def _union_of(self, i):
    view = self._ops[i]
    union = self._plan.operand_union(view.symbol.name,
                                     getattr(view.symbol, 'obj', None))
    if union is None:
      union = BoundingBox([l + o for l, o in zip(view.bbox.lower(), view.offset)],
                          [u + o for u, o in zip(view.bbox.upper(), view.offset)])
    return union

  def _register_image_cost(self, i, lead_pos):
    """`(bytes, budget)` of staging operand `i` in registers, or `(None,
    None)` where there is nothing to check.

    The image as the loader allocates it: the operand's box, the lead
    dimension rounded up to whole slots of `num_threads` lanes.

    Under the explicit-SIMD lowering one work-item holds the whole image, and
    the image alone is held against the thread's register file.  Under SPMD a
    lane holds `1 / num_threads` of it, which alone never comes near the file;
    what does is several of them at once.  So there the figure is this
    image's share per lane plus every register image the build staged
    already, held against `Options.preload_register_share` of the lane's
    file -- and nothing is checked where that share is 0.
    """
    budget = getattr(self._context.target.hw,
                     'max_reg_per_thread', None)
    if budget is None:
      return None, None
    view = self._ops[i]
    sizes = [u - l for l, u in zip(view.bbox.lower(), view.bbox.upper())]
    threads = self._num_threads or 1
    if sizes:
      sizes[lead_pos] = -(-sizes[lead_pos] // threads) * threads
    volume = 1
    for n in sizes:
      volume *= n
    dtype = getattr(view.symbol.obj, 'datatype', None) or self._context.fp_type
    if _explicit_simd(self._context):
      return volume * dtype.size(), budget
    share = getattr(self._context.get_user_options(),
                    'preload_register_share', 0.0) or 0.0
    if share <= 0:
      return None, None
    resident = 0
    for copy in self._staged.values():
      image = copy.image
      if image.stype == SymbolType.Register and image.obj.size:
        elem = getattr(image, 'datatype', None) or self._context.fp_type
        resident += image.obj.size * elem.size()
    return (volume // threads * dtype.size() + resident,
            int(share * budget))

  def _stage_shift(self, i, absorb_lead):
    """How the staged image is indexed relative to the tensor.

    Position `r` of the image holds tensor element `r + shift`.

    A register image spreads its lead dimension over the lanes: position `r`
    sits in lane `(r div w) mod T`.  The lead loop computes the destination's
    row `n` in the lane of position `n + theta` (`_lead_origin_shift`), and
    reads the operand's row `n` at position `n + offset - shift`; so the shift
    is congruent to `offset - theta` modulo a round of the lanes, `T * w`,
    and every row is read by the lane that holds it.  Where the operand's
    rows are the destination's, the origin being the destination's own, that
    is a shift by whole rounds, and the image holds row `r` of its tensor in
    lane `(r div w) mod T`, as the operation's result does.

    Within that, the shift absorbs as much of the union's lead lower bound as
    it can: free, since the loader forms an address per element anyway, and
    the slot count is `ceil(u/S) - floor(l/S)` at `S = T * w`, so every round
    below the union left in the image is a slot nobody reads.  What remains
    below a round can still cost one: `[8,24)` at T=16 straddles two rounds
    where `[0,16)` fills one.  The remaining dimensions stay in storage
    coordinates, where the offset is a plain constant in the address and
    absorbing it buys nothing.

    A shared-memory image is a verbatim copy of the whole storage box, so its
    coordinates already are the tensor's and the shift is zero throughout.  So
    is the linearized register path, which copies flat and cannot express a
    shift at all, and the transposed one, whose lane axis the loader does not
    shift (`_make_load_op` sends it through shared memory where it would need
    one).
    """
    rank = self._ops[i].bbox.rank()
    if not absorb_lead or rank == 0:
      return [0] * rank
    lead_pos = self._lead_pos[i]
    shift = [0] * rank
    lower = self._union_of(i).lower()[lead_pos]
    span = self._lane_span()
    if not span:
      shift[lead_pos] = lower
      return shift
    # the largest shift with the residue the rows need that absorbs no row of
    # the union
    residue = (self._ops[i].offset[lead_pos] - self._theta) % span
    shift[lead_pos] = lower - (lower - residue) % span
    # Under a two-level lead the destination's axis 1 is on the lanes as well,
    # and a slice that starts within a round of its blocks -- `A[i, j + 1]`
    # over two -- needs the same of the operand's dimension for it.  One that
    # starts on a whole round needs nothing: a constant in the address, like
    # the dimensions no lane shares.
    second, blocks = self._walked_second(i)
    if second is not None and self._ops[i].offset[second] % blocks:
      residue = self._ops[i].offset[second] % blocks
      lower = self._union_of(i).lower()[second]
      shift[second] = lower - (lower - residue) % blocks
    return shift

  def _stage_view(self, i, shift):
    """The operand as the staging load should see it: the whole union, in the
    image's own coordinates."""
    union = self._union_of(i)
    return SymbolView(self._ops[i].symbol,
                      BoundingBox([l - s for l, s in zip(union.lower(), shift)],
                                  [u - s for u, s in zip(union.upper(), shift)]),
                      list(shift))

  def _staged_region(self, i, staged, shift):
    """The staged symbol as the *compute* site should see it: this operand's
    own logical box, with its offset rebased onto the image."""
    return SymbolView(staged.symbol, self._ops[i].bbox,
                      [o - s for o, s in zip(self._ops[i].offset, shift)])

  def _lane_span(self) -> int:
    """Rows of the lead dimension one round of the lanes holds, `T * w`; 0
    where nothing is spread over lanes."""
    if not self._num_threads:
      return 0
    return self._num_threads * max(1, getattr(self, '_lead_width', 1))

  def _walked_second(self, i) -> Tuple[Optional[int], int]:
    """`(dimension, blocks)` of operand `i` that a two-level lead walks lane
    by lane beside the rows, the destination's axis 1; `(None, 1)` for an
    operand without one.  A contraction axis on the high lanes
    (`_second_axis`) is none: its elements are read by number."""
    second = self._second_axis(i, self._lead_pos[i])
    if second is None or self._descr.target[i][second] != 1:
      return None, 1
    return second, self._split_axes()[1]

  def _in_loop_lanes(self, i, shift) -> bool:
    """Would a register image of operand `i`, its position `r` tensor element
    `r + shift` (a number per dimension, empty for none), hold each of its
    elements in the lane the lead loops compute that element in?

    Only a question for an operand whose lane axis carries the destination's
    lead index; the reduction's origin is the instruction's to pick
    (`MultilinearInstruction._reduction_origin_shift`).
    """
    target = self._descr.target[i]
    lead_pos = self._lead_pos[i]
    span = self._lane_span()
    if not span or 0 not in target or target.index(0) != lead_pos:
      return True
    offset = [o - s for o, s in
              zip(self._ops[i].offset, shift or [0] * len(target))]
    second, blocks = self._walked_second(i)
    if second is not None and offset[second] % blocks:
      return False
    return (offset[lead_pos] - self._theta) % span == 0

  def _filled_flat(self, i, lead_pos) -> bool:
    """Is a register image of operand `i` filled in the order of its
    storage (`_make_load_op`)?"""
    target, obj = self._descr.target[i], self._ops[i].symbol.obj
    in_place = (0 in target
                and self._descr.permute[i] == list(range(len(target))))
    return (not in_place and lead_pos == 0
            and obj is not None and not obj.is_dense())

  def _image_serves(self, i, copy, lead_pos) -> bool:
    """Does the staged image `copy` hold operand `i` where this operation
    reads it?

    Only register images have lanes at all; a shared-memory staging is a
    verbatim copy and serves any orientation.  A register image has to spread
    the dimension this operand needs, and to be filled as this operand is
    read: a packed tensor by its entries or by its rows (`StagedCopy.flat`),
    `C = A A` one after the other.

    An operand that carries the destination's lead is read lane by lane, each
    lane its own elements, so the image has to be spread as this operand's
    own staging would spread it (`_image_lead`) -- the same dimensions over
    the same blocks of lanes -- and hold each row in the lane that reads it
    (`_in_loop_lanes`).  The dimension alone does not say that: staged for
    the operand the product contracts over it, the image has the dimension on
    every lane of the wave, where a two-level lead reads its rows on the low
    lanes alone; and in a multiplication of several sub-groups it has the
    first rows in each of them.  Every other operand is read an element at a
    time, broadcast from the lane that holds it (`Symbol.reading_lane`),
    whatever the blocks are -- as long as they lie in one sub-group, which is
    as far as a broadcast reaches.
    """
    image = copy.image
    if image.stype not in (SymbolType.Register, SymbolType.Scratch):
      return True
    if copy.flat != self._filled_flat(i, lead_pos):
      return False
    if 0 not in self._descr.target[i]:
      group = (self._context.target.sub_group_width(self._num_threads)
               if self._num_threads else None)
      return (image.lead_dims == [lead_pos]
              and (group is None
                   or image.register_layout().block_span() <= group))
    wanted = self._temporaries.distribution(self._image_lead(
        lead_pos, True, False, self._second_axis(i, lead_pos)))
    return ((image.lead_dims, image.lead_axes) == wanted
            and self._in_loop_lanes(i, copy.shift))

  def _resolve_reuse(self, i, name):
    """Decide whether the copy staged under `name` can serve this operand.

    The copy is indexed in *its own* coordinates --- position `r` holds tensor
    element `r + shift` --- while the operand states its offset against the
    tensor, so it has to be rebased before the symbol is swapped underneath
    it.

    And the copy only covers what was staged.  An operand that wants a
    different part drops it: memory still holds the value, and the ordinary
    path stages the range that is actually wanted.
    """
    copy = self._staged[name]
    view = self._ops[i]
    if copy.covered is None:
      if any(o != 0 for o in view.offset):
        raise GenerationError(
            f'{name}: reusing a staged image whose covered range was not '
            f'recorded, with a non-zero slicing offset {view.offset}')
      return True

    if not copy.holds(view.bbox, view.offset):
      del self._staged[name]
      return False

    view.offset = [o - s for o, s in zip(view.offset, copy.shift)]
    return True

  def _split_axes(self):
    """The two lane axes of a two-level lead (`Options.lead_split`), as
    `(rows, blocks)`: the destination's lead rows on lanes `t % rows`, and
    `blocks` blocks of its axis 1 on `t // rows`; None where the option is
    off or the operation does not fit it.

    It fits where the lead rows times the blocks fill the lanes exactly --
    the eight simulations of a fused build, twice, in a sub-group of 16 --
    the destination has an axis 1, and the lead loop runs one element wide
    from its own origin.  The exchange a product over the split axis reads
    its other block through needs `Lexic.exchange_xor` (SPMD SYCL), and two
    blocks: one exchange and a select a read."""
    split = int(getattr(self._context.get_user_options(), 'lead_split', 1)
                or 1)
    if split != 2 or not self._num_threads or self._lead_width != 1:
      return None
    if self.lanes_part:
      # Two lanes would hold the rows of an operand without axis 1, and only
      # one of them has what the trip has made of them.
      return None
    if self._context.target.lexic.exchange_xor('{0}', 1) is None:
      return None
    group = self._context.target.sub_group_width(self._num_threads)
    if group is None or self._num_threads > group:
      # The exchange reaches within one sub-group: a multiplication over
      # several would read its other block from another sub-group.
      return None
    wave = getattr(self._context.target.hw, 'vec_unit_length', 0) or 0
    if self._num_threads < wave:
      # A multiplication narrower than the vector unit shares its sub-group
      # with another (`Options.sycl_split_broadcast`), which fills the
      # lanes the split would.  On the Max 1550 the products leading with
      # four rows in eight lanes ran up to 21 % slower split: acoustic
      # `projectDerivativeToNodalBoundaryRotated` at order 3 in double
      # (sng2 560417).
      return None
    box = self._dest_obj.bbox
    if box.rank() < 2 or box.lower()[0] != 0:
      return None
    rows = box.upper()[0]
    if rows * split != self._num_threads or self._theta:
      return None
    return rows, split

  def _lead_origin_shift(self):
    """The origin of the lead loop: where the destination's rows compute.

    `n0` is an internal loop variable of this instruction, and its origin
    decides only which lane computes which row: the destination's row `n`
    sits at position `n + theta` of the accumulator, in lane
    `((n + theta) div w) mod T`.  An operand staged for this operation is
    staged in the lanes the origin says (`_stage_shift`), and so is a bias
    loaded from memory (`_dest_preload_view`).

    The origin is the destination's offset modulo a round of the lanes, so
    that the accumulator holds row `r` of its tensor in lane `(r div w) mod T`
    -- the lanes an operand staged for the same rows takes, so that the next
    operation loads each row of the result back in the lane that stored it,
    and the pseudo-IR can take the round trip back (`pir.forward`).
    """
    span = self._lane_span()
    if not span:
      return 0
    return (self._dest_obj.offset[0] if self._dest_obj.offset else 0) % span

  def _second_axis(self, i, lead_pos):
    """Which dimension of operand `i`, one that carries the destination's
    lead, a two-level lead (`_split_axes`) puts on the high lanes.

    The one that is the destination's axis 1, wherever it stands: the
    product walks that axis over the high lanes in every operand that has it
    (`MultilinearInstruction._split_lead`), so each lane reads its own
    block's elements and no others.  An operand without it may have a
    contraction axis there, the one after its lead, whose other block a read
    takes by exchange (`Symbol._exchanged_axis`).  None otherwise, and the
    operand's rows are then copied into every block."""
    if self._split_axes() is None:
      return None
    target = self._descr.target[i]
    if 0 not in target or target.index(0) != lead_pos:
      return None
    if 1 in target:
      return target.index(1)
    after = lead_pos + 1
    return after if after < len(target) and target[after] < 0 else None

  def _image_lead(self, lead_pos, carries_lead, linearize, second):
    """The lanes a register image of an operand is spread over, as
    `Temporaries.register_array` takes them: the operand's dimension
    `lead_pos`, and `second` under a two-level lead (`_second_axis`).

    An operand that does *not* carry the destination's lead dimension is
    read across the lanes -- every product broadcasts an element of it --
    and a broadcast reaches only within one sub-group.  So where the
    multiplication is wider than one, such an image is spread over a
    sub-group and replicated into each rather than spread over the whole
    multiplication: `[(dim, block)]` with a block that divides the lane count
    is what `Temporaries._lead_axes` reads as replication.

    The one that *does* carry it keeps the whole width, and that is the
    point of the arrangement: its rows are the destination's rows, split over
    the lanes, while the operand every row needs is copied.  Replicated too,
    it would hold the same rows in every sub-group: at 56 rows over 64 lanes,
    rows 0..31 in both sub-groups and rows 32..55 in neither.
    """
    if self._num_threads and not carries_lead:
      group = self._context.target.sub_group_width(self._num_threads)
      if group is not None and group < self._num_threads:
        return [(lead_pos, group)]
    split = self._split_axes() if carries_lead and not linearize else None
    if split is None:
      return lead_pos
    # Two-level lead: the lead rows on the low lanes, and `second` in blocks
    # on the high ones.  Without a second axis the rows are copied into every
    # block, which is what a lead loop over the low lanes alone reads.
    rows, blocks = split
    return ([(lead_pos, rows)] if second is None
            else [(lead_pos, rows), (second, blocks)])

  def _make_loader_and_symbol_reg(self, opview, linearize,
                                  lead_pos: int = 0,
                                  carries_lead: bool = True,
                                  second: Optional[int] = 1,
                                  ahead: Optional[Tuple[int, int]] = None
                                  ) -> Tuple[Symbol, GlbToRegLoader]:
    operand = opview.symbol

    # the register image holds the operand's *logical* region: GlbToRegLoader
    # consumes the slicing offset while loading, so everything downstream of
    # this point indexes logically.
    #
    # The linearized path is the exception: it copies spp.count_nz() elements
    # flat, so the array has to span the whole stored region --- and it cannot
    # express a slice at all (GlbToRegLoader asserts the offset is zero there).
    if linearize:
      bbox = operand.data_view._bbox
    else:
      bbox = opview.bbox

    registers, registerAlloc = self._temporaries.register_array(
        bbox, self._image_lead(lead_pos, carries_lead, linearize, second),
        spp=None if operand.obj.is_dense() else operand.obj.spp,
        datatype=base_elem(operand))
    # Past the rows it loads, the image holds a zero: the loader's accesses
    # are held to them (`LeadIndex.valid`), or keep off the slot's other
    # lanes, which hold the zeros the image is declared with.  Not said of a
    # flat copy, which has no rows to be past (`_zero_past`).
    registers.zero_past = not linearize
    if ahead is not None:
      # What the image asks of the transfer into it (`pir.wrap`'s `_asked`):
      # an accumulated output's read, `_output_ahead`.
      registerAlloc.ahead = ahead
    self._instructions.append(registerAlloc)

    load_op = GlbToRegLoader(context=self._context,
                                     dest=registers,
                                     src=operand,
                                     num_threads=self._num_threads,
                                     linearize = linearize,
                                     lead_width = self._lead_width,
                                     src_bbox = bbox,
                                     src_offset = opview.offset)
    return SymbolView(registers, bbox), load_op

  def _stage_row_elements(self) -> int:
    """Elements the staged image's leading dimension is rounded up to.

    `Options.stage_row_bytes` in elements, and 1 -- no padding -- when it is
    not set, which is the default and what every recorded kernel has.

    The row is the only dimension worth padding: it is the one a wide access
    runs along, and it is the stride of every dimension above it, so an odd
    one makes every later row start at an odd element.  That is why the damage
    step's `(125, 6)` buffers refuse every pack and its `(20, 9)` one takes
    them all.  Padding it costs the pad and buys the rows above it as well.
    """
    want = self._context.get_user_options().stage_row_bytes
    if not want:
      return 1
    elem = self._context.fp_type.size()
    return max(1, want // elem)

  def _make_loader_and_symbol(self, opview, is_transpose) -> Tuple[Symbol, GlbToShrLoader]:
    operand = opview.symbol
    shr_mem_region = Symbol(name=self._temporaries.next_shared_name(),
                            stype=SymbolType.SharedMem,
                            obj=operand.obj)

    self._scopes.add_symbol(shr_mem_region)
    load_op = GlbToShrLoader(context=self._context,
                                     dest=shr_mem_region,
                                     src=operand,
                                     shr_mem=self._shr_mem,
                                     num_threads=self._num_threads,
                                     alignment=self._stage_row_elements(),
                                     permute=is_transpose)
    # GlbToShrLoader copies the whole storage bounding box verbatim and gives
    # the copy the *same* bbox (only the shape is padded), so the operand's
    # logical->storage shift is just as valid against the shared-memory image
    # as it was against global memory.  Shared memory addresses through the
    # untyped branch of Symbol.build_address, so the offset can simply survive
    # here rather than having to be consumed the way the register path does.
    return SymbolView(shr_mem_region, opview.bbox, opview.offset), load_op

  def _alloc_register_array(self):
    """The array this operation accumulates its result into.

    Sized from what the operation *writes*: the destination's box, in the
    theta-shifted origin the compute and the store both index it in.
    `_analyze` may narrow the range below that --- an operand covering less
    than the destination declares --- which leaves slots unused, and that is
    harmless.

    Not from the *bias image's* box, even for an accumulation: that is what
    the operation reads, not what it writes, and the two part company whenever
    the image does not match the destination -- a broadcast leaves a rank-1
    image behind for a rank-2 destination, and an array sized from it would
    have one slot where the store walks three.  The destination's box says
    the same thing as a matching image and stays right when it does not
    match, so ask it directly.

    The lane axis is 0 because `MultilinearDescr._lead_dim` aligns the thread
    count to the destination's axis 0 and the whole multilinear path is built
    on that.  A per-operand answer would come from
    `[t for t in self._descr.target[0] if t >= 0]` once there is one.

    Of the type the operation is computed in (`_work_type`), which is what
    the products are summed in and what the compute instruction reads off
    this array -- the partial sums, the epilogue, and the matrix path it
    chooses (`MultilinearInstruction._plan`).
    """
    split = self._split_axes()
    lead = 0 if split is None else [(0, split[0]), (1, split[1])]
    registers, registerAlloc = self._temporaries.register_array(
        self._dest_obj.bbox, lead=lead, shift=self._theta,
        datatype=self._work_type())
    self._instructions.append(registerAlloc)
    return registers

  def _work_type(self):
    """What this operation is computed in: the widest floating type of its
    destination and its operands (`work_type`), the kernel's where none of
    them states one.  A product written into a double is summed in double
    in a kernel that reads floats, as SeisSol's `toCanonical` in single
    precision has it; summed in the kernel's float, its double operator's
    numbers were rounded to floats on the way in, and so was every sum."""
    tensors = [self._descr.dest] + list(self._descr.ops)
    return work_type([getattr(getattr(view, 'tensor', None), 'datatype', None)
                      for view in tensors], self._context.fp_type)

  def _target_image_fits(self, name):
    """Does the copy staged under `name` hold exactly this destination?

    What a destination finds under its name may have been staged for an
    operand of the same product -- a different slice of the same tensor,
    `m2[:, 11] += m2[:, 12] ...`.  Taking it as the accumulation bias would
    then read the wrong elements, from the wrong lanes.  The bias staged
    ahead of the product and asked for again behind it -- the case the reuse
    exists for -- has the staged region equal to the destination's, so
    require that.

    And a register image has to hold the box the way the accumulation adds
    over it: spread along the destination's axis 0, over the whole wave.  An
    image `_dest_preload_view` left is; an operand's staging of the same box
    need not be.  Under a two-level lead no image over the whole wave holds
    them so, the accumulator's rows being on the low lanes (`_split_axes`).

    Last, any copy has to have each row where the accumulation looks for it,
    in the lanes of the loop's origin (`_lead_origin_shift`) and in the round
    of them: an operand's window is staged from its first round on, whichever
    that is in the tensor (`_stage_shift`), and `C[4:8] += C[4:8]` over four
    lanes read zeros behind the end of that copy.
    """
    copy = self._staged.get(name)
    if copy is None or copy.covered is None \
        or copy.covered.rank() != self._dest_obj.bbox.rank():
      return False
    want = self._dest_obj.storage_box()
    if copy.region() != (list(want.lower()), list(want.upper())):
      return False
    image = copy.image
    if (image.stype in (SymbolType.Register, SymbolType.Scratch)
        and image.lead_dims and self._lane_span()
        and (image.lead_dims != [0]
             or getattr(image, 'lead_axes', None) is not None
             or self._split_axes() is not None)):
      return False
    return list(copy.shift) == list(self._dest_preload_view(None).offset)

  def _dest_preload_view(self, dest_symbol):
    """The destination, staged in the tensor's own lead coordinates.

    `GlbToRegLoader` consumes a slicing offset while loading: it reads
    `index + offset` and stores at `index`.  For an operand that is what
    `_stage_shift` asks of it, with a shift that keeps each row in the lane
    the loop reads it in, and `_staged_region` rebases the operand's offset
    to match.

    The destination has no such rebasing.  `_lead_origin_shift` takes theta
    from `_dest_obj.offset[0]`, and `_analyze` shifts the whole lead loop by
    it, so the compute and the store address row `n0` in the lane of
    `n0 + theta`.  An absorbed offset would put the preloaded bias somewhere
    else entirely: for `m2[10:20, 12] += ...` the loader would fill lanes
    0..9 while lanes 10..19 do the arithmetic and store, so every
    accumulation would read a bias of zero and the destination's previous
    value would be dropped -- `+=` silently becoming `=`.

    Folding the *lead* offset into the box instead leaves that axis in tensor
    coordinates, where lane `l` holds row `l` --- which is what theta assumes.
    The other axes keep theirs: the compute addresses them logically, so an
    absorbed offset there would send the read past the start of the array.
    """
    bbox = self._dest_obj.bbox
    offset = list(self._dest_obj.offset)
    if not offset:
      return SymbolView(dest_symbol, bbox, offset)
    # The slot-aligned part of the offset stays in the offset, so the loader
    # consumes it and the image lands in the same lane and the same slot the
    # lead loop addresses.  Only the remainder below a slot boundary goes into
    # the box, which is what puts the image in the loop's frame rather than the
    # tensor's -- `theta` is that remainder, and every other participant is
    # shifted by it too.
    span = self._lane_span()
    theta = getattr(self, '_theta', None)
    if theta is None:
      theta = offset[0] % span if span else 0
    shift = offset[0] - theta if span else 0
    lower, upper = list(bbox.lower()), list(bbox.upper())
    lower[0] += offset[0] - shift
    upper[0] += offset[0] - shift
    offset[0] = shift
    return SymbolView(dest_symbol, BoundingBox(lower, upper), offset)

  def _output_ahead(self) -> Optional[Tuple[int, int]]:
    """What the register image of the output an accumulation reads asks of
    the transfer into it, or None for nothing: under `Options.wrap_outputs`
    `auto` and `always`, to be read one element ahead wherever it stands
    (`pir.wrap.WRAP_OUTPUT`), which the wrap pass prices under `auto` --
    for an output the caller hands in, which no earlier section of the
    kernel wrote."""
    from tensorforge.common.options import wrap_outputs_mode
    mode = wrap_outputs_mode(self._context.get_user_options().wrap_outputs)
    if mode == 'never':
      return None
    # What an earlier section wrote is the kernel's own intermediate, not what
    # the caller hands in: SeisSol's derivative at order 8, cut into sections,
    # reads dQ(k) back in the next one (`Tensor.written_before`).  Within a
    # section, the write ahead of the read keeps it in its element anyway
    # (`pir.wrap`).
    tensor = getattr(self._dest_obj, 'tensor', self._dest_obj)
    if getattr(tensor, 'written_before', False):
      return None
    from tensorforge.backend.pir.wrap import WRAP_OUTPUT
    return WRAP_OUTPUT

  def _get_target_symbol(self, prev=False, next=False, ahead=None):
    dest_symbol = self._scopes.get_symbol(self._dest_obj.tensor)
    if dest_symbol is None:
      return None
    if (dest_symbol.name in self._staged
        and not self._target_image_fits(dest_symbol.name)):
      # staged for something else: it cannot serve as this destination, and
      # the ordinary path below stages the region this operation needs
      del self._staged[dest_symbol.name]
    # The destination keeps the hardware's own preference: a destination
    # staged in shared memory would have to be written back from there, which
    # nothing here does (`_placement_policy` stages sources alone).
    policy = self._context.target.prefs.placement
    if dest_symbol.name in self._staged:
      return self._staged[dest_symbol.name].image
    elif (policy.preload_operands_into_registers
          and dest_symbol.stype == SymbolType.Global and not next):
      view = self._dest_preload_view(dest_symbol)
      symbol, load_op = self._make_loader_and_symbol_reg(view, False,
                                                         ahead=ahead)
      self._staged[dest_symbol.name] = StagedCopy(
          symbol.symbol, symbol.symbol.data_view.get_bbox(),
          list(view.offset))
      self._instructions.append(load_op)
      return symbol.symbol
    elif (policy.preload_operands_into_shared
          and dest_symbol.stype == SymbolType.Global and not next):
      view = self._dest_preload_view(dest_symbol)
      symbol, load_op = self._make_loader_and_symbol(view, None)
      self._staged[dest_symbol.name] = StagedCopy(
          symbol.symbol, symbol.symbol.data_view.get_bbox(),
          list(view.offset))
      self._instructions.append(load_op)
      return symbol.symbol
    else:
      return dest_symbol

  def _make_compute(self):
    prev = self._get_target_symbol(True) if self._add else None
    # A register image `_get_target_symbol` hands out holds the destination's
    # whole box -- it fits exactly or it is not handed out -- so the result is
    # written over all of it: the product where this term reaches, `prev`
    # elsewhere, and the store writes the box whole.  A chain whose terms
    # narrow (the ADER Taylor expansion, `I += dQ(k) c_k` over fewer rows
    # each time) hands every term on whole, through the store of the term
    # before it, and the pseudo-IR takes that round trip back where it may
    # (`pir.forward`).
    whole_prev = (prev is not None and prev.stype == SymbolType.Register
                  and any(c.image is prev for c in self._staged.values()))
    compute = MultilinearInstruction(context=self._context,
                                     whole_prev=whole_prev,
                                     ops=self._mem_regions,
                                     target=self._descr.target,
                                     dest=self._temp_regs,
                                     num_threads=self._num_threads,
                                     prev=prev,
                                     prev_offset=self._prev_offset(prev),
                                     next=self._get_target_symbol(True, True),
                                     productOperation=MulOperator(),
                                     sumOperation=AddOperator(),
                                     dest_obj=self._dest_obj,
                                     theta=self._theta,
                                     lead_width=getattr(self, '_lead_width', 1),
                                     k_width=self._k_width(self._descr))
    self._instructions.append(compute)
    # The bias, behind the product it is no operand of (`alloc_destination`).
    bias = tuple(getattr(self, '_bias_loads', ()))
    self._instructions.extend(bias)
    self._bias_loads = []
    # What the multiplication does with its result -- scale it, add the
    # previous value, write the destination's box -- is an instruction of its
    # own, right behind it.
    epilogue = compute.epilogue()
    if epilogue is not None:
      self._instructions.append(epilogue)
    promise = self._promised_zeros(compute)
    if promise is not None:
      self._instructions.append(promise)
    if self._add and self._context.get_user_options().mma_d_layout:
      # Recorded for `dchain.link`, which may replace all of it with a chain
      # of products that keep the sum in the matrix instruction's layout;
      # the store joins in `_make_store`.
      from tensorforge.backend.instructions.compute.dchain import Companions
      compute.companions = self._companions = Companions(
          alloc=getattr(self, '_result_alloc', ()), bias=bias,
          epilogue=epilogue, promise=promise)
    # For the products built after this one.  Where the multiplication writes
    # the image itself it says once more what it left there, and `promise`
    # goes by that.
    compute._dest.zero_past = promise is not None or not self._writes_past(
        compute)

  def _promised_zeros(self, compute):
    """What the result's register image holds past its rows, said where
    only the multiplication knows it (`PromisedZeros`), or None.

    Only where the multiplication itself writes the image past its rows: it
    has no epilogue, and its last slot computes on every lane
    (`MultilinearInstruction._full_lane_tail`).  An epilogue writes the rows
    alone, and a loop that keeps to its rows writes nothing past them; the
    image then holds the zeros it is declared with there, which the passes
    see.  And only where what it writes there is a zero: every operand that
    carries the destination's lead index reads one past the rows
    (`MultilinearInstruction._beside`), so every product there has a zero
    factor.  Not before the rows: a head computed on every lane may read
    whole what lies before a window (`Symbol._memory_first`)."""
    image = compute._dest
    if (image.stype not in (SymbolType.Register, SymbolType.Scratch)
        or len(image.lead_dims) != 1 or not self._writes_past(compute)):
      return None
    _, past = compute._beside().get(compute._lead_dims[0], (True, True))
    if past:
      return None
    lead = image.lead_dims[0]
    box = compute._idest.data_view.get_bbox()
    if box.rank() <= lead:
      return None
    return PromisedZeros(self._context, image,
                         (box.lower()[lead], box.upper()[lead]),
                         self._num_threads, getattr(self, '_lead_width', 1))

  @staticmethod
  def _writes_past(compute) -> bool:
    """Does the multiplication itself write its image past the rows: no
    epilogue, and a last slot computed on every lane?"""
    if compute._has_epilogue:
      return False
    d = compute._lead_dims[0]
    return d < len(compute._ns) and compute._full_lane_tail(d, *compute._ns[d])

  def _prev_offset(self, prev):
    """Where the accumulation bias sits, relative to the loop indices.

    A staged image was loaded through `_dest_preload_view`, so it already sits
    where the loop indices point and needs no shift.  A destination read live
    out of memory --- which is what `_get_target_symbol` falls back to for a
    shared temporary --- does not: the loop indices are the descriptor's own,
    and its slicing offset has to be added, exactly as `_make_store` adds it on
    the way out.  Without it a `t0[10:20, 8] += ...` would read its bias from
    `t0[0:10, 0]` and write the sum to the right place, so the temporary
    would accumulate onto the wrong elements.
    """
    if prev is None:
      return None
    if prev is self._scopes.get_symbol(self._dest_obj.tensor):
      return self._store_offset()
    return None

  def _store_offset(self):
    """Destination offset seen by the store, in the shifted origin.

    The accumulator is indexed by the lead loop variable, which runs in the
    theta-shifted space; the global destination is not, so the shift has
    to come back out on the way to memory.  Dimension 0 of the destination is
    the one carrying the lead index.
    """
    return [o - (self._theta if j == 0 else 0)
            for j, o in enumerate(self._dest_obj.offset)]

  def _closes(self) -> bool:
    """Whether the store of this term writes the zeros again that an
    assignment ahead of it in the section owes past its box
    (`Options.closing_zeros`).

    `I = dQ(0) c_0` and `I += dQ(k) c_k` hand their sum on in registers, and
    of their stores the last one's is left (`pir.forward`) -- but for the
    first one's, which has the zeros behind the 56 rows of a column of 64 in
    the write of its last rows.  With the zeros in the last store as well,
    the first has nothing left that is read."""
    if (not self._add or getattr(self._dest_obj, 'sliced', False)
        or not self._context.get_user_options().closing_zeros
        or not self._plan.closes_assignment(self._dest_obj.tensor,
                                            self._descr)):
      return False
    held, box = self._temp_regs.data_view.get_bbox(), self._promised_box()
    return held.rank() == box.rank() and all(
        hl <= bl and bu <= hu for hl, hu, bl, bu in zip(
            held.lower(), held.upper(), box.lower(), box.upper()))

  def _store_to_memory(self, dest_symbol):
    """The store of the result into the tensor's own memory, with the zeros
    this operation owes past what it computed (`_promised_box`), or closes
    an assignment with (`_closes`)."""
    closes = self._closes()
    return StoreRegToGlb(context=self._context,
                         src=self._temp_regs,
                         dest=dest_symbol,
                         num_threads=self._num_threads,
                         lead_width=self._lead_width,
                         dest_offset=self._store_offset(),
                         dest_bbox=self._promised_box(closes),
                         zero_fill=closes or not self._add,
                         closes=closes)

  def _promised_box(self, closes=False):
    """What this operation undertakes to define, in the accumulator's frame.

    Two different things can look like a narrow destination box, and they want
    opposite treatment.

    A descriptor whose destination has no slicing offset addresses the tensor
    itself; its box is the *eqspp window*, the range yateto knows the result
    can be nonzero in.  Everything outside that window is zero, not
    unspecified, so the store has to write it as zero --- there is no other
    operation that will.  The poroelastic space-time predictor has exactly
    this shape: `m4[:, 6:13] = Q[:, 10:13] x S` is the only assignment to
    `m4`, and the three accumulations that follow read columns 0..5 back.

    A destination the frontend marked as *sliced* is a view: a slice of the
    tensor, with its own index space, and the rest belongs to other
    descriptors.  Touching anything outside it destroys their work.  A nonzero
    offset implies it, but a slice starting at index 0 has none --- the
    space-time predictor writes exactly that, one row and one column at a
    time --- so the flag carries it instead.

    An accumulation never zero-fills either way: it is defined in terms of
    what is already there.  But where it ``closes`` an assignment
    (`_closes`), which defined the tensor's box.

    `_analyze` may narrow the accumulator below whichever box applies --- a
    sparse operand, an intersection with what the operands support --- and
    that difference is what the store legitimately fills with zeros.
    """
    if (self._add and not closes) or getattr(self._dest_obj, 'sliced', False):
      bbox = self._dest_obj.bbox
    else:
      bbox = self._dest_obj.tensor.get_bbox()
    lower = list(bbox.lower())
    upper = list(bbox.upper())
    if lower:
      lower[0] += self._theta
      upper[0] += self._theta
    return BoundingBox(lower, upper)

  def _assignment_zero_box(self):
    """Where an assignment into a shared buffer owes zeros, or None.

    The shared-memory side of the promise `StoreRegToGlb` keeps: an
    assignment defines its whole promised box (`_promised_box`), the part
    `_analyze` narrowed away as zeros.  Without it, a temporary assigned anew
    from a narrower operand would keep whatever its buffer held outside the
    new values -- SeisSol's free-surface-gravity kernel re-assigns `MPrev`
    from a product that one row of the Taylor derivative supports, and the
    accumulation that follows would add to the previous step's rows.

    In buffer coordinates, as `StoreRegToShr` takes it.  None for an
    accumulation, which promises nothing, and where the accumulator covers
    the promise anyway.
    """
    if self._add:
      return None
    promise = self._promised_box()
    covered = self._temp_regs.data_view.get_bbox()
    if promise.rank() == 0 or covered.rank() != promise.rank():
      return None
    if all(cl <= pl and pu <= cu for pl, pu, cl, cu in zip(
        promise.lower(), promise.upper(), covered.lower(), covered.upper())):
      return None
    shift = self._store_offset()
    return BoundingBox([l + o for l, o in zip(promise.lower(), shift)],
                       [u + o for u, o in zip(promise.upper(), shift)])

  def _make_store(self):
    """The store of the result, behind the product: what this operation
    computes goes where its symbol says, and the next one finds it there.

    A tensor of the caller's that an earlier operation of the section staged
    into shared memory to read it as an operand -- one without the
    destination's lead index, which NVIDIA and the explicit vector read
    staged only (`legal_operand_placements`) -- is that copy in the scope
    from then on (`_make_loader_and_symbol`): the section's image of it.
    The result goes to the tensor's own storage (`_home_symbol`), and into
    the copy as well, so that what reads the tensor behind in the section
    finds the new value where it looks.  Dropped instead, the copy would
    send those reads to global memory behind a store of other lanes, which
    nothing within a section orders.  SeisSol's curvilinear derivative read
    `Q` so and added into it last: into the copy alone, which left the
    caller's `Q` as it was on every NVIDIA target."""
    if self._dest_obj.tensor in self._scopes:
      dest_symbol = self._scopes.get_symbol(self._dest_obj.tensor)
      if dest_symbol.stype == SymbolType.SharedMem:
        if self._plan.written_in_slices(self._dest_obj.tensor):
          # assembled from several writes: this slice lands in its place in
          # the buffer, which is laid out for all of them -- or, a copy of
          # the caller's memory, over all of that
          zero_box = self._assignment_zero_box()
          self._instructions.append(StoreRegToShr(context=self._context,
                                                  src=self._temp_regs,
                                                  dest=dest_symbol,
                                                  shr_mem=self._shr_mem,
                                                  num_threads=self._num_threads,
                                                  lead_width=self._lead_width,
                                                  dest_bbox=self._buffer_box(dest_symbol, self._dest_obj, False),
                                                  dest_offset=self._store_offset(),
                                                  clear=zero_box is not None,
                                                  clear_within=zero_box))
          self._store_home(dest_symbol)
          return
        self._instructions.append(self._store_whole(dest_symbol))
        self._store_home(dest_symbol)
      elif dest_symbol.stype == SymbolType.Global:
        store = self._store_to_memory(dest_symbol)
        self._instructions.append(store)
        if getattr(self, '_companions', None) is not None:
          self._companions.store = store
      else:
        raise InternalError(f'gemm-builder: `res` must be either in shr. or glb. mem., given: {dest_symbol.stype}')
    else:
      if not self._dest_obj.tensor.is_tmp:
        raise InternalError('gemm-buider: `res` is not in scopes and thus must be tmp')

      dest_symbol = self._temporaries.shared_symbol(self._dest_obj.tensor)
      if self._plan.written_in_slices(self._dest_obj.tensor):
        # the first write of the temporary: where the plan found a use of
        # cells nothing defined before it, this store clears the buffer; an
        # assignment clears at least what it promised and did not compute
        zero_first = self._plan.zero_first(self._dest_obj.tensor)
        zero_box = self._assignment_zero_box()
        self._instructions.append(StoreRegToShr(context=self._context,
                                                src=self._temp_regs,
                                                dest=dest_symbol,
                                                shr_mem=self._shr_mem,
                                                num_threads=self._num_threads,
                                                lead_width=self._lead_width,
                                                dest_bbox=self._plan.dest_union(self._dest_obj.tensor),
                                                dest_offset=self._store_offset(),
                                                clear=zero_first or zero_box is not None,
                                                clear_within=None if zero_first else zero_box))
        return
      self._instructions.append(self._store_whole(dest_symbol))

  def _store_home(self, copy):
    """The result into the tensor's own storage, behind its store into
    `copy` (`_make_store`), where the copy stands for one."""
    home = self._home_symbol(self._dest_obj.tensor, copy)
    if home is None:
      return
    self._instructions.append(self._store_to_memory(home))

  def _store_whole(self, dest_symbol):
    """The store of a shared buffer one write defines whole: the
    accumulator, in its place in the buffer (`_in_buffer`).

    A copy of the caller's memory holds more than what this section reads and
    writes of the tensor, and more than the accumulator, which `_analyze` may
    have narrowed: what an assignment owes past it as zeros
    (`_assignment_zero_box`) goes into the copy too.  A temporary that is
    read there is cleared by its first store (`SectionPlan.zero_first`)."""
    box, offset = self._in_buffer(dest_symbol)
    zero_box = (None if self._dest_obj.tensor.is_tmp
                else self._assignment_zero_box())
    return StoreRegToShr(context=self._context,
                         src=self._temp_regs,
                         dest=dest_symbol,
                         shr_mem=self._shr_mem,
                         num_threads=self._num_threads,
                         lead_width=self._lead_width,
                         dest_bbox=box,
                         dest_offset=offset,
                         clear=zero_box is not None,
                         clear_within=zero_box)

  def _in_buffer(self, dest_symbol):
    """Where the accumulator lands in its shared buffer: the box the buffer
    is laid out over, and the accumulator's shift against it.

    Both in the tensor's coordinates, in which every reader finds its cells:
    a slice of a temporary sits where the slice is, not where the
    accumulator's own origin would put it (`_store_offset`).

    The buffer as its first store or its load laid it out, where that holds
    every cell of the accumulator.  An accumulation onto what the buffer
    holds computes the rows its product reaches and leaves the rest to the
    buffer: SeisSol's `projectToDR` adds a derivative of ten rows onto a sum
    of twenty.  Laid out over its own box, its store would re-stride every
    access of the buffer, the earlier stores' among them, to those rows.
    Where the buffer has no layout yet, or does not hold the accumulator, the
    store lays it out over the accumulator.
    """
    offset = self._store_offset()
    own = self._temp_regs.data_view.get_bbox()
    own = BoundingBox([l + o for l, o in zip(own.lower(), offset)],
                      [u + o for u, o in zip(own.upper(), offset)])
    view = dest_symbol.data_view
    if view is None:
      return own, offset
    box = view.get_bbox()
    if box.rank() != own.rank() or any(
        ol < bl or ou > bu for ol, ou, bl, bu in zip(
            own.lower(), own.upper(), box.lower(), box.upper())):
      return own, offset
    return box, offset

  def _insert_sync_block(self):
    """A barrier around the shared traffic, where nothing later will derive one.

    With `enable_sync_block_opt`, `pir.barriers` reads the final order of the
    section's statements and puts barriers where that order needs them, which
    is strictly better information than this builder has.  It keeps the ones
    it finds, so a barrier appended here would stand in the stream for the
    whole optimization pipeline -- and a barrier is a wall for a transfer
    into shared memory moving up (`pir.move`).  On `local_flux` that would
    pin all five global-to-shared transfers where they are built: not one
    would move, so every `__pipeline_commit` would end up next to its
    `__pipeline_wait_prior(0)` and the asynchronous copies would be issued and
    awaited in the same breath.

    So they are inserted only where they are the final word: with the option
    off, nothing else derives a barrier and these are the kernel's own.
    """
    if self._context.get_user_options().enable_sync_block_opt:
      return
    self._instructions.append(SyncThreads(context=self._context,
                                          num_threads_per_mult=self._num_threads))

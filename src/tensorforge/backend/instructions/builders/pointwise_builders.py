# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Builders for the operations that iterate exactly what they declare.

They are short, and the reason they are short is the point of the base class:
resolving operands and recording the result are the same for them as for a
contraction, so all they have to say is what their destination looks like and
which instruction to emit.  They read their operands where their symbols
say, and lay their own loop over the lanes without being asked how.
"""

from math import prod
from typing import List

from tensorforge.backend.instructions.builders.operation_builder import (
    OperationBuilder)
from tensorforge.backend.instructions.compute import ComputeInstruction
from tensorforge.backend.instructions.compute.batch_reduction import (
    BatchReductionInstruction, BatchReductionMeeting, Held)
from tensorforge.backend.instructions.compute.call import CallInstruction
from tensorforge.backend.symbol import SymbolView
from tensorforge.backend.instructions.compute.elementwise import (
    ElementwiseInstruction, ScalarLike)
from tensorforge.backend.instructions.compute.reduction import (
    ReductionInstruction)
from tensorforge.backend.instructions.compute.scalar import (
    ScalarContractionInstruction)
from tensorforge.common.basic_types import is_floating, work_type
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.common.operation import Operation
from tensorforge.plan.descriptions import (ElementwiseDescr,
                                           MultilinearDescr)


class ElementwiseBuilder(OperationBuilder):
    def resolve_operands(self, descr) -> List:
        # Scalars are values, not tensors: they are handed to the
        # instruction as they are.
        views = iter(super().resolve_operands(descr))
        return [s if isinstance(s, ScalarLike) else next(views)
                for s in descr.srcs]

    def alloc_destination(self, descr, operands):
        # Iteration axis `i` is axis `i` of every operand here, so the
        # destination spreads whichever axis its sources do.
        lead_pos = ComputeInstruction.shared_lead_dim(
            ElementwiseInstruction,
            [v for v in operands if not isinstance(v, ScalarLike)],
            'elementwise')
        return self.pointwise_dest(descr, lead_pos)

    def emit_compute(self, descr, operands, dest) -> None:
        self._instructions.append(ElementwiseInstruction(
            self._context, descr.op, dest, operands,
            descr.prefer_align, self._num_threads))


class CallBuilder(ElementwiseBuilder):
    """A function that somebody writes, called once a cell for all its results
    that stand side by side (`plan.descriptions.OneCall`), each of which goes
    where that of a pointwise operation does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stores: List = []

    def resolve_operands(self, descr) -> List:
        return super().resolve_operands(descr.parts[0])

    def alloc_destination(self, descr, operands):
        dests, self._stores = [], []
        for part in descr.parts:
            self._home_store = self._memory_store = None
            dests.append(super().alloc_destination(part, operands))
            self._stores += [self._home_store, self._memory_store]
        return dests

    def emit_compute(self, descr, operands, dest) -> None:
        first = descr.parts[0]
        self._instructions.append(CallInstruction(
            self._context, first.op, [part.op.member for part in descr.parts],
            dest, operands, first.cells, self._num_threads))

    def record_result(self, descr, dest) -> None:
        self._instructions.extend(make() for make in self._stores
                                  if make is not None)


def zeros_over(tensor, box) -> ElementwiseDescr:
    """The operation that writes zeros into the cells `box` of `tensor`, in
    the tensor's coordinates, and nothing beside them."""
    return ElementwiseDescr(Operation.COPY,
                            SubTensor(tensor, box, sliced=True), [0.0])


class ZeroBuilder(ElementwiseBuilder):
    """A contraction that sums nothing (`MultilinearDescr.sums_nothing`).

    An assignment writes the zeros its destination is promised, as a
    pointwise operation writes a number, and an accumulation has nothing to
    add.  Claimed ahead of `MultilinearBuilder`: its loops, images and stores
    lie over the range the boxes leave, and of a range that ends before it
    begins they made something -- the store of `Y[1,:] = A[1,:] Z`, `A`
    stored from row 2 on, zeroed the rows from the slice's up to `A`'s first,
    row 2 with them, which is none of the slice's.
    """

    @staticmethod
    def accepts(descr) -> bool:
        return isinstance(descr, MultilinearDescr) and descr.sums_nothing()

    def build(self, descr) -> None:
        dest = descr.dest
        if descr.add and self._scopes.get_symbol(dest.tensor) is not None:
            self._reset()
            return
        super().build(zeros_over(dest.tensor,
                                 dest.owed_zeros() or dest.storage_box()))


class ScalarBuilder(OperationBuilder):
    """A contraction whose destination has no axes.

    A multilinear by its descriptor, and one value by what it computes: see
    `ScalarContractionInstruction`.  Claimed ahead of `MultilinearBuilder`,
    which distributes an axis this destination does not have.
    """

    @staticmethod
    def accepts(descr) -> bool:
        return (isinstance(descr, MultilinearDescr)
                and descr.dest.bbox.rank() == 0)

    def build(self, descr) -> None:
        """A long sum over one axis is a product and a fold, not a loop.

        `alpha = alphaNodal[l] * quadratureWeights[l]` over 125 elements is
        one value, and every lane computed all of it: 125 reads of a shared
        buffer per lane, where the tensor is spread over the lanes to begin
        with.  Written as a pointwise product into a register image and a
        reduction over it, each lane multiplies the four elements it owns and
        the lanes fold their partials (`CrossLaneFold`).

        Both halves are instructions that already exist, which is the point:
        the fold is the reduction's, not a second one written here.  SeisSol's
        damage step has ten such contractions and they are 11 % of its shared
        traffic.
        """
        box = self._foldable(descr)
        if box is None:
            super().build(descr)
            return
        self._reset()
        self._home_store = None
        operands = self.resolve_operands(descr)
        self._instructions.extend(self._product_and_fold(descr, operands, box))
        self.record_result(descr, None)

    def _foldable(self, descr):
        """`(lo, hi)` of the contracted axis where folding is the better shape.

        Narrow on purpose.  One contracted axis, every operand a tensor spread
        over it, nothing accumulated, and an extent past the lane count -- at
        13 elements over 32 lanes the fold would exchange more than the loop
        reads.  `target` says which of an operand's axes the destination has,
        and for these all of them are contracted (`-1`).
        """
        if descr.add or len(descr.ops) != 2:
            return None
        lo, hi = None, None
        for view, axes in zip(descr.ops, descr.target):
            if (list(axes) != [-1] or view.bbox.rank() != 1
                    or any(view.offset or [0])):
                return None
            low, high = view.bbox.lower()[0], view.bbox.upper()[0]
            lo = low if lo is None else max(lo, low)
            hi = high if hi is None else min(hi, high)
        if hi - lo <= self._num_threads:
            return None
        return lo, hi

    def _product_and_fold(self, descr, operands, box) -> List:
        from tensorforge.common.operation import AddOperator, Operation

        lo, hi = box
        extent = BoundingBox([0], [hi - lo])
        # The products, in what the contraction is computed in: its operands'
        # and its destination's widest floating type (`work_type`).
        registers, alloc = self._temporaries.register_array(
            extent, 0, datatype=work_type(
                [getattr(getattr(view, 'tensor', None), 'datatype', None)
                 for view in [descr.dest] + list(descr.ops)],
                self._context.fp_type))
        product = SymbolView(registers, extent, [0])
        # Each operand over the part all of them cover, read at `i + lo`:
        # `ElementwiseInstruction` indexes a source by the loop value plus its
        # box's lower corner and its offset.  The views below are rebuilt with
        # a zero offset, which is why `_foldable` refuses a view that carries
        # one.
        srcs = [SymbolView(view.symbol, BoundingBox([lo], [hi]), [0])
                for view in operands]
        dest = self.materialize_dest(descr, ()) or self.view_of(descr.dest)
        return [alloc,
                ElementwiseInstruction(self._context, Operation.MUL, product,
                                       srcs, False, self._num_threads),
                ReductionInstruction(self._context, dest, product, [0],
                                     AddOperator(), False, self._num_threads)]

    def alloc_destination(self, descr, operands):
        return self.materialize_dest(descr, ()) or self.view_of(descr.dest)

    def emit_compute(self, descr, operands, dest) -> None:
        self._instructions.append(ScalarContractionInstruction(
            self._context, dest, operands, descr.target, descr.add,
            self._num_threads))


class ReductionBuilder(OperationBuilder):
    def alloc_destination(self, descr, operands):
        """The destination keeps the axes the reduction does not contract.

        Dropping the contracted axes renumbers what is left, so the source's
        lane axis sits at `kept.index(src_lead)` in the destination.  Getting
        it wrong means the lane that computes a value and the lane that stores
        it are different lanes, which is wrong in a way no shape check would
        catch; `ReductionInstruction` checks this one specifically.
        """
        var, = operands
        kept = [d for d in range(var.bbox.rank()) if d not in set(descr.dims)]
        src_lead = ComputeInstruction.lead_dim(var)
        lead_pos = kept.index(src_lead) if src_lead in kept else 0
        return self.pointwise_dest(descr, lead_pos)

    def emit_compute(self, descr, operands, dest) -> None:
        var, = operands
        self._instructions.append(ReductionInstruction(
            self._context, dest, var, descr.dims, descr.op,
            descr.prefer_align, self._num_threads, zeros=descr.zeros))


class BatchReductionBuilder(OperationBuilder):
    """One result for all the elements of a launch
    (`compute.batch_reduction`).

    What an element does for it stands in the batch loop like any operation.
    What the lanes hold of it is declared ahead of that loop, `ahead`, and
    taken to memory behind it, `behind`: the section puts them there."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ahead: List = []
        self.behind: List = []

    def alloc_destination(self, descr, operands):
        return self.view_of(descr.dest)

    def emit_compute(self, descr, operands, dest) -> None:
        var, = operands
        kept = descr.kept()
        extents = tuple(int(var.bbox.size(axis)) for axis in kept)
        on_lanes = (ComputeInstruction.lead_dim(var)
                    if var.bbox.rank() else None)
        lead = kept.index(on_lanes) if on_lanes in kept else None
        datatype = descr.dest.tensor.datatype or self._context.fp_type
        if is_floating(datatype):
            datatype = work_type((datatype, descr.var.tensor.datatype),
                                 datatype)
        registers, alloc = self._temporaries.register_array(
            BoundingBox([0], [prod(Held.slots(extents, lead,
                                              self._num_threads))]), (),
            datatype=datatype, begin=descr.op.neutral(datatype))
        held = Held(registers, extents, lead, self._num_threads)
        self.ahead.append(alloc)
        self._instructions.append(BatchReductionInstruction(
            self._context, held, var, descr.dims, descr.op, self._num_threads,
            zeros=descr.zeros))
        self.behind.append(BatchReductionMeeting(self._context, dest, held,
                                                 descr.op))

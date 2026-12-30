# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from .spp import SparsityPattern, FullSPP, NonzeroSPP
from .boundingbox import BoundingBox
from . import forms

from functools import reduce
from operator import index
from typing import List, Union

import numpy as np
from ..basic_types import (Addressing, DataFlowDirection, Datatype,
                           ElementAddressing, Residence, element_addressing)
from tensorforge.common.exceptions import GenerationError

class Tensor:
    def __init__(self,
        shape: List[int],
        addressing: Addressing,
        bbox: Union[List[int], None]=None,
        alias: Union[str, None]=None,
        is_tmp: bool = False,
        spp: SparsityPattern = None,
        data: Union[np.ndarray, dict, None] = None,
        datatype: Datatype = None,
        alignment: int = 0,
        residence: Residence = Residence.MEMORY,
        attrs: Union[dict, None] = None):
        self.name = None
        self.alias = alias
        self.shape = tuple(map(index, shape))
        #: Whether the tensor was described without axes and is not a scalar:
        #: one value per batch element, in memory or in a register.  Carried
        #: with no axes -- an operand is read with an empty index, and an
        #: operation whose destination has none is the scalar branch's
        #: (`ScalarContractionInstruction`), since there is no axis to spread
        #: over the lanes.
        self.rank0 = len(self.shape) == 0 and addressing != Addressing.SCALAR
        self.is_tmp = is_tmp
        #: A name a loop body uses where an operand varies between iterations.
        #:
        #: A third kind beside a parameter and a temporary, and it has to be
        #: one: it is not passed in, because it stands for several things that
        #: are; and it is not the generator's own scratch, because it is never
        #: written.  It resolves inside the loop to whichever member the
        #: counter names, so the signature leaves it out and the body binds it.
        self.is_variant = False
        #: Where the tensor is found that is one of a family, another for
        #: every element (`selection.Selection`), or None for one that has a
        #: storage of its own.  Not a parameter either: the family is, and the
        #: number that chooses.
        self.selection = None
        #: Whether an element may leave the tensor out, an output of the
        #: kernel: its pointer to it is null then, and nothing is stored
        #: (`generators.optional_outputs`).
        self.optional = False
        #: Of a temporary, the output whose place it takes in the list, one
        #: that an element may leave out: it is copied there at the end.
        self.stands_for = None
        #: Scalars one *logical* element occupies in memory.
        #:
        #: One for every tensor the frontend describes, and that is the whole
        #: of it as far as a frontend is concerned: this is a codegen
        #: decision, not a description of the operation.  The generator raises
        #: it when it decides to store an operand already prepared -- a value
        #: split into the halves a matrix instruction multiplies, say -- so
        #: that the kernel reads the parts instead of computing them.
        #:
        #: It is a count and not a flag because the schemes differ in it: two
        #: parts for a TF32 split, three for a BF16 one.  What the parts *mean*
        #: is the preparing function's business and not this attribute's; this
        #: one only says how much room they take, which is what an address
        #: needs to know.
        self.storage_parts = 1
        #: Whether the parts are planar -- every element's first part, then
        #: every element's second -- rather than adjacent per element.
        #:
        #: Adjacent is the default and right where one lane reads one element:
        #: its parts are one access.  Planar is for an operand stored in a
        #: fragment order, where a lane reads several neighboring slots at
        #: once and the instruction wants each part's slots in one register
        #: group; adjacent parts would interleave them and every group would
        #: have to be sorted back with moves.  Set with the order, by the
        #: instruction that decides it (`MultilinearInstruction._offer_order`).
        self.storage_planar = False
        #: Which bounding-box cell each storage slot holds, or `None` for the
        #: identity.
        #:
        #: The sibling of `storage_parts`, and the other half of the same
        #: question: that one says how much room an element takes, this one
        #: says which element a slot is.  Both are the generator's to set --
        #: the frontend describes a matrix, not a buffer -- and both are read
        #: by the host packer, so what the kernel assumes and what the host
        #: writes come from one statement rather than two.
        #:
        #: A slot naming `-1` has no source cell.  That is the one thing a
        #: pure permutation cannot express and the reason this is not just a
        #: reordering: a fragment image is tiled, and a tile that runs off the
        #: end of the matrix has slots no element belongs in.  They read zero.
        self.storage_order = None
        #: `(threads, group, ld)` when `storage_order` is the SIMT interleave
        #: `multilinear._offer_simt_order` states: per column `k`, the `group`
        #: slots `g*group .. g*group+group-1` of lane `l` -- rows
        #: `l + threads*slot` -- sit together at `k*ld + g*group*threads +
        #: group*l`, so a lane reads them in one aligned vector.  The order
        #: says which cell each slot holds, for the host; this says how the
        #: kernel addresses it, which a bare permutation cannot.
        self.simt_interleave = None
        #: `(threads, depth)` when `storage_order` is slot-major
        #: (`primitives.intel.slot_major_order`): row `s*threads + l` of column
        #: `k` at `(s*depth + k)*threads + l`, a slot's columns side by side and
        #: `depth` of them per slot -- the columns, rounded up to what the
        #: reader takes in one block.  So the lane vectors one slot reads over
        #: consecutive columns are one contiguous run, which the explicitly
        #: vectorized lowering reads as one block message where a column-major
        #: operand costs one per column.  The order says which cell each slot
        #: holds, for the host; this says how the kernel addresses it
        #: (`Symbol._slot_major_index`).
        self.slot_major = None
        #: `(columns, group)` where `storage_order` is a 2D surface read by
        #: block messages (`primitives.intel_spmd.surface_order`,
        #: `Options.sycl_dpas_block2d`): rows of `columns` slots, the parts
        #: planar `group` slots at a time -- a tile's first part, then its
        #: second, then the next tile's -- where `storage_planar` alone has
        #: them planar over the whole order.  The order says which cell each
        #: slot holds, for the host; this how the parts lie, and that the
        #: kernel reads the operand a block of rows at a time
        #: (`MatmulOperands.A_block2d`), never a slot by its address.
        self.storage_surface = None
        #: The `matrix.packing.Packing` `storage_order` leaves out the box's
        #: empty cells by, or `None` where the box is stored whole.
        #:
        #: The third sibling of `simt_interleave` and `slot_major`, and the
        #: one that makes the storage *smaller* rather than merely different:
        #: the order says which cell a slot holds, this says which slot a cell
        #: is in -- and, for the cells in no slot at all, that a read of them
        #: is a lane the access is held off (`Symbol._packed_index`).  Set
        #: with the order, by `MultilinearInstruction._offer_packing`.
        self.packing = None
        #: The name of the kernel parameter holding the packing's per-column
        #: numbers, or `None` where no read needs them.
        #:
        #: A read at a column the *kernel computes* -- a rolled reduction --
        #: cannot have those numbers as immediates, and a non-uniform packing
        #: has one set per column.  They go into param space rather than into
        #: the code: `KernelParam.numbers` says why that is the one space
        #: worth putting them in.  Set beside `packing`, by
        #: `MultilinearInstruction._offer_packing`, and read by
        #: `Symbol._tabled_packed_index`.
        self.packing_table = None
        #: Whether that table rides in the kernel's arguments.  False where
        #: it did not fit them and is a namespace-scope array in the
        #: generated file instead (`Lexic.module_constant`) -- the same
        #: numbers, read the same way, out of the module rather than the
        #: argument space.
        self.packing_table_param = True
        #: `(rows, columns)` where the matrix is stored in blocks of `rows`
        #: of its rows, each block column-major on its own and the blocks
        #: one after another: row `r` of column `q` at `r mod rows + rows q
        #: + rows columns (r div rows)`, or `None` for one column-major
        #: matrix.
        #:
        #: The face traces of a stacked product (`legalize._stacked_rows`):
        #: four faces' rows computed as one matrix, each face's block of it
        #: stored where the caller keeps that face -- the matrix is the
        #: caller's tensor of one more axis, read as a stack of its blocks.
        #: An order the kernel writes, not one the host prepares: the
        #: addresses are `Symbol.build_address`'s and
        #: `multi_element._address`'s, and `storage_map` says which cell a
        #: slot holds for whoever reads the buffer back.
        self.row_blocks = None
        #: The zeros ahead of the first number in the table that a copy is in
        #: the generated file (`Residence.MODULE`), for the lanes that read
        #: there (`operator_copies.read_ahead`).
        self.table_head = 0
        self.direction: Union[DataFlowDirection, None] = None
        self.data = data
        #: `nonzero_pattern`'s answer once derived; the derivation walks
        #: the index space and the cost model asks per point.
        self._nonzero_pattern = None
        self.spp = spp
        self.datatype = datatype
        self.alignment = alignment
        #: What each element starts on, in bytes, where that is more than a
        #: column (`alignment`); 0 where nothing says so.  A reader that knows
        #: the columns' distance finds from it which of them are aligned
        #: further than all are: past 224 bytes a column, on 32.
        self.start_alignment = 0
        #: What the caller states about the data beyond what a kernel is built
        #: from: the tensor attributes yateto exports, as far as the frontend
        #: reads them (`DescriptionReader.TENSOR_ATTRIBUTES`).
        #:
        #: Each one permits an optimization and asks for none (`padded`,
        #: `time_invariant`), so a kernel built without them is as right.
        #: On the tensors a frontend makes; one the generator derives --
        #: a stand-in, a stack, a dense image -- starts without, and whoever
        #: first needs them there decides what they mean for it.
        self.attrs = dict(attrs) if attrs else {}

        if self.spp is None:
            self.spp = FullSPP(self.shape)

        if bbox is not None:
            self.bbox = bbox
        else:
            self.bbox = BoundingBox([0] * len(self.shape), list(self.shape))

        # One spelling per meaning: an `ElementAddressing` whose parameters
        # are all defaults is the bare kind, so that comparing two tensors'
        # addressings (`is_similar`) compares what they mean, and so that a
        # description stating the defaults renders as one that states none.
        if isinstance(addressing, ElementAddressing):
            addressing = addressing.normalized()
        self.addressing = addressing
        self.residence = residence
        self.ptr_type = self.addressing.to_pointer()

        if self.addressing == Addressing.SCALAR:
            # allow higher-order tensors, if they're effectively a scalar anyways
            assert all(d == 1 for d in self.shape)

        # `value()` indexes this by coordinate tuple, which a list answers with
        # a TypeError.  It asks the sparsity pattern first -- the right
        # question -- so the access is reached; `realindex in self.data` would
        # on a list test the *elements*, which a coordinate tuple never
        # matches, and every lookup would fall through to `None` with the
        # ill-typed access never reached.
        #
        # Checked rather than coerced.  A `np.asarray` here would accept a
        # caller that hands over a list and leave it as it is, which would
        # give the requirement two homes.
        if self.data is not None:
            if isinstance(self.data, dict):
                # TODO: proper dtype
                data = np.zeros(self.shape, dtype=np.float64)
                for pos, value in self.data.items():
                    data[pos] = value
                self.data = data
            if not isinstance(self.data, np.ndarray):
                raise GenerationError(
                    f'Tensor {self}: data must be an ndarray of shape '
                    f'{self.shape}, got {type(self.data).__name__}')
            if self.data.shape != self.shape:
                raise GenerationError(
                    f'Tensor {self}: data has shape {self.data.shape}, '
                    f'tensor is {self.shape}')

        #: A batch-constant array whose numbers the caller passes rather than
        #: their address (`Residence.ARGUMENT`).  A scalar with that residence
        #: is passed by value as every scalar is, so it is not one of these.
        self.passed_by_value = (self.residence is Residence.ARGUMENT
                                and self.addressing == Addressing.NONE)
        if self.residence is Residence.CODE and not self.has_values():
            # Nothing else can supply them: there is no parameter for the
            # operand and no address to read.
            raise GenerationError(
                f'Tensor {self} resides in the code but carries no data.')
        if (self.residence is Residence.ARGUMENT
                and self.addressing not in (Addressing.NONE,
                                            Addressing.SCALAR)):
            # A value is passed once per launch -- a scalar factor, or a
            # batch-constant array; what varies per batch element can only be
            # reached through an address.
            raise GenerationError(
                f'Tensor {self} is passed as an argument, which holds one datum '
                f'for every batch element, and it is addressed '
                f'{self.addressing}.')

        # check whether bbox was given correctly
        if any(dimshape < dimsize for dimshape, dimsize in zip(self.shape, self.bbox.sizes())):
            raise GenerationError(f'Tensor {self} is smaller than bounding box {self.bbox}')

        if any(dimshape < dimupper for dimshape, dimupper in zip(self.shape, self.bbox.upper())):
            raise GenerationError(f'Bounding box {self.bbox} is smaller than tensor {self}')

    def element_addressing(self):
        """The parameters of this tensor's addressing, defaults filled in
        (`basic_types.element_addressing`); None where the batch shares it or
        it is a scalar."""
        return element_addressing(self.addressing)

    @property
    def time_invariant(self) -> bool:
        """Whether the caller claims the data does not change over the time loop.

        What a prologue would read: anything that depends on such operands
        alone can be computed once, ahead of the loop, instead of in every
        step.
        """
        return self.attrs.get('temporal') == 'invariant'

    @property
    def padded(self) -> int:
        """The bytes each element of this tensor starts on a multiple of and
        has to itself up to the next one, 0 where nothing says so (`attrs`):
        what lies there behind its last number nobody reads, and a kernel may
        write over it.  Elements that lie one right behind the other start on
        no more than one of them is long."""
        padded = int(self.attrs.get('padded', 0))
        address = self.element_addressing() if padded else None
        if (address is not None and address.stride is None
                and not address.kind.by_pointer()):
            apart = int(self.storage_volume()) * self.datatype.size()
            padded = min(padded, apart & -apart)
        return padded

    def free_tail(self, starts: int) -> int:
        """The numbers behind an element's last that a kernel may write over
        (`padded`), where by its address an element starts on `starts` bytes
        (`Symbol.start_align_bytes`)."""
        room = min(self.padded, starts or 0)
        until = room // self.datatype.size() if room else 0
        return -int(self.storage_volume()) % until if until else 0

    def set_data_flow_direction(self, direction: DataFlowDirection):
        if self.direction is None or self.direction == direction:
            self.direction = direction
        else:
            self.direction = DataFlowDirection.SOURCESINK

    @property
    def storage_parts(self):
        return self._storage_parts

    @storage_parts.setter
    def storage_parts(self, value):
        # Checked at the assignment rather than at the address, because the
        # generator sets this and a nonsensical count does not fail there: it
        # sizes a buffer, and the kernel then reads the operand at a stride
        # nothing else disagrees with.
        if int(value) < 1:
            raise GenerationError(
                f'Tensor {self.alias}: storage_parts is the number of scalars '
                f'per element and must be at least 1, got {value}')
        self._storage_parts = int(value)

    @property
    def storage_order(self):
        return self._storage_order

    @storage_order.setter
    def storage_order(self, value):
        if value is None:
            self._storage_order = None
            return
        if not self.is_dense():
            # Two orders, and composing them is a decision rather than a
            # detail: the compressed order already says which cell a slot
            # holds, so a second map would either replace it or be applied to
            # it, and nothing here can tell which was meant.  Refused until a
            # caller needs it and says so.
            raise GenerationError(
                f'Tensor {self.alias}: a storage order and a sparsity pattern '
                f'both claim to say which cell a slot holds; only a dense '
                f'tensor may be given an order')
        cells = int(self.get_actual_volume())
        order = tuple(int(c) for c in value)
        bad = [c for c in order if c != -1 and not 0 <= c < cells]
        if bad:
            raise GenerationError(
                f'Tensor {self.alias}: storage order names cell(s) {bad[:4]} '
                f'outside the bounding box, which holds {cells}')
        seen = [c for c in order if c != -1]
        if len(set(seen)) != len(seen):
            raise GenerationError(
                f'Tensor {self.alias}: storage order holds a cell twice; a '
                f'slot may share an element with no other slot')
        if len(seen) != cells:
            # An order *may* discard, but only what is provably not there.
            # A dropped cell has no slot, so a read of it would address
            # another cell's -- which is why the dropped ones have to be the
            # ones nothing reads, and the only statement about that which
            # does not depend on the emitted code is the operand's own
            # numbers (`nonzero_pattern`).
            #
            # Without numbers there is nothing to prove and nothing may go:
            # `nonzero_pattern` falls back to the storage pattern there, so
            # every stored cell counts as present and the rule below refuses
            # exactly as it used to.
            # A merged run's stand-in stores nothing: its members are the
            # buffers, and each one answers for its own cells when it takes
            # the order (`multilinear._offer_order`).  Without numbers of its
            # own it could prove no cell zero.
            kept = set(seen)
            held = ([] if self.is_variant else
                    [c for c in range(cells)
                     if c not in kept and not self._box_cell_is_zero(c)])
            if held:
                raise GenerationError(
                    f'Tensor {self.alias}: storage order drops '
                    f'{len(held)} of {cells} cells that carry a value '
                    f'(first: {held[:4]}); an order may discard a cell only '
                    f'where the operand\'s own numbers say it is zero')
        self._storage_order = order

    @property
    def row_blocks(self):
        return self._row_blocks

    @row_blocks.setter
    def row_blocks(self, value):
        if value is None:
            self._row_blocks = None
            return
        rows, columns = (int(v) for v in value)
        box = [int(extent) for extent in self.get_actual_shape()]
        # Checked here rather than at the address: a block that does not
        # divide the box, or a column count other than the box's, addresses
        # past the buffer or leaves holes in it, and neither fails where it
        # is computed.
        if (len(box) != 2 or rows < 1 or box[0] % rows
                or columns != box[1]):
            raise GenerationError(
                f'Tensor {self.alias}: blocks of {rows} rows and {columns} '
                f'columns do not tile its box {box}')
        if not self.is_dense():
            raise GenerationError(
                f'Tensor {self.alias}: stored sparse, it has no rows to '
                f'store in blocks')
        if self._storage_order is not None:
            raise GenerationError(
                f'Tensor {self.alias}: a storage order and row blocks both '
                f'claim to say which cell a slot holds')
        self._row_blocks = (rows, columns)

    def _box_cell_is_zero(self, cell: int) -> bool:
        """Is the bounding box's `cell`-th slot, in F-order, a known zero?

        The unit `storage_order` and `storage_map` speak -- a position in
        the box, not a coordinate of the tensor -- so the box's lower corner
        is what separates the two.
        """
        box = tuple(self.get_actual_shape())
        lower = tuple(self.bbox.lower())
        idx, rest = [], int(cell)
        for extent in box:
            idx.append(rest % extent)
            rest //= extent
        return not self.nonzero_pattern.is_nz(
            tuple(i + lo for i, lo in zip(idx, lower)))

    def has_values(self):
        return self.data is not None

    def get_values(self):
        return self.data

    def value(self, index):
        realindex = tuple(index)
        if self.spp.is_nz(realindex):
            return self.data[realindex]
        else:
            return None

    def linear_index(self, index):
        realindex = tuple(index)
        return self.spp.linear_index(realindex)

    def memory(self):
        return self.spp.count_nz()

    def storage_elements(self):
        """Elements one batch element of this tensor stores.

        A dense tensor is stored over its bounding box -- address zero is the
        box's lower corner and the buffer spans upper minus lower.  A sparse
        one is stored compressed, in the order ``linear_index`` assigns, and
        nothing is reserved for the structural zeros.  A bounding box is the
        same under either reading, which is why it needs no case of its own.

        This is the count in *elements*, which is the unit ``linear_index``
        and ``storage_map`` speak: they say which value sits in which slot, a
        question preparing an operand does not change the answer to.
        """
        if self._storage_order is not None:
            # An order may be longer than the matrix: a fragment image is
            # tiled, and the slots a tile runs past the end into are stored
            # like any other.  So the order is the count, not the box.
            return len(self._storage_order)
        return self.get_actual_volume() if self.is_dense() else self.memory()

    def storage_volume(self):
        """Scalars one batch element of this tensor occupies in memory.

        The one place the storage convention is decided.  Deciding it twice
        invites deciding it differently: a batch stride taken from the
        bounding box while the staging loop copies ``count_nz`` cells would
        have the host write a masked tensor densely and the kernel read it
        compressed.

        Two factors answering two questions: which elements are stored, and
        how much room one takes.  Everything sizing or striding a buffer wants
        the product -- the batch stride in ``ptr_manip``, the allocation the
        harness makes, the bound an address is checked against -- and
        everything naming an element wants ``storage_elements``.
        """
        # `storage_parts` multiplies whichever of the two readings applies:
        # preparing an operand does not change which cells are stored, only
        # how many scalars each of them takes.
        return self.storage_elements() * self.storage_parts

    def storage_map(self):
        """Which cell of the bounding box each storage slot holds.

        ``None`` when the tensor is stored dense in F-order, because then the
        two orders are the same thing and a map would only be a way to
        disagree with itself.  Otherwise a tuple of length
        ``storage_elements``, indexed by slot and giving the F-order position
        within the bounding box -- for a storage order, a packing, a sparse
        pattern, and row blocks (`row_blocks`).

        Read off ``linear_index``, so everything that has to agree about the
        order -- the kernel, the test harness, the host oracle -- agrees by
        construction rather than by three parallel derivations.
        """
        if self._storage_order is not None:
            # Already in the unit this returns -- slot to F-order cell -- and
            # the setter has checked it is one.  The `-1` for a slot with no
            # source cell is this method's contract too: `storage_runs` and
            # the host packer both read it here.
            return self._storage_order
        if self._row_blocks is not None:
            # Slot `m + rows q + rows columns f` holds row `f rows + m` of
            # column `q`: the box's F-order cell `f rows + m + height q`.
            rows, columns = self._row_blocks
            height = int(self.get_actual_shape()[0])
            return tuple(slot // (rows * columns) * rows + slot % rows
                         + height * (slot // rows % columns)
                         for slot in range(height * columns))
        if self.is_dense():
            return None
        # `linear_index` speaks full-tensor coordinates; the dense view a
        # caller compares against spans the bounding box.  So the slot is
        # asked of the one and the cell reported in the other, and the box's
        # lower corner is what separates them.
        box = tuple(self.get_actual_shape())
        lower = tuple(self.bbox.lower())
        strides, acc = [], 1
        for extent in box:
            strides.append(acc)
            acc *= extent
        slots = [-1] * int(self.storage_elements())
        for idx in _f_order(tuple(self.get_real_shape())):
            if not self.spp.is_nz(idx):
                continue
            cell = tuple(i - lo for i, lo in zip(idx, lower))
            if any(c < 0 or c >= extent for c, extent in zip(cell, box)):
                raise ValueError(
                    f'{self.alias!r}: a non-zero at {idx} lies outside the '
                    f'bounding box that is supposed to contain them')
            slots[self.linear_index(idx)] = sum(c * s for c, s
                                                in zip(cell, strides))
        if any(slot < 0 for slot in slots):
            raise ValueError(
                f'{self.alias!r}: linear_index left storage slots unassigned; '
                f'the pattern and the index map disagree')
        return tuple(slots)

    def stored_otherwise(self):
        """In words, how the tensor is stored where it is not as the cells of
        its box, one number each, one after another in F-order; None where it
        is.

        That is where a store puts an element (`Symbol.build_address`); every
        other way to store a tensor is one of the reads.  Not `row_blocks`,
        an order the kernel writes, nor a pattern that holds every cell of
        the box in its place (`BoundingBoxSPP`).
        """
        if self.packing is not None:
            return 'packed'
        if self._storage_order is not None:
            return 'in an order of its own'
        if self.storage_parts != 1:
            return f'with {self.storage_parts} numbers an element'
        if (not self.is_dense()
                and self.storage_map()
                != tuple(range(int(self.get_actual_volume())))):
            return f'by {self.memory()} of its cells alone'
        return None

    def storage_values(self):
        """The numbers the tensor carries, slot by slot as it is stored.

        What a caller puts into its buffer, in the order the kernel addresses
        it: the bounding box in F-order where the tensor is stored dense, the
        order of `storage_map` where not.  A slot with no source cell reads
        zero, as `storage_map` says it does.

        Where an element is spread over several slots (`storage_parts`), the
        slots hold arithmetic on the cell's value rather than the value, and
        the arithmetic is the derived form's (`forms.stored`): two parts of an
        F32 operand are the TF32 halves a matrix instruction multiplies, three
        the BF16 terms an emulated product multiplies.  `None` without
        numbers, and for a decomposition nothing computes yet.
        """
        if not self.has_values():
            return None
        if self.storage_parts != 1 and not self._prepares_parts():
            return None
        box = tuple(int(extent) for extent in self.get_actual_shape())
        lower = tuple(int(bound) for bound in self.bbox.lower())
        smap = self.storage_map()
        cells = range(int(np.prod(box))) if smap is None else smap
        out = []
        for cell in cells:
            if cell < 0:
                out.append(0.0)
                continue
            local = np.unravel_index(int(cell), box, order='F')
            out.append(float(self.data[tuple(lo + c for lo, c
                                              in zip(lower, local))]))
        if self.storage_parts == 1:
            return tuple(out)
        # Planar puts each part's slots in one run, which is what the reader
        # wants where a lane holds several neighbouring slots; adjacent is
        # right where one lane reads one element.
        planar = int(self.storage_elements()) if self.storage_planar else 0
        if self.storage_surface is not None:
            # Planar a group at a time (`storage_surface`).
            planar = int(self.storage_surface[1])
        form = forms.stored(self.storage_parts)
        return tuple(float(v) for v in form.store(
            np.asarray(out, dtype=np.float32), planar=planar))

    def _prepares_parts(self):
        """Whether the decomposition this tensor is stored in can be produced.

        The TF32 pair and the three BF16 terms, both of an F32 operand
        (`forms.stored`): the count says which, since no target reads three
        TF32 halves or two BF16 terms.
        """
        return (forms.stored(self.storage_parts) is not None
                and self.datatype == Datatype.F32)

    def storage_runs(self):
        """The stored cells as `(slot, cell, length)` runs, or `None`.

        A run is a stretch that is contiguous in both the compressed order
        and the bounding box at once, so copying one is a block copy with two
        constant bases and no per-element index.  That is what lets a sparse
        tensor be expanded into a dense image without an index table: the run
        list is the table, and it is spent at code-generation time.

        Worth it only when there are few runs.  The corpus splits sharply --
        `rDivM(2)` at order 8 is 2866 non-zeros in 62 runs, while `kDivM(0)`
        is 1446 in 1446, one per element -- and the second kind is cheaper
        staged dense in the first place.
        """
        pack = self.storage_map()
        if pack is None:
            return None
        runs = []
        start = 0
        for slot in range(1, len(pack) + 1):
            if (slot < len(pack)
                    and pack[slot] == pack[slot - 1] + 1):
                continue
            runs.append((start, pack[start], slot - start))
            start = slot
        return tuple(runs)

    def densified(self):
        """The same tensor with nothing left out, or `None` if already dense.

        Its bounding box, shape and type are this one's; only the pattern
        differs.  Somewhere to expand into: a consumer reading the image asks
        `is_dense()` and gets the answer that is true of the image rather than
        the one that is true of where it came from.
        """
        if self.is_dense():
            return None
        twin = Tensor(shape=self.shape, addressing=self.addressing,
                      bbox=self.bbox, alias=self.alias, is_tmp=self.is_tmp,
                      spp=None, data=self.data, datatype=self.datatype,
                      alignment=self.alignment)
        twin.name = self.name
        twin.direction = self.direction
        # the image is expanded from this tensor's memory, so it is read under
        # this tensor's convention
        twin.storage_parts = self.storage_parts
        twin.storage_planar = self.storage_planar
        twin.storage_order = self.storage_order
        twin.simt_interleave = self.simt_interleave
        twin.slot_major = self.slot_major
        twin.storage_surface = self.storage_surface
        twin.packing = self.packing
        twin.packing_table = self.packing_table
        twin.packing_table_param = self.packing_table_param
        twin.row_blocks = self.row_blocks
        return twin

    def get_actual_shape(self):
        return self.bbox.sizes()

    def get_actual_volume(self):
        return reduce(lambda x,y:x*y, self.get_actual_shape(), 1)

    def get_real_shape(self):
        return self.shape

    def get_real_volume(self):
        return reduce(lambda x,y:x*y, self.get_real_shape(), 1)

    def get_offset_to_first_element(self):
        return str(self.table_head)

    def get_bbox(self):
        return self.bbox

    def is_similar(self, other):
        # `storage_parts` belongs in here and not merely alongside: two
        # tensors agreeing on shape, addressing and box still address memory
        # differently when one is stored prepared, and whatever treats them as
        # one operand would read the second at the first's stride.
        is_similar = self.shape == other.shape
        is_similar &= self.addressing == other.addressing
        is_similar &= self.bbox == other.bbox
        is_similar &= self.storage_parts == other.storage_parts
        is_similar &= self.storage_planar == other.storage_planar
        is_similar &= self.storage_order == other.storage_order
        is_similar &= self.storage_surface == other.storage_surface
        is_similar &= self.packing == other.packing
        is_similar &= self.row_blocks == getattr(other, 'row_blocks', None)
        return is_similar

    def is_same(self, other):
        return self.is_similar(other) # and self.alias == other.alias and self.is_tmp == other.is_tmp

    def gen_descr(self):
        # The suffix appears only where there is something to say.  This
        # string is read by the metainfo header and the reproduction tools,
        # and a field every operand carries identically is one they all have
        # to parse to learn nothing.
        parts = f' /{self.storage_parts}' if self.storage_parts != 1 else ''
        parts += ' planar' if self.storage_planar and self.storage_parts != 1 else ''
        parts += ' ordered' if self.storage_order is not None else ''
        parts += ' surface' if self.storage_surface is not None else ''
        parts += f' {self.packing.kind}-packed' if self.packing is not None else ''
        parts += (' blocks of {}x{}'.format(*self.row_blocks)
                  if self.row_blocks is not None else '')
        if self.selection is not None:
            by = ', '.join(str(number.tensor.name)
                           for number in self.selection.reads()[1:])
            parts += f' of {self.selection.family.name} by {by}'
        return f'{self.name} {"×".join(str(d) for d in self.shape)}({"×".join(str(d) for d in self.bbox.sizes())}) {self.bbox} {self.addressing}{parts}'

    @property
    def nonzero_pattern(self):
        """Which entries the arithmetic has to touch.

        Not the same question as ``spp``, which says which entries are
        *stored* and where.  A tensor carrying its own numbers answers this
        one better than its storage can: an operator stored dense over its
        bounding box is still mostly zero, and a product reading one of those
        zeros contributes nothing to any batch element.

        Derived and not described, so that it cannot disagree with the data
        -- and so that every frontend gets it, not just the one that happened
        to be taught to pass a pattern.  Without data there is nothing to
        derive and the storage pattern is the honest answer: an entry that is
        stored may hold anything.

        Read by the cost model, which counts what the operation needs rather
        than what the emitted code does.  Nothing addressing an operand may
        read it; ``NonzeroSPP`` refuses to be asked.
        """
        if self._nonzero_pattern is None:
            if self.data is None:
                self._nonzero_pattern = self.spp
            elif self.spp.count_nz() == self.get_real_volume():
                # everything is stored, so the numbers are the whole answer
                self._nonzero_pattern = NonzeroSPP(self.data != 0)
            else:
                stored = np.fromiter(
                    (self.spp.is_nz(idx) for idx in _c_order(self.shape)),
                    dtype=bool, count=int(self.get_real_volume()))
                mask = (self.data != 0) & stored.reshape(self.shape)
                self._nonzero_pattern = NonzeroSPP(mask)
        return self._nonzero_pattern

    def nonzero_density(self):
        """What share of the stored entries can be non-zero."""
        stored = self.spp.count_nz()
        return self.nonzero_pattern.count_nz() / stored if stored else 1.0

    def density(self):
        return self.spp.count_nz() / self.get_real_volume()

    def is_dense(self):
        return self.spp.count_nz() == self.get_real_volume()

    def of_the_batch(self):
        """Whether the memory a kernel reads the tensor from is the batch's:
        one tensor for all of its elements, or one of a family they share
        (`selection.Selection`), few either way and in a cache once the
        first elements have read them."""
        if self.selection is not None:
            return self.selection.family.of_the_batch()
        if self.is_variant and self.addressing.kind is Addressing.SELECTED:
            return all(m.of_the_batch() for m in self.variant_members)
        return self.addressing.kind is Addressing.NONE

    def __str__(self):
        return self.gen_descr()

    def __repr__(self):
        return self.gen_descr()

def _c_order(shape):
    """Every index of ``shape``, last axis fastest -- `ndarray`'s own order,
    so a run built from it reshapes back onto the data without a transpose."""
    if not shape:
        yield ()
        return
    for head in range(shape[0]):
        for rest in _c_order(shape[1:]):
            yield (head,) + rest

def _f_order(shape):
    """Every index of ``shape``, first axis fastest."""
    if not shape:
        yield ()
        return
    for rest in _f_order(shape[1:]):
        for i in range(shape[0]):
            yield (i,) + rest


class TensorWrapper:
    pass

class SubTensor(TensorWrapper):
    def __init__(self,
        tensor: Tensor,
        bbox: Union[BoundingBox, None] = None,
        offset: Union[list[int], None] = None,
        sliced: bool = False,
        selectors: Union[list, None] = None):
        self.tensor = tensor
        self.bbox = bbox
        if bbox is None:
            self.bbox = self.tensor.bbox
        self.offset = (list(map(index, offset)) if offset
                       else [0] * self.bbox.rank())
        # Whether this names a *slice* of the tensor rather than the tensor
        # itself.  The two look alike -- both carry a box narrower than the
        # tensor's -- but they mean opposite things when the box is written:
        # a narrow box on the tensor itself is an eqspp window, so everything
        # outside it is zero and a write has to say so; a slice owns only what
        # it names.  A nonzero offset gives it away, but a slice starting at
        # index 0 has none, so the frontend states it instead of leaving the
        # backend to guess.
        self.sliced = sliced or any(o != 0 for o in self.offset)
        #: For each axis the number that its index is offset by besides, a
        #: view of one integer of the element's own, or None where the box and
        #: the offset say all; None where that is every axis.  So stated by a
        #: caller; the generator reads the member it chooses
        #: (`selection.member`).
        self.selectors = (list(selectors) if selectors is not None
                          and any(s is not None for s in selectors) else None)
        if (self.selectors is not None
                and len(self.selectors) != self.bbox.rank()):
            raise GenerationError(
                f'{self.tensor}: {len(self.selectors)} numbers to choose by '
                f'for {self.bbox.rank()} axes')

    def storage_box(self) -> BoundingBox:
        """This view's box in the *tensor's* coordinates.

        A view states a box in its own index space plus the offset at which
        that space sits in the tensor.  Anything comparing two views of one
        tensor -- a union of reads, a coverage test -- has to do it in the
        tensor's coordinates, and doing the addition at each site is how two
        of them come to disagree about whether the offset is already included.
        """
        return BoundingBox(
            [l + o for l, o in zip(self.bbox.lower(), self.offset)],
            [u + o for u, o in zip(self.bbox.upper(), self.offset)])

    def owed_zeros(self) -> Union[BoundingBox, None]:
        """The box an assignment through this view defines beyond its own, or
        None where there is nothing beyond.

        The tensor's box, in the tensor's coordinates, for a view that is the
        tensor itself with a narrower window: the window has the values and
        the rest of the box is zero.  Nothing for a slice, which owns only
        what it names, for a view without axes, and where the window already
        covers the box.  An accumulation owes nothing either way; that is the
        caller's to say, since a view does not know how it is written.
        """
        if self.sliced or self.bbox is None or self.bbox.rank() == 0:
            return None
        promise = self.tensor.get_bbox()
        own = self.storage_box()
        if promise is None or promise.rank() != own.rank():
            return None
        if all(ol <= pl and pu <= ou for pl, pu, ol, ou in zip(
                promise.lower(), promise.upper(), own.lower(), own.upper())):
            return None
        return promise

    def __str__(self):
        return f'{self.tensor}({self.bbox})'

    def __repr__(self):
        return f'{self.tensor}({self.bbox})'

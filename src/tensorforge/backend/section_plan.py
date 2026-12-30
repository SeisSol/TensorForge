# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What one section's descriptor list says, before any of it is built.

Three questions are asked of a whole section rather than of one operation, and
all three have to be answered before the first instruction is emitted:

* how wide a staging has to be: every operation that stages a tensor stages
  as much of it as the section reads;
* whether a destination is assembled from several partial writes, which decides
  whether its store lands in a buffer laid out for all of them;
* whether a temporary is used anywhere no earlier write defined it, which is
  zero and has its buffer cleared by the first store (`zero_first`), or ahead
  of one that not every element runs (`zero_ahead`).

None of that is specific to contraction.  It is a function of the descriptor
list and of which tensors already have a symbol, so it lives here and is handed
to whoever builds.  Every descriptor kind states its own geometry through
`OperationDescription.reads`, `writes` and `effective_boxes`, so this module
does not know what kinds there are.

Two coordinate systems appear and they are not interchangeable.  A *declared*
box is what a descriptor states about an operand or a destination; an
*effective* box is what remains after the operation's own range narrowing --
for a contraction, the intersection of everything sharing a target index.
Coverage has to be judged on effective boxes, since a declared read of the
whole tensor from an operand that supports half of it reads half.  Which of the
two a descriptor reports is the descriptor's business; for everything but a
contraction they coincide.

Everything is in tensor storage coordinates: lower bound plus slicing offset.
"""

import itertools
from typing import Optional

from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.plan.descriptions import OperationDescription


#: How many conditions a use of a temporary may leave open before the plan
#: stops going through the ways they can fall (`SectionPlan._ways`).
MOST_CONDITIONS = 8


def _hull(a: Optional[BoundingBox], b: BoundingBox) -> BoundingBox:
    return b if a is None else a.unite(b)


class SectionPlan:
    """The read/write geometry of one section, keyed by tensor.

    Constructing it runs the initialization check, so a section that reads a
    temporary somewhere nothing writes fails here rather than several hundred
    lines of generated source later.
    """

    def __init__(self, descr_list, scopes):
        #: symbol name -> union of every operand access.
        #:
        #: Keyed by symbol name and not by tensor, unlike everything else here,
        #: because the consumer -- a builder resolving an operand -- holds a
        #: `SymbolView` and has no way back to the tensor.  The two keys are
        #: not equivalent: a temporary has no symbol until the operation that
        #: first writes it creates one, which is after this runs, so keying by
        #: tensor would give temporaries an entry they do not have today and
        #: change how wide their staging comes out.
        self._operand_union = {}
        #: The same unions keyed by id(tensor), for a merged run's stand-in: its
        #: symbol is made after this plan, so its name finds nothing, and it
        #: answers with its members' (`operand_union`).
        self._operand_tensor_union = {}
        #: id(tensor) -> union of what its writes cover.  A temporary written
        #: by one operation covering everything is stored into a buffer of
        #: its box; one written in slices is assembled in a buffer of this
        #: union, since each operation only ever holds its own slice.
        self._dest_union = {}
        #: id(tensor) -> union of every read, declared.
        self._read_union = {}
        #: id(tensor) -> every individual declared write box, not their union:
        #: writes to [0,2) and [8,10) union to [0,10), and a union-against-union
        #: test would wave through a read of [2,8) that nothing ever wrote.
        self._dest_boxes = {}
        #: id(tensor) -> whether each of those writes accumulates, in the same
        #: order: what tells an accumulation chain from pieces.
        self._write_adds = {}
        #: id(tensor) -> the operation that writes it last, and the tensors
        #: one of whose writes stands under a condition.
        self._last_write = {}
        self._guarded_writes = set()
        #: tensor -> effective read box, and id(tensor) -> effective write
        #: boxes.  These are what coverage is judged on.
        self._eff_reads = {}
        self._eff_writes = {}
        #: id(tensor) -> the effective boxes its writes have defined so far,
        #: in section order, each with the guard it stands under
        #: (`_guard_of`); and the temporaries an operation uses where no
        #: earlier write defined them -- see `zero_first` and `zero_ahead`.
        self._defined = {}
        self._zero_first = set()
        self._zero_ahead = set()
        #: id(tensor) -> how many operations read it, each once however
        #: many of its operands name it.
        self._readers = {}

        # Expanded rather than walked: a descriptor that stands for several
        # operations is asked for them, so a section's geometry is the same
        # whether the list states a repetition once or writes it out.  The
        # kinds that contain others stay their own business.
        for outer in descr_list:
            if not isinstance(outer, OperationDescription):
                continue
            for descr in outer.operations():
                self._add_reads(descr, scopes)
                tensor = self._add_writes(descr)
                self._add_effective(descr, tensor)
                self._track_definitions(descr, tensor)

        self._check_initialized()

    # -- construction ---------------------------------------------------- #

    def _add_reads(self, descr, scopes) -> None:
        # The guard's operands are read here too. They are not operands of the
        # operation and no builder resolves them as such, but the section has
        # to stage them all the same, and this is what decides that.
        counted = set()
        for op in itertools.chain(descr.reads(), descr.condition_reads()):
            tensor = getattr(op, 'tensor', None)
            if tensor is None:
                continue
            if id(tensor) not in counted:
                counted.add(id(tensor))
                self._readers[id(tensor)] = self._readers.get(id(tensor), 0) + 1
            box = op.storage_box()

            # Recorded before the symbol lookup: a temporary has no symbol
            # until the operation that first writes it creates one, so
            # guarding this on the lookup would leave every temporary with an
            # empty read union, and `written_in_slices` would then see nothing
            # to cover.
            self._read_union[id(tensor)] = _hull(
                self._read_union.get(id(tensor)), box)

            symbol = scopes.get_symbol(tensor)
            if symbol is None:
                continue
            self._operand_union[symbol.name] = _hull(
                self._operand_union.get(symbol.name), box)
            self._operand_tensor_union[id(tensor)] = _hull(
                self._operand_tensor_union.get(id(tensor)), box)

    def _add_writes(self, descr):
        dest = descr.writes()
        tensor = getattr(dest, 'tensor', None) if dest is not None else None
        if tensor is None:
            return None
        box = dest.storage_box()
        self._dest_union[id(tensor)] = _hull(self._dest_union.get(id(tensor)),
                                             box)
        self._dest_boxes.setdefault(id(tensor), []).append(box)
        self._write_adds.setdefault(id(tensor), []).append(
            (bool(getattr(descr, 'add', False)),
             bool(getattr(tensor, 'is_tmp', False))))
        self._last_write[id(tensor)] = descr
        if descr.condition:
            self._guarded_writes.add(id(tensor))
        return tensor

    def _add_effective(self, descr, tensor) -> None:
        eff = descr.effective_boxes()
        if eff is None:
            return
        eff_reads, eff_write = eff
        for t, box in eff_reads.items():
            self._eff_reads[t] = _hull(self._eff_reads.get(t), box)
        if tensor is not None:
            self._eff_writes.setdefault(id(tensor), []).append(eff_write)

    def _track_definitions(self, descr, tensor) -> None:
        """Note every use of a temporary that no earlier write defined.

        In section order, which the union of all writes cannot see: an
        accumulation onto cells an earlier assignment left out adds to
        whatever the buffer held, and it counts as a write all the same.
        yateto means zero there -- an assignment defines its whole
        destination, the window with values and the rest with zeros
        (`initializeWithZero`) -- and so does a read of cells no operation
        writes.  A temporary with such a use has its buffer cleared by the
        store that first writes it (`zero_first`).

        The first write defines what it writes, accumulating or not: there is
        no earlier value for it to add to.

        A write under a guard defines what it writes in the elements that
        take it, and leaves the others with what they had: `T[1:3,:] = A B`,
        `if (c) T = D E`, `Z = F T` reads zeros around the slice where `c`
        does not hold.  So a use is judged for every way the conditions its
        own guard leaves open can fall (`_ways`), against the writes that
        run then.  Where the first write is not among those of an element
        that needs the zeros, its store cannot put them there, and they go in
        ahead of it, under no guard (`zero_ahead`).

        A condition the kernel decides itself is a temporary as well, which
        the guard it is part of reads: one decided under another condition is
        false in the elements that did not decide it.
        """
        eff = descr.effective_boxes()
        if eff is None:
            return
        reads, write = eff
        under = self._guard_of(descr)
        for t, box in reads.items():
            if getattr(t, 'is_tmp', False):
                self._track_use(id(t), box, under)
        for literal in descr.condition or ():
            flag = literal.tensor
            if getattr(getattr(flag, 'tensor', None), 'is_tmp', False):
                self._track_use(id(flag.tensor), flag.storage_box(), under)
        if tensor is None or not getattr(tensor, 'is_tmp', False):
            return
        key = id(tensor)
        if key in self._defined and getattr(descr, 'add', False):
            self._track_use(key, write, under)
        self._defined.setdefault(key, []).append((write, under))

    def _track_use(self, key, box, under) -> None:
        """Whether a use of `box`, under the guard `under`, finds every cell
        defined in every element that takes it -- and what has to put zeros
        there where it does not."""
        defined = self._defined.get(key)
        if not defined:
            self._zero_first.add(key)
            return
        for ran in self._ways(defined, under):
            if ran and self._uncovered_by([one for one, _ in ran],
                                          box) is None:
                continue
            if ran and ran[0] is defined[0]:
                self._zero_first.add(key)
            else:
                self._zero_ahead.add(key)

    @staticmethod
    def _guard_of(descr) -> frozenset:
        """The guard of an operation as a set of its literals."""
        return frozenset(literal.key() for literal in descr.condition or ())

    @staticmethod
    def _ways(writes, under):
        """The writes that ran, for every way the conditions in the guards
        of `writes`, `(box, guard)` each, can fall in an element that takes
        `under`.  Where these are too many to go through, once those that run
        whichever way they fall: zeros nobody needs are the worst that comes
        of it."""
        held = {(tensor, version, bit): negated
                for tensor, version, negated, bit in under}
        left = sorted({(tensor, version, bit) for _, guard in writes
                       for tensor, version, _, bit in guard} - set(held))
        if len(left) > MOST_CONDITIONS:
            yield [one for one in writes if one[1] <= under]
            return
        for fall in itertools.product((False, True), repeat=len(left)):
            fell = {**held, **dict(zip(left, fall))}
            yield [one for one in writes
                   if all(fell[tensor, version, bit] == negated
                          for tensor, version, negated, bit in one[1])]

    # -- the initialization check ---------------------------------------- #

    def _uncovered(self, key, read):
        return self._uncovered_by(self._eff_writes.get(key, []), read)

    def _uncovered_by(self, boxes, read):
        """The first sub-box of `read` that none of `boxes` covers, or None.

        Coordinate compression: cut every dimension at all the box boundaries
        that fall inside `read`.  Each resulting cell then lies either wholly
        inside or wholly outside every write box, so "is this cell covered" is
        an exact test and the whole check is exact rather than conservative.
        """
        rank = read.rank()
        if rank == 0 or not boxes or any(b.rank() != rank for b in boxes):
            return None
        cuts = []
        for j in range(rank):
            lo, hi = read.lower()[j], read.upper()[j]
            if lo >= hi:
                return None                    # empty read, nothing to cover
            pts = {lo, hi}
            for b in boxes:
                for v in (b.lower()[j], b.upper()[j]):
                    if lo < v < hi:
                        pts.add(v)
            cuts.append(sorted(pts))
        for corner in itertools.product(*[range(len(c) - 1) for c in cuts]):
            lo = [cuts[j][corner[j]] for j in range(rank)]
            hi = [cuts[j][corner[j] + 1] for j in range(rank)]
            if any(all(b.lower()[j] <= lo[j] and hi[j] <= b.upper()[j]
                       for j in range(rank)) for b in boxes):
                continue
            return BoundingBox(lo, hi)
        return None

    def _check_initialized(self):
        """Refuse to read a temporary where nothing ever wrote.

        A temporary is created by the kernel, so anything read outside what the
        kernel writes is whatever the shared or global allocation happened to
        contain.  Global inputs and outputs are exempt: an input is legitimately
        never written, and an output may hold a value the caller put there.

        Cells some operation reads but none writes are zero, and the store that
        first writes the temporary clears its buffer for them (`zero_first`);
        that store owns the buffer, since nothing touched it before.  Where it
        stands under a guard and an element that does not take it reads such
        cells, a store ahead of it does (`zero_ahead`).  A temporary no
        operation writes at all has no such store, and is refused.  The buffer
        of a cleared temporary spans what is read as well as what is written,
        so the zeros have somewhere to be.
        """
        cleared = self._zero_first | self._zero_ahead
        for tensor, read in self._eff_reads.items():
            if not getattr(tensor, 'is_tmp', False):
                continue
            key = id(tensor)
            if key not in self._eff_writes:
                raise GenerationError(
                    f'{getattr(tensor, "alias", None) or tensor}: temporary is '
                    f'read over {read} but never written')
            gap = self._uncovered(key, read)
            if gap is not None and key not in cleared:
                raise GenerationError(
                    f'{getattr(tensor, "alias", None) or tensor}: temporary is '
                    f'read over {read} but {gap} is never written by any '
                    f'operation (writes: {self._eff_writes[key]}), and the '
                    f'section order did not see the read')
        for tensor, read in self._eff_reads.items():
            if id(tensor) in cleared:
                self._dest_union[id(tensor)] = _hull(
                    self._dest_union.get(id(tensor)),
                    self._read_union.get(id(tensor), read))

    # -- queries --------------------------------------------------------- #

    @staticmethod
    def _keys(tensor):
        """The tensors whose facts answer for `tensor`.

        A merged run's body is built against stand-ins, which are made after
        this plan and appear in no descriptor it saw: asked about one as
        itself, every query would answer as for a tensor nothing writes or
        reads, and the body would store whole what its members, written out,
        assemble from slices -- the poroelastic time derivative writes
        `dQ(k+1)` in two boxes, and the loop would lose one of them.  A
        stand-in answers as its members do, all of them: what holds for one
        iteration holds for the body that stands for every one.
        """
        members = getattr(tensor, 'variant_members', None)
        return [id(m) for m in members] if members else [id(tensor)]

    def operand_union(self, symbol_name, tensor=None) -> Optional[BoundingBox]:
        """Every access to this symbol as an operand, or None if it has none.

        A staging sized to this serves every consumer in the section: what one
        operation staged, the next stages alike, and the pseudo-IR reads it
        where the first one holds it (`pir.forward`).

        A stand-in answers with its members, as in every other query here:
        the body stages what any of its trips reads.
        """
        members = getattr(tensor, 'variant_members', None)
        if members:
            union = None
            for member in members:
                box = self._operand_tensor_union.get(id(member))
                if box is not None:
                    union = _hull(union, box)
            return union
        return self._operand_union.get(symbol_name)

    def readers(self, tensor) -> int:
        """How many operations of this section read `tensor` -- for a
        stand-in, the most that read any one of its members."""
        return max((self._readers.get(key, 0) for key in self._keys(tensor)),
                   default=0)

    def dest_union(self, tensor) -> Optional[BoundingBox]:
        """Everything this tensor's writes cover, declared."""
        union = None
        for key in self._keys(tensor):
            box = self._dest_union.get(key)
            if box is not None:
                union = _hull(union, box)
        return union

    def zero_first(self, tensor) -> bool:
        """Does the store that first writes this temporary clear its buffer?

        Where some operation reads cells, or accumulates onto cells, that no
        earlier write defined -- see `_track_definitions`.
        """
        return any(key in self._zero_first - self._zero_ahead
                   for key in self._keys(tensor))

    def zero_ahead(self, tensor) -> bool:
        """Does this temporary have to be zero before its first write?

        Where that write stands under a guard, and an element which does not
        take it uses cells that nothing it runs defines before
        (`_track_definitions`): a store under the guard cannot clear them.
        """
        return any(key in self._zero_ahead for key in self._keys(tensor))

    def written_in_slices(self, tensor) -> bool:
        """Does this tensor get assembled from several writes?

        A result one operation writes whole is stored into a buffer of its
        own box.  With several writers each operation holds only its own
        slice, and those go into a buffer laid out for all of them, each slice
        in its place (`dest_union`).

        Several writers are *not* by themselves such a case.  An accumulation
        chain -- `d = a1 b1` followed by `d += a2 b2` and so on, which is what
        a yateto flux or ADER derivative kernel looks like -- has every writer
        covering the same box, each reading what the previous one produced
        and storing the whole of it.  So the question is not how many writers
        there are but whether any of them writes less than the union.

        Ask it of what each writer *actually* writes, not of what its
        descriptor declares.  `_analyze` intersects the range down to what the
        operands support, so an accumulation onto the whole box from an operand
        that spans half of it writes half -- the elastic ADER kernels are full
        of `t += Q_face * c`, all declaring the whole tensor and each covering
        the rows its own face touches.  Judged on the declared boxes those look
        like one writer covering everything, and the register image each of
        them stores holds only its own rows; the read that follows then wants
        the union and finds part of it.
        """
        return any(self._assembled(key) for key in self._keys(tensor))

    def _accumulation_chain(self, key) -> bool:
        """Is this tensor an accumulation chain every term can add into?

        The first write assigns its whole declared box -- nothing narrowed it
        -- and every later one accumulates onto that same declared box, however
        few of its rows the term's operands reach.  Then the first term's
        register image holds everything, and each later term writes the whole
        image back: the product where it reaches, the image elsewhere
        (`MultilinearInstruction`'s `whole_prev`).  The ADER Taylor
        expansion, `I = dQ(0) c_0` then `I += dQ(k) c_k` over fewer rows each
        time, is the shape; judged as pieces, every term would store a slice.
        """
        declared = self._dest_boxes.get(key, [])
        eff = self._eff_writes.get(key, [])
        writes = self._write_adds.get(key, [])
        if (len(declared) < 2 or len(eff) != len(declared)
                or len(writes) != len(declared)):
            return False
        adds = [add for add, _ in writes]
        temporary = any(tmp for _, tmp in writes)

        def same(a, b):
            return (list(a.lower()) == list(b.lower())
                    and list(a.upper()) == list(b.upper()))

        first = declared[0]
        if not all(add and same(box, first)
                   for box, add in zip(declared[1:], adds[1:])):
            return False
        # The first image holds the whole box when the first term assigns all
        # of it -- or, for a tensor memory holds, when it accumulates too:
        # its bias is the destination staged from memory, which is the whole
        # box.  A temporary has nothing in memory to start from.
        if adds[0]:
            return not temporary
        return same(eff[0], first)

    def closes_assignment(self, tensor, descr) -> bool:
        """Is `descr` the last of the terms added onto an assignment of
        `tensor` as a whole, in the elements that take any of them?

        Then `tensor` holds behind it what these writes gave it and nothing
        else: past their box the zeros the assignment owes
        (`MultilinearBuilder._closes`)."""
        key = id(tensor)
        return (self._last_write.get(key) is descr
                and key not in self._guarded_writes
                and self._accumulation_chain(key)
                and not self._write_adds[key][0][0])

    def _assembled(self, key) -> bool:
        """`written_in_slices` for one tensor, by its id."""
        # Only a store into a buffer laid out for its writes clears it
        # (`MultilinearBuilder._make_store`).
        if key in self._zero_first or key in self._zero_ahead:
            return True
        boxes = (self._eff_writes.get(key) or self._dest_boxes.get(key, []))
        union = None
        for b in boxes:
            union = _hull(union, b)
        # Unless it is a chain every term adds into (`_accumulation_chain`).
        if union is not None and any(
                b.lower()[j] > union.lower()[j] or b.upper()[j] < union.upper()[j]
                for b in boxes for j in range(union.rank())) \
                and not self._accumulation_chain(key):
            return True
        # One writer is still not enough if it does not cover everything that
        # gets read back: `_analyze` intersects `_ns` down to what the operands
        # support, so a single store can easily be narrower than the declared
        # destination box.
        written = self._dest_union.get(key)
        read = self._read_union.get(key)
        if written is None or read is None:
            return False
        return any(read.lower()[j] < written.lower()[j]
                   or read.upper()[j] > written.upper()[j]
                   for j in range(written.rank()))

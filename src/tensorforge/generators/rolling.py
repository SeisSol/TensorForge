# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Stating a repeated run once, and putting it back.

The first of the bindings: a run's varying operands bound to a counter.  The
analysis under :mod:`tensorforge.analysis` says which slices repeat, what a
repetition costs and what holds between its chunks; this turns that into a
descriptor and back again.

`unroll(roll(x))` is the property the rest of the work is checked against.  A
rewrite that cannot be undone exactly is a rewrite whose meaning is only
approximately the original's, and the whole approach -- one body, several
bindings -- rests on binding being the inverse of generalizing.  Testing it on
the loop binder tests it for the binders that follow, since they differ only
in what the hole is bound *to*.

Four refusals.  Three are deliberate.  A run whose chunk contains a barrier is
not rolled: the descriptor list is split into sections at every barrier, so a
barrier inside a loop body is one the split cannot see, and hiding it would
turn a synchronization into a silent reordering.  A run that varies in nothing
is not rolled either -- it is the same computation done several times, which is
a question for whoever wrote it and not something to make tidier.  Nor is a run
any of whose operations runs under a guard (`OperationDescription.condition`):
the generalization keeps none -- the skeleton compares no guard
(`antiunify._attrs`, `_slots`) and `antiunify.rebuild` builds an operation
without one -- so the loop's body would run every guarded operation, and
`unroll(roll(x))` would not be `x`.  SeisSol's LSW friction kernel, rolled over
its time points, ran both halves of the ternary `legalize` hoists for its
forced rupture, `where(riseTime == 0, step, ramp)`, and kept the ramp written
last: where a forced rupture time equals a time point the ramp is 0 / 0, which
nvcc's clamp to [0, 1], a saturating add, takes to 0 -- no rupture there.

The fourth is of what the loop could not hold.  A run that varies in
temporaries reaches them through a few buffers they take in turn, and one that
would read a temporary the next has taken the buffer of stays written out
(`_rotatable`).
"""

import functools
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from tensorforge.analysis import rotation
from tensorforge.analysis.antiunify import (STORAGE_FIELDS, instantiate,
                                            substitute)
from tensorforge.analysis.dependence import (Carried, binding_period,
                                             carried, escapes, shifts)
from tensorforge.analysis.families import find_repeats
from tensorforge.backend.scopes import Scopes
from tensorforge.backend.section_plan import SectionPlan
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.generators.descriptions import (OperationDescription,
                                                 operand_name)


class ForDescr(OperationDescription):
    """A run of chunks stated once, with a table of what varies.

    Holds the generalization of the run rather than a body with placeholders in
    it: iteration `i` *is* the common body with `bindings[i]` in its holes, so
    there is one definition of what the loop means and `unroll` is its inverse
    rather than a second implementation of it.

    The facts that decide the lowering are carried alongside and not recomputed:
    `dependence` says whether the iterations may be reordered or overlapped,
    `periods` says whether a hole names its tensors again on a stride, and
    `escaping` says which of the outputs are read after the loop.  A rotation is
    legal only where a hole has a period *and* the buffers it skips do not
    escape; either fact alone chooses wrong.
    """

    def __init__(self, general, dependence, periods=(), escaping=(), shifts=()):
        #: The one body this emits and what each hole stands for, decided once.
        #:
        #: Cached rather than derived on demand, because the stand-ins are
        #: *identities*: the generator names operands in one phase and resolves
        #: them in another, and a decomposition rebuilt between the two would hand
        #: the second phase tensors the first has never seen.  One call, one set.
        self._decomposition = None
        self.general = general
        self.dependence = dependence
        self.periods = tuple(periods)
        self.escaping = tuple(escaping)
        # `(source, target, distance)`: what hole `source` names at iteration `k`
        # is what hole `target` names at `k + distance`.  A column that is another
        # column moved along does not have to be carried twice.
        self.shifts = tuple(shifts)

    @property
    def independent_holes(self):
        """The holes whose tables are not another hole's table at an offset."""
        derived = {target for _, target, _ in self.shifts}
        return tuple(h for h in range(self.arity) if h not in derived)

    @property
    def iterations(self) -> int:
        return len(self.general.bindings)

    @property
    def arity(self) -> int:
        return self.general.arity

    @property
    def sequential(self) -> bool:
        """Whether the order the iterations were written in is part of the meaning."""
        return self.dependence.ordered

    def body(self, iteration: int) -> List:
        return instantiate(self.general, iteration)

    def bodies(self) -> List[List]:
        return [self.body(i) for i in range(self.iterations)]

    def barrier(self):
        return any(d.barrier() for d in self.general.template)

    def operations(self) -> List:
        return [descr for body in self.bodies() for descr in body]

    def decompose(self, prefix: str = 'variant'):
        """`(body, variants)`, the same pair every time it is asked for."""
        if self._decomposition is None:
            self._decomposition = variant_body(self, prefix)
        return self._decomposition

    def variants(self) -> List:
        return list(self.decompose()[1])

    def stand_ins(self) -> List:
        """The names the emitted body uses where an operand varies.

        Not parameters and not temporaries: each one resolves, inside the loop, to
        whichever member the counter names.  Whoever builds the signature has to
        leave them out, and whoever builds the body has to bind them.
        """
        return [variant.stand_in for variant in self.decompose()[1]]

    def matrix_list(self) -> List:
        """Every operand of every iteration, first use first.

        In the order the operations state them, so that naming a rolled list and
        naming the same list written out reach the same names.  A kernel whose
        parameters change places because a repetition was stated once would be a
        different kernel for no reason anyone asked for.
        """
        seen = {}
        for stand_in in self.stand_ins():
            seen.setdefault(stand_in.tensor, stand_in)
        for descr in self.operations():
            for matrix in descr.matrix_list():
                seen.setdefault(matrix.tensor, matrix)
        return list(seen.values())

    def destinations(self) -> List:
        seen = []
        for body in self.bodies():
            for descr in body:
                dest = descr.writes()
                if dest is not None and not any(dest.tensor is s.tensor for s in seen):
                    seen.append(dest)
        return seen

    def reads(self) -> List:
        seen = []
        for body in self.bodies():
            for descr in body:
                for op in descr.reads():
                    if not any(op.tensor is s.tensor for s in seen):
                        seen.append(op)
        return seen

    def writes(self):
        """The destination, when every iteration has the same one.

        A loop that writes several tensors has no single answer, and `None` is the
        reading the base class already gives to a descriptor that cannot say.  Ask
        `destinations()` for the set.
        """
        dests = self.destinations()
        return dests[0] if len(dests) == 1 else None

    def __str__(self):
        order = 'in order' if self.sequential else 'any order'
        return (f'for {self.iterations} ({self.arity} varying, {order}): '
                f'{len(self.general.template)} op(s)')

    def summary(self) -> str:
        """The loop, its body over the stand-ins, and what each stand-in is at
        each iteration -- a macro-op as the kernel states it, where `__str__` only
        counts."""
        body, variants = self.decompose()
        order = 'in order' if self.sequential else 'any order'
        lines = [f'for {self.iterations} iterations ({order}):']
        for descr in body:
            text = descr.summary() if hasattr(descr, 'summary') else str(descr)
            lines.extend(f'  {line}' for line in text.splitlines())
        for variant in variants:
            members = ', '.join(operand_name(m) for m in variant.members)
            lines.append(f'  {operand_name(variant.stand_in)} ∈ {{{members}}}')
        return '\n'.join(lines)

    def to_dict(self, data=False, pack=False) -> dict:
        body, variants = self.decompose()
        return dict(kind='for',
                    iterations=int(self.iterations),
                    sequential=bool(self.sequential),
                    body=[d.to_dict(data, pack) if hasattr(d, 'to_dict')
                          else dict(kind=str(d)) for d in body],
                    holes=[dict(stand_in=operand_name(v.stand_in),
                                members=[operand_name(m) for m in v.members])
                           for v in variants])



def _chunks(descrs: Sequence[OperationDescription], start: int, period: int,
            count: int) -> List[List[OperationDescription]]:
    return [list(descrs[start + period * i:start + period * (i + 1)])
            for i in range(count)]


def _temporaries_of(run) -> List:
    """The distinct temporaries this run's holes bind, in the order named."""
    out = []
    for binding in run.general.bindings:
        for view in binding:
            tensor = getattr(view, 'tensor', view)
            if getattr(tensor, 'is_tmp', False) and not any(
                    tensor is t for t in out):
                out.append(tensor)
    return out


def rotation_families(groups: Sequence[Sequence]) -> List[List]:
    """Merge the per-hole tensor lists into the families that share buffers.

    A hole and the hole it feeds are one family: a derivative chain reads
    `dQane_1..4` through one hole and writes `dQane_2..5` through another,
    which is five tensors and not two sets of four.  They are recognised by
    overlapping, which is what being the same chain means here.

    Order within a family *is* the rotation -- the member's position decides
    its slot -- so it has to be the order the chain is written in, and
    appending each hole's new members is not that order.  A hole and the
    hole it feeds are the same list shifted: `dQane_1..4` read against
    `dQane_2..5` written line up at an offset of one, and `dQane_1` belongs
    at the *front* of the family rather than after `dQane_5`.  Appended
    there it would take the slot its own successor wants, and the single
    buffer the family could share would come out as two.

    So the groups are merged by that offset.  Where the overlap does not
    line up at one constant offset the two holes are not one chain, and the
    family is left as the first hole's -- `_same_shape` and the caller's
    shape check then decide, as they do for any family they cannot place.

    One rule in one place because two callers need it and need the same
    answer -- `_rotatable` to decide and `Generator._rotate_members` to act.
    Separately they could disagree, and the disagreement would be a run
    admitted here and refused there, which is a build that stops.
    """
    families: List[List] = []
    for group in groups:
        members = [t for t in group if t is not None]
        if not members:
            continue
        hit = next((f for f in families
                    if any(t is u for t in f for u in members)), None)
        if hit is None:
            families.append(list(members))
            continue
        shifts = {f_at - g_at
                  for g_at, t in enumerate(members)
                  for f_at, u in enumerate(hit) if t is u}
        if len(shifts) != 1:
            continue
        shift = shifts.pop()
        placed = {id(t): g_at + shift for g_at, t in enumerate(members)}
        placed.update({id(t): f_at for f_at, t in enumerate(hit)})
        merged = list(hit) + [t for t in members
                              if not any(t is u for u in hit)]
        merged.sort(key=lambda t: placed[id(t)])
        hit[:] = merged
    return families


def _same_shape(family: Sequence) -> bool:
    """Whether a family's members are stored alike.

    Not that their buffers are laid out alike: that goes by what is written
    of a temporary, which may be fewer rows than are stored (`_laid_out`)."""
    shapes = set()
    for tensor in family:
        try:
            shapes.add((tuple(int(x) for x in tensor.get_actual_shape()),
                        tuple(int(x) for x in tensor.get_bbox().lower()),
                        tuple(int(x) for x in tensor.get_bbox().upper())))
        except (AttributeError, TypeError):
            return False
    return len(shapes) == 1


def _laid_out(tensors: Sequence, first, plan: SectionPlan) -> BoundingBox:
    """The box a store lays its buffer out over that finds it without a layout
    (`MultilinearBuilder._make_store`): all the list writes of the temporary
    where several operations assemble it, and what the operation computes
    where one holds all of it.

    `tensors` is what the store writes: a temporary ahead of a run, and in a
    run's body the ones all of its trips do, which the plan answers for
    together (`SectionPlan._keys`).  `first` has the step that first writes a
    temporary, by its id."""
    if any(plan.written_in_slices(t) for t in tensors):
        return functools.reduce(BoundingBox.unite,
                                [plan.dest_union(t) for t in tensors])
    return first[id(tensors[0])].write.box


def _buffers_suffice(descrs, run, chunks, families, width) -> bool:
    """Whether the members of every family, taking `width` buffers in turn,
    are still there where the list reads them (`rotation.first_fault`).

    The distance of the run's dependence does not say it: that is the
    smallest at which two passes depend on each other, and what stands behind
    the run is no pass.  A recurrence over two steps reads the member before
    the last, and a sum behind the run every one of them.  More buffers would
    serve some of those runs, at the price of holding them all through the
    loop; they are left written out.

    And the buffers of a family have to be laid out over one box, as the store
    ahead of the run and the one in its body would each do from what it
    writes.  Where the body writes past what was filled ahead, its store lays
    the buffers out anew, and the read of the filled one misses its cells.
    Where it writes less, its store keeps the layout it finds
    (`OperationBuilder._buffer_box`) and the run would be right; it is left
    written out like the other.
    """
    played = (rotation.steps(descrs[:run.start])
              + [rotation.step(descr, trip) for trip, chunk in enumerate(chunks)
                 for descr in chunk]
              + rotation.steps(descrs[run.stop:]))
    try:
        plan = SectionPlan(descrs, Scopes())
    except GenerationError:
        # The list reads a temporary that nothing writes.  No build takes it,
        # rolled or not, and the build is what says so.
        return True
    first = {}
    for step in played:
        if step.write is not None:
            first.setdefault(id(step.write.tensor), step)
    places = {}
    for family in families:
        ahead = [t for t in family if first[id(t)].trip is None]
        inside = [t for t in family if first[id(t)].trip is not None]
        boxes = [_laid_out(tensors, first, plan)
                 for tensors in [*([t] for t in ahead), inside] if tensors]
        if any(box != boxes[0] for box in boxes):
            return False
        # As `Generator._rotate_members` hands the buffers out: what is
        # written ahead of the run has one from there, and keeps it.
        owners = {}
        for position, tensor in enumerate(family):
            owner = owners.setdefault(position % width, tensor)
            if any(tensor is t for t in ahead):
                owner = tensor
            places[id(tensor)] = rotation.Place.dense(id(owner), boxes[0])
    if any(id(tensor) not in places for tensor in _temporaries_of(run)):
        # Of a hole that lines up with no family (`rotation_families`): it
        # takes no turn, so it has a buffer of its own at most, which the
        # body would reach as if it were one of the family's.
        return False
    return rotation.first_fault(
        played, lambda use, _: places.get(id(use.tensor))) is None


def _rotatable(descrs, run, chunks) -> bool:
    """Whether the temporaries this run varies in can share a few buffers.

    A loop reaches its members through a table of their addresses, and an
    address is something a symbol has.  A kernel argument has one from the
    prologue; a temporary's buffer is handed out by whichever operation
    first asks for it, and a member the loop writes has nobody who has
    asked.  Giving each one a buffer is no answer either: SeisSol's
    anelastic derivative varies in temporaries worth 89 kB per
    multiplication, which the allocator aliases down to 8, and tabling them
    apart puts every one of them live at once.

    What makes it possible is the run *carrying* them.  Where the
    dependence is a flow at a finite distance and a value written on one pass
    is read no more than `distance` passes later (`_buffers_suffice`),
    `distance + 1` buffers serve the whole family and the members take them
    in turn (`Generator._rotate_members`).  Without a carry there is nothing
    to say how long a member has to last, and the run is left written out.

    Shapes have to agree, since a slot is one buffer.  They do wherever
    this arises -- a derivative chain names one shape `order` times -- and
    where they do not, the run is written out rather than two extents
    addressing one allocation.
    """
    temporaries = _temporaries_of(run)
    if not temporaries:
        return True
    dependence = carried(chunks)
    distance = getattr(dependence, 'distance', None)
    if not distance or distance < 1:
        return False
    if Carried.FLOW not in getattr(dependence, 'kinds', frozenset()):
        return False
    holes = [[getattr(v, 'tensor', v) for v in hole]
             for hole in zip(*run.general.bindings)]
    temporary_holes = [[t for t in hole if getattr(t, 'is_tmp', False)]
                       for hole in holes]
    names = set(getattr(dependence, 'tensors', ()) or ())
    families = rotation_families(temporary_holes)
    for family in families:
        if not _same_shape(family):
            return False
        # Carried, and not merely temporary.  A scratch that is written and
        # read inside one chunk is dead at its end: it wants the registers
        # every trip declares afresh (`Generator._emit_closed_loop`), and a
        # buffer per slot would take those away.  Only a family that crosses
        # an iteration boundary has anything to rotate -- the ends do not
        # have to be carried themselves, since the first is what the
        # prologue leaves and the last is what the epilogue reads.
        if not any(getattr(t, 'alias', None) in names for t in family):
            return False
    return _buffers_suffice(descrs, run, chunks, families, distance + 1)


def roll(descrs: Sequence[OperationDescription],
         min_count: int = 2,
         max_period: Optional[int] = None,
         max_arity: Optional[int] = None,
         allow_barriers: bool = False,
         keep_unrolled_under: Optional[float] = None,
         fit_within: Optional[float] = None,
         size: Optional[Callable[[Sequence[OperationDescription]], float]] = None,
         ) -> List[OperationDescription]:
    """Replace each repeated run of a descriptor list with a `ForDescr`.

    Runs that are not rolled are left where they are, so the result is the same
    list with some slices replaced and nothing reordered.

    Two different questions decide whether a run is rolled, and they are asked
    separately because they are not the same question.

    `keep_unrolled_under` asks whether *this* run is worth a loop at all.  A
    small body is better left alone: written out it keeps every operand at a
    compile-time address, while rolled it costs a counter, an indexed load per
    varying operand, and what its trips hand each other through memory.

    `fit_within` asks whether the *list* is too large, and is the one that
    answers to an instruction cache.  A cache holds the body that repeats, not
    one run of it, so every roll changes the same total and a threshold applied
    run by run answers a question nobody asked.  Runs are taken in order of
    what they save until the total fits, so a list that already fits keeps
    every operand where it was.

    Both are stated in whatever `size` answers in -- what a list of
    descriptors becomes.  The generator measures it: bytes of code from an
    unmerged build, split over the list by arithmetic (`Generator._auto_merge`)
    -- a line count from a regression over one SeisSol corpus would be twice
    too large at the other end of the scale.

    Left unset neither is weighed and every run is rolled.
    """
    if (keep_unrolled_under is not None or fit_within is not None) \
            and size is None:
        raise ValueError('a budget is weighed against a size, and none was '
                         'given')
    runs = find_repeats(descrs, min_count=min_count, max_period=max_period,
                        max_arity=max_arity)

    eligible = []
    for run in runs:
        chunks = _chunks(descrs, run.start, run.period, run.count)
        if not allow_barriers and any(d.barrier() for d in chunks[0]):
            continue
        if any(getattr(d, 'condition', None) for chunk in chunks
               for d in chunk):
            continue
        if run.arity == 0:
            continue
        if not _rotatable(descrs, run, chunks):
            continue
        flat = [d for chunk in chunks for d in chunk]
        written_out = size(flat) if size is not None else 0
        if keep_unrolled_under is not None and written_out < keep_unrolled_under:
            continue
        saving = written_out - size(chunks[0]) if size is not None else 0
        eligible.append((run, chunks, saving))

    if fit_within is not None:
        total = size([op for descr in descrs for op in descr.operations()])
        # Largest saving first, and only as many as the total needs.  Ties go
        # to the earlier run so that the same list always rolls the same way.
        taken = []
        for run, chunks, saving in sorted(
                eligible, key=lambda e: (-e[2], e[0].start)):
            if total <= fit_within:
                break
            taken.append((run, chunks, saving))
            total -= saving
        eligible = sorted(taken, key=lambda e: e[0].start)

    out: List[OperationDescription] = []
    cursor = 0
    for run, chunks, _ in eligible:

        out.extend(descrs[cursor:run.start])
        holes = list(zip(*run.general.bindings))
        loop = ForDescr(
            run.general,
            carried(chunks),
            periods=tuple(binding_period(h) for h in holes),
            escaping=escapes(descrs, run.start, run.stop),
            shifts=shifts(run.general.bindings))
        out.append(loop)
        cursor = run.stop

    out.extend(descrs[cursor:])
    return out


def unroll(descrs: Sequence[OperationDescription]
           ) -> List[OperationDescription]:
    """Expand every loop back into the operations it stands for.

    Exact rather than equivalent: the descriptors that come out are the ones
    that went in, rebuilt operand by operand from the same views.
    """
    out: List[OperationDescription] = []
    for descr in descrs:
        if isinstance(descr, ForDescr):
            for body in descr.bodies():
                out.extend(body)
        else:
            out.append(descr)
    return out


# ---------------------------------------------------------------------------
# What a builder needs from a loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One hole, as the thing a body names and the things it stands for.

    ``stand_in`` is a tensor with the members' shape, sparsity, addressing and
    type and a name of its own; ``members`` are the views the iterations
    actually bind, in order.

    The body is built against the stand-in and not against the first member.
    Building against a member would leave that member's name in the generated
    body, which is right for one iteration in four and wrong for the rest -- so
    it is given a name that belongs to no iteration, and what the name resolves
    to is the table's business.
    """

    stand_in: object
    members: Tuple[object, ...]

    @property
    def count(self) -> int:
        return len(self.members)


def _stand_in(view, name: str):
    """A tensor interchangeable with `view`'s, under a name of its own."""
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    source = view.tensor
    clone = Tensor(list(source.shape), source.addressing, source.bbox,
                   alias=name, is_tmp=source.is_tmp, spp=source.spp,
                   datatype=source.datatype,
                   alignment=getattr(source, 'alignment', 0))
    clone.direction = source.direction
    clone.is_variant = True
    # The body reads every member through the stand-in, so the stand-in has to
    # read what the members store: an operand held as two TF32 halves per
    # element read as one scalar is a wrong kernel, not a slow one, and so is
    # a stack of face traces, stored in blocks of rows, written as one matrix.
    # The members agree on it -- `operand_key` compares it -- so the first
    # speaks for all.  What a build stores a constant as on top of it is
    # decided for the stand-in and its members together
    # (`MultilinearInstruction.settle_storage`).
    for field in STORAGE_FIELDS:
        setattr(clone, field, getattr(source, field))
    # And a stack of elements as its members hold it (`stacking.factor`):
    # its last axis picks a pointer, where it would otherwise be an offset.
    if getattr(source, 'stack', 1) > 1:
      clone.stack = source.stack
    return SubTensor(clone, view.bbox, list(view.offset),
                     getattr(view, 'sliced', False))


def variant_body(loop, prefix: str = 'variant'
                 ) -> Tuple[List[OperationDescription], List[Variant]]:
    """The one body a loop emits, and what each of its holes stands for.

    The step between a rewritten descriptor list and a builder: the loop knows
    which operands vary and what they are per iteration, the builder needs one
    body to build and one name per hole to resolve through a table.  Splitting
    it here keeps the substitution -- which is `antiunify`'s -- out of the
    backend, and keeps the backend's question to where a name resolves.
    """
    variants = []
    for index, column in enumerate(zip(*loop.general.bindings)):
        stand_in = _stand_in(column[0], f'{prefix}{index}')
        # What the stand-in resolves to, iteration by iteration.  Not needed
        # to build the body -- that is the point of a stand-in -- but needed
        # by a decision about the members' storage that the body's reads have
        # to follow (`MultilinearInstruction._offer_simt_order`).
        stand_in.tensor.variant_members = tuple(view.tensor for view in column)
        variants.append(Variant(stand_in, tuple(column)))
    body = substitute(loop.general, [v.stand_in for v in variants])
    return body, variants

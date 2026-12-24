# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Whether temporaries that share a buffer still hold what is read of them.

In a list written out every temporary has a buffer of its own.  A merged run
that hands values from trip to trip has fewer: the temporaries it varies in
take a few buffers in turn (`Generator._rotate_members`), and its body
reaches them through pointers that name another one on every trip.  That
computes what the list says as long as

* a temporary stays in its buffer until its last reader is through, in the
  run and behind it;
* whatever reaches a buffer addresses it alike: the store ahead of the run
  that fills the first temporary's, the body through its pointers, and what
  reads the last temporary behind the run;
* a trip reads no cell of a temporary that the temporary's own writes left
  out.  Such a cell is zero in a buffer of its own
  (`SectionPlan.zero_first`); in a shared one it is what the temporary
  before it left there.

None of the three shows in a build that succeeds: a kernel that breaks one
runs and computes something else.  So the list is played through, operation by
operation and trip by trip, with the numbers of the writes in the place of
values: what the list says a cell holds, beside what lies at the cell's
address.  A read that finds another number there is a fault (`first_fault`).

Nothing here knows of distances, families or slots.  Where a temporary lies is
the caller's to say: `rolling._rotatable` asks about the buffers a run would
take, and the generator about the ones a section was built with
(`Generator._check_rotation`).
"""

from dataclasses import dataclass
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.generators.descriptions import OperationDescription


@dataclass(frozen=True)
class Place:
    """Where a temporary's cells lie: in `buffer`, `size` elements long, laid
    out over `box` with the box's lower corner at address 0 and the axes
    `strides` apart."""

    buffer: Hashable
    box: BoundingBox
    strides: Tuple[int, ...]
    size: int

    @classmethod
    def dense(cls, buffer: Hashable, box: BoundingBox) -> 'Place':
        """A buffer that holds `box` and nothing else."""
        strides = [1]
        for size in box.sizes():
            strides.append(strides[-1] * size)
        return cls(buffer, box, tuple(strides[:-1]), strides[-1])

    def addresses(self, box: BoundingBox) -> np.ndarray:
        """The address of every cell of `box`, inside the buffer or not."""
        at = np.zeros(1, dtype=np.int64)
        for lo, hi, first, stride in zip(box.lower(), box.upper(),
                                         self.box.lower(), self.strides):
            at = np.add.outer(at, (np.arange(lo, hi) - first) * stride)
        return at.ravel()


@dataclass(frozen=True)
class Use:
    """The cells `box` of the temporary `tensor`, reached as `name`: the
    stand-in in a merged run's body, the temporary itself elsewhere."""

    tensor: object
    name: object
    box: BoundingBox


@dataclass(frozen=True)
class Step:
    """One operation of the list, as far as its temporaries go.

    ``trip`` is the iteration of the merged run it belongs to, None outside
    of one.  ``defines`` is the box its write leaves defined, which is more
    than the cells it computes where an assignment promises zeros around them.
    ``keeps`` says that what was there stays part of the result: the operation
    accumulates, or it runs under a guard that may be false.
    """

    descr: OperationDescription
    trip: Optional[int]
    reads: Tuple[Use, ...]
    write: Optional[Use]
    defines: Optional[BoundingBox]
    keeps: bool

    def uses(self) -> Tuple[Use, ...]:
        return self.reads + (() if self.write is None else (self.write,))


#: What can be wrong with a cell an operation uses (`Fault.why`).
OTHER = 'hold another value'
UNDEFINED = 'were never written'
OUTSIDE = 'lie outside the buffer'


@dataclass(frozen=True)
class Fault:
    """`cells` of the `of` cells one operation uses of a temporary, which do
    not meet what the list has there."""

    step: Step
    tensor: object
    cells: int
    of: int
    why: str

    def __str__(self) -> str:
        descr = self.step.descr
        what = descr.summary() if hasattr(descr, 'summary') else str(descr)
        trip = '' if self.step.trip is None else f' on trip {self.step.trip}'
        name = getattr(self.tensor, 'alias', None) or self.tensor
        return (f'{self.cells} of {self.of} cells of {name} {self.why} at '
                f'`{what}`{trip}')


# ---------------------------------------------------------------------------
# What a list does to its temporaries
# ---------------------------------------------------------------------------


def _named(views) -> List:
    return [view for view in views
            if getattr(view, 'tensor', None) is not None]


def step(descr: OperationDescription, trip: Optional[int] = None,
         built: Optional[OperationDescription] = None) -> Step:
    """`descr` as a step, of `trip` where it belongs to a merged run; `built`
    is the operation built for it where that is another one, the run's body
    over its stand-ins.

    What it reads and computes are its effective boxes, as the section's plan
    takes them (`SectionPlan`): declared, an operand over more rows than the
    others support would be read where nothing reads it.
    """
    built = descr if built is None else built
    dest = descr.writes()
    effective = descr.effective_boxes()
    # By operand and not by temporary: a trip may name one temporary by two
    # operands of the body, each with a pointer of its own.  An operand of a
    # contraction that sums nothing is not read.
    reads = [Use(view.tensor, name.tensor,
                 view.storage_box() if effective is None
                 else effective[0][view.tensor])
             for view, name in zip(_named(descr.reads()),
                                   _named(built.reads()))
             if effective is None or view.tensor in effective[0]]
    reads += [Use(view.tensor, view.tensor, view.storage_box())
              for view in _named(descr.condition_reads())]

    add = bool(getattr(descr, 'add', False))
    write = defines = None
    if dest is not None and getattr(dest.tensor, 'is_tmp', False):
        write = Use(dest.tensor, built.writes().tensor,
                    dest.storage_box() if effective is None else effective[1])
        # An assignment defines what it promises: the whole of a tensor it
        # writes a window of, and of a slice the slice
        # (`MultilinearBuilder._promised_box`).
        defines = write.box if add else (dest.owed_zeros()
                                         or dest.storage_box())
    return Step(descr, trip,
                tuple(use for use in reads
                      if getattr(use.tensor, 'is_tmp', False)),
                write, defines, add or descr.guarded())


def steps(descrs: Sequence[OperationDescription]) -> List[Step]:
    """The steps of a list, a merged run's trips one after the other."""
    out: List[Step] = []
    for outer in descrs:
        if hasattr(outer, 'decompose'):
            body, _ = outer.decompose()
            out.extend(step(descr, trip, built)
                       for trip, chunk in enumerate(outer.bodies())
                       for descr, built in zip(chunk, body))
        else:
            out.extend(step(descr) for descr in outer.operations())
    return out


# ---------------------------------------------------------------------------
# Playing them through
# ---------------------------------------------------------------------------


def first_fault(played: Sequence[Step],
                place: Callable[[Use, Optional[int]], Optional[Place]]
                ) -> Optional[Fault]:
    """The first use in `played` that does not meet what the list has there,
    or None.

    `place(use, trip)` is where a use reaches its temporary, and None for a
    temporary that shares its buffer with no other: that one is not judged.

    Two rules are the generator's own.  Within an operation the reads come
    before the write.  And the first write of a temporary outside of a run
    defines the whole of it, accumulating or not: there is nothing to add to,
    and where a later operation uses a cell nothing defines, the plan has that
    store clear the buffer (`SectionPlan.zero_first`).  Inside a run a trip's
    write is a store like any other, and what it leaves out is what the buffer
    held.
    """
    # The cells of each temporary over everything the list uses of it, by
    # number, and the write each of them holds by the order of the list -- 0
    # for none.  One nothing writes has no cells here: it is the plan's to
    # refuse (`SectionPlan._check_initialized`).
    hulls: Dict[int, BoundingBox] = {}
    for one in played:
        for use in one.uses():
            hull = hulls.get(id(use.tensor), use.tensor.get_bbox())
            hulls[id(use.tensor)] = hull.unite(use.box)
        if one.write is not None:
            key = id(one.write.tensor)
            hulls[key] = hulls[key].unite(one.defines)
    cells = {id(one.write.tensor): Place.dense(None, hulls[id(one.write.tensor)])
             for one in played if one.write is not None}
    holds: Dict[int, np.ndarray] = {}
    # The write each address of a buffer holds, by the same numbers.
    memory: Dict[Hashable, np.ndarray] = {}
    fresh = 1

    def at(one: Step, use: Use) -> Optional[Place]:
        if id(use.tensor) not in cells:
            return None
        found = place(use, one.trip)
        if found is not None:
            memory.setdefault(found.buffer,
                              np.zeros(found.size, dtype=np.int64))
        return found

    def fault(one: Step, use: Use, bad: np.ndarray, why: str
              ) -> Optional[Fault]:
        return (Fault(one, use.tensor, int(np.count_nonzero(bad)), bad.size,
                      why) if bad.any() else None)

    def outside(one: Step, use: Use, there: Place) -> Optional[Fault]:
        address = there.addresses(use.box)
        return fault(one, use, (address < 0) | (address >= there.size),
                     OUTSIDE)

    def misses(one: Step, use: Use, there: Place) -> Optional[Fault]:
        """What is wrong with a read of `use`, if anything."""
        wrong = outside(one, use, there)
        if wrong is not None:
            return wrong
        numbers = cells[id(use.tensor)]
        want = holds.get(id(use.tensor), np.zeros(numbers.size, dtype=np.int64)
                         )[numbers.addresses(use.box)]
        found = memory[there.buffer][there.addresses(use.box)]
        return (fault(one, use, want == 0, UNDEFINED)
                or fault(one, use, found != want, OTHER))

    for one in played:
        for use in one.reads:
            there = at(one, use)
            wrong = None if there is None else misses(one, use, there)
            if wrong is not None:
                return wrong

        use = one.write
        there = None if use is None else at(one, use)
        if there is None:
            continue
        key = id(use.tensor)
        begins = one.trip is None and key not in holds
        wrong = (misses(one, use, there) if one.keeps and not begins
                 else outside(one, use, there))
        if wrong is not None:
            return wrong
        numbers = cells[key]
        value = np.arange(fresh, fresh + numbers.size)
        fresh += numbers.size
        defines = numbers.box if begins else one.defines
        held = holds.setdefault(key, np.zeros(numbers.size, dtype=np.int64))
        held[numbers.addresses(defines)] = value[numbers.addresses(defines)]
        # The zeros reach as far as the buffer is laid out, and no further.
        for box in (defines.intersect(there.box), use.box):
            memory[there.buffer][there.addresses(box)] = \
                value[numbers.addresses(box)]
    return None

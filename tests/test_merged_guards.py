# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A repeated run with a guarded operation in it is not merged.

`legalize` turns a ternary on one condition per element into two
operations, each under a guard (`OperationDescription.condition`): `dest =
yes` where the condition holds, `dest = no` where it does not.  The run
search does not see guards -- the skeleton compares no condition
(`antiunify._attrs`, `_slots`) -- and the generalization drops them
(`antiunify.rebuild`), so a merged run built every guarded operation of its
body unconditionally, one after the other: the half written last won.
SeisSol's LSW friction kernel, rolled over time points 1..4, so took the
forced rupture's ramp where `riseTime == 0` asks for the step; the two agree
but where a forced rupture time equals a time point, where the ramp is
0 / 0 -- the host clamped that NaN to 1 and the GPU's saturating add to 0,
and the GPU ruptured those points a time point late (GB200, Horizon 140893).
`rolling.roll` now refuses such a run, and `unroll(roll(x))` is `x` again.
"""

from __future__ import annotations

import contextlib
import io
import warnings

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.operation import Operation
from tensorforge.generators.descriptions import ElementwiseDescr
from tensorforge.generators.generator import Generator
from tensorforge.generators.legalize import legalize
from tensorforge.generators.rolling import ForDescr, roll, unroll

F32 = Datatype.F32
TRIPS = 4


def _view(alias):
    return SubTensor(Tensor([8], Addressing.STRIDED, BoundingBox([0], [8]),
                            alias=alias, datatype=F32))


def _condition(alias='q'):
    return SubTensor(Tensor([], Addressing.STRIDED, alias=alias,
                            datatype=Datatype.BOOL))


def _ternaries(trips=TRIPS, guarded=range(TRIPS)):
    """`Q_t = q ? Y_t : N_t` for every trip, legalized: the trips in
    `guarded` as the two guarded halves `legalize` makes of the ternary, the
    others as its first half alone, unguarded."""
    q = _condition()
    selects = []
    for t in range(trips):
        select = ElementwiseDescr(Operation.SELECT, _view(f'Q{t}'),
                                  [_view(f'Y{t}'), _view(f'N{t}'), q])
        select.condition = []
        selects.append(select)
    out = legalize(selects)
    assert len(out) == 2 * trips
    for t in range(trips):
        if t not in guarded:
            # the same skeleton as a guarded trip: the second half writes the
            # destination again, from another operand
            out[2 * t].condition = out[2 * t + 1].condition = None
    return out


def _guards(descrs):
    return [tuple(g.key() for g in (d.condition or ())) for d in descrs]


def test_every_trip_of_the_run_is_guarded():
    descrs = _ternaries()
    assert len(descrs) == 2 * TRIPS
    assert all(d.guarded() for d in descrs)


def test_the_same_run_unguarded_is_rolled():
    """The run is one: without its guards it merges."""
    rolled = roll(_ternaries(guarded=()), min_count=2)
    assert any(isinstance(d, ForDescr) for d in rolled)


def test_a_run_with_a_guarded_operation_is_not_rolled():
    rolled = roll(_ternaries(), min_count=2)
    assert not any(isinstance(d, ForDescr) for d in rolled)


def test_a_guard_on_a_later_trip_alone_keeps_the_run_written_out():
    """The skeleton of a trip does not say whether its operations run under
    a guard, so every trip is asked, not the first."""
    rolled = roll(_ternaries(guarded=(2,)), min_count=2)
    assert not any(isinstance(d, ForDescr) for d in rolled)


def test_unrolled_every_guard_is_where_it_was():
    descrs = _ternaries()
    assert _guards(unroll(roll(descrs, min_count=2))) == _guards(descrs)


def test_merge_variants_builds_a_guarded_run_written_out():
    """Asked to merge, the generator finds no run to merge, and every half
    keeps its guard: a region each."""
    from tensorforge.backend.instructions.control.conditional import \
        GuardedRegion
    gen = Generator(_ternaries(), Context(
        arch='sm_86', backend='cuda', fp_type=F32,
        options=Options(merge_variants=True, merge_min_count=2)))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    assert not any(isinstance(d, ForDescr) for d in gen.descr_list)
    ir = [i for section in gen._sections for i in section.ir]
    assert not any(type(i).__name__ == 'VariantLoop' for i in ir)
    assert sum(isinstance(i, GuardedRegion) for i in ir) == 2 * TRIPS

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A guard travels with the operation it guards.

yateto states, per operation, a conjunction of literals over rank-0 condition
tensors that decides whether the operation runs.  That guard is a field on the
descriptor rather than a descriptor wrapping another one, because everything
that walks a section -- `SectionPlan`, the builders, temporaries -- asks each
descriptor for its geometry through `reads`, `writes` and `effective_boxes`
and deliberately does not know what kinds of descriptor there are.  A wrapper
would have to be unwrapped by each of those walks, and a walk that forgot
would read a guarded write as an unconditional one.

A guard lowers to a `GuardedRegion`: the operations under one conjunction
become one region, the condition is read once where it opens, and `verify`
recurses through the region as it does through a loop's body.  Asserted here
is that the guard reaches the descriptor, that the section sees the tensors
it reads, that neighbors under one guard share a region, and that a region
is only mult-uniform -- a block-wide barrier inside one deadlocks.
"""

from __future__ import annotations

import re

import pytest

from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.exceptions import InternalError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.plan.descriptions import (ElementwiseDescr,
                                           GuardLiteral,
                                           OperationDescription)
from tensorforge.common.operation import Operation
from tensorforge.generators.generator import Generator
from tensorforge.generators.lanes import LaneConfig

DTYPE = Datatype.F32


def _mat(alias):
    return SubTensor(Tensor([16, 16], Addressing.STRIDED,
                            BoundingBox([0, 0], [16, 16]),
                            alias=alias, datatype=DTYPE))


def _flag(alias):
    return SubTensor(Tensor([1], Addressing.STRIDED, BoundingBox([0], [1]),
                            alias=alias, datatype=Datatype.BOOL))


def _sqrt(dest="A", src="B"):
    return ElementwiseDescr(Operation.SQRT, _mat(dest), [_mat(src)])


def _generate(descrs, lanes=None):
    ctx = Context(arch="sm_86", backend="cuda", fp_type=DTYPE)
    gen = Generator(descrs, ctx, attrs={}, lanes=lanes)
    gen.generate()
    return gen


# ----------------------------------------------------------------------
# The field
# ----------------------------------------------------------------------

def test_an_operation_without_a_guard_always_runs():
    descr = _sqrt()
    assert descr.condition is None
    assert not descr.guarded()
    assert descr.condition_reads() == []


def test_an_empty_conjunction_is_also_always():
    """yateto sends `[]` for a guard it has already decided is true.

    Not the same as `None`, which is how it says the statement is dead, but
    the two agree on whether the operation runs.
    """
    descr = _sqrt()
    descr.condition = []
    assert not descr.guarded()


def test_a_guard_is_read_by_the_operation_it_guards():
    flag = _flag("c")
    descr = _sqrt()
    descr.condition = [GuardLiteral(flag, version=0, negated=False)]
    assert descr.guarded()
    assert descr.condition_reads() == [flag]
    # and it is not one of the operands: a builder resolves those, and the
    # guard is read to decide whether to run, not to compute with
    assert flag not in descr.reads()


def test_two_versions_of_one_tensor_are_two_values():
    """Without the version a guard could be simplified against a value it
    never had: yateto may write a condition tensor and write it again."""
    flag = _flag("c")
    first = GuardLiteral(flag, version=0, negated=False)
    second = GuardLiteral(flag, version=1, negated=False)
    negated = GuardLiteral(flag, version=0, negated=True)
    assert first.key() != second.key()
    assert first.key() != negated.key()
    assert first.key() == GuardLiteral(flag, version=0, negated=False).key()


# ----------------------------------------------------------------------
# What the generator does with one
# ----------------------------------------------------------------------

def _regions(gen):
    from tensorforge.backend.instructions.control.conditional import \
        GuardedRegion
    return [instr
            for section in gen._sections
            for instr in section.ir
            if isinstance(instr, GuardedRegion)]


def test_a_guarded_operation_becomes_a_region():
    descr = _sqrt()
    descr.condition = [GuardLiteral(_flag("c"))]
    regions, = _regions(_generate([descr]))
    assert len(regions.region()) > 0


def test_neighbors_under_one_guard_share_a_region():
    """The condition is read once, not once per operation."""
    flag = _flag("c")
    first, second = _sqrt(dest="A"), _sqrt(dest="C")
    first.condition = [GuardLiteral(flag)]
    second.condition = [GuardLiteral(flag)]
    assert len(_regions(_generate([first, second]))) == 1


def test_a_different_guard_is_a_different_region():
    first, second = _sqrt(dest="A"), _sqrt(dest="C")
    first.condition = [GuardLiteral(_flag("c"))]
    second.condition = [GuardLiteral(_flag("d"))]
    assert len(_regions(_generate([first, second]))) == 2


def _reads_ahead(gen):
    from tensorforge.backend.instructions.control.conditional import \
        ReadConditions
    return [instr
            for section in gen._sections
            for instr in section.ir
            if isinstance(instr, ReadConditions)]


def test_the_conditions_of_a_trip_are_read_together_ahead_of_it():
    """A guard that read its own would wait for memory behind what the guard
    ahead of it let run."""
    first, second = _sqrt(dest="A"), _sqrt(dest="C")
    first.condition = [GuardLiteral(_flag("c"))]
    second.condition = [GuardLiteral(_flag("d"), negated=True)]
    gen = _generate([_sqrt(dest="D"), first, second])
    head, = _reads_ahead(gen)
    assert [symbol.obj.alias for symbol in head.uses()] == ['c', 'd']
    section, = gen._sections
    regions = _regions(gen)
    assert all(region._ahead is head for region in regions)
    assert section.ir.index(head) < section.ir.index(regions[0])
    assert not _reads_ahead(_generate([_sqrt()]))


def test_a_fence_holds_the_reads_of_the_conditions_where_they_stand():
    """ptxas moves a read down to what takes it first, but not across a
    fence: one of the multiplication's own eight lanes, since another that
    shares their warp may have left the loop."""
    ops = Operations(flags='p q')
    ops.scaled('A', 'B', when='p')
    ops.scaled('C', 'B', when='!q')
    text = ops.build('sm_90', multi_element='off').get_kernel()
    head, trip, *_ = text.split(
        '__syncwarp(0x000000ffu << (threadIdx.y % 4 * 8));')
    reads = re.compile(r'bool \w+ = \w+\[0\];')
    assert len(reads.findall(head)) == 2 and not reads.findall(trip)
    assert trip.count('if (') == 2


def test_a_condition_the_kernel_computes_is_read_by_its_guard():
    """The number at the head of the trip is the one before it."""
    ops = Operations(flags='p q', shapes={'x': (), 'y': ()})
    ops.decide('q', 'x', 'y')
    ops.scaled('A', 'B', when='p')
    ops.scaled('C', 'B', when='q')
    built = ops.build('sm_90', multi_element='off')
    head, = _reads_ahead(built)
    assert [symbol.obj.alias for symbol in head.uses()] == ['p']
    races = []
    assert not ops.wrong('sm_90', races, multi_element='off')
    assert not races


def test_an_unguarded_neighbor_stays_out_of_the_region():
    guarded, plain = _sqrt(dest="A"), _sqrt(dest="C")
    guarded.condition = [GuardLiteral(_flag("c"))]
    regions = _regions(_generate([guarded, plain]))
    assert len(regions) == 1
    assert len(regions[0].region()) > 0


def test_a_region_is_only_mult_uniform():
    """The condition is addressed per batch element, so two elements in one
    block may decide differently.  A block-wide barrier inside the region is
    then reached by some threads and not others, which deadlocks -- `verify`
    tightens its limit through `uniform_scope` on the way in."""
    from tensorforge.backend.pir.core import Uniformity

    descr = _sqrt()
    descr.condition = [GuardLiteral(_flag("c"))]
    region, = _regions(_generate([descr]))
    assert region.uniform_scope() is Uniformity.MULT


def test_the_section_sees_the_tensors_a_guard_reads():
    """The guard's operands are not operands of the operation, but the
    section still has to stage them, so the plan has to count them."""
    from tensorforge.backend.section_plan import SectionPlan

    flag = _flag("c")
    descr = _sqrt()
    descr.condition = [GuardLiteral(flag)]

    class _NoSymbols:
        def get_symbol(self, tensor):
            return None

    plan = SectionPlan([descr], _NoSymbols())
    assert id(flag.tensor) in plan._read_union


# ----------------------------------------------------------------------
# An operation nothing builds
# ----------------------------------------------------------------------

def test_a_descriptor_nobody_builds_stops_the_generator():
    """Falling out of the dispatch and being dropped would turn a missing
    builder into a wrong kernel rather than an error.  The lanes are given,
    as `lanes.asked` would refuse the descriptor first."""

    class Unknown(OperationDescription):
        def matrix_list(self):
            return [_mat("A")]

        def __str__(self):
            return "an operation nothing builds"

    with pytest.raises(InternalError, match="no registered builder"):
        _generate([Unknown()], lanes=LaneConfig(32, 32, 1))


def test_a_descriptor_without_a_lane_geometry_stops_the_generator():
    class Unknown(OperationDescription):
        def matrix_list(self):
            return [_mat("A")]

    with pytest.raises(InternalError, match="asks for no lane geometry"):
        _generate([Unknown()])


# ----------------------------------------------------------------------
# The kernel description is data
# ----------------------------------------------------------------------

def _tensor(name, shape):
    # `residence` is part of interface 7, which every yateto that sends it
    # states; a description without it is refused before a guard is read
    return dict(name=name, addressing="n&+o&", residence="memory",
                datatype="f64",
                storage=dict(shape=list(shape), type="bbox",
                             start=[0] * len(shape), sizes=list(shape)),
                values=None, alignment=64,
                flags=dict(temporary=False, constant=False))


def _ref(name, indices, shape):
    return dict(name=name, indices=list(indices),
                bbox=[[0] * len(shape), list(shape)],
                offset=[0] * len(shape), sliced=False)


def _matmul_description():
    """``C_ij = A_ik B_kj``, spelled the way yateto sends it."""
    return dict(
        version=6,
        tensors=[_tensor(n, [8, 8]) for n in ("A", "B", "C")] + [
            dict(name="_scalar0", addressing="", residence="argument",
                 datatype="f64",
                 storage=dict(shape=[], type="full"), alignment=0,
                 values=dict(kind="entries", data=[[[], 1.0]]),
                 flags=dict(temporary=False, constant=True))],
        operations=[dict(
            type="multilinear",
            result=_ref("C", "ij", [8, 8]),
            args=[_ref("A", "ik", [8, 8]), _ref("B", "kj", [8, 8])],
            condition=[],
            permute=[[0, 1], [0, 1]],
            target=[[0, -1], [-1, 1]],
            linear=dict(alpha=dict(name="_scalar0", indices=[], bbox=None,
                                   offset=None, sliced=False),
                        add=False))])


def test_a_kernel_description_survives_being_written_out_and_read_back():
    """Nothing in it needs Python to be understood.

    The host-side tooling records these and works off the recording rather
    than running yateto again, so a field only Python can carry is a field
    that tooling cannot.
    """
    import json

    from tensorforge.frontend.yateto import DescriptionReader, YatetoFrontend

    description = _matmul_description()
    description["version"] = YatetoFrontend.INTERFACE_VERSION
    # Version 8 states a binding for every tensor: the defaults for the
    # ones that reach an element, none for the scalar.  Version 9 states
    # whether an element may leave it out, version 10 the kernel's options.
    description["options"] = {}
    for tensor in description["tensors"]:
        tensor["binding"] = (dict(stride=None, offset=0, slots=1, slot=0)
                             if tensor["addressing"] else None)
        tensor["flags"] = {**tensor["flags"], "optional": False}
    replayed = json.loads(json.dumps(description))
    assert replayed == description

    descrs, cache = DescriptionReader(_ARCH, {}).read(replayed)
    assert len(descrs) == 1
    assert {name for name in cache} == {"A", "B", "C", "_scalar0"}


@pytest.mark.parametrize("offset", [-7, +1])
def test_a_description_from_another_interface_version_is_refused(offset):
    """One older than the oldest this reads, or newer than the newest: the
    reader speaks 7 to 13 (`YatetoFrontend.READABLE_VERSIONS`)."""
    from tensorforge.frontend.yateto import DescriptionReader, YatetoFrontend

    description = _matmul_description()
    description["version"] = YatetoFrontend.INTERFACE_VERSION + offset
    assert description["version"] not in YatetoFrontend.READABLE_VERSIONS
    with pytest.raises(NotImplementedError, match="interface version"):
        DescriptionReader(_ARCH, {}).read(description)


class _Arch:
    name = "sm_86"
    backend = "cuda"
    typename = "double"
    alignment = 64

    def alignedLower(self, index):
        return index

    def alignedUpper(self, index):
        return index


_ARCH = _Arch()

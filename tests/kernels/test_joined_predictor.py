# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's time predictor with all that a cell hands over its faces, in one
kernel: the traces of the derivatives, their sums over the substeps of a
neighbor, a copy of the trace of the integral and one added to a buffer, the
displacements, and the numbers a fault takes, for each of four faces.  A cell
has a number of which each bit asks for one of them, for the integral, and for
one of its traces.

Fifty results of operators that the degrees of freedom and the derivatives go
through: what the slot form computes one behind the other, each for the
elements of a warp that want it (`test_slot_conditions`, `test_slot_turned`,
`test_slot_tails`), and what differs in the face alone once for all of them
(`test_slot_alike`).

Checked: that the slot form takes the kernels, in which order, and what it has
a loop over the faces for; and every output against NumPy, of cells that ask
for one thing or another, in the slot form and per element."""

from __future__ import annotations

import copy
import json
import lzma
from pathlib import Path

import pytest

import test_slot_carry as carry
from harness.subject import Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

FIXTURE = (Path(__file__).resolve().parent.parent / 'fixtures' / 'seissol'
           / 'joinedpredictor.json.xz')
KERNELS = ('acoustic-o3-s', 'elastic-o3-s', 'elastic-o4-s')

FORMS = {'slots by lines': {**carry.SLOTS, 'slot_lines': 'on'},
         'slots': {**carry.SLOTS, 'slot_lines': 'off'},
         'element': {'multi_element': 'off'}}


@pytest.fixture(scope='module')
def descriptions():
    with lzma.open(FIXTURE, 'rt') as f:
        return json.load(f)['descriptions']


def _subject(descriptions, kernel, batch):
    return Subject(copy.deepcopy(descriptions[
        f'gpu_predictorOutputs/{kernel}']), Datatype.F32, batch)


@pytest.fixture(scope='module')
def order_4(descriptions):
    """The plan, with phases of its own for each face and without."""
    out = {}
    for once in (False, True):
        built = _subject(descriptions, 'elastic-o4-s', 1).build(
            'sm_90a', 'cuda', **FORMS['slots'], slot_alike=once).built
        assert built._element_group is not None, built._group_refusal
        assert eg.plan_form(built._element_group) == 'slots'
        out[once] = built._element_group
    return out


def test_the_order_that_what_a_face_gets_is_computed_in(order_4):
    """A trace of the integral lies in registers to the displacements of its
    face, which come behind all four in the caller's list; what one bit asks
    for stands together; and the state is added to when all have read it."""
    phases = order_4[False].section.phases()
    place = {step.dest.alias: n for n, phase in enumerate(phases)
             for step in (*phase.main, *phase.scales)}
    for face in range(4):
        assert (place[f'faceDisplacements({face})']
                == place[f'faceTraces({face})'] + 1)
        for kind in ('faceBufferSubsteps', 'faceBufferDerivatives'):
            mine = sorted(place[f'{kind}({face},{n})'] for n in range(4))
            assert mine == list(range(mine[0], mine[0] + 4)), kind
    assert place['Q'] == len(phases) - 1


def test_what_the_faces_get_is_there_once(order_4):
    """A loop over the faces for each of the six things one gets by a bit of
    its own, and one for the traces, whose bits come behind all of those."""
    section = order_4[True].section
    assert sorted([flag.bit for flag, in family.whens]
                  for family in section.alike) == [
        *([kind + 6 * face for face in range(4)] for kind in range(6)),
        [25, 26, 27, 28]]
    assert len(section.phases()) < 0.4 * len(order_4[False].section.phases())


@pytest.mark.parametrize('once', [False, True])
def test_a_register_file_for_as_many_warps_as_by_hand(order_4, once):
    """128 registers a lane, half of the most a kernel may have: what is held
    from one pass to the next, by the plan's count."""
    lanes = order_4[once].lanes
    assert max(lanes.registers, *(
        plan.registers for plan in lanes.phases if plan)) < 100


@pytest.mark.oracle
@pytest.mark.parametrize('kernel,form', [
    *((kernel, form) for kernel in KERNELS[:2] for form in sorted(FORMS)),
    (KERNELS[2], 'slots by lines')])
def test_every_output(kernel, form, descriptions):
    subject = _subject(descriptions, kernel, 9)
    verdict = subject.on_host(subject.build('sm_90a', 'cuda', **FORMS[form]),
                              padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.gpu
@pytest.mark.parametrize('form', sorted(FORMS))
@pytest.mark.parametrize('kernel', KERNELS)
def test_every_output_on_a_device(kernel, form, descriptions, target,
                                  cache_root, tensorforge_include):
    subject = _subject(descriptions, kernel, 67)
    verdict = subject.on_device(
        subject.build(target.arch, target.backend, **FORMS[form]), target,
        cache_root, tensorforge_include, padding_kept=True)
    assert verdict.right, verdict

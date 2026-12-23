# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's plasticity in one kernel computes what its description says.

`gpu_plasticity`, as SeisSol's nodal branch has it: a bound of a cell's stress,
from its modes, says whether the cell may yield at all; where it may, the
stress is taken to the nodes and held against the criterion there; and where a
node yields, the adjustment goes back into the modes and into the plastic
strain.  `fixtures/seissol/nodalplasticity.json.xz` holds it at order 4 in
single precision, as yateto hands it over.

It has what no kernel of `test_seissol_numbers.py` has: operations under a
guard, some of them under two; steps counted in integers beside a stress in
floats; and cells found by their numbers in a list, every tensor at a stride
the launch states.
"""

from __future__ import annotations

import functools
import json
import lzma
import re
from pathlib import Path

import pytest

from harness.subject import Subject
from tensorforge.common.basic_types import Datatype

FIXTURE = (Path(__file__).resolve().parent / 'fixtures' / 'seissol'
           / 'nodalplasticity.json.xz')


class Untold(AssertionError):
    """The numbers are right, and the text has no word of what the lanes of a
    wave hand on, as that of the kernels in `test_seissol_numbers.UNTOLD`."""


UNTOLD = pytest.mark.xfail(strict=True, raises=Untold, reason=(
    'The generator writes nothing where the lanes of a wave hand something on '
    '(`HipLexic.sync_simd`).'))


class Plasticity(Subject):
    """Three elements that take the three ways through the kernel: the first
    is within its margin, the second is looked at node by node and within the
    criterion at each, and the third is adjusted."""

    def _numbers(self, alias, tensor):
        out = super()._numbers(alias, tensor)
        if alias == 'yieldMargin':
            out[0::3] = 100
        elif alias == 'cohesionTimesCosAngularFriction':
            out[1::3] = 100
        return out


def _description() -> dict:
    return json.loads(lzma.decompress(FIXTURE.read_bytes()))


@functools.lru_cache(maxsize=None)
def _subject() -> Plasticity:
    return Plasticity(_description(), Datatype.F32)


def test_its_elements_take_the_three_ways():
    """Or the comparison below would say nothing of one of them."""
    subject = _subject()
    grown = {alias: (subject.expected[alias]
                     - subject.before[alias]).ravel().tolist()
             for alias in ('checkedSteps', 'yieldedSteps')}
    assert grown == {'checkedSteps': [0, 1, 1], 'yieldedSteps': [0, 0, 1]}
    for alias in ('QStress', 'pstrain'):
        changed = subject.expected[alias] != subject.before[alias]
        assert changed.any(axis=(1, 2)).tolist() == [False, False, True]


@pytest.mark.parametrize('arch,backend,options', [
    pytest.param('sm_86', 'cuda', {'multi_element': 'auto'}, id='sm_86'),
    pytest.param('sm_100a', 'cuda', {'multi_element': 'auto'}, id='sm_100a'),
    pytest.param('gfx942', 'hip', {}, id='gfx942', marks=UNTOLD),
    pytest.param('gfx1150', 'hip', {}, id='gfx1150', marks=UNTOLD),
])
def test_it_computes_what_its_description_says(arch, backend, options):
    subject = _subject()
    said = subject.judged(subject.build(arch, backend, **options))
    if re.fullmatch(r'\d+ accesses that nothing orders, RAW on shared slot '
                    r'\d+: .*', said, re.S):
        raise Untold(said)
    assert said == 'right', said


@pytest.mark.parametrize('condition,counter', [
    ('plMayYield', 'checkedSteps'), ('plAdjusts', 'yieldedSteps')])
def test_a_guard_left_out_is_noticed(condition, counter):
    """The kernel of the description without it does one step too many, for
    the first element or for the second."""
    description = _description()
    for operation in description['operations']:
        operation['condition'] = [
            literal for literal in operation['condition']
            if literal['tensor']['name'] != condition]
    unguarded = Subject(description, Datatype.F32).build('sm_86', 'cuda')
    assert re.search(rf'; wrong: .*\b{counter}\b',
                     _subject().judged(unguarded))


def test_a_cell_is_found_by_its_number():
    """And not by the element's place in the batch, which the kernel altered
    here goes by."""
    subject = _subject()
    assert sorted(subject.cells) != list(range(subject.batch))
    gen = subject.build('sm_86', 'cuda')
    text, times = re.subn(r'\belementIndices\[([^][]*)\]', r'(\1)',
                          gen.get_kernel())
    assert times
    gen.get_kernel = lambda: text
    assert re.search(r'\d+ of \d+ cells differ from NumPy',
                     subject.judged(gen))

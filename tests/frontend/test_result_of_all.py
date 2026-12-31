# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One result for all the elements of a launch, as a frontend states it.

From interface version 13 on an operation of a description may be one, of the
type `batch_reduction`: stated as a reduction is, by `Add`, `Min` or `Max`,
into a tensor that the elements share.

The kernel here has an energy of all the elements, the sum over what each
point has of it by its weight, and the smallest time that a wave takes through
one of them: of those alone that say they are awake.
"""

from __future__ import annotations

import numpy as np
import pytest

from harness.subject import Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan.descriptions import BatchReductionDescr

POINTS, NUMBERS = 40, 3

AXES = {'Q': 'pq', 'S': 'pq', 'w': 'p', 'T': 'p', 'awake': '', 'E': '',
        'most': 'q', 'dt': ''}
SHARED = ('E', 'most', 'dt')


def _shape(name):
    return [{'p': POINTS, 'q': NUMBERS}[axis] for axis in AXES[name]]


def _tensor(name, stored=None):
    return {
        'name': name, 'datatype': 'bool' if name == 'awake' else 'f64',
        'alignment': 0, 'attrs': {}, 'residence': 'memory',
        'addressing': '&' if name in SHARED else 'n*N+o&',
        'storage': stored or {'shape': _shape(name), 'type': 'full'},
        'values': None,
        'binding': (None if name in SHARED else
                    dict(stride=None, offset=0, slots=1, slot=0)),
        'flags': {'temporary': name == 'S', 'constant': False,
                  'optional': False}}


def _ref(name, axes=None, rows=None):
    shape = _shape(name)
    if rows is not None:
        shape[0] = rows
    return {'name': name, 'indices': list(AXES[name]),
            'offset': [0] * len(shape),
            'bbox': [[0] * len(shape), shape] if shape else None,
            'offset_from': None, 'sliced': False}


def _of_all(result, optype, arg, **more):
    return {'type': 'batch_reduction', 'optype': optype, 'condition': [],
            'result': _ref(result), 'args': [_ref(arg)], **more}


SQUARES = {'type': 'elementwise', 'optype': 'Mul', 'condition': [],
           'result': _ref('S'), 'args': [_ref('Q'), _ref('Q')],
           'linear': {'alpha': None, 'add': False}}
WEIGHTED = {**SQUARES, 'args': [_ref('S'), _ref('w')]}
AWAKE = [{'tensor': _ref('awake'), 'version': 0, 'negated': False}]


def _stated(*operations, version=13, tensors=AXES):
    return {'version': version, 'options': {},
            'tensors': [_tensor(name) if isinstance(name, str) else name
                        for name in tensors],
            'operations': list(operations) or [
                SQUARES, WEIGHTED, _of_all('E', 'Add', 'S'),
                _of_all('most', 'Max', 'Q'),
                _of_all('dt', 'Min', 'T', condition=AWAKE)]}


def _read(*operations, **more):
    descrs, _ = DescriptionReader(None, {}).read(
        _stated(*operations, **more))
    return [d for d in descrs if isinstance(d, BatchReductionDescr)]


def test_what_numpy_has_of_all_the_elements():
    subject = Subject(_stated(), Datatype.F64, batch=6)
    given = subject.before
    energy = np.einsum('epq,epq,ep->', given['Q'], given['Q'], given['w'])
    np.testing.assert_allclose(subject.expected['E'], given['E'] + energy)
    np.testing.assert_array_equal(
        subject.expected['most'][0],
        np.maximum(given['most'][0], given['Q'].max(axis=(0, 1))))
    awake = given['awake'].reshape(-1) != 0
    assert 0 < awake.sum() < 6
    assert (subject.expected['dt'].item()
            == min(given['dt'].item(), given['T'][awake].min()))


@pytest.mark.parametrize('arch,backend', [
    ('sm_90a', 'cuda'), ('sm_100a', 'cuda'), ('gfx942', 'hip')])
def test_the_kernel_is_numpys(arch, backend):
    subject = Subject(_stated(), Datatype.F64, batch=6)
    verdict = subject.on_host(subject.build(arch, backend))
    assert verdict.right, str(verdict)


def test_what_is_read():
    energy, most, least = _read()
    assert [str(d.op) for d in (energy, most, least)] == ['+', 'max', 'min']
    assert energy.dims == [0, 1] and most.dims == [0] and least.dims == [0]
    assert least.guarded() and not energy.guarded()


def test_rows_that_memory_leaves_out_are_zeros():
    """Where the description says how far the axes go."""
    part = _of_all('dt', 'Min', 'T', extents=[POINTS])
    part['args'] = [_ref('T', rows=POINTS - 8)]
    assert _read(part)[0].zeros
    assert not _read(_of_all('dt', 'Min', 'T', extents=[POINTS]))[0].zeros


def test_a_guard_that_never_holds_leaves_none():
    assert _read(_of_all('dt', 'Min', 'T', condition=None)) == []


def test_an_older_description_has_none():
    with pytest.raises(NotImplementedError,
                       match='version 12 has no result of all the elements'):
        _read(version=12)


def test_it_takes_no_factor():
    with pytest.raises(NotImplementedError, match='a factor is the operand'):
        _read(_of_all('E', 'Add', 'Q', linear={'alpha': 2.0, 'add': False}))


@pytest.mark.parametrize('optype', ['Mul', 'Or'])
def test_an_operation_that_memory_does_not_take(optype):
    with pytest.raises(NotImplementedError, match='a sum, a minimum or a max'):
        _read(_of_all('E', optype, 'Q'))


def test_the_kernel_says_what_it_is():
    built = Subject(_stated(), Datatype.F64).build('sm_90a', 'cuda')
    assert 'over dims=[0, 1] and all elements' in built.get_kernel()

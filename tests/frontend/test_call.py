# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A function of C++ that somebody writes, as a frontend states it.

From interface version 14 on an operation of a description may be one, of the
type `call`: its name, `function`, with the namespace; the `header` that
declares it for the device; under `cells` the indices of a cell; `args`, each
a tensor or a number; and `results`, each a `tensor` with the `member` of what
the function gives back that goes there, or null for that itself.  What
indexes a tensor besides the cells are rows, all of them the function's.

The kernel here has a friction law at every point of a face: it slips along
the traction where that is more than the friction holds.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from harness import evaluate
from harness.subject import Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan.descriptions import CallPart

SIZES = {'p': 40, 'i': 2, 'k': 1}
AXES = {'T': 'pi', 'mu': 'p', 'S': 'pi', 'late': 'p', 'X': 'ip', 'held': ''}


def slip(traction, strength, slope):
    """How fast a point slips, along each axis, and whether it does."""
    size = np.hypot(*traction)
    over = max(0.0, size - abs(strength))
    return SimpleNamespace(rate=[slope * over * t / size for t in traction],
                           late=float(over > 0))


FUNCTIONS = {**evaluate.TOTAL, 'law::slip': slip}


def _shape(name):
    return [SIZES[axis] for axis in AXES[name]]


def _tensor(name):
    return {
        'name': name, 'datatype': 'bool' if name == 'held' else 'f64',
        'alignment': 0, 'attrs': {}, 'residence': 'memory',
        'addressing': 'n*N+o&',
        'storage': {'shape': _shape(name), 'type': 'full'}, 'values': None,
        'binding': dict(stride=None, offset=0, slots=1, slot=0),
        'flags': {'temporary': False, 'constant': False, 'optional': False}}


def _ref(name, columns=None):
    shape = _shape(name)
    if columns is not None:
        shape[1] = columns
    return {'name': name, 'indices': list(AXES[name]),
            'offset': [0] * len(shape),
            'bbox': [[0] * len(shape), shape] if shape else None,
            'offset_from': None, 'sliced': False}


def _call(rate='S', args=(_ref('T'), _ref('mu'), 0.25), **more):
    return {'type': 'call', 'function': 'law::slip', 'header': 'law.h',
            'cells': ['p'], 'condition': [],
            'results': [{'member': 'rate', 'tensor': _ref(rate)},
                        {'member': 'late', 'tensor': _ref('late')}],
            'args': list(args), **more}


def _stated(*operations, version=14):
    return {'version': version, 'options': {},
            'tensors': [_tensor(name) for name in AXES],
            'operations': list(operations) or [_call()]}


def _read(*operations, **more):
    descrs, _ = DescriptionReader(None, {}).read(
        _stated(*operations, **more))
    return descrs


def test_what_numpy_has_at_every_point():
    subject = Subject(_stated(), Datatype.F64, functions=FUNCTIONS)
    given = subject.before
    size = np.linalg.norm(given['T'], axis=2)
    over = np.maximum(0, size - abs(given['mu']))
    np.testing.assert_allclose(subject.expected['S'],
                               .25 * (over / size)[..., None] * given['T'])
    np.testing.assert_array_equal(subject.expected['late'], over > 0)
    assert 0 < (over > 0).sum() < over.size


HELD = [{'tensor': _ref('held'), 'version': 0, 'negated': True}]


@pytest.mark.parametrize('call', [_call(), _call('X'), _call(condition=HELD)],
                         ids=['', 'rows-ahead', 'some-held'])
@pytest.mark.parametrize('arch,backend', [
    ('sm_90a', 'cuda'), ('sm_100a', 'cuda'), ('gfx942', 'hip')])
def test_the_kernel_is_numpys(call, arch, backend):
    subject = Subject(_stated(call), Datatype.F64, functions=FUNCTIONS)
    built = subject.build(arch, backend)
    verdict = subject.on_host(built)
    assert verdict.right, str(verdict)
    assert built.get_helper_headers() == ['law.h']


def test_a_result_is_an_operation_and_both_are_of_one_call():
    rate, late = _read()
    assert isinstance(rate, CallPart) and isinstance(late, CallPart)
    assert (rate.op.member, late.op.member) == ('rate', 'late')
    assert rate.srcs == late.srcs and rate.srcs[2] == 0.25
    assert rate.target_of(0) == [0, -1] and rate.target_of(1) == [0]


def test_both_are_under_the_condition_of_the_call():
    for part in _read(_call(condition=HELD)):
        literal, = part.condition
        assert literal.negated and literal.tensor.tensor.alias == 'held'


def test_rows_that_memory_leaves_out_are_zeros():
    """Where the description says how far the axes go: the function takes all
    of them."""
    part = _call(args=(_ref('T', columns=1), _ref('mu'), 0.25))
    assert _read(part)[-1].srcs[0].bbox.sizes() == [40, 2]
    told = _call(args=(_ref('T', columns=1), _ref('mu'), 0.25),
                 extents=[[40, 1], None, None])
    assert _read(told)[-1].srcs[0].bbox.sizes() == [40, 1]


def test_a_number_has_the_type_of_the_tensors():
    """Which a frontend may state as one of another."""
    stated = _stated(_call(args=(_ref('T'), _ref('mu'), {
        'name': 'slope', 'indices': [], 'offset': [], 'bbox': [[], []],
        'offset_from': None, 'sliced': False})))
    for tensor in stated['tensors']:
        tensor['datatype'] = tensor['datatype'].replace('64', '32')
    stated['tensors'].append({
        **_tensor('held'), 'name': 'slope', 'datatype': 'f64',
        'addressing': '', 'binding': None,
        'values': {'kind': 'entries', 'data': [[[], 0.25]]},
        'flags': {'temporary': False, 'constant': True, 'optional': False}})
    rate, _ = DescriptionReader(None, {}).read(stated)[0]
    assert rate.srcs[2].tensor.datatype is Datatype.F32


def test_a_guard_that_never_holds_leaves_none():
    assert _read(_call(condition=None)) == []


def test_an_older_description_has_none():
    with pytest.raises(NotImplementedError,
                       match='version 13 has no function of C'):
        _read(version=13)


@pytest.mark.parametrize('change,why', [
    ({'function': 'slip(T)'}, 'a function has a name'),
    ({'header': ''}, 'a header that declares it'),
    ({'results': []}, 'gives back nothing'),
    ({'cells': []}, 'without axes that has rows')],
    ids=['no-name', 'no-header', 'no-result', 'no-cells'])
def test_what_is_no_call_is_refused(change, why):
    with pytest.raises((InternalError, NotImplementedError), match=why):
        _read({**_call(), **change})

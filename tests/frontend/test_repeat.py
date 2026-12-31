# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop that each cell leaves for itself, as a frontend states it.

From interface version 12 on an operation of a description may be one, of the
type `repeat`: under `body` the operations of a trip, stated as the kernel's
own are; `until`, the condition with axes that they compute, which ends the
loop of a cell where it holds; `limit`, how many trips there are at most, a
number or an integer that the kernel is given; and `unless`, the condition
under which a cell runs none, or null.

The kernel here finds at every point what slides under a load, the V of
`V + S V V V = T`, by Newton's method -- as a friction law does.
"""

from __future__ import annotations

import numpy as np
import pytest

from harness.subject import TRIPS, Subject
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan.descriptions import RepeatDescr

POINTS = 40

#: Where a point's trips end: its last step is no longer than that.
CLOSE = 1e-6

NUMBERS = {'one': 1.0, 'three': 3.0, 'minus': -1.0, 'close': CLOSE,
           'tenth': 0.1}

#: An element's that have no axes.
SINGLE = {'flag': 'bool', 'most': 'i32'}

#: What the kernel keeps for itself.
OWN = {'s': 'f64', 'n': 'f64', 'c': 'f64', 'd': 'f64', 'g': 'f64',
       'stop': 'bool'}


def _tensor(name, datatype='f64', points=True, own=False, value=None):
    given = value is not None
    return {
        'name': name, 'datatype': datatype, 'alignment': 0, 'attrs': {},
        'addressing': '' if given else 'n*N+o&',
        'residence': 'argument' if given else 'memory',
        'storage': {'shape': [POINTS] if points else [], 'type': 'full'},
        'values': {'kind': 'entries', 'data': [[[], value]]} if given
        else None,
        'binding': None if given else dict(stride=None, offset=0, slots=1,
                                           slot=0),
        'flags': {'temporary': own, 'constant': given, 'optional': False}}


def _ref(name):
    axes = [] if name in (*NUMBERS, *SINGLE, 'count') else ['p']
    return {'name': name, 'indices': axes, 'offset': [0] * len(axes),
            'bbox': [[0], [POINTS]] if axes else None, 'offset_from': None,
            'sliced': False}


def _apply(result, optype, *args, add=False):
    return {'type': 'elementwise', 'optype': optype, 'condition': [],
            'result': _ref(result), 'args': [_ref(name) for name in args],
            'linear': {'alpha': None, 'add': [0] if add else False}}


#: V -= (V + S V V V - T) / (1 + 3 S V V)
STEP = [_apply('c', 'Mul', 'V', 'V'), _apply('c', 'Mul', 'c', 's'),
        _apply('d', 'Mul', 'c', 'three'), _apply('d', 'Add', 'd', 'one'),
        _apply('c', 'Add', 'c', 'one'), _apply('g', 'Mul', 'c', 'V'),
        _apply('g', 'Add', 'g', 'n'), _apply('g', 'Div', 'g', 'd'),
        _apply('V', 'Mul', 'g', 'minus', add=True), _apply('g', 'Abs', 'g'),
        _apply('stop', 'CmpLt', 'g', 'close')]


def _loop(body=STEP, until='stop', limit=30, unless=None, condition=()):
    return {'type': 'repeat', 'body': body, 'until': _ref(until),
            'limit': limit, 'unless': unless and _ref(unless),
            'condition': condition if condition is None else list(condition)}


def _stated(*loops, version=12):
    return {
        'version': version, 'options': {},
        'tensors': [
            *(_tensor(name) for name in 'TSV'), _tensor('held', 'bool'),
            _tensor('counts', 'i32'),
            _tensor('count', 'i32', points=False, own=True),
            *(_tensor(name, type_, points=False)
              for name, type_ in SINGLE.items()),
            *(_tensor(name, type_, own=True) for name, type_ in OWN.items()),
            *(_tensor(name, value=x, points=False)
              for name, x in NUMBERS.items())],
        'operations': [_apply('s', 'Abs', 'S'), _apply('n', 'Mul', 'T', 'minus'),
                       *(loops or [_loop()])]}


def _read(*loops, **more):
    """The loops that are read, and the operations around them."""
    descrs, _ = DescriptionReader(None, {}).read(_stated(*loops, **more))
    return ([d for d in descrs if isinstance(d, RepeatDescr)],
            [d for d in descrs if not isinstance(d, RepeatDescr)])


def test_every_point_has_its_root():
    subject = Subject(_stated(), Datatype.F64)
    load, strength, root = (subject.before['T'], abs(subject.before['S']),
                            subject.expected['V'])
    np.testing.assert_allclose(root + strength * root ** 3, load, atol=1e-10)


@pytest.mark.parametrize('loop', [
    _loop(), _loop(limit=2), _loop(limit=_ref('most')), _loop(unless='held')],
    ids=['until-close', 'by-the-limit', 'as-often-as-told', 'some-held'])
@pytest.mark.parametrize('arch,backend', [
    ('sm_90a', 'cuda'), ('sm_100a', 'cuda'), ('gfx942', 'hip')])
def test_the_kernel_is_numpys(loop, arch, backend):
    subject = Subject(_stated(loop), Datatype.F64)
    verdict = subject.on_host(subject.build(arch, backend))
    assert verdict.right, str(verdict)
    if loop['unless']:
        held = subject.before['held'] != 0
        assert (subject.expected['V'][held] == subject.before['V'][held]).all()
        assert (subject.expected['V'][~held]
                != subject.before['V'][~held]).all()


def test_how_often_is_a_number_of_the_element():
    """And at least once."""
    told = Subject(_stated(_loop(limit=_ref('most'))), Datatype.F64, batch=8)
    most = told.before['most'].reshape(-1)
    assert most.max() < TRIPS and len(set(most)) > 1
    for trips in set(most):
        same = Subject(_stated(_loop(limit=max(1, int(trips)))), Datatype.F64,
                       batch=8)
        np.testing.assert_array_equal(told.expected['V'][most == trips],
                                      same.expected['V'][most == trips])


def test_what_is_read():
    (loop,), around = _read(_loop(limit=_ref('most'), unless='held'))
    assert loop.legal() and loop.limit.tensor.alias == 'most'
    assert 'held' in {view.tensor.alias for d in around for view in d.reads()}
    # and what the trips leave in V
    assert around[-1].dest.tensor.alias == 'V'


def test_a_loop_in_a_loop():
    """The load falls by a tenth of what slides, five times."""
    outer = _loop([_loop(), _apply('n', 'Mul', 'V', 'tenth', add=True),
                   _apply('c', 'Abs', 'V'), _apply('held', 'CmpLt', 'c',
                                                   'close')],
                  until='held', limit=5)
    (read,), _ = _read(outer)
    assert sum(isinstance(op, RepeatDescr) for op in read.body) == 1
    subject = Subject(_stated(outer), Datatype.F64)
    verdict = subject.on_host(subject.build('sm_90a', 'cuda'))
    assert verdict.right, str(verdict)


def test_a_loop_under_a_condition_of_the_element():
    flag = {'tensor': _ref('flag'), 'version': 0, 'negated': False}
    (loop,), _ = _read(_loop(condition=[flag]))
    assert loop.guarded() and all(op.guarded() for op in loop.operations())
    subject = Subject(_stated(_loop(condition=[flag])), Datatype.F64)
    verdict = subject.on_host(subject.build('sm_90a', 'cuda'))
    assert verdict.right, str(verdict)


def test_a_loop_whose_guard_never_holds_is_none():
    assert _read(_loop(condition=None))[0] == []


def test_the_kernel_says_which_loop_it_runs():
    built = Subject(_stated(_loop()), Datatype.F64).build('sm_90a', 'cuda')
    loop, = built.kernel_info()['loops']
    assert loop['kind'] == 'repeat' and loop['limit'] == 30
    assert loop['until']['shape'] == [POINTS] and loop['unless'] is None
    assert len(loop['body']) >= len(STEP)
    assert 'at most 30 times:' in built.get_kernel()


def test_an_older_description_has_no_loops():
    with pytest.raises(NotImplementedError,
                       match='version 11 has no loop among its operations'):
        _read(version=11)


@pytest.mark.parametrize('limit', ['one', 'flag', 'counts', 'count'])
def test_how_often_is_an_integer_that_the_kernel_is_given(limit):
    """Not a number of another type, nor one a point, nor its own."""
    with pytest.raises(NotImplementedError, match='integer without axes'):
        _read(_loop(limit=_ref(limit)))

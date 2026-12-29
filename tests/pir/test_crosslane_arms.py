# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What reads the registers of other lanes is evaluated by every lane.

C evaluates `c ? a : b`, `a && b` and `a || b` in part, and what a predicate
guards not at all; a shuffle is an instruction of the whole warp.  The emitter
writes a value that has one reader into that reader, and wrote a shuffle into
an arm so: on a GH200 the pointers of the elements, chosen by `c ? gather(...)
: ...`, stopped the launch in fourteen of SeisSol's kernels and took twice the
time in four others, where the compiler had the lanes that took the other arm
wait.  Now such a value is named ahead of what a lane may pass by
(`Emitter._plan_inlining`), and the oracle, which has every lane's values
whichever arm it takes, refuses a text that holds one there
(`kernel_eval._CArithmetic`)."""

from __future__ import annotations

import re

import pytest

import test_amd_oracle as oracle
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import BOOL, INDEX, MemSpace, ScalarType
from tensorforge.backend.pir.emit import Emitter
from tensorforge.backend.writer import Writer
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context
from tensorforge.reference import kernel_eval as ke

F32 = ScalarType(Datatype.F32)
LANES = 32


def _less(b, x, bound):
    return b.op('lt', BOOL, x, bound, hint='l')


def _select(b, *args):
    return b.op('select', F32, *args, hint='r')


def _shuffled(b, x, lane, type_=F32):
    return b.relayout('shfl', {'width': LANES}, x, lane, type_=type_,
                      hint='x')


#: Where the shuffle is written: under a name of its own, as part of a value
#: that has a name, or into the statement that reads the last of them.
ALONE, PART = 'alone', 'part of a value'
STORE, IF = 'the store', 'the condition of an if'
_PLACES = ((r'\w+ \w+ = \(?tensorforge::gather<32>\([^;]*\)\)?;', ALONE),
           (r'\w+ \w+ = .*;', PART), (r'm1\[.*\] = .*;', STORE),
           (r'if \(.*\) ?{?', IF))

#: How `x`, lane 5's number, is read by a statement of lane `lane`; what lane
#: `n` then stores; and where the shuffle is written.
READERS = {
    'a sum': (lambda b, lane, x: b.op('add', F32, x, 1.0, hint='r'),
              lambda n: 6.0, STORE),
    'an arm': (lambda b, lane, x: _select(b, _less(b, lane, 3), x, 1.0),
               lambda n: 5.0 if n < 3 else 1.0, ALONE),
    'the other arm': (
        lambda b, lane, x: _select(b, _less(b, lane, 3), 1.0, x),
        lambda n: 1.0 if n < 3 else 5.0, ALONE),
    'a sum in an arm': (
        lambda b, lane, x: _select(b, _less(b, lane, 3), b.op(
            'add', F32, x, 1.0, hint='s'), 1.0),
        lambda n: 6.0 if n < 3 else 1.0, PART),
    'the condition': (
        lambda b, lane, x: _select(b, _less(b, x, 6.0), 2.0, 1.0),
        lambda n: 2.0, STORE),
    'behind an and': (
        lambda b, lane, x: _select(b, b.op('and', BOOL, _less(
            b, lane, 3), _less(b, x, 6.0), hint='a'), 2.0, 1.0),
        lambda n: 2.0 if n < 3 else 1.0, PART),
    'behind an or': (
        lambda b, lane, x: _select(b, b.op('or', BOOL, _less(
            b, lane, 3), _less(b, x, 1.0), hint='a'), 2.0, 1.0),
        lambda n: 2.0 if n < 3 else 1.0, PART),
    'ahead of an and': (
        lambda b, lane, x: _select(b, b.op('and', BOOL, _less(
            b, x, 6.0), _less(b, lane, 3), hint='a'), 2.0, 1.0),
        lambda n: 2.0 if n < 3 else 1.0, STORE),
    'text': (lambda b, lane, x: b.rawexpr(
        '({0} < 3 ? {1} : 1.0f)', lane, x, type_=F32, pure=True,
        movable=True, hint='r'), lambda n: 5.0 if n < 3 else 1.0, ALONE),
    'text of an and': (lambda b, lane, x: b.rawexpr(
        '(2.0f * ({0} < 3 && {1} < 6.0f))', lane, x, type_=F32, pure=True,
        movable=True, hint='r'), lambda n: 2.0 if n < 3 else 0.0, ALONE),
    'plain text': (lambda b, lane, x: b.rawexpr(
        '({1} + {0})', lane, x, type_=F32, pure=True, movable=True,
        hint='r'), lambda n: 5.0 + n, STORE),
}


#: The same of what a statement guards or repeats by it.
GUARDS = {'a guarded store': (lambda n: 5.0 if n < 3 else None, ALONE),
          'an if': (lambda n: 1.0, IF),
          'a loop': (lambda n: 1.0, ALONE)}


def _source(name):
    """The body that stores what `READERS[name]` makes of lane 5's number --
    or stores that number where a predicate says so, or a one as an `if` or a
    loop does whose condition or end another lane hands over."""
    context = Context(arch='sm_90', backend='cuda', fp_type=Datatype.F32)
    b = IRBuilder(fptype=Datatype.F32, context=context)
    held, out = (b.alloc(Datatype.F32, (4 * LANES,), MemSpace.GLOBAL,
                         hint=hint, extern=extern)
                 for hint, extern in (('i', 'm0'), ('o', 'm1')))
    lane = b.thread_id('x')
    if name == 'a loop':
        with b.for_(0, _shuffled(b, lane, 1, INDEX)) as loop:
            b.store(out, 1.0, b.op('add', INDEX, lane, loop.induction,
                                   hint='n'))
    else:
        x = _shuffled(b, b.load(held, lane, hint='v'), 5)
        if name in READERS:
            b.store(out, READERS[name][0](b, lane, x), lane)
        elif name == 'an if':
            with b.if_(_less(b, x, 6.0)):
                b.store(out, 1.0, lane)
        else:
            b.store(out, x, lane, predicate=_less(b, lane, 3))
    writer = Writer()
    Emitter(writer, context).run(b.finish())
    # `m0` and `m1` are the kernel's parameters (`test_amd_oracle._run`).
    return re.sub(r'(?m)^\s*float m[01]\[\d+\];\n', '', writer.get_src())


@pytest.mark.parametrize('name', [*READERS, *GUARDS])
def test_no_lane_passes_a_read_of_other_lanes_by(name):
    """Every lane evaluates it, and its reader has what it had; and it has a
    name of its own, or stands in a value that has one, only where a lane
    would pass it by."""
    source = _source(name)
    want, place = READERS[name][1:] if name in READERS else GUARDS[name]
    got = oracle._run([source], range(LANES), LANES)
    assert [got.get(n) for n in range(LANES)] == [
        want(n) for n in range(LANES)], source
    line, = (line.strip() for line in source.splitlines()
             if 'gather<32>' in line)
    assert next(kind for pattern, kind in _PLACES
                if re.fullmatch(pattern, line)) == place, source


READS = {'gather': 'tensorforge::gather<32>(v, 5)',
         'readlane': 'tensorforge::readlane(v, 5)',
         'broadcast': 'tensorforge::broadcast<16, 1, 5>(v)',
         'movdpp16': 'tensorforge::movdpp16<5>(v)',
         'swap': 'tensorforge::swap<16>(v)'}


@pytest.mark.parametrize('read', READS)
@pytest.mark.parametrize('text,every', [
    ('me < 3 ? {} : 1.0f', False), ('me < 3 ? 1.0f : (1.0f + {})', False),
    ('(me < 3 && {} < 6.0f) ? 2.0f : 1.0f', False),
    ('(me < 3 || {} < 6.0f) ? 2.0f : 1.0f', False),
    ('({} < 6.0f && me < 3) ? 2.0f : 1.0f', True),
    ('{} < 6.0f ? 2.0f : 1.0f', True), ('1.0f + {}', True)])
def test_the_oracle_refuses_one_in_a_part(read, text, every):
    lines = ['float v = m0[me];', f'm1[me] = {text.format(READS[read])};']
    if every:
        assert len(oracle._run(lines, range(LANES), LANES)) == LANES
        return
    with pytest.raises(ke.Abort, match='only the lanes that a condition'):
        oracle._run(lines, range(LANES), LANES)

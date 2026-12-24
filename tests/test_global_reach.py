# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""No lane reads global memory behind an operator of the batch.

AMD's exchange reads an operator by every lane, and those past its rows drop
what they find: mostly a part of the next column.  Behind the last column it is
what the block's shared memory has there, which the launch asks for
(`test_shared_reach`) -- and where the block does not hold that column, it is
what the caller has behind the operator, or nobody.  So there, and nowhere
else, the lanes are stopped at the operator's last number
(`pir.reach.stop_at_end`).

No number shows such a read: it is dropped.  So the reads are watched on the
host oracle and held to how many numbers the operator is stored over.
"""

from __future__ import annotations

import pytest

from small_lists import Operations
from tensorforge.backend.pir import reach
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, BufferType, Effect,
                                          MemSpace, Op, ScalarType)
from tensorforge.common.basic_types import Datatype
from tensorforge.generators.generator import Generator
from tensorforge.reference import kernel_eval

# --------------------------------------------------------------------------- #
# Which loads of a body are stopped, and where
# --------------------------------------------------------------------------- #

LANES = 32


class _Body:
    """A body of loads from operators in global memory, by `LANES` lanes."""

    def __init__(self, fptype=Datatype.F64):
        self.fptype = fptype
        self.b = IRBuilder(fptype=fptype)
        self.lane = self.b.thread_id('x')
        self.extents = {}

    def operator(self, name, numbers, members=()):
        """A binding of `name`, an operator stored over so many `numbers`;
        with None the generator says of it nothing.  Or the pointer to one of
        `members`, whichever a trip has."""
        if numbers is not None:
            self.extents[name] = numbers
        return self.b.decl_expr(
            f'const double *const {name}', f'{name}Given',
            BufferType(self.fptype, (1,), MemSpace.GLOBAL, readonly=True),
            name, args=members, kind=Effect.READ, space=MemSpace.GLOBAL,
            hint=name, extern=name)

    def plus(self, a, b):
        return self.b.op('add', INDEX, a, b, hint='i')

    def times(self, a, b):
        return self.b.op('mul', INDEX, a, b, hint='i')

    def columns(self, a, rows, columns):
        """`columns` columns of `a`, `rows` apart, each by every lane."""
        for k in range(columns):
            self.b.load(a, self.plus(self.lane, k * rows))

    def stopped(self, **more):
        """The body with its lanes stopped, and by its loads the greatest
        index each may have, None where the load is as it was."""
        body = self.b.finish()
        out = reach.stop_at_end(body, self.extents, {'x': LANES, 'y': 1},
                                self.b.scratch, **more)
        before = {id(s) for s in _statements(body)}
        made, last = {}, []
        for s in _statements(out):
            made.update((value.id, s) for value in s.target)
            if s.op == Op.LOAD:
                last.append(None if id(s) in before else _held(s, made))
        assert (out is body) == (last == [None] * len(last))
        return out, last

    def last(self, **more):
        return self.stopped(**more)[1]


def _statements(body):
    for s in body:
        yield s
        for region in s.regions:
            yield from _statements(region.body)


def _held(load, made):
    """The number that the index of `load` is held to."""
    index = made[load.args[1].id]
    assert index.op == 'min'
    return index.args[1]


@pytest.mark.parametrize('rows,columns,past', [
    (20, 3, 1), (12, 5, 2), (LANES, 3, 0), (35, 3, 0)])
def test_the_columns_that_end_behind_the_operator_are_stopped(rows, columns,
                                                              past):
    """The last one, and the one before it too where the rows are few.  None
    where every lane has a row, the operator's or the caller's padding."""
    body = _Body()
    body.columns(body.operator('a', rows * columns), rows, columns)
    assert body.last() == ([None] * (columns - past)
                           + [rows * columns - 1] * past)


def test_the_index_is_held_and_nothing_else_of_the_load_changes():
    body = _Body()
    a, at = body.operator('a', 20), body.lane
    held = body.b.load(a, at, hint='of', align=8)
    out, _ = body.stopped()
    index, load = out[-2:]
    assert (index.op, index.args) == ('min', (at, 19))
    assert load.args == (a, index.target[0]) and load.target == (held,)
    before = body.b.finish()[-1]
    assert (load.attrs, load.accesses, load.effect) == (
        before.attrs, before.accesses, before.effect)


def test_a_load_held_to_the_rows_is_left_as_it_is():
    """By one of its own or by a condition around it.  The other arm is that
    of the lanes past the rows."""
    rows = 20
    body = _Body()
    a = body.operator('a', rows)
    below = body.b.op('lt', BOOL, body.lane, rows, hint='g')
    body.b.load(a, body.lane, predicate=below)
    arms = body.b.if_else(below, ())
    with arms.then():
        body.b.load(a, body.lane)
    with arms.otherwise():
        body.b.load(a, body.lane)
    assert body.last() == [None, None, rows - 1]


def test_a_load_in_a_loop_is_stopped_for_its_last_trip():
    for trips, last in ((2, None), (3, 59)):
        body = _Body()
        a = body.operator('a', 60)
        with body.b.for_(0, trips) as loop:
            body.b.load(a, body.plus(body.lane,
                                     body.times(loop.induction, 20)))
        assert body.last() == [last]


def test_a_member_is_stopped_where_the_shortest_ends():
    """A pointer to one of several operators, which the body reads alike: no
    row of theirs is behind the end of any."""
    body = _Body()
    members = [body.operator('a', 64), body.operator('b', 60)]
    body.columns(body.operator('one', None, members), 20, 3)
    assert body.last() == [None, None, 59]


def test_what_nobody_says_the_end_of_is_left_as_it_is():
    """An operand of the elements', behind whose part the next element's is;
    a pointer to one of them; an address read from somewhere."""
    body = _Body()
    known, unknown = body.operator('a', 60), body.operator('m', None)
    body.columns(unknown, 20, 3)
    body.columns(body.operator('one', None, [known, unknown]), 20, 3)
    body.b.load(known, body.plus(body.lane, body.b.rawexpr(
        'start[{0}]', body.lane, type_=INDEX)))
    assert body.last() == [None] * 7


def test_of_several_numbers_a_lane_each_is_read_by_itself():
    """The last lane has the first of its two in the operator and the second
    behind it: the first is what it read."""
    rows, columns = 2 * LANES - 1, 3
    body = _Body(Datatype.F32)
    a = body.operator('a', rows * columns)
    pair = ScalarType(Datatype.F32, 2)
    twice = body.times(body.lane, 2)
    pairs = [body.b.load(a, body.plus(twice, k * rows), type_=pair, align=8)
             for k in range(columns)]
    out, last = body.stopped()
    assert last == [None, None, rows * columns - 1, rows * columns - 1]
    made = {value.id: s for s in out for value in s.target}
    pack = made[pairs[-1].id]
    assert pack.op == Op.PACK and pack.target == (pairs[-1],)
    first, second = (made[value.id] for value in pack.args)
    assert first.attr('align') is second.attr('align') is None
    start = made[first.args[1].id].args[0]
    assert start is made[made[second.args[1].id].args[0].id].args[0]
    assert made[made[second.args[1].id].args[0].id].args[1] == 1
    assert (made[start.id].op, made[start.id].args) == (
        'add', (twice, 2 * rows))


# --------------------------------------------------------------------------- #
# What the lanes of a kernel read
# --------------------------------------------------------------------------- #

#: The block holds no operator: every lane reads it from global memory.
APART = dict(preload_globals=False, preload_shards=False)
AMD = ['gfx90a', 'gfx942', 'gfx1100', 'gfx1201', 'gfx1250']


def _product(rows, columns, wide=4, datatype=Datatype.F64, stored=None):
    """`X = A Z` with an operator the batch shares, over its first `rows` rows
    of the `stored` ones."""
    ops = Operations(constants='A', datatype=datatype, shapes={
        'A': (stored or rows, columns), 'Z': (columns, wide),
        'X': (stored or rows, wide)})
    ops.product('X', 'A', 'Z', rows=rows if stored else None)
    return ops


def _behind(ops, arch, monkeypatch, **options):
    """By the operators of `ops`, how many numbers behind their last the lanes
    read, all numbers of the kernel right."""
    farthest, read = {}, kernel_eval.Slot.read

    def watched(self, base, idx):
        farthest[base] = max(farthest.get(base, 0), int(idx))
        return read(self, base, idx)
    with monkeypatch.context() as patch:
        patch.setattr(kernel_eval.Slot, 'read', watched)
        assert ops.wrong(arch, **options) == {}
    tensors = [ops.tensors[name] for name in ops.constants]
    return [farthest[t.name] + 1 - int(t.storage_volume()) for t in tensors]


def _text(ops, arch, **options):
    return ops.build(arch, 'hip' if arch.startswith('gfx') else 'cuda',
                     **options).get_kernel()


def _unstopped(patch):
    patch.setattr(Generator, '_stopped_at_end', lambda self, body: body)


@pytest.mark.oracle
@pytest.mark.parametrize('rows,past', [(35, 29), (84, 12), (20, 12)])
@pytest.mark.parametrize('arch', AMD)
def test_the_lanes_past_the_rows_stop_at_the_operator_s_end(arch, rows, past,
                                                            monkeypatch):
    """The one load of the last column, by a `min` of its index."""
    assert _behind(_product(rows, 5), arch, monkeypatch, **APART) == [0]
    text = _text(_product(rows, 5), arch, **APART)
    assert text.count('(min(') == 1
    _unstopped(monkeypatch)
    assert _behind(_product(rows, 5), arch, monkeypatch, **APART) == [past]
    assert '(min(' not in _text(_product(rows, 5), arch, **APART)


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx1100', 'gfx1201'])
def test_they_stop_where_the_block_has_no_room_for_the_operator(arch,
                                                                monkeypatch):
    """At the defaults: 120 by 120 numbers are more than a block can have, and
    what it has of them starts with the first column."""
    assert _behind(_product(120, 120, 1), arch, monkeypatch) == [0]
    _unstopped(monkeypatch)
    assert _behind(_product(120, 120, 1), arch, monkeypatch) == [8]


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['gfx90a', 'gfx942', 'gfx950'])
def test_the_lane_at_the_last_row_reads_the_part_it_has(arch, monkeypatch):
    """Four rows a lane (`Options.lead_vectorize`), of an operator that two
    products read, one from either side: it keeps the caller's order, whose
    35 rows no product pads.  Lane 8 has the last three of a column, and what
    is behind them is the operator's in all columns but the last."""
    def ops():
        out = Operations(constants='A', datatype=Datatype.F32, alignment=16,
                         shapes={'A': (35, 35), 'Z': (35, 4), 'X': (35, 4),
                                 'V': (4, 35), 'W': (4, 35)})
        out.product('X', 'A', 'Z')
        out.product('W', 'V', 'A')
        return out
    options = dict(APART, lead_vectorize=True)
    assert _behind(ops(), arch, monkeypatch, **options) == [0]
    assert _text(ops(), arch, **options).count('(min(') == 4
    _unstopped(monkeypatch)
    assert _behind(ops(), arch, monkeypatch, **options) == [29]


@pytest.mark.oracle
@pytest.mark.parametrize('arch', AMD)
def test_a_member_of_a_run_is_read_to_its_end(arch, monkeypatch):
    """Four operators read by one loop, through a pointer to the trip's."""
    names = [f'A{d}' for d in range(4)]
    ops = Operations(constants=' '.join(names), shapes={
        **dict.fromkeys(names, (35, 6)), 'Z': (6, 4), 'X': (35, 4)})
    for name in names:
        ops.product('X', name, 'Z', add=True)
    options = dict(APART, merge_variants=True, stage_members=False)
    assert _behind(ops, arch, monkeypatch, **options) == [0] * 4
    text = _text(ops, arch, **options)
    assert text.count('(min(') == 1 and ' ? ' in text


@pytest.mark.parametrize('arch,ops,options', [
    ('gfx942', (64, 5), APART),
    ('gfx1201', (35, 5, 4, Datatype.F64, 64), APART),
    ('gfx942', (35, 5), {}), ('gfx1201', (35, 5), {}),
    ('sm_90', (35, 5), APART)], ids=str)
def test_a_kernel_whose_lanes_stay_in_the_operator_is_as_it_was(
        arch, ops, options, monkeypatch):
    """As many rows as lanes; an operator stored with more rows than the
    product has; one that the block holds; lanes held to the rows."""
    text = _text(_product(*ops), arch, **options)
    _unstopped(monkeypatch)
    assert text == _text(_product(*ops), arch, **options)

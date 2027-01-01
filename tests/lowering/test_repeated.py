# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A loop that each cell leaves for itself (`plan.descriptions.RepeatDescr`).

Newton's iteration at every point of a face: how many trips it takes nobody
knows ahead of it, and no two points agree.  What a point is left with depends
on that point alone, however many of them one lane holds and however many
lanes run together (`generators.repeated`), and that is what NumPy, which
stops every point by itself, is asked here.  The lanes of a wave leave such a
loop one after another, and what a trip leaves for the next stays in their
registers.
"""

from __future__ import annotations

import re

import pytest

from tensorforge.analysis.cost import list_flops
from tensorforge.common.context import Context
from tensorforge.common.operation import MaxOperator, Operation as Op
from tensorforge.generators.legalize import legalize
from tensorforge.generators.reassociate import reassociate
from tensorforge.generators.rolling import ForDescr
from tensorforge.plan.descriptions import ElementwiseDescr, RepeatDescr

from small_lists import Operations

TARGETS = [('sm_90', 'cuda'), ('sm_100a', 'cuda'), ('gfx90a', 'hip'),
           ('gfx942', 'hip'), ('gfx1100', 'hip'), ('sm_86', 'acpp'),
           ('pvc', 'oneapi')]


def _points(names, own, by_cells='stop', points=40, shapes=None, **more):
    """Tensors with a number a point; `own` are the kernel's."""
    return Operations(temporaries=own, by_cells=by_cells, shapes={
        **{x: (points,) for x in f'{names} {own} {by_cells}'.split()},
        **(shapes or {})}, **more)


def _newton(ops, x='x', b='b', limit=30, within=1e-3, n='', unless=None,
            when=''):
    """x = sqrt(b), from the x there is."""
    q, d, stop = 'q' + n, 'd' + n, 'stop' + n
    with ops.repeated(stop, limit, unless, when):
        ops.cellwise(q, Op.DIV, b, x)
        ops.cellwise(q, Op.ADD, q, x)
        ops.cellwise(q, Op.MUL, q, 0.5)
        ops.cellwise(d, Op.SUB, q, x)
        ops.cellwise(d, Op.ABS, d)
        ops.cellwise(x, Op.COPY, q)
        ops.cellwise(stop, Op.LT, d, within)


def _square(ops):
    """b = a a + 1"""
    ops.cellwise('b', Op.MUL, 'a', 'a')
    ops.cellwise('b', Op.ADD, 'b', 1.0)


# -- the lists --------------------------------------------------------------- #

def _a_root(limit=30, points=40):
    ops = _points('a x', 'b q d', points=points)
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops, limit=limit)
    return ops


def _of_few_points():
    """Fewer points than a warp has lanes: some hold none."""
    return _a_root(points=6)


def _left_by_its_limit():
    return _a_root(limit=2)


def _one_behind_the_other():
    ops = _points('a x y', 'b q d q2 d2', 'stop stop2')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops)
    ops.cellwise('y', Op.COPY, 'x')
    _newton(ops, 'y', 'x', n='2')
    return ops


def _from_what_is_ahead_of_it():
    ops = _points('a x', 'b q d')
    _square(ops)
    ops.cellwise('x', Op.MUL, 'x', 'x')
    ops.cellwise('x', Op.ADD, 'x', 1.0)
    _newton(ops)
    return ops


def _from_the_callers_memory():
    ops = _points('x', 'n')
    with ops.repeated('stop', 5):
        ops.cellwise('n', Op.MUL, 'x', 0.5)
        ops.cellwise('x', Op.COPY, 'n')
        ops.cellwise('n', Op.ABS, 'n')
        ops.cellwise('stop', Op.LT, 'n', 0.2)
    return ops


def _of_numbers_the_caller_has():
    """The x of x + s x x x = a."""
    ops = _points('a s x', 'c g d')
    ops.cellwise('s', Op.ABS, 's')
    ops.cellwise('x', Op.COPY, 0.0)
    with ops.repeated('stop', 30):
        ops.cellwise('c', Op.MUL, 'x', 'x')
        ops.cellwise('c', Op.MUL, 'c', 's')
        ops.cellwise('g', Op.MUL, 'c', 'x')
        ops.cellwise('g', Op.ADD, 'g', 'x')
        ops.cellwise('g', Op.SUB, 'g', 'a')
        ops.cellwise('d', Op.MUL, 'c', 3.0)
        ops.cellwise('d', Op.ADD, 'd', 1.0)
        ops.cellwise('g', Op.DIV, 'g', 'd')
        ops.cellwise('x', Op.SUB, 'x', 'g')
        ops.cellwise('g', Op.ABS, 'g')
        ops.cellwise('stop', Op.LT, 'g', 1e-6)
    return ops


def _of_one_number_for_all_points():
    """Read ahead of the loop too, and again where registers are short."""
    ops = _points('a x', 'd', shapes={'g': ()})
    ops.cellwise('x', Op.MUL, 'g', 'g')
    ops.cellwise('x', Op.ADD, 'x', 'a')
    with ops.repeated('stop', 6):
        ops.cellwise('d', Op.SUB, 'x', 'g')
        ops.cellwise('x', Op.MUL, 'd', 0.5)
        ops.cellwise('d', Op.ABS, 'd')
        ops.cellwise('stop', Op.LT, 'd', 0.8)
    return ops


def _sums_and_counts():
    """What a trip adds on, a cell that is done does not."""
    ops = _points('a x', 's c')
    ops.cellwise('c', Op.COPY, 0.0)
    with ops.repeated('stop', 9):
        ops.cellwise('c', Op.ADD, 'c', 1.0)
        ops.cellwise('x', Op.MUL, 'a', 0.25, add=True)
        ops.cellwise('s', Op.ABS, 'x')
        ops.cellwise('stop', Op.GT, 's', 0.7)
    ops.cellwise('a', Op.ADD, 'a', 'c')
    return ops


def _columns_of_a_point(points=40, columns=3):
    """Some numbers a point, and it stops by the largest."""
    ops = _points('', 'n', points=points,
                  shapes={x: (points, columns) for x in 'AXNC'})
    ops.temporaries += ['X', 'N']
    ops.cellwise('X', Op.COPY, 'A')
    with ops.repeated('stop', 12):
        ops.cellwise('N', Op.MUL, 'X', 0.5)
        ops.cellwise('X', Op.COPY, 'N')
        ops.cellwise('N', Op.ABS, 'N')
        ops.largest('n', 'N')
        ops.cellwise('stop', Op.LT, 'n', 0.1)
    ops.cellwise('C', Op.COPY, 'X')
    return ops


def _two_columns_of_eight_points():
    """All of them a sub-group of sixteen could hold, a number a lane.  In
    the loop a lane has its own rows, of both columns."""
    return _columns_of_a_point(8, 2)


def _cells_of_two_axes():
    """A loop for each of three numbers that a point has."""
    ops = _points('', 'N', shapes={x: (24, 3) for x in ('A', 'X', 'N',
                                                        'stop')})
    ops.cellwise('X', Op.COPY, 'A')
    with ops.repeated('stop', 12):
        ops.cellwise('N', Op.MUL, 'X', 0.5)
        ops.cellwise('X', Op.COPY, 'N')
        ops.cellwise('N', Op.ABS, 'N')
        ops.cellwise('stop', Op.LT, 'N', 0.1)
    return ops


def _between_products():
    ops = _points('', '', shapes={
        **{x: (20, 1) for x in ('B', 'E', 'X', 'C', 'q', 'd', 'stop')},
        'A': (20, 9), 'M': (9, 1), 'D': (20, 20)}, constants='D')
    ops.temporaries += ['q', 'd', 'B', 'E']
    ops.product('B', 'A', 'M')
    ops.cellwise('E', Op.MUL, 'B', 'B')
    ops.cellwise('E', Op.ADD, 'E', 1.0)
    ops.cellwise('X', Op.COPY, 1.0)
    _newton(ops, 'X', 'E')
    ops.product('C', 'D', 'X', add=True)
    return ops


def _where_no_other_condition_holds():
    ops = _points('a b x', 'q d', 'stop skip')
    _square(ops)
    ops.cellwise('x', Op.COPY, 7.0)
    ops.cellwise('skip', Op.GT, 'a', 0.0)
    _newton(ops, limit=20, unless='skip')
    return ops


def _of_what_no_trip_reads():
    """A cell that never starts keeps the `y` it had, and so does one that a
    loop within leaves alone."""
    ops = _points('a x y z', 'b q d', 'stop skip stop1')
    ops.cellwise('b', Op.ABS, 'a')
    ops.cellwise('skip', Op.GT, 'a', 0.5)
    ops.cellwise('x', Op.COPY, 'b')
    ops.cellwise('z', Op.ADD, 'z', 1.0)
    with ops.repeated('stop', 6, 'skip'):
        ops.cellwise('y', Op.ADD, 'x', 2.0)
        ops.cellwise('x', Op.MUL, 'x', 0.5)
        ops.cellwise('skip', Op.GT, 'x', 0.2)
        with ops.repeated('stop1', 3, 'skip'):
            ops.cellwise('z', Op.MUL, 'x', 3.0)
            ops.cellwise('stop1', Op.GT, 'z', 0.1)
        ops.cellwise('stop', Op.LT, 'x', 0.1)
    return ops


def _in_another(unless=None, limit=4):
    """x = sqrt(1 + a a + x / 4), by a loop around the root's."""
    ops = _points('a x', 'b y e q d', 'stop stop1 skip')
    ops.cellwise('x', Op.COPY, 1.0)
    with ops.repeated('stop1', limit):
        ops.cellwise('y', Op.COPY, 'x')
        _square(ops)
        ops.cellwise('y', Op.MUL, 'y', 0.25)
        ops.cellwise('b', Op.ADD, 'b', 'y')
        ops.cellwise('y', Op.COPY, 'x')
        ops.cellwise('skip', Op.GT, 'b', 2.0)
        _newton(ops, unless=unless)
        ops.cellwise('e', Op.SUB, 'x', 'y')
        ops.cellwise('e', Op.ABS, 'e')
        ops.cellwise('stop1', Op.LT, 'e', 0.05)
    return ops


def _in_another_and_not_everywhere():
    return _in_another('skip', 5)


def _of_what_an_inner_loop_leaves():
    """Its last y, which no trip reads."""
    ops = _points('a x s', 'y', 'stop stop1')
    ops.cellwise('x', Op.ABS, 'a')
    ops.cellwise('s', Op.COPY, 0.0)
    with ops.repeated('stop', 3):
        with ops.repeated('stop1', 4):
            ops.cellwise('y', Op.MUL, 'x', 0.5)
            ops.cellwise('x', Op.COPY, 'y')
            ops.cellwise('stop1', Op.LT, 'y', 0.2)
        ops.cellwise('s', Op.ADD, 's', 'y')
        ops.cellwise('x', Op.ADD, 'x', 0.7)
        ops.cellwise('stop', Op.GT, 's', 0.9)
    return ops


def _by_what_the_trip_before_decided():
    """Which cells start the loop within.  Those that do not have the y of
    an earlier trip, or the one from ahead of the loop."""
    ops = _points('a x', 'b y', 'stop stop1 skip')
    ops.cellwise('b', Op.ABS, 'a')
    ops.cellwise('y', Op.ADD, 'a', 3.0)
    ops.cellwise('skip', Op.GT, 'a', 0.5)
    with ops.repeated('stop', 5):
        with ops.repeated('stop1', 3, 'skip'):
            ops.cellwise('b', Op.MUL, 'b', 0.75)
            ops.cellwise('y', Op.ADD, 'b', 1.0)
            ops.cellwise('stop1', Op.LT, 'b', 0.3)
        ops.cellwise('x', Op.ADD, 'x', 'y')
        ops.cellwise('skip', Op.GT, 'y', 1.4)
        ops.cellwise('stop', Op.LT, 'b', 0.1)
    return ops


def _until_an_inner_loop_ends():
    """x halved until it is between 0.2 and 0.4, which it is once."""
    ops = _points('a x', 'y d')
    ops.cellwise('x', Op.ABS, 'a')
    with ops.repeated('stop', 5):
        with ops.repeated('stop', 2):
            ops.cellwise('y', Op.MUL, 'x', 0.5)
            ops.cellwise('x', Op.COPY, 'y')
            ops.cellwise('d', Op.SUB, 'y', 0.3)
            ops.cellwise('d', Op.ABS, 'd')
            ops.cellwise('stop', Op.LT, 'd', 0.1)
    return ops


def _until_an_inner_loop_that_a_cell_may_not_start_ends():
    """Those that do not start it have the answer of the trip before, or the
    one from ahead of the loop."""
    ops = _points('a x', 'y', 'stop skip')
    ops.cellwise('x', Op.ABS, 'a')
    ops.cellwise('stop', Op.GT, 'x', 1.0)
    ops.cellwise('skip', Op.GT, 'a', 0.0)
    with ops.repeated('stop', 6):
        ops.cellwise('x', Op.ADD, 'x', 0.25)
        with ops.repeated('stop', 2, 'skip'):
            ops.cellwise('y', Op.MUL, 'x', 0.75)
            ops.cellwise('x', Op.COPY, 'y')
            ops.cellwise('stop', Op.LT, 'y', 0.6)
        ops.cellwise('skip', Op.GT, 'x', 0.9)
    return ops


def _whose_names_mean_something_else_behind_it():
    ops = _a_root()
    ops.cellwise('q', Op.DIV, 'b', 'x')
    ops.cellwise('d', Op.SUB, 'q', 'x')
    ops.cellwise('x', Op.ADD, 'x', 'd')
    return ops


def _whose_names_mean_something_else_in_some_elements():
    """The others read what the loop left."""
    ops = _points('a x y', 'b q d', flags='c')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops)
    ops.maximum('q', 'a', 'b', when='c')
    ops.cellwise('y', Op.COPY, 'q')
    return ops


def _whose_names_another_loop_takes(when='', unless=None):
    """The y there is x where that loop does not run, or a cell does not start
    it."""
    ops = _points('a x y', 'b q d', 'stop skip', flags='c')
    _square(ops)
    ops.cellwise('skip', Op.GT, 'a', 0.0)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops)
    ops.cellwise('y', Op.COPY, 'x')
    with ops.repeated('stop', 3, unless, when):
        ops.cellwise('q', Op.MUL, 'y', 0.5)
        ops.cellwise('d', Op.ADD, 'q', 0.25)
        ops.cellwise('y', Op.COPY, 'd')
        ops.cellwise('stop', Op.LT, 'd', 0.75)
    ops.cellwise('y', Op.ADD, 'y', 'q')
    return ops


def _whose_names_another_loop_takes_in_some_elements():
    return _whose_names_another_loop_takes('c')


def _whose_names_another_loop_takes_in_some_cells():
    return _whose_names_another_loop_takes(unless='skip')


def _as_often_as_the_kernel_is_told():
    ops = _points('a x', 'b q d', choices={'most': 9})
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops, limit='most', within=1e-9)
    return ops


def _with_a_number_a_column():
    """Each lane needs all of `w`: no copy of it is made on every trip."""
    ops = _points('', 'n', shapes={
        **{x: (40, 3) for x in ('A', 'X', 'N')}, 'w': (3,), 'v': (3,)})
    ops.temporaries += ['N']
    ops.cellwise('X', Op.COPY, 'A')
    with ops.repeated('stop', 9):
        ops.cellwise('N', Op.ADD, ('v', (1,)), ('w', (1,)))
        ops.cellwise('N', Op.ABS, 'N')
        ops.cellwise('N', Op.ADD, 'N', 2.0)
        ops.cellwise('X', Op.DIV, 'X', 'N')
        ops.cellwise('X', Op.MUL, 'X', ('v', (1,)))
        ops.cellwise('N', Op.ABS, 'X')
        ops.largest('n', 'N')
        ops.cellwise('stop', Op.LT, 'n', 0.05)
    return ops


def _with_a_choice_by_the_element():
    ops = _points('a x', 'b q d', flags='c')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    with ops.repeated('stop', 20):
        ops.cellwise('q', Op.DIV, 'b', 'x')
        ops.cellwise('q', Op.ADD, 'q', 'x')
        ops.cellwise('q', Op.MUL, 'q', 0.5)
        ops.cellwise('d', Op.MUL, 'x', 0.5)
        ops.cellwise('q', Op.SELECT, 'q', 'd', 'c')
        ops.cellwise('d', Op.SUB, 'q', 'x')
        ops.cellwise('d', Op.ABS, 'd')
        ops.cellwise('x', Op.COPY, 'q')
        ops.cellwise('stop', Op.LT, 'd', 1e-3)
    return ops


def _in_some_elements_alone():
    ops = _points('a x', 'b q d', flags='c')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops, when='c')
    ops.cellwise('b', Op.ADD, 'b', 'x')
    ops.cellwise('a', Op.COPY, 'b')
    return ops


def _whose_end_every_element_asks_for():
    """A condition that some elements alone decide is false in the others."""
    ops = _points('a x y', 'b q d', flags='c')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops, limit=4, when='c')
    ops.cellwise('y', Op.SELECT, 'x', 'b', 'stop')
    return ops


def _of_an_output_that_may_be_left_out():
    ops = _points('a x y', 'b q d', optional='x')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops)
    ops.cellwise('y', Op.COPY, 'b')
    return ops


def _by_a_condition_no_trip_changes():
    """One trip, or as many as there may be."""
    ops = _points('a x', 'd')
    with ops.repeated('stop', 4):
        ops.cellwise('d', Op.MUL, 'x', 0.5)
        ops.cellwise('x', Op.ADD, 'd', 'a')
        ops.cellwise('stop', Op.GT, 'a', 0.5)
    return ops


def _of_a_number_that_one_arm_forms():
    """A logarithm for the points whose choice of the trip before says so
    (`pir.arms`), which the next choice is made of."""
    ops = _points('a x', 'v', 'stop')
    ops.cellwise('stop', Op.GT, 'a', 0.0)
    with ops.repeated('stop', 5):
        ops.cellwise('v', Op.ABS, 'a')
        ops.cellwise('v', Op.LOG, 'v')
        ops.cellwise('x', Op.SELECT, 'a', 'v', 'stop')
        ops.cellwise('stop', Op.LT, 'x', -0.5)
    return ops


def _by_the_condition_of_another_loop():
    """That one runs for some elements alone, this one not in every cell."""
    ops = _points('a x y', 'b q d', by_cells='stop off', flags='c')
    _square(ops)
    ops.cellwise('x', Op.COPY, 1.0)
    _newton(ops, when='c')
    ops.cellwise('y', Op.COPY, 2.0)
    ops.cellwise('off', Op.GT, 'a', 0.5)
    _newton(ops, x='y', unless='off')
    return ops


LISTS = [_a_root, _of_few_points, _left_by_its_limit, _one_behind_the_other,
         _from_what_is_ahead_of_it, _from_the_callers_memory,
         _of_numbers_the_caller_has, _of_one_number_for_all_points,
         _sums_and_counts,
         _columns_of_a_point, _two_columns_of_eight_points,
         _cells_of_two_axes,
         _between_products, _where_no_other_condition_holds,
         _of_what_no_trip_reads, _in_another,
         _in_another_and_not_everywhere, _of_what_an_inner_loop_leaves,
         _by_what_the_trip_before_decided,
         _until_an_inner_loop_ends,
         _until_an_inner_loop_that_a_cell_may_not_start_ends,
         _whose_names_mean_something_else_behind_it,
         _whose_names_mean_something_else_in_some_elements,
         _whose_names_another_loop_takes,
         _whose_names_another_loop_takes_in_some_elements,
         _whose_names_another_loop_takes_in_some_cells,
         _as_often_as_the_kernel_is_told,
         _with_a_number_a_column, _with_a_choice_by_the_element,
         _in_some_elements_alone, _whose_end_every_element_asks_for,
         _of_an_output_that_may_be_left_out,
         _by_a_condition_no_trip_changes, _of_a_number_that_one_arm_forms,
         _by_the_condition_of_another_loop]


@pytest.mark.parametrize('arch,backend', TARGETS)
@pytest.mark.parametrize('stated', LISTS,
                         ids=lambda case: case.__name__.strip('_'))
def test_a_cell_has_what_its_own_trips_leave_it(stated, arch, backend):
    ops, races = stated(), []
    assert ops.wrong(arch, races, backend=backend) == {}
    assert races == []
    assert ops.trips > 1                        # and it was a loop


@pytest.mark.parametrize('arch,backend', TARGETS)
def test_every_pass_leaves_a_body_that_holds_together(arch, backend):
    """The text's own form is checked between the passes."""
    _in_another().build(arch, backend=backend, ir_debug='report')


@pytest.mark.parametrize('arch,backend,lanes', [
    ('sm_90', 'cuda', 8), ('sm_90', 'cuda', 16), ('gfx942', 'hip', 16),
    ('pvc', 'oneapi', 8)])
def test_however_many_points_a_lane_holds(arch, backend, lanes):
    """One that is done waits for the others, and stays as it is."""
    assert _a_root().wrong(arch, backend=backend, lanes_per_mult=lanes) == {}


# -- what the kernel looks like ---------------------------------------------- #

def _bodies(text):
    """The loops of `text` that a lane leaves for itself, one in another
    behind that; of each version of the kernel's body."""
    out = []
    for start in re.finditer(r'trip = [^;]*;\s*while \(true\) \{', text):
        depth, at = 1, start.end()
        while depth:
            depth += {'{': 1, '}': -1}.get(text[at], 0)
            at += 1
        out.append(text[start.end():at - 1])
    return out


@pytest.mark.parametrize('arch,backend', TARGETS)
@pytest.mark.parametrize('stated,loops', [
    (_a_root, 1), (_of_numbers_the_caller_has, 1),
    (_of_one_number_for_all_points, 1),
    (_with_a_number_a_column, 1), (_in_another, 2)],
    ids=lambda case: getattr(case, '__name__', '').strip('_'))
def test_what_the_trips_hand_on_stays_in_registers(stated, loops, arch,
                                                   backend):
    """No lane waits for another in the loop, and none goes to memory, the
    caller's numbers a point read ahead of it."""
    bodies = _bodies(stated().build(arch, backend=backend).get_kernel())
    assert bodies and len(bodies) % loops == 0
    for body in bodies:
        assert 'break;' in body
        assert not re.search(
            r'sync|barrier|shrMem|localmem|glb_|\bm\d+\b|\bv\d+\b',
            re.sub(r'//.*', '', body))


def test_a_refused_kernel_keeps_what_the_trips_hand_on(monkeypatch):
    """It goes without the passes that cost most (`Context.refused_past`),
    and not without those that leave the loop no barrier to need."""
    whole = Context.__init__

    def refused(self, *args, **options):
        whole(self, *args, **options)
        self.refused_past = 0
    monkeypatch.setattr(Context, '__init__', refused)
    ops = _a_root()
    assert not ops.wrong_in(ops.build('sm_90', multi_element='off'))


@pytest.mark.parametrize('arch,backend', TARGETS)
def test_a_lane_waits_for_no_row_but_its_own(arch, backend):
    """The last rows are of some lanes alone, where these are the wave's."""
    body, *_ = _bodies(_a_root().build(arch, backend=backend,
                                       lane_a_point=False).get_kernel())
    assert re.search(r'else \{\s*(v\w+) = true;\s*\}\s*if \(.*\b\1\b', body)


def _first_loop(ops):
    return next(op for op in legalize(ops.descriptions)
                if isinstance(op, RepeatDescr))


@pytest.mark.parametrize('stated,kept', [
    (_a_root, 1), (_sums_and_counts, 2), (_columns_of_a_point, 1),
    (_in_another, 1), (_whose_names_mean_something_else_behind_it, 1),
    (_whose_names_mean_something_else_in_some_elements, 2),
    (_whose_names_another_loop_takes, 1),
    (_whose_names_another_loop_takes_in_some_elements, 2),
    (_whose_names_another_loop_takes_in_some_cells, 2)],
    ids=lambda case: getattr(case, '__name__', '').strip('_'))
def test_a_cell_keeps_what_somebody_sees(stated, kept):
    """The rest is each trip's own: of x, q and d the root is left."""
    chosen = [op.dest.tensor for op in _first_loop(stated()).operations()
              if isinstance(op, ElementwiseDescr) and op.op is Op.SELECT]
    assert len({id(tensor) for tensor in chosen}) == kept


def test_what_nobody_reads_behind_a_loop_is_not_copied_into_it():
    """The cells that never start keep the d there is ahead of it, and no
    operation asks for it."""
    ops = _points('a x', 'd', 'stop skip')
    ops.cellwise('d', Op.ABS, 'a')
    ops.cellwise('x', Op.COPY, 'd')
    ops.cellwise('skip', Op.GT, 'a', 0.5)
    with ops.repeated('stop', 5, 'skip'):
        ops.cellwise('d', Op.MUL, 'x', 0.5)
        ops.cellwise('x', Op.COPY, 'd')
        ops.cellwise('stop', Op.LT, 'd', 0.1)
    ahead = legalize(ops.descriptions)
    ahead = ahead[:[isinstance(op, RepeatDescr) for op in ahead].index(True)]
    assert [op.dest.tensor.alias for op in ahead
            if 'd' in {view.tensor.alias for view in op.reads()}] == ['x']


def test_what_is_the_same_on_every_trip_is_computed_ahead():
    ops = legalize(_with_a_number_a_column().descriptions)
    loop, = [n for n, op in enumerate(ops) if isinstance(op, RepeatDescr)]
    read = {view.tensor.alias for op in ops[loop].body for view in op.reads()}
    assert not {'w', 'v'} & read
    assert {'w', 'v'} <= {view.tensor.alias for op in ops[:loop]
                          for view in op.reads()}


def test_how_often_it_may_run_is_among_what_a_loop_reads():
    from tensorforge.backend.instructions.control.repeat import RepeatedRegion
    ops = _as_often_as_the_kernel_is_told()
    built = ops.build(lanes_dispatch='off')
    region, = (instr for instr in built._sections[0].ir
               if isinstance(instr, RepeatedRegion))
    read, written = ({getattr(symbol.obj, 'alias', None) for symbol in those}
                     for those in (region.uses(), region.defs()))
    assert 'most' in read - written
    # Whoever calls the kernel may hold it as a constant.
    name = ops.tensors['most'].name
    assert f'const int32_t * {name},' in built.get_launcher()


def test_one_trip_is_counted():
    """How many there are is not known, so a rate of operations is a lower
    bound."""
    ops = _a_root()
    ahead = [op for op in ops.descriptions if not isinstance(op, RepeatDescr)]
    body = _a_root().descriptions[-1].body
    assert list_flops(ops.descriptions) == list_flops(ahead) + list_flops(body)
    assert list_flops(body) == 3 * 40          # and one division a point


# -- what rewrites a list ---------------------------------------------------- #

def _products_around(written=''):
    """T = X S, a loop that writes `written`, Q = A T."""
    ops = _points('', '', shapes={x: (8, 8) for x in 'AXSTQNY'})
    ops.shapes['stop'] = (8,)
    ops.temporaries += ['T', 'N', 'n']
    ops.shapes['n'] = (8,)
    ops.product('T', 'X', 'S')
    if written:
        with ops.repeated('stop', 5):
            ops.cellwise(written, Op.MUL, written, 0.5)
            ops.cellwise('N', Op.ABS, written)
            ops.largest('n', 'N')
            ops.cellwise('stop', Op.LT, 'n', 0.1)
    ops.product('Q', 'A', 'T')
    return ops


@pytest.mark.parametrize('written,exchanged', [
    ('', True), ('Y', True), ('A', False), ('X', False), ('S', False),
    ('T', False)])
def test_products_are_not_exchanged_past_a_loop_that_writes_them(written,
                                                                 exchanged):
    ops = _products_around(written)
    out = reassociate(ops.descriptions)
    assert any(new is not old for new, old in zip(
        out, ops.descriptions)) == exchanged
    assert ops.wrong('sm_90', reassociate_products=True) == {}


def _of_what_a_run_leaves(orders=5):
    """The loop reads each of the products ahead of it."""
    names = [f'W{n}' for n in range(orders)]
    ops = _points('', '', shapes={
        **{x: (24, 4) for x in ('X', 'N', *names)}, 'A': (24, 24),
        **{f'M{n}': (24, 4) for n in range(orders)}, 'n': (24,),
        'stop': (24,)}, constants='A')
    ops.temporaries += ['N', 'n', *names]
    for n, name in enumerate(names):
        ops.product(name, 'A', f'M{n}')
    ops.cellwise('X', Op.COPY, 1.0)
    with ops.repeated('stop', 6):
        for name in names:
            ops.cellwise('N', Op.MUL, 'X', 0.25)
            ops.cellwise('X', Op.ADD, 'N', name)
        ops.cellwise('N', Op.ABS, 'X')
        ops.largest('n', 'N')
        ops.cellwise('stop', Op.LT, 'n', 0.6)
    return ops


def test_what_a_launch_leaves_for_the_loop_of_the_next():
    assert _of_what_a_run_leaves().wrong('sm_90', fission=2) == {}


def _behind_a_chain(read, orders=5):
    """D1 = A D0, D2 = A D1 and so on, and a loop that reads the members
    `read` of the chain."""
    names = [f'D{n}' for n in range(orders + 1)]
    ops = _points('', '', shapes={
        **{x: (24, 4) for x in ('X', 'N', *names)}, 'A': (24, 24),
        'n': (24,), 'stop': (24,)}, constants='A')
    ops.temporaries += ['N', 'n', *names[1:]]
    for before, name in zip(names, names[1:]):
        ops.product(name, 'A', before)
    ops.cellwise('X', Op.COPY, 1.0)
    with ops.repeated('stop', 6):
        for n in read:
            ops.cellwise('N', Op.MUL, 'X', 0.25)
            ops.cellwise('X', Op.ADD, 'N', f'D{n}')
        ops.cellwise('N', Op.ABS, 'X')
        ops.largest('n', 'N')
        ops.cellwise('stop', Op.LT, 'n', 0.6)
    return ops


@pytest.mark.parametrize('read,merged', [
    ((5,), True), ((4, 5), True), ((1, 5), False), ((2,), False)])
def test_a_chain_is_merged_where_its_last_members_are_read(read, merged):
    """Merged, its members take two places in turn."""
    ops = _behind_a_chain(read)
    built = ops.build('sm_90', merge_variants=True)
    runs = [d for d in built.built._descr_list if isinstance(d, ForDescr)]
    assert [run.escaping for run in runs] == (
        [tuple(f'D{n}' for n in read)] if merged else [])
    assert ops.wrong_in(built) == {}


def test_a_group_of_elements_takes_no_loop():
    """One element a multiplication, whose lanes leave the loop."""
    ops = _between_products()
    built = ops.build('sm_90', multi_element='force')
    assert built._element_group is None
    assert 'loop that each cell leaves' in built._group_refusal
    assert ops.wrong_in(built) == {}


# -- what is refused, by name ------------------------------------------------ #

def _a_sum_over_the_points(ops):
    ops.shapes['s'] = ()
    ops.temporaries.append('s')
    ops.folded('s', 'x', 0, MaxOperator())
    ops.cellwise('stop', Op.LT, 'x', 0.1)


def _the_values_of_other_points(ops):
    ops.shapes.update({'X': (40, 40), 'Y': (40, 40)})
    ops.cellwise('Y', Op.ABS, 'X')
    ops.cellwise('X', Op.COPY, ('Y', (1, 0)))
    ops.cellwise('stop', Op.LT, 'x', 0.1)


def _a_product(ops):
    ops.shapes.update({'D': (40, 40), 'X': (40, 1), 'Y': (40, 1)})
    ops.product('Y', 'D', 'X')
    ops.cellwise('stop', Op.LT, 'x', 0.1)


def _a_condition_of_its_own(ops):
    ops.shapes.update({'c': ()})
    ops.flags.append('c')
    ops.versions['c'] = 0
    ops.shapes.update({'D': (40, 40), 'X': (40, 1), 'Y': (40, 1)})
    ops.product('Y', 'D', 'X', when='c')
    ops.cellwise('stop', Op.LT, 'x', 0.1)


@pytest.mark.parametrize('body,why', [
    (_a_sum_over_the_points, 'computes all of them, each from itself'),
    (_the_values_of_other_points, 'reads Y in other cells'),
    (_a_product, 'computes a cell from the cell'),
    (_a_condition_of_its_own, 'under no condition but the loop')],
    ids=lambda case: getattr(case, '__name__', '').strip('_'))
def test_what_a_cell_cannot_run_for_itself_is_refused(body, why):
    ops = _points('x', '')
    with ops.repeated('stop', 5):
        body(ops)
    with pytest.raises(NotImplementedError, match=why):
        ops.build('sm_90')


def test_an_element_leaves_no_loop_as_a_whole():
    ops = _points('x', '', shapes={'stop': (), 's': (), 'r': ()})
    ops.temporaries.append('s')
    with ops.repeated('stop', 5):
        ops.cellwise('s', Op.MUL, 'r', 0.5)
        ops.cellwise('stop', Op.LT, 's', 0.1)
    with pytest.raises(NotImplementedError, match='without axes'):
        ops.build('sm_90')


def test_the_explicit_vector_runs_no_such_loop():
    with pytest.raises(NotImplementedError, match='explicit vector'):
        _a_root().build('pvc', backend='esimd')

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The orders of a predictor as the trips of one loop
(`element_group.Series`, `Options.slot_series`).

In SeisSol's modal basis a derivative takes a row from rows of a higher
degree alone, and the functions are sorted by degree.  What the slot form
does for the second order is then the beginning of what it does for the
first, and so on: the text has the walk of the first alone, and every trip
leaves it where the order it reads ends.

Checked: which phases are a series and what ends one; who has the loop; that
the text has the walk once, reads no order back and writes to memory what the
text without the loop does; and the numbers against NumPy on the host oracle,
the padding of every column left as that text leaves it.  CPU only."""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest

import test_multi_element as me
import test_slot_carry as carry
from small_lists import Operations
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import Uniformity
from tensorforge.common.basic_types import Datatype
from tensorforge.common.options import parse_slot_series
from tensorforge.plan import element_group as eg
from tensorforge.plan.element_group import series as found
from tensorforge.plan.element_group import slots as planned

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

COLUMNS = 9


def _modes(order):
    """How many functions the basis of `order` has."""
    return order * (order + 1) * (order + 2) // 6


def _degree(mode):
    return next(n for n in range(mode + 1) if mode < _modes(n + 1))


def _operator(rows, seed):
    """Numbers where the column is of a higher degree than the row, most of
    them."""
    return np.array([[
        (1 + (3 * i + 5 * k + seed) % 7) / 4 if _degree(k) > _degree(i)
        and (i + 2 * k + seed) % 4 else 0.0
        for k in range(rows)] for i in range(rows)])


def _orders(change='', order=4, when=None, unread=False, twice=False,
            optional='', **how):
    """The state `Q` of an element, its derivatives `D1` to that of the last
    order, each by two operators from the one ahead mixed by the element's
    `S0` and `S1`, and their sum `I` -- but for the `change`.  `when`: under
    which condition the sum takes a derivative, by its number.  `unread`:
    nothing keeps the derivatives.  `twice`: with a second sum, `J`."""
    rows = [_modes(n) for n in range(order, 0, -1)]
    orders = range(1, order)
    numbers = {f'K{c}': _operator(rows[0], c) for c in (0, 1)}
    numbers['L0'] = numbers['K0'].copy()
    if change == 'a number of the last':
        numbers['L0'][0, 1] += 1.0
    if change == 'a number of the second':
        numbers['L0'][0, rows[2]] += 1.0
    if change == 'a row out of its own degree':
        numbers['K0'][5, 2] = 0.5
    if change == 'a row of zeros':
        for each in ('K0', 'K1', 'L0'):
            numbers[each][2, :rows[1]] = 0.0
    if change == 'rows of zeros in every order':
        for each in ('K0', 'K1', 'L0'):
            numbers[each][rows[2]:] = 0.0
    if change == 'its own column alone at first':
        numbers['K1'][:, :rows[-2]] = 0.0
    numbers['p'] = (1.0 + np.arange(2 * order).reshape(2, order)) / 8
    derivatives = [f'D{n}' for n in orders]
    mixed = [f'T{n}{c}' for n in orders for c in (0, 1)]
    ops = Operations(
        flags='a b c', constants='K0 K1 L0 p', numbers=numbers,
        temporaries=' '.join(mixed + (derivatives if unread else [])),
        optional=optional,
        stored={**{f'D{n}': ([0, 0], [rows[n], COLUMNS]) for n in orders},
                **({'S0': ([0, 0], [1, 1])}
                   if change == 'its own column alone at first' else {})},
        shapes={**{x: (rows[0], COLUMNS) for x in (
            'Q', 'I', 'J', 'A', *derivatives, *mixed)},
                **{x: (COLUMNS, COLUMNS) for x in ('S0', 'S1', 'R0')},
                **{x: (rows[0], rows[0]) for x in ('K0', 'K1', 'L0')},
                'p': (2, order)}, **how)
    when, last = when or {}, order - 1
    sums = 'IJ' if twice else 'I'
    for m, total in enumerate(sums):
        ops.scaled(total, 'Q', factor='p', at=(m, 0))
    for n in orders:
        ahead, reads, writes = (f'D{n - 1}' if n > 1 else 'Q'), (
            0, rows[n - 1]), (0, rows[n])
        here = {'when': 'c'} if change == 'under a condition' and (
            n == last) else {}
        first = 'L0' if n == {'a number of the last': last,
                              'a number of the second': 2}.get(change) else (
                                  'K0')
        star = 'R0' if change == 'another star' and n == last else 'S0'
        # By term the operator, the mixing matrix and the columns, None for
        # all of them.
        terms = [(first, star, None), ('K1', 'S1', None)]
        if change == 'its own column alone at first':
            terms = [('K1', 'S1', None), ('K0', 'S0', (0, 1))]
        for c, (_, small, own) in enumerate(terms):
            ops.windowed(f'T{n}{c}', ahead, small, rows=reads, columns=own,
                         inner=own, **here)
        for c, (operator, _, own) in enumerate(terms):
            ops.windowed(f'D{n}', operator, f'T{n}{c}', rows=writes,
                         columns=own, inner=reads, factor=('p', (1, n))
                         if c and change == 'a factor of its own' else None,
                         add=c > 0 or change == 'an order that adds'
                         and n == 2, **here)
        if change == 'added to' and n == 1:
            ops.windowed('D1', 'A', rows=writes, add=True)
        for m, total in enumerate(sums):
            ops.windowed(total, f'D{n}', rows=writes, factor=('p', (m, n)),
                         add=True, when=when.get(n, here.get('when', '')))
    return ops


def _built(ops, arch='sm_100a', **options):
    """The kernel in the slot form."""
    gen = ops.build(arch, backend='hip' if arch.startswith('gfx') else 'cuda',
                    **{**carry.SLOTS, 'slot_lines': 'off',
                       'slot_series': 'on', **options})
    group = gen.built._element_group
    assert group is not None, gen.built._group_refusal
    assert eg.plan_form(group) == 'slots'
    return gen


def _series(gen):
    return gen.built._element_group.lanes.series


# -- which phases ----------------------------------------------------------- #

def test_the_option_takes_nothing_else():
    assert [parse_slot_series(text) for text in ('AUTO', ' off ', 'on')
            ] == ['auto', 'off', 'on']
    with pytest.raises(ValueError, match='slot_series'):
        parse_slot_series('2')


@pytest.mark.parametrize('order', [3, 4, 5, 6])
def test_seissols_orders_are_the_trips_of_one_loop(order):
    """The master's predictor: every derivative, the state it starts from
    ahead of them.  A trip takes the walk as far as the order it reads has
    rows, and each part of it adds to the rows of a lower degree."""
    plan, section, _ = carry._plan('derivative', order, 's',
                                   slot_series='on')
    series = plan.series
    assert (series.first, series.trips) == (1, order - 1)
    assert list(series.phases) == [
        n for n, phase in enumerate(section.phases()) if phase.main]
    ends = [0, *(_modes(n) for n in range(2, order + 1))]
    assert [tuple(part) for part in series.parts] == [
        (low, high, order - 1 - n, tuple(range(_modes(n + 1))))
        for n, (low, high) in enumerate(zip(ends, ends[1:]))]
    # The first function is constant: no derivative takes it.
    assert series.rows == tuple(range(1, _modes(order - 1)))
    assert series.operand.alias == 'Q'
    # A row of the order ahead is free once the first of a higher degree adds
    # to the output's row that takes its place.
    assert series.held == _modes(order - 1)


#: What the change of `_orders` leaves of the series: the number of its first
#: phase and of its trips, or None.
CHANGES = {'': (1, 3), 'a row of zeros': (1, 3),
           'rows of zeros in every order': (1, 3),
           'its own column alone at first': (1, 3),
           'a number of the last': (1, 2), 'a number of the second': (2, 2),
           'another star': (1, 2), 'added to': (2, 2),
           'an order that adds': None, 'a factor of its own': None,
           'under a condition': (1, 2),
           'a row out of its own degree': (2, 2)}


@pytest.mark.parametrize('change', CHANGES)
def test_what_ends_a_series(change):
    """Another number, factor, operand or condition of a phase's, a second
    step into what the next one reads, one that adds to what is there, and an
    entry that the shorter order leaves out of what it shares with the
    longer."""
    series = _series(_built(_orders(change)))
    assert (series and (series.first, series.trips)) == CHANGES[change]


def test_a_phase_goes_on_from_the_rows_that_the_one_ahead_writes():
    """With the same lanes, shuffles and small operands, each number the same
    -- or it is none of the series."""
    plan, section, _ = carry._plan('derivative', 4, 's')
    first, second = (found._walk(section, section.phases()[n],
                                 plan.phases[n]) for n in (1, 2))
    assert found._goes_on(first, second)
    k = max(second.at)
    numbers, mixed = second.at[k]
    for changed in (dict(operand=first.operand), dict(shape=()), dict(at={}),
                    dict(at={**second.at, k: (numbers[1:], mixed)}),
                    dict(at={**second.at, k: (numbers, mixed[1:])}),
                    dict(at={n: second.at[n] for n in second.at if n != 3})):
        assert not found._goes_on(first, second._replace(**changed)), changed
    low, high = first.rows
    for rows in ((low + 2, high), (low, high - 1)):
        assert not found._goes_on(first._replace(rows=rows), second), rows


def test_a_row_has_its_register_until_it_is_read():
    """Where one row of the output adds up first, all those of the operand
    are still to be read."""
    series = _series(_built(_orders('rows of zeros in every order')))
    assert series.rows == tuple(range(1, _modes(3)))
    assert series.held == 1 + len(series.rows)


@pytest.mark.parametrize('changed', ['shift', 'part', 'first'])
def test_a_phase_of_shifted_columns_or_a_few_rows_at_a_time_is_none(changed):
    """What its lanes hold is not the column that the next one shuffles."""
    plan, section, _ = carry._plan('derivative', 4, 's')
    assert found.series_of(section, plan.phases).trips == 3
    plans = plan.phases
    if changed == 'shift':
        section = dataclasses.replace(section, steps=tuple(
            dataclasses.replace(step, products=tuple(
                dataclasses.replace(p, shift=1) for p in step.products))
            for step in section.steps))
    else:
        plans = tuple(each and dataclasses.replace(each, **{changed: 1})
                      for each in plans)
    assert found.series_of(section, plans) is None


@pytest.mark.parametrize('kernel,what,has', [
    ('4s', {'slot_series': 'on'}, True), ('4s', {'slot_series': 'off'}, False),
    ('4s', {'arch': 'sm_86', 'slot_series': 'on'}, True),
    ('4s', {'arch': 'gfx942', 'backend': 'hip', 'slot_series': 'on'}, True),
    ('4s', {'arch': 'sm_90a', 'slot_series': 'on'}, True),
    ('6s', {'arch': 'sm_90a'}, False), ('7s', {'arch': 'sm_90a'}, True),
    ('7s', {'arch': 'sm_90a', 'slot_series': 'off'}, False),
    ('7s', {'arch': 'sm_86'}, False),
    ('6d', {'arch': 'sm_90a'}, True), ('6d', {'arch': 'sm_100a'}, False),
    ('7s', {'arch': 'sm_100a'}, True)],
    ids=['on', 'off', 'sm_86', 'gfx942', 'sm_90a', 'short', 'long',
         'long-off', 'not-measured', 'sm_90a-between', 'sm_100a-between',
         'sm_100a-long'])
def test_who_has_the_loop(kernel, what, has):
    """Who asks for it; by itself what has more code without than the
    instruction cache holds, where that was measured."""
    plan, _, _ = carry._plan('derivative', int(kernel[0]), kernel[1], **what)
    assert (plan.series is not None) == has


@pytest.mark.parametrize('dtype,registers', [(Datatype.F32, 1),
                                             (Datatype.F64, 2)])
def test_how_much_code_the_orders_are(dtype, registers):
    """An order multiplies by the numbers of its two operators and, at each
    row that one of them takes, by the nine of a column of the small matrix
    ahead of it.  The columns of a row go to all lanes of the element, once
    for both, a register at a time."""
    group = _built(_orders(datatype=dtype), slot_series='off'
                   ).built._element_group
    count = 0
    for order in (4, 3, 2):
        taken = [np.count_nonzero(_operator(_modes(4), c)[
            :_modes(order - 1), :_modes(order)], axis=0) for c in (0, 1)]
        count += sum(t.sum() + COLUMNS * np.count_nonzero(t) for t in taken)
        count += registers * COLUMNS * np.count_nonzero(sum(taken))
    assert eg.slot_code(group.section, group.lanes.phases) == count


@pytest.mark.parametrize('shape,has', [('nodal', True), ('copied', False),
                                       ('bernstein', False)])
def test_whose_orders_are_a_series(shape, has):
    """The Taylor predictor of the nodal branch.  In the Bernstein basis each
    order has operators of its own."""
    plan, _, _ = carry._plan(shape, 4, 's', slot_series='on')
    assert (plan.series is not None) == has


def test_no_loop_that_no_register_file_takes(monkeypatch):
    """One that holds more numbers at once than a lane can name."""
    real = planned.series_of
    assert carry._plan('derivative', 4, 's', slot_series='on')[0].series
    monkeypatch.setattr(planned, 'series_of', lambda *each: (
        dataclasses.replace(real(*each), held=300)))
    assert carry._plan('derivative', 4, 's', slot_series='on')[
        0].series is None


@pytest.mark.parametrize('budget', ['off', 60, 90, 130, 10 ** 6])
@pytest.mark.parametrize('order,precision', [(4, 's'), (4, 'd'), (6, 's')])
def test_what_goes_round_is_what_a_later_trip_takes(order, precision,
                                                    budget):
    """Of the sum the rows that at least two trips add to, those of the
    third order and what lies with them in thirty-two bytes, as far as the
    lane has registers for them; without any there is the loop alone."""
    plan, section, _ = carry._plan('derivative', order, precision,
                                   slot_series='on', slot_carry=budget)
    held, passes = plan.carry, eg.slot_passes(section, plan.phases)
    assert len(held.keep) == len(held.late) == len(passes)
    orders = {step.dest.alias for step in section.steps
              if step.kind is eg.Kind.OPERATOR}
    names = [t.alias for t in held.tensors]
    assert not {names[n] for n, _ in held.round} & orders
    # Those first that the most trips add to.
    rows = sorted(i for _, i in held.round)
    assert rows == list(range(len(rows)))
    tile = 8 if precision == 's' else 4
    twice = {(names.index('I'), i)
             for i in range(-(-_modes(order - 2) // tile) * tile)}
    assert held.round <= twice
    if budget in ('off', 10 ** 6):
        assert held.round == (set() if budget == 'off' else twice)


def test_the_first_trip_finds_all_that_no_memory_has():
    """In a loop that starts from an order which nothing stores: in registers
    as well the rows of it that no later trip reads."""
    group = _built(_orders('a number of the second', unread=True,
                           twice=True)).built._element_group
    series, held = group.lanes.series, group.lanes.carry
    at = planned._in_series(group.section, series).start
    reads = eg.slot_passes(group.section, group.lanes.phases)[at].reads[
        id(series.operand)]
    assert reads > set(series.rows)
    assert {i for n, i in held.keep[at - 1]
            if held.tensors[n] is series.operand} == reads


# -- the text --------------------------------------------------------------- #

def _walks(text):
    """How many values the text brings to a lane by a shuffle."""
    return len(re.findall(r'gather<\d+>\(\w+, \w+\)', text))


@pytest.mark.parametrize('order,precision', [(4, 's'), (5, 'd')])
def test_the_walk_is_there_once(order, precision):
    """That of the first derivative, whatever order there is: nine words a
    row of the state, where the text without the loop has as many for each
    row of every order.  The loop is one of a constant number of trips that
    nothing unrolls."""
    looped, plain = (carry._built('derivative', order, precision,
                                  slot_series=how).get_kernel()
                     for how in ('on', 'off'))
    loops = re.findall(r'^ *#pragma unroll 1\n *for \(.*_order < (\d+);.*$',
                       looped, re.M)
    assert loops == [str(order - 1)]
    assert '_order' not in plain
    rows = [_modes(n) - 1 for n in range(2, order + 1)]
    more = _walks(plain) - _walks(looped)
    assert more == COLUMNS * sum(rows[:-1])


@pytest.mark.parametrize('order', [4, 6])
def test_the_work_counts_as_it_did(order):
    """What the trips compute, each part of the walk for those that take it.
    Not so in F64, where a row's sum has a factor of its own that the numbers
    fit an instruction with: each part takes it once."""
    looped, plain = (carry._built('derivative', order, 's',
                                  slot_series=how).metrics.emitted_flops
                     for how in ('on', 'off'))
    assert looped == plain


def _name(gen, alias):
    """That of tensor `alias` in the text."""
    return 'glb_' + next(m.tensor.name for outer in gen.descr_list
                         for d in outer.operations() for m in d.matrix_list()
                         if m.tensor.alias == alias)


def test_what_every_trip_needs_is_read_ahead_of_them():
    """The entries of the small operands, and the rows of the state that the
    trips behind the first have of the order ahead.  What the first takes
    besides it reads itself, behind a fence: the copy of the state has read
    that too, and ptxas would hold it for all of them."""
    gen = carry._built('derivative', 4, 's', slot_series='on')
    ahead, loop = gen.get_kernel().split('#pragma unroll 1\n')
    for n in range(3):
        star = _name(gen, f'star({n})') + '['
        assert star in ahead and star not in loop
    state = _name(gen, 'Q') + '['
    assert state in loop
    assert state not in ahead[ahead.rindex('__syncwarp();'):]


def test_what_goes_round_is_a_lanes_own(monkeypatch):
    """Of the element that the lane has: no pass over the program may take it
    for a number that all of them have."""
    loops, real = [], IRBuilder.for_
    monkeypatch.setattr(IRBuilder, 'for_', lambda self, *args, **how: (
        loops.append(real(self, *args, **how)) or loops[-1]))
    carry._built('derivative', 4, 's', slot_series='on')
    (loop,) = (each for each in loops if len(each.iter_args) > 1)
    assert {value.uniformity for value in (*loop.iter_args, *loop.results)
            } == {Uniformity.LANE}


def test_memory_is_given_what_it_was():
    """Each derivative and the sum once, and none of them read."""
    for order, precision in ((4, 's'), (4, 'd'), (6, 's')):
        looped, plain = (carry._built('derivative', order, precision,
                                      slot_series=how, slot_carry=10 ** 6)
                         for how in ('on', 'off'))
        for alias in ['I', *(f'dQ({n})' for n in range(order))]:
            stores, loads = carry._stored(looped, alias)
            assert loads == 0, (order, alias)
            assert stores == carry._stored(plain, alias)[0], (order, alias)


# -- the numbers ------------------------------------------------------------ #

PADDING = -7.25

#: Shape, order, precision, architecture, options.
ORACLE = [('derivative', order, precision, arch, options)
          for order, precision, arch, options in (
              (4, 's', 'sm_100a', {}), (4, 's', 'sm_90a', {}),
              (4, 's', 'sm_86', {}), (4, 'd', 'sm_90a', {}),
              (4, 's', 'sm_100a', {'slot_carry': 'off'}),
              (4, 's', 'sm_100a', {'slot_carry': 60}),
              (4, 'd', 'sm_100a', {'slot_carry': 10 ** 6}),
              (4, 's', 'sm_90a', {'slot_lines': 'on'}),
              (4, 'd', 'sm_100a', {'slot_lines': 'on'}),
              (5, 's', 'sm_90a', {'slot_lines': 'on', 'slot_carry': 90}),
              (6, 's', 'sm_100a', {'slot_lines': 'on'}),
              (6, 'd', 'sm_90a', {}))] + [
    ('nodal', 4, 's', 'sm_100a', {}),
    ('nodal', 6, 's', 'sm_90a', {'slot_lines': 'on'})]


@pytest.mark.oracle
@pytest.mark.parametrize(
    'shape,order,precision,arch,options', ORACLE,
    ids=['-'.join([f'{s}-o{o}{p}', a, *(f'{k}={v}' for k, v in w.items())])
         for s, o, p, a, w in ORACLE])
def test_every_output_and_the_padding(shape, order, precision, arch,
                                       options):
    """Over a group and seven elements more: NumPy's numbers, and where no
    operation computes any what the text without the loop leaves there."""
    import test_nodal_predictor_oracle as npo
    descrs = carry.SHAPES[shape](order, precision)
    left = []
    for how in ('on', 'off'):
        gen = me._generate(
            carry.SHAPES[shape](order, precision), carry._context(
                precision, arch, **{'slot_series': how, **options}))
        group = gen.built._element_group
        assert (group.lanes.series is not None) == (how == 'on')
        count = group.elements + 7
        tensors, inputs, scalars, after = me._on_the_oracle(
            gen, count, padding=lambda alias: PADDING)
        want = me._reference_all(descrs)(inputs, scalars)
        left.append({alias: after(tensors[alias]) for alias in want})
    masks = npo._written(descrs)
    assert want
    for alias, mask in ((alias, masks[alias]) for alias in want):
        looped, plain = (each[alias] for each in left)
        assert np.array_equal(looped[:, ~mask], plain[:, ~mask]), alias
        for e in range(count):
            ref = want[alias][e][mask]
            error = np.abs(looped[e][mask] - ref).max()
            assert error <= npo.TOLERANCE[precision] * (
                np.abs(ref).max() or 1.0), (alias, e, error)


#: What the sums take under conditions, what is kept nowhere, what an element
#: may leave out.
LISTS = {
    'plain': {}, 'two sums': {'twice': True},
    'unread': {'unread': True, 'twice': True},
    'one under a condition': {'when': {2: 'a'}},
    'each under its own': {'when': {1: 'a', 2: 'b', 3: 'c'}, 'twice': True},
    'all under one': {'when': {1: 'a', 2: 'a', 3: 'a'}},
    'unread from the second on': {'change': 'a number of the second',
                                  'unread': True, 'twice': True},
    'orders left out': {'optional': 'D1 D2 D3'},
    'a sum left out': {'optional': 'J D2', 'twice': True},
    **{change: {'change': change} for change in CHANGES if CHANGES[change]
       and change}}

WAYS = [('sm_90a', Datatype.F32, {'slot_lines': 'on'}),
        ('sm_100a', Datatype.F64, {'slot_lines': 'on'}),
        ('sm_100a', Datatype.F32, {}),
        ('sm_90a', Datatype.F32, {'slot_carry': 60}),
        ('sm_100a', Datatype.F32, {'slot_carry': 'off', 'slot_lines': 'on'}),
        ('gfx942', Datatype.F32, {})]


@pytest.mark.oracle
@pytest.mark.parametrize('arch,datatype,options', WAYS, ids=[
    '-'.join([a, d.name, *(f'{k}={v}' for k, v in w.items())])
    for a, d, w in WAYS])
@pytest.mark.parametrize('name', LISTS)
def test_every_list_gives_numpys_numbers(name, arch, datatype, options):
    """And no lane reads what another is writing."""
    ops = _orders(datatype=datatype, **LISTS[name])
    if arch.startswith('gfx') and (
            ops.optional or name == 'unread from the second on'):
        pytest.skip('an output left out is for CUDA, and what no memory has '
                    'for lanes with registers across the phases')
    gen, races = _built(ops, arch, **options), []
    assert _series(gen) is not None
    assert ops.wrong_in(gen, races, within=(
        1e-10 if datatype is Datatype.F64 else 2e-5)) == {}
    assert races == []

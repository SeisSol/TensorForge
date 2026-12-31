# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Orders of a chain that nothing stores (`element_group.unstored`), and the
corrector and the next step's predictor as one kernel.

A predictor computes each order's derivative from the order before, and the
time integral and the volume's part take them all.  Where no neighbor asks for
the derivatives, the nodal branch's kernel does not write them
(`gpu_derivative[1]`): several outputs read them, and the slot form holds them
from one phase to the next in registers, and in the warp's shared memory what
those do not take (`element_group.slot_orders`).

SeisSol corrects a cell by its faces, then predicts the next step from it.  In
one kernel, `gpu_step`, the corrected cell is the predictor's order 0,

    dQ(0) = the faces' sum;  dQ(0) += Q;  ...;  Q = the volume's part;
    Q += dQ(0)

and `Q` is read once and written once.

Checked: that this states the two kernels one after the other; which
intermediates are such orders and which are none, and that the section has the
phases it has where they are stored; that the plan has a place for every row a
later phase reads and is refused, with its reason, where they find none; that
the text stores the outputs once and nothing else; and every output against
NumPy, in the slot form and per element.  CPU only."""

from __future__ import annotations

import copy
import dataclasses
import functools
import re
from types import SimpleNamespace

import numpy as np
import pytest

import test_bernstein_predictor as bernstein
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
import test_slot_carry as carry
import test_slot_lines as lines
from harness.element_group import every
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')


# -- the statements --------------------------------------------------------- #

def _views(d):
    return [view for op in d['operations'] for view in
            (op['result'], *op['args'], op['linear']['alpha'])]


def _used(d):
    names = {view['name'] for view in _views(d)}
    return {**d, 'tensors': [t for t in d['tensors'] if t['name'] in names]}


def _unwritten(d):
    """`d` with the derivatives its own."""
    for tensor in d['tensors']:
        if tensor['name'].startswith('dQ('):
            tensor['flags']['temporary'] = True
            tensor['addressing'] = 'n*N+o&'
    return d


def _predictor(system='elastic', order=4, precision='s', stored=False):
    """The next step's predictor; `Q` is its order 0 where the derivatives
    are not stored."""
    d = bernstein._description(system, order, precision)
    if stored:
        return d
    assert d['operations'].pop(0)['result']['name'] == 'dQ(0)'
    return _used(_unwritten(d))


def _step(system='elastic', order=4, precision='s', stored=False):
    """The corrector and the next step's predictor."""
    first = corrector._summed(corrector._description(system, order,
                                                     precision))
    second = bernstein._description(system, order, precision)
    for view in _views(second) + second['tensors']:
        if view['name'].startswith('_'):
            view['name'] = 'next' + view['name']
    assert corrector._tensor(first, 'Q') == corrector._tensor(second, 'Q')
    *faces, total = first['operations']
    begins, *rest, volume = second['operations']
    assert total['result']['name'] == volume['result']['name'] == 'Q'
    # dQ(0) = the faces' sum; dQ(0) += Q, read from there on.
    total['result']['name'], total['linear']['add'] = 'dQ(0)', False
    ends = copy.deepcopy(begins)
    begins['linear']['add'] = [0, 1]
    for op in rest:
        for view in op['args']:
            view['name'] = 'dQ(0)' if view['name'] == 'Q' else view['name']
    # Q = the volume's part; Q += dQ(0).
    volume['linear']['add'], ends['linear']['add'] = False, [0, 1]
    ends['result']['name'], ends['args'][0]['name'] = 'Q', 'dQ(0)'
    own = {t['name'] for t in first['tensors']}
    d = {**second, 'operations': [*faces, total, begins, *rest, volume, ends],
         'tensors': first['tensors'] + [t for t in second['tensors']
                                        if t['name'] not in own]}
    return _used(d if stored else _unwritten(d))


def _kept(then, order=4):
    """The step with its time integral in an intermediate that the element's
    `I` is a copy of, as a kernel states it that reads the integral again:
    `then` in a second copy, `J`, or in a derivative of it."""
    d = _step(order=order)
    whole = corrector._tensor(d, 'I')
    for view in _views(d):
        view['name'] = 'integral' if view['name'] == 'I' else view['name']
    plain = d['operations'][-1]                     # Q += dQ(0)
    assert [view['name'] for view in plain['args']] == ['dQ(0)']
    again = plain if then == 'copy' else next(
        op for op in d['operations']
        if op['args'][0]['name'].startswith('kDivMTDegree('))
    d['tensors'] += [{**whole, 'name': 'integral', 'addressing': 'n*N+o&',
                      'flags': {**whole['flags'], 'temporary': True}},
                     {**whole, 'name': 'J', 'storage': corrector._tensor(
                         d, again['result']['name'])['storage']}]
    for name, op in (('I', plain), ('J', again)):
        op = copy.deepcopy(op)
        op['result']['name'], op['args'][-1]['name'] = name, 'integral'
        op['linear']['add'] = False
        d['operations'].append(op)
    return d


KERNELS = {'predictor': _predictor, 'step': _step}

#: The orders the fixtures hold both kernels at.
CASES = [('elastic', 4, 's'), ('elastic', 6, 's'), ('acoustic', 6, 's'),
         ('elastic', 6, 'd'), ('elastic', 8, 's')]
IDS = [f'{s}-o{o}{p}' for s, o, p in CASES]


@functools.lru_cache(maxsize=None)
def _section(kernel, system='elastic', order=4, precision='s', stored=False):
    """Cached: the tests only read it."""
    section, why = eg.classify(corrector._read(KERNELS[kernel](
        system, order, precision, stored)))
    assert section is not None, why
    return section


def _tensors(descrs):
    return {m.tensor.alias: m.tensor for d in descrs for op in d.operations()
            for m in d.matrix_list() if hasattr(m, 'tensor')}


@pytest.mark.parametrize('stored', [True, False],
                         ids=['stored', 'unstored'])
@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_step_is_the_two_kernels_one_after_the_other(
        system, order, precision, stored):
    """In NumPy, of any numbers."""
    first, second, both = (corrector._read(d) for d in (
        corrector._description(system, order, precision),
        bernstein._description(system, order, precision),
        _step(system, order, precision, stored)))
    rng = np.random.default_rng(order)
    given, scalars = {}, {}
    for alias, t in {**_tensors(first), **_tensors(second)}.items():
        lower, upper = t.bbox.lower(), t.bbox.upper()
        if not t.is_tmp:
            given[alias] = rng.standard_normal((2, *(
                int(hi) - int(lo) for lo, hi in zip(lower, upper))))
        if not lower:
            scalars[alias] = float(rng.standard_normal())
    corrected = me._reference_all(first)(given, scalars)
    want = {**corrected, **me._reference_all(second)(
        {**given, **corrected}, scalars)}
    got, masks = me._reference_all(both)(given, scalars), npo._written(both)
    assert sorted(got) == sorted(['I', 'Q'] + [
        f'dQ({n})' for n in range(order) if stored])
    for alias, mask in masks.items():
        assert np.abs(got[alias] - want[alias])[:, mask].max() <= 1e-12 * (
            np.abs(want[alias]).max()), alias


# -- which intermediates are orders ----------------------------------------- #

def _phases(section, but=()):
    """The tensors each phase's steps write, by alias, `but` those."""
    phases = [tuple([s.dest.alias for s in steps if s.dest.alias not in but]
                    for steps in (phase.main, phase.scales))
              for phase in section.phases()]
    return [phase for phase in phases if any(phase)]


@pytest.mark.parametrize('kernel', sorted(KERNELS))
@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_section_is_the_one_that_stores_them(kernel, system, order,
                                                 precision):
    """But that they are no output of it."""
    own, stored = (_section(kernel, system, order, precision, s)
                   for s in (False, True))
    orders = [f'dQ({n})' for n in range(kernel == 'predictor', order)]
    assert sorted({s.dest.alias for s in own.steps
                   if eg.unstored(s.dest)}) == orders
    assert not any(eg.unstored(s.dest) for s in stored.steps)
    assert sorted(t.alias for t in own.outputs) == ['I', 'Q']
    assert sorted(t.alias for t in stored.outputs) == sorted(
        ['I', 'Q'] + [f'dQ({n})' for n in range(order)])
    assert not any(b.tensor.alias in orders for b in own.inputs)
    copied = () if kernel == 'step' else ('dQ(0)',)
    assert _phases(own) == _phases(stored, copied)


def test_one_tensor_stands_for_an_order_in_every_classification():
    """The plan and the lowering each classify the description, and tell its
    tensors apart by identity."""
    descrs = corrector._read(_predictor())
    one, two = ([s.dest for s in eg.classify(descrs)[0].steps
                 if eg.unstored(s.dest)] for _ in range(2))
    assert one and all(a is b for a, b in zip(one, two, strict=True))
    # The intermediates of the description itself are what they were.
    assert all(t.is_tmp and not eg.unstored(t) for alias, t in
               _tensors(descrs).items() if alias.startswith('dQ('))


#: The operators of `_chain`, their numbers known to the generator.
NUMBERS = {'D': np.eye(20) + 2 * np.eye(20, k=3),
           'E': np.eye(20) - np.eye(20, k=-1)}


def _chain(change='', unread=False):
    """`T`, the derivative of `A` mixed, into the outputs `C`, and by its own
    derivative `P`: an order of a chain -- but for the `change`.  With one
    more intermediate ahead of it that nothing reads, where `unread`."""
    numbers = {name: each.copy() for name, each in NUMBERS.items()}
    if change == 'a row of zeros':
        numbers['D'][5] = 0.0
    ops = Operations(temporaries='T U V W' + ' F' * unread,
                     constants='D E', numbers=numbers,
                     shapes={**{x: (20, 9) for x in 'ABCFPTUVW'},
                             'M': (9, 9), 'D': (20, 20), 'E': (20, 20)})
    if unread:
        ops.product('F', 'E', 'B')
    if change == 'mixes nothing':
        ops.product('T', 'D', 'A')
    else:
        ops.product('U', 'A', 'M')
        ops.product('T', 'D', 'U',
                    rows=12 if change == 'rows assigned' else None)
    if change == 'added to':
        ops.product('T', 'E', 'B', add=True)
    ops.product('C', 'E', 'T')
    if change == 'beside what mixes nothing':
        ops.product('W', 'D', 'B')
        ops.product('C', 'E', 'W', add=True)
    if change == 'assigned twice':
        ops.product('W', 'B', 'M')
        ops.product('T', 'D', 'W')
    if change == 'one output':
        return ops
    ops.product('V', 'T', 'M')
    ops.product('P', 'D', 'V')
    if change == 'beside what mixes nothing':
        ops.product('P', 'E', 'W', add=True)
    if change == 'assigned again':
        ops.product('W', 'B', 'M')
        ops.product('T', 'D', 'W')
        ops.product('F', 'E', 'T')
    return ops


#: The changes of `_chain`: what is an order then, and the form that takes it.
CHAINS = {'': (['T'], 'slots'), 'added to': (['T'], 'slots'),
          'a row of zeros': (['T'], 'slots'), 'one output': ([], 'slots'),
          'assigned again': (['T'], 'slots'), 'assigned twice': ([], 'group'),
          'mixes nothing': ([], 'group'),
          'beside what mixes nothing': (['T'], 'element')}


@pytest.mark.parametrize('change', CHAINS)
def test_what_is_an_order_of_a_chain(change):
    """Not what one output reads, nor what no product has mixed: a lane
    computes that as an intermediate.  Of a name given to two values each by
    itself."""
    section, why = eg.classify(_chain(change).descriptions)
    assert section is not None, why
    assert sorted({s.dest.alias for s in section.steps
                   if eg.unstored(s.dest)}) == CHAINS[change][0]


def test_an_intermediate_of_two_phases_that_mixes_nothing_is_refused():
    """The phase into `C` computes it, and the one into `P` reads it: no
    order, and no memory holds it between them."""
    section, why = eg.classify(_chain('beside what mixes nothing'
                                      ).descriptions)
    assert section is not None and section.chained, why
    plan, why = eg.slots_plan(section, carry._context())
    assert plan is None and why == (
        'the phase into P: W, an intermediate it reads, is computed in '
        'another phase')


@pytest.mark.parametrize('unread', [False, True])
def test_a_row_nothing_assigns_is_read_by_no_section(unread):
    """The reason names the operation as the description counts it."""
    section, why = eg.classify(_chain('rows assigned', unread).descriptions)
    assert section is None
    assert why == f'operation {2 + unread} reads T where nothing wrote it'


@pytest.mark.oracle
@pytest.mark.parametrize('change', ['', 'one output', 'mixes nothing'])
def test_what_nothing_reads_is_not_computed(change):
    ops = _chain(change, unread=True)
    one, all_of_it = (eg.classify(x.descriptions)[0]
                      for x in (_chain(change), ops))
    assert ([s.dest.alias for s in one.steps]
            == [s.dest.alias for s in all_of_it.steps])
    assert one.gathered is all_of_it.gathered is False
    group = ops.build('sm_90', **carry.SLOTS).built._element_group
    assert eg.plan_form(group) == CHAINS[change][1]
    assert ops.wrong('sm_90', **carry.SLOTS) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('held', ['auto', 'off'])
@pytest.mark.parametrize('change', [*CHAINS, 'rows assigned'])
def test_the_chain_on_the_oracle(change, held):
    """With `T` in registers, and in shared memory."""
    ops, slots = _chain(change), dict(carry.SLOTS, slot_carry=held)
    group = ops.build('sm_90', **slots).built._element_group
    assert eg.plan_form(group) == CHAINS.get(change, [[], 'element'])[1]
    assert ops.wrong('sm_90', **slots) == {}
    if held == 'auto':
        assert ops.wrong('sm_90') == {}


# -- the plan --------------------------------------------------------------- #

def _plan(kernel, system='elastic', order=4, precision='s', stored=False,
          arch='sm_100a', **options):
    section = _section(kernel, system, order, precision, stored)
    return section, *eg.slots_plan(section, carry._context(
        precision, arch, **options))


#: Where the slot form has the registers.
HELD = [(kernel, *case) for kernel in sorted(KERNELS) for case in CASES[:3]]
HELD_IDS = [f'{k}-{s}-o{o}{p}' for k, s, o, p in HELD]


@pytest.mark.parametrize('kernel,system,order,precision', HELD, ids=HELD_IDS)
def test_every_row_a_later_pass_reads_is_held(kernel, system, order,
                                              precision):
    """From the pass before into the one that reads it."""
    section, plan, why = _plan(kernel, system, order, precision)
    assert plan is not None, why
    assert not plan.carry.lost
    passes = eg.slot_passes(section, plan.phases)
    orders = {id(t): n for n, t in enumerate(plan.carry.tensors)
              if eg.unstored(t)}
    read = [(z, orders[t], i) for z, each in enumerate(passes)
            for t, rows in each.reads.items() if t in orders for i in rows]
    assert {n for _, n, _ in read} == set(orders.values())
    assert len(orders) == order - (kernel == 'predictor')
    assert all((n, i) in plan.carry.keep[z - 1] for z, n, i in read)


#: Where it has not: at order 6 in double precision and at order 8 more than
#: a pass may come to, or than the option says; and where columns are not held
#: at all, all of them.
SHARED = [(kernel, *size, options) for kernel in sorted(KERNELS)
          for size, options in [
              (('elastic', 6, 'd'), {}), (('elastic', 8, 's'), {}),
              (('acoustic', 6, 's'), {'slot_carry': 90}),
              (('elastic', 4, 's'), {'slot_carry': 'off'}),
              (('elastic', 4, 's'), {'slot_carry': 'off', 'arch': 'sm_90a',
                                     'slot_lines': 'on'}),
              (('elastic', 4, 's'), {'arch': 'sm_86'})]]
SHARED_IDS = ['-'.join([k, s, f'o{o}{p}', *map(str, w.values())])
              for k, s, o, p, w in SHARED]


def _shared(kernel, system, order, precision, options):
    """`(section, plan, areas)`: the plan, and what the warp's shared memory
    holds by it."""
    section, plan, why = _plan(kernel, system, order, precision, **options)
    assert plan is not None, why
    return section, plan, eg.slot_areas(
        section, plan, carry._context(precision, **options), lambda t: 128)


def _found(plan, n, t):
    """The rows of tensor `t`, by `id`, that pass `n` finds in registers."""
    if plan.carry is None or not n:
        return set()
    return {i for m, i in plan.carry.keep[n - 1]
            if id(plan.carry.tensors[m]) == t}


@pytest.mark.parametrize('kernel,system,order,precision,options', SHARED,
                         ids=SHARED_IDS)
def test_what_the_registers_do_not_take_lies_in_shared_memory(
        kernel, system, order, precision, options):
    """Each order of which a pass reads a row that it does not find there, in
    whole accesses of sixteen bytes; blocks of one warp, for whose places an
    SM has room at least four times."""
    section, plan, areas = _shared(kernel, system, order, precision, options)
    passes = eg.slot_passes(section, plan.phases)
    orders = {id(s.dest): s.dest for s in section.steps
              if eg.unstored(s.dest)}
    want = {t for n, each in enumerate(passes) for t in orders
            if not {*each.reads.get(t, ()), *each.adds.get(t, ())}
            <= _found(plan, n, t)}
    places = {id(a.tensor): a for a in areas if eg.unstored(a.tensor)}
    assert set(places) == want != set()
    size, lanes = section.dtype.size(), plan.mapping
    for t, area in places.items():
        assert area.width * size == 16 and area.last == -1
        assert area.height % area.width == 0
        assert area.pitch >= area.height >= orders[t].bbox.sizes()[0]
        assert area.room >= area.pitch * min(lanes.width, 1 + lanes.lanes
                                             * lanes.elements)
    assert plan.warps == 1
    assert max(a.place + a.room for a in areas) * size * 4 <= (
        carry._context(precision, **options
                       ).target.hw.local_mem_size_per_sm)


@pytest.mark.parametrize('kernel,system,order,precision,options', SHARED,
                         ids=SHARED_IDS)
def test_no_two_lie_on_the_same_bytes_while_a_pass_reads_them(
        kernel, system, order, precision, options):
    section, plan, areas = _shared(kernel, system, order, precision, options)
    passes = eg.slot_passes(section, plan.phases)
    holds = [set() for _ in passes]
    for area in areas:
        t = id(area.tensor)
        reads = [n for n, each in enumerate(passes) if not {
            *each.reads.get(t, ()), *each.adds.get(t, ())}
            <= _found(plan, n, t)]
        begins = min(n for n, each in enumerate(passes) if t in each.assigns)
        for n in range(begins, max([area.last, *reads]) + 1):
            mine = set(range(area.place, area.place + area.room))
            assert not mine & holds[n]
            holds[n] |= mine


def test_a_pass_that_finds_what_it_reads_keeps_no_place(monkeypatch):
    """The registers hold the first four rows of an order: the third pass
    reads no others, and the next order, which the second pass computes once
    it has read, lies on the same bytes."""
    first, second = (lines._tensor(24, unstored=True) for _ in range(2))
    passes = [lines._pass(assigns=[(first, range(24))]),
              lines._pass(reads=[(first, range(8))],
                          assigns=[(second, range(24))]),
              lines._pass(adds=[(first, range(4))]),
              lines._pass(reads=[(second, range(4))])]
    held = frozenset((0, i) for i in range(4))
    areas = lines._areas(
        passes, [first, second], monkeypatch, held=eg.Carry(
            (held, held, held), (), 0, (first,),
            frozenset(map(id, (first, second)))))
    assert [(area.tensor, area.place) for area in areas] == [
        (first, 0), (second, 0)]


def test_a_place_from_the_pass_that_computes_it_to_the_last_that_reads_it(
        monkeypatch):
    """The first order is read by the two passes behind it.  The first of
    them computes the next, which has a place of its own; the second reads
    both and then computes the third, on their bytes."""
    orders = [lines._tensor(n, unstored=True) for n in (24, 20, 16)]
    passes = [lines._pass(**{
        'reads': [(order, range(8)) for order in orders[max(n - 2, 0):n]],
        'assigns': [(orders[n], range(16))] if n < 3 else []})
        for n in range(4)]
    first, second, third = lines._areas(
        passes, orders, monkeypatch,
        held=eg.Carry((frozenset(),) * 3, (), 0, (), frozenset(
            map(id, orders))))
    assert [area.tensor for area in (first, second, third)] == orders
    assert (first.place, second.place, third.place) == (0, first.room, 0)


NOWHERE = (', an order of the chain, is stored nowhere, and neither the '
           'registers a lane may hold across the phases '
           '(`Options.slot_carry`) nor the warp\'s shared memory take it '
           '(`slot_orders`)')


@pytest.mark.parametrize('what', ['', 'room', 'cuda', 'one element a warp'])
def test_no_slot_form_where_they_have_no_place(what, monkeypatch):
    """Where the shared memory of an SM does not take all of them so many
    times; under HIP; and in a warp of one element, a block of which has two
    warps."""
    options, case = {'slot_carry': 'off'}, ('step', 'elastic', 6, 'd')
    if what == 'room':
        # All but the largest have it.
        _, _, areas = _shared(*case, options)
        rooms = sorted(area.room for area in areas)
        assert rooms[-2] < rooms[-1]
        monkeypatch.setattr(every, 'SLOT_ORDER_BLOCKS', carry._context(
            ).target.hw.local_mem_size_per_sm // 8 // (rooms[-1] - 1))
    elif what == 'cuda':
        # Where a GPU of AMD would have room for them.
        case = ('step', 'elastic', 4, 's')
        monkeypatch.setattr(every, 'SLOT_ORDER_BLOCKS', 1)
        options.update(arch='gfx942', backend='hip')
    elif what:
        split = eg.split_mapping
        monkeypatch.setattr(every, 'split_mapping',
                            lambda lanes, columns, width:
                            split(lanes, columns, lanes))
    _, plan, why = _plan(*case, **options)
    if what:
        assert plan is None and why == f'dQ(0){NOWHERE}'
        _, plan, why = _plan(*case, stored=True, **options)
    assert plan is not None, why


@pytest.mark.parametrize('budget', [60, 130, 170, 250])
@pytest.mark.parametrize('kernel,system,order,precision', HELD, ids=HELD_IDS)
def test_the_rest_comes_to_no_more_than_the_orders(kernel, system, order,
                                                   precision, budget):
    """What memory holds too may come to as much as the pass with the most of
    the orders, or to the budget where that is more; the orders to the budget
    where the option states one, and to `SLOT_UNSTORED` where not."""
    def most(budget):
        section, plan, why = _plan(kernel, system, order, precision,
                                   slot_carry=budget)
        assert plan is not None, why
        passes = eg.slot_passes(section, plan.phases)
        orders = {n for n, t in enumerate(plan.carry.tensors)
                  if eg.unstored(t)}
        into = (frozenset(), *plan.carry.keep)
        alone = max(each.registers + sum(n in orders for n, _ in held)
                    for each, held in zip(passes, into))
        assert plan.registers == max(
            each.registers + len(held) for each, held in zip(passes, into)
            ) <= max(eg.SLOT_CARRY['sm_90'][section.dtype.size()]
                     if budget == 'auto' else budget, alone)
        return alone, max(each.registers for each in passes)
    alone, own = most(budget)
    assert alone <= max(own, budget)
    assert most('auto')[0] <= max(own, eg.SLOT_UNSTORED)


def test_the_orders_are_given_room_first(monkeypatch):
    """`R` and `S`, which are stored, and `T`, which is not, all from the pass
    that reads the ones and computes the other into the next, which has room
    for two of them."""
    ops = Operations(temporaries='T U V W X', constants='D E',
                     numbers=NUMBERS, shapes={
                         **{x: (20, 9) for x in 'ACPRSTUVWX'},
                         'M': (9, 9), 'D': (20, 20), 'E': (20, 20)})
    steps = 'UAM RDU XRM SDX VSM VRM TDV CET CES CER WTM PDW'.split()
    for n, (dest, *factors) in enumerate(steps):
        ops.product(dest, *factors, add=any(
            before[0] == dest for before in steps[:n]))
    section, why = eg.classify(ops.descriptions)
    assert section is not None, why

    def held(plan):
        """The tensors of which rows are held into each pass."""
        return [{plan.carry.tensors[n].alias for n, _ in into}
                for into in (frozenset(), *plan.carry.keep)]
    context = carry._context('d', 'sm_90', slot_carry=10 ** 6)
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    own = [each.registers for each in eg.slot_passes(section, plan.phases)]
    full = held(plan).index({'R', 'S', 'T'})
    room = max(n + 2 * 20 * ('T' in into) for n, into in zip(own, held(plan)))
    assert own[full] + 2 * 40 <= room < own[full] + 2 * 60
    monkeypatch.setattr(every, 'SLOT_UNSTORED', room)
    plan, why = eg.slots_plan(section, carry._context('d', 'sm_90',
                                                      slot_carry=room))
    assert plan is not None, why
    assert 'T' in held(plan)[full] and len(held(plan)[full]) == 2


def test_an_order_whose_lanes_change_is_lost(monkeypatch):
    """Two passes that read it from another first column on: a lane's column
    of it is another in each, and no memory has it."""
    moved = SimpleNamespace(bbox=SimpleNamespace(lower=lambda: [0, 0]),
                            unstored=True)
    passes = [eg.SlotPass({id(moved): {0, 1}}, {}, {}, first, 0)
              for first in (0, 9)]
    monkeypatch.setattr(every, 'slot_passes', lambda *_: passes)
    monkeypatch.setattr(every, 'slot_widths', lambda *_: (4,))
    section = SimpleNamespace(
        dtype=Datatype.F32, by_rows=(), chained=True, steps=[SimpleNamespace(
            products=(), dest=moved, reads=lambda: [moved])])
    held = eg.slot_carry(section, (), carry._context())
    assert held.lost == {id(moved)}
    plans = [SimpleNamespace(mapping=eg.split_mapping(9, 9, 32))]
    assert eg.slot_orders(section, plans, held, carry._context()) is None


@pytest.mark.parametrize('kernel,first', [('predictor', 'dQ(1)'),
                                          ('step', 'dQ(0)')])
def test_the_other_forms_leave_it(kernel, first):
    """The lanes form reads an order from memory; to the warp form and the
    tile it is a chained section as another."""
    section = _section(kernel)
    lanes, warp, tile = (eg.fill(section, me._context(
        arch, 's', **options), **form)[1] for arch, options, form in (
            ('sm_90a', corrector.LANES, {}), ('sm_90a', corrector.WARP, {}),
            ('sm_100a', corrector.TILE, {'form': 'tile'})))
    assert lanes == (f'{first}, an order of the chain, is stored nowhere, and '
                     f'the lanes form reads the orders before from memory')
    assert warp == tile and warp.startswith('a chained section is the lanes')


def test_a_predictor_that_stores_no_order_is_a_kind_of_its_own():
    """`summed`, and the one that stores them `added`; the step, which mixes
    what its operators compute and goes on with the chain, is `joined`
    either way."""
    kinds = {(kernel, stored): eg.lanes_only_kind(_section(kernel,
                                                           stored=stored))
             for kernel in ('predictor', 'step') for stored in (False, True)}
    assert kinds == {('predictor', False): 'summed',
                     ('predictor', True): 'added',
                     ('step', False): 'joined',
                     ('step', True): 'joined'}


@pytest.mark.parametrize('system,order,precision,arch,form', [
    ('elastic', 4, 's', 'sm_100a', 'slots'),
    ('elastic', 6, 's', 'sm_100a', 'slots'),
    ('acoustic', 6, 's', 'sm_100a', 'slots'),
    ('elastic', 6, 'd', 'sm_100a', 'slots'),
    ('elastic', 8, 's', 'sm_100a', 'slots'),
    ('elastic', 4, 's', 'sm_90a', 'slots'),
    ('elastic', 6, 's', 'sm_90a', 'slots'),
    ('acoustic', 6, 's', 'sm_90a', 'slots'),
    ('elastic', 8, 's', 'sm_90a', 'element'),
    ('elastic', 4, 's', 'sm_86', 'element')])
def test_auto_takes_the_predictor_by_rows_of_its_own(
        system, order, precision, arch, form):
    """By the rows of its kind, and where none holds the per-element
    kernel."""
    context = me._context(arch, precision, multi_element='auto')
    section = _section('predictor', system, order, precision)
    group, why = eg.auto_plan(section, context)
    assert eg.plan_form(group) == form
    if form == 'slots':
        assert eg.lanes_only_choice(section, context).kind == 'summed'
    else:
        assert eg.LANES_ONLY_KINDS['summed'] in why


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_auto_takes_the_step_of_the_elements_that_were_measured(arch):
    """A chain that mixes an intermediate has rows of its own (`joined`), of
    an elastic element's nine columns: with its orders stored, too."""
    context = me._context(arch, 's', multi_element='auto')
    for stored in (False, True):
        group, why = eg.auto_plan(_section('step', stored=stored), context)
        assert why == '' and eg.plan_form(group) == 'slots'
        assert eg.lanes_only_kind(group.section) == 'joined'
        group, why = eg.auto_plan(
            _section('step', 'acoustic', 6, stored=stored), context)
        assert group is None and why.endswith('(`LANES_ONLY_CHOICES`)')


# -- the text --------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def _built(kernel, system='elastic', order=4, precision='s', stored=False,
           options=()):
    return me._generate(corrector._read(KERNELS[kernel](
        system, order, precision, stored)), carry._context(
            precision, **dict(options)))


@pytest.mark.parametrize(
    'kernel,system,order,precision', HELD + [
        ('predictor', 'elastic', 6, 'd'), ('step', 'elastic', 6, 'd')],
    ids=[*HELD_IDS, 'predictor-elastic-o6d', 'step-elastic-o6d'])
def test_the_outputs_are_stored_once_and_the_orders_nowhere(
        kernel, system, order, precision):
    """The time integral is never read, and by the step the cell once."""
    gen, rows = _built(kernel, system, order, precision), corrector.BASIS[
        order]
    assert carry._stored(gen, 'I') == (rows, 0)
    stores, loads = carry._stored(gen, 'Q')
    assert stores == rows
    if kernel == 'step':
        assert loads == -(-rows // 8) * 8       # in whole accesses
    tensors = _tensors(gen.descr_list)
    for n in range(kernel == 'predictor', order):
        assert carry._stored(gen, f'dQ({n})') == (0, 0)
        assert f'glb_{tensors[f"dQ({n})"].name}' not in gen.get_kernel()


def test_the_step_that_stores_them_stores_each_once():
    gen = _built('step', order=6, stored=True)
    assert carry._stored(gen, 'Q') == (56, 56)
    assert carry._stored(gen, 'I') == (56, 0)
    for n in range(6):
        height = (6 - n) * (7 - n) * (8 - n) // 6
        stores, loads = carry._stored(gen, f'dQ({n})')
        assert stores == height and (loads == 0 or n == 0)


def test_a_row_neither_stored_nor_held_is_an_error(monkeypatch):
    plan = eg.slot_carry

    def forgetful(*given):
        held = plan(*given)
        return dataclasses.replace(held, keep=tuple(
            frozenset() for _ in held.keep), late=held.keep)
    monkeypatch.setattr(every, 'slot_carry', forgetful)
    with pytest.raises(InternalError, match='which nothing stores, no '
                                            'register holds and no shared'):
        me._generate(corrector._read(_predictor()), carry._context())


def test_an_order_that_lies_in_no_place_is_an_error(monkeypatch):
    """Where others do."""
    plan = eg.slot_orders
    monkeypatch.setattr(every, 'slot_orders', lambda *given: plan(*given)[1:])
    with pytest.raises(InternalError, match='which nothing stores, no '
                                            'register holds and no shared'):
        me._generate(corrector._read(_predictor()),
                     carry._context(slot_carry='off'))


@pytest.mark.parametrize('kernel,system,order,precision,options', SHARED,
                         ids=SHARED_IDS)
def test_every_number_is_written_there_once(kernel, system, order, precision,
                                            options):
    """Each access of a place once a lane, and those of the rows that a later
    pass adds to once more: the step adds the element's own to its order 0,
    and every order to the integral."""
    gen = _built(kernel, system, order, precision,
                 options=tuple(options.items()))
    section, plan, areas = _shared(kernel, system, order, precision, options)
    stores = [int(n) for n in re.findall(
        r'(?m)^\s*\*\(tensorforge::VectorT<\w+, (\d+)>\*\)&\w+_a\[[^\n]*\] = ',
        gen.get_kernel())]
    size = gen.built._element_group.section.dtype.size()
    assert {n * size for n in stores} == {16}
    passes = eg.slot_passes(section, plan.phases)
    assert len(stores) == sum(
        area.height * size // 16 + sum(
            len({i * size // 16 for i in each.adds.get(id(area.tensor), ())})
            for each in passes) for area in areas)


# -- the numbers ------------------------------------------------------------ #

#: What the padding holds before the kernel runs.
PADDING = -7.25


def _judged(gen, count, precision, padding_kept):
    """The kernel over `count` elements against NumPy; the cells that no
    operation names hold what they held, where the form does not zero them
    (`padding_kept`), and zero where it writes an output by the line."""
    tensors, inputs, scalars, after = me._on_the_oracle(
        gen, count, padding=lambda alias: PADDING)
    descrs = gen.descr_list
    want = me._reference_all(descrs)(inputs, scalars)
    masks, unused = npo._written(descrs), me._padding_cells(gen)
    lines = me._by_the_line(gen)
    assert {'I', 'Q'} <= set(want)
    for alias in want:
        got, mask = after(tensors[alias]), masks[alias]
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            error = np.abs(got[e][mask] - ref).max() / scale
            assert error <= npo.TOLERANCE[precision], (alias, e, error)
        assert not padding_kept or (got[:, unused[alias]] == (
            0.0 if alias in lines else PADDING)).all(), alias


ORACLE = [(*case, False, {}) for case in HELD] + [
    (*case, False, options) for *case, options in SHARED] + [
    ('step', 'elastic', 4, 's', True, {}),
    ('step', 'elastic', 6, 'd', True, {}),
    ('step', 'acoustic', 6, 's', True, {}),
    ('step', 'elastic', 4, 's', True, {'slot_carry': 'off'}),
    ('step', 'elastic', 4, 's', False, {'arch': 'sm_90a', 'slot_carry': 60,
                                        'slot_lines': 'auto'}),
    ('predictor', 'elastic', 4, 's', False, {'slot_carry': 60})]


@pytest.mark.oracle
@pytest.mark.parametrize(
    'kernel,system,order,precision,stored,options', ORACLE,
    ids=['-'.join([k, s, f'o{o}{p}', *(['stored'] if t else []),
                   *map(str, w.values())]) for k, s, o, p, t, w in ORACLE])
def test_every_output_in_the_slot_form(kernel, system, order, precision,
                                       stored, options):
    gen = _built(kernel, system, order, precision, stored,
                 tuple(options.items()))
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots'
    _judged(gen, group.elements + 7, precision, True)


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['slots', 'element'])
@pytest.mark.parametrize('then', ['copy', 'derivative'])
def test_the_integral_read_again(then, form):
    """Each scaled copy adds an order to it, and the next copy of it reads
    the sum with the last."""
    gen = me._generate(corrector._read(_kept(then)), carry._context()
                       if form == 'slots' else me._context('sm_90', 's'))
    group = gen.built._element_group
    assert eg.plan_form(group) == form
    _judged(gen, 5 if group is None else group.elements + 7, 's',
            form == 'slots')


@pytest.mark.oracle
@pytest.mark.parametrize('stored', [True, False],
                         ids=['stored', 'unstored'])
@pytest.mark.parametrize('kernel,system,order,precision', [
    ('step', 'elastic', 4, 's'), ('step', 'acoustic', 6, 's'),
    ('predictor', 'elastic', 4, 's')])
def test_every_output_per_element(kernel, system, order, precision, stored):
    gen = me._generate(
        corrector._read(KERNELS[kernel](system, order, precision, stored)),
        me._context('sm_90', precision))
    assert gen.built._element_group is None
    _judged(gen, 5, precision, False)

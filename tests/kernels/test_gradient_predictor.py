# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A predictor that takes the derivatives along the reference axes to the
physical ones ahead of the exchange between the lanes.

SeisSol hands an element one matrix a reference axis, `star(d)`, each a sum
over the physical axes: nine numbers of the geometry times the system's matrix
along each, `star(d) = sum_i metric[d, i] jac(i)`.  Stated by those,

    dQ(n + 1) = sum_i (sum_d metric[d, i] K_d dQ(n)) jac(i),

a lane of the slot form computes the gradient of the one quantity it holds,
and a physical axis brings a row one other quantity: three shuffles a row
where `star(d)` takes five.

Checked: an entry of an element's matrix as the factor of a copy, and what is
none; the shuffles, one an axis and row, planned operand by operand
(`element_group._tables_apart`); the rows of the gradient computed a few at a
time (`Options.slot_part`), what a lane then holds, and that it reads nothing
twice for it; and every output against NumPy over SeisSol's own statement, in
the slot form and per element.  CPU only."""

from __future__ import annotations

import copy
import functools

import numpy as np
import pytest

import test_bernstein_predictor as bernstein
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
import test_slot_carry as carry
from harness.element_group import every
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.common.options import parse_slot_part
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

#: The quantity whose derivative enters another's rate, and along which axis:
#: of the stresses xx yy zz xy yz xz and the velocities, of the pressure and
#: the velocities.
AXES = {
    'elastic': {(6, 0): 0, (7, 0): 1, (8, 0): 2, (6, 1): 0, (7, 1): 1,
                (8, 1): 2, (6, 2): 0, (7, 2): 1, (8, 2): 2, (6, 3): 1,
                (7, 3): 0, (7, 4): 2, (8, 4): 1, (6, 5): 2, (8, 5): 0,
                (0, 6): 0, (3, 6): 1, (5, 6): 2, (3, 7): 0, (1, 7): 1,
                (4, 7): 2, (5, 8): 0, (4, 8): 1, (2, 8): 2},
    'acoustic': {(1, 0): 0, (2, 0): 1, (3, 0): 2, (0, 1): 0, (0, 2): 1,
                 (0, 3): 2}}

#: The rows of all derivatives past the first, by order.
ROWS = {order: sum(n * (n + 1) * (n + 2) // 6 for n in range(1, order))
        for order in (4, 6)}


# -- the statement ---------------------------------------------------------- #

def _view(name, rows, columns, indices):
    return {'name': name, 'bbox': [[0, 0], [rows, columns]],
            'indices': list(indices), 'offset': [0, 0], 'offset_from': None,
            'sliced': False}


def _entry(name, at):
    """One entry of a matrix: a view over no axis."""
    return {'name': name, 'bbox': [[], []], 'indices': [], 'offset': list(at),
            'offset_from': None, 'sliced': True}


def _step(dest, args, factor, add):
    """`dest (+)= factor args`, a copy of one or the product of two."""
    target = [[0, 1]] if len(args) == 1 else [[0, -1], [-1, 1]]
    return {'type': 'multilinear', 'result': copy.deepcopy(dest),
            'args': args, 'condition': [], 'target': target,
            'linear': {'add': [0, 1] if add else False, 'alpha': factor},
            'permute': [[0, 1]] * len(args)}


def _description(system='elastic', order=4, precision='s'):
    """SeisSol's predictor, stated by the geometry and the system's
    matrices."""
    given = bernstein._description(system, order, precision)
    tensors = {t['name']: t for t in given['tensors']}
    axes, star = AXES[system], tensors['star(0)']
    assert {tuple(e) for e in star['storage']['entries']} == set(axes)
    size = star['storage']['shape'][0]
    one = given['operations'][0]['linear']['alpha']
    assert tensors[one['name']]['values']['data'] == [[[], 1.0]]
    temporary = next(t for t in given['tensors'] if t['flags']['temporary'])

    def add(like, name, shape, **storage):
        tensors[name] = {**copy.deepcopy(like), 'name': name, 'storage': {
            'type': 'bbox', 'shape': shape, 'sizes': shape, 'start': [0, 0],
            **storage}}

    add(star, 'metric', [3, 3])
    for i in range(3):
        cells = sorted((c for c in axes if axes[c] == i),
                       key=lambda c: c[::-1])
        tensors[f'jac({i})'] = {**copy.deepcopy(star), 'name': f'jac({i})',
                                'storage': {'type': 'spp',
                                            'shape': [size, size],
                                            'entries': list(map(list, cells))}}
    steps, mixed = [], {}
    for op in given['operations']:
        last = op['args'][-1]['name']
        if last.startswith('star('):
            mixed[op['result']['name']] = (op['args'][0]['name'],
                                           int(last[5:-1]))
            continue
        if last not in mixed:
            steps.append(op)
            continue
        # dQ(n) (+)= K_axis (source star(axis)): the derivative alone.
        (source, axis), dest = mixed[last], op['result']
        n, rows = int(dest['name'][3:-1]), dest['bbox'][1][0]
        along, grad = [[_view(f'{what}({n},{i})', rows, size, 'kp')
                        for i in range(3)] for what in ('along', 'grad')]
        add(temporary, along[axis]['name'], [rows, size])
        steps.append(_step(along[axis], [
            op['args'][0], {**op['args'][1], 'name': source}],
            op['linear']['alpha'], False))
        if axis < 2:
            continue
        for i in range(3):
            add(temporary, grad[i]['name'], [rows, size])
            steps += [_step(grad[i], [along[d]], _entry('metric', (d, i)),
                            d > 0) for d in range(3)]
        steps += [_step(dest, [_view(f'grad({n},{i})', rows, size, 'kq'),
                               _view(f'jac({i})', size, size, 'qp')], one,
                        i > 0) for i in range(3)]
    used = {view['name'] for op in steps
            for view in (op['result'], *op['args'], op['linear']['alpha'])}
    return {**given, 'operations': steps,
            'tensors': [t for t in tensors.values() if t['name'] in used]}


@functools.lru_cache(maxsize=None)
def _section(system='elastic', order=4, precision='s', stated='gradient'):
    """The section of the predictor, or of SeisSol's own statement of it --
    cached: the tests only read it."""
    how = _description if stated == 'gradient' else bernstein._description
    section, why = eg.classify(corrector._read(how(system, order, precision)))
    assert section is not None, why
    return section


def _context(precision='s', arch='sm_100a', **options):
    return carry._context(precision, arch, **options)


@functools.lru_cache(maxsize=None)
def _built(system='elastic', order=4, precision='s', arch='sm_100a',
           options=()):
    gen = me._generate(corrector._read(_description(system, order, precision)),
                       _context(precision, arch, **dict(options)))
    return gen


def _slots(**options):
    gen = _built(options=tuple(options.items()))
    assert eg.plan_form(gen.built._element_group) == 'slots'
    return gen


# -- a number of the element's own ------------------------------------------ #

def _scaled(dest='C', numbers=None, **given):
    """`dest = A S[2, 1]`, as the generator takes it."""
    ops = Operations(numbers=numbers, **given)
    ops.scaled(dest, 'A', 'S', (2, 1))
    return ops


@pytest.mark.parametrize('given,own', [
    ({}, True), ({'constants': 'S'}, False), ({'temporaries': 'S'}, False),
    ({'cells': {'S': [(0, 0), (2, 1)]}}, False)],
    ids=['own', 'shared', 'intermediate', 'sparse'])
def test_what_is_a_number_of_the_element_s_own(given, own):
    """One entry of a dense matrix that every element has of its own -- not of
    one the batch shares, nor the kernel's, nor stored by its entries."""
    view = _scaled(**given).descriptions[0].ops[1]
    assert eg.own_number(view) == own
    section, why = eg.classify(_scaled(**given).descriptions)
    assert (section is not None) == own, why
    assert own or 'scales by S, which is no scalar' in why


def test_a_whole_matrix_and_a_scalar_are_none():
    ops = Operations(shapes={'s': ()})
    assert not eg.own_number(ops._view('S'))
    assert not eg.own_number(ops._view('s'))


def test_a_number_of_another_type_is_none():
    ops = _scaled()
    ops.tensors['S'].datatype = Datatype.F32
    assert eg.classify(ops.descriptions)[0] is None


def test_a_number_the_description_holds_is_the_entry_s():
    numbers = np.arange(64.0).reshape(8, 8)
    ops = _scaled(constants='S', numbers={'S': numbers})
    assert eg.known_number(ops.descriptions[0].ops[1]) == numbers[2, 1]
    alone = Operations(constants='s', shapes={'s': ()},
                       numbers={'s': np.array(5.0)})
    assert eg.known_number(alone._view('s')) == 5.0


@pytest.mark.oracle
@pytest.mark.parametrize('arch', ['sm_90', 'gfx942', 'gfx1100'])
@pytest.mark.parametrize('whose', ['own', 'shared', 'known'])
def test_a_copy_scaled_by_an_entry_per_element(arch, whose):
    """Of the entry its view names, not the matrix's first: of an element's
    matrix, of one the batch shares, and of one the generator is told."""
    numbers = {'S': np.arange(1.0, 65.0).reshape(8, 8)}
    ops = Operations(constants='' if whose == 'own' else 'S',
                     numbers=numbers if whose == 'known' else None)
    ops.scaled('C', 'A', 'S', (2, 1))
    ops.scaled('C', 'B', 'S', (0, 3), add=True)
    ops.product('C', 'A', 'B', add=True, factor=('S', (4, 5)))
    assert ops.wrong(arch) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('whose', ['own', 'known'])
@pytest.mark.parametrize('form', ['slots', 'lanes'])
def test_a_copy_scaled_by_an_entry_in_the_lanes_forms(form, whose):
    """Two entries of one matrix, into the intermediate that a product mixes,
    or that an operator takes on; and two more of a matrix whose numbers the
    description holds, as the factors of products."""
    numbers = {'S': np.arange(1.0, 65.0).reshape(8, 8),
               'D': np.eye(20) + 2 * np.eye(20, k=3)}
    ops = Operations(temporaries='T',
                     constants='D' if whose == 'own' else 'D S',
                     numbers={k: v for k, v in numbers.items()
                              if k == 'D' or whose == 'known'},
                     shapes={**{x: (20, 9) for x in 'ABCT'}, 'M': (9, 9),
                             'D': (20, 20)})
    ops.scaled('T', 'A', 'S', (2, 1))
    ops.scaled('T', 'B', 'S', (0, 3), add=True)
    for at in ((4, 5), (6, 7)):
        ops.product('C', *('TM' if form == 'slots' else 'DT'), add=True,
                    factor=('S', at) if whose == 'known' else None)
    options = {**carry.SLOTS, 'multi_element_fma': form}
    gen = ops.build('sm_90', **options)
    assert eg.plan_form(gen.built._element_group) == form
    assert ops.wrong('sm_90', **options) == {}


@pytest.mark.oracle
@pytest.mark.parametrize('box', [((1, 0), (6, 8)), ((0, 0), (5, 8))],
                         ids=['past the first row', 'from the first row'])
@pytest.mark.parametrize('form', ['slots', 'lanes'])
def test_an_entry_lies_where_the_matrix_s_box_has_it(form, box):
    """Memory holds a box of the element's matrix, not its whole shape."""
    ops = Operations(temporaries='T', constants='D', stored={'S': box},
                     numbers={'D': np.eye(20) + 2 * np.eye(20, k=3)},
                     shapes={**{x: (20, 9) for x in 'ABCT'}, 'M': (9, 9),
                             'D': (20, 20)})
    ops.scaled('T', 'A', 'S', (2, 1))
    ops.scaled('T', 'B', 'S', (3, 7), add=True)
    ops.product('C', *('TM' if form == 'slots' else 'DT'), add=True)
    options = {**carry.SLOTS, 'multi_element_fma': form}
    gen = ops.build('sm_90', **options)
    assert eg.plan_form(gen.built._element_group) == form
    assert ops.wrong('sm_90', **options) == {}


# -- the shuffles ----------------------------------------------------------- #

SECTIONS = [('elastic', 4), ('elastic', 6), ('acoustic', 6)]
SECTION_IDS = [f'{s}-o{o}' for s, o in SECTIONS]


def _phases(system, order, stated='gradient', **options):
    """`(section, plan)` of each phase with products."""
    context = _context(**options)
    section = _section(system, order, stated=stated)
    plan, why = eg.slots_plan(section, context)
    assert plan is not None, why
    return [(section.phase_section(phase), each) for phase, each in zip(
        section.phases(), plan.phases) if phase.main]


@pytest.mark.parametrize('system,order', SECTIONS, ids=SECTION_IDS)
def test_an_axis_brings_a_row_by_one_shuffle(system, order):
    """SeisSol's own statement takes five or more a row."""
    taken, before = (sum(eg.slot_shuffles(*each) for each in _phases(
        system, order, stated)) for stated in ('gradient', 'star'))
    assert taken == 3 * ROWS[order]
    if system == 'elastic':
        assert before >= 5 * ROWS[order]


def test_the_text_has_the_shuffles_the_plan_counts():
    assert _slots().get_kernel().count('tensorforge::gather<32>('
                                       ) == 3 * ROWS[4]


@pytest.mark.parametrize('system,order', SECTIONS, ids=SECTION_IDS)
def test_every_lane_gets_what_it_needs_from_the_lane_that_has_it(
        system, order):
    for section, plan in _phases(system, order):
        mapping, exchange = plan.mapping, plan.exchange
        needs = eg.slot_needs(section, mapping, 0)
        for lane, _, element, _ in mapping.items:
            got = [(received[lane], sources[lane]) for received, sources in
                   zip(exchange.received, exchange.sources)
                   if received[lane] >= 0]
            assert sorted(x for x, _ in got) == sorted(needs[lane])
            assert all(source == mapping.place(element, x)[0]
                       for x, source in got)


def test_the_shuffles_are_handed_out_operand_by_operand():
    """Two lanes need column 2 of one operand and each another column of the
    other: the one's in the first shuffle of both, the other's in the
    second."""
    one, other = {0: {2}, 1: {2}}, {0: {1}, 1: {0}}
    both = {0: {1, 2}, 1: {0, 2}}
    assert every._tables_apart(both, 2, [one, other]) == {
        0: {2: 0, 1: 1}, 1: {2: 0, 0: 1}}


def test_a_column_that_two_operands_have_is_brought_once():
    """Lane 0 has column 3 of either operand by its second shuffle, so the
    second operand's of lane 1 comes by that one as well."""
    one, other = {0: {2, 3}}, {0: {3}, 1: {7}}
    assert every._tables_apart({0: {2, 3}, 1: {7}}, 2, [one, other]) == {
        0: {2: 0, 3: 1}, 1: {7: 1}}


def test_the_lanes_with_the_fewest_shuffles_left_choose_first():
    """Lane 1 has one left when the second operand comes, lane 0 two: it takes
    the one lane 1 has to take."""
    needs = {0: {1}, 1: {0, 2}}
    taken = every._tables_apart(needs, 2, [{1: {2}}, {0: {1}, 1: {0}}])
    assert taken[1] == {2: 0, 0: 1} and taken[0] == {1: 1}


def test_operands_are_kept_apart_where_that_saves_shuffles():
    mapping = eg.split_mapping(4, 4, 32)
    lanes = [lane for lane, *_ in mapping.items]
    needs = {lane: {(lane + 1) % 4, (lane + 2) % 4} for lane in lanes}
    usual = eg.plan_exchange(mapping, needs)
    # In the usual order the nearest column comes first: each operand's own.
    near, far = ({lane: {(lane + n) % 4} for lane in lanes} for n in (1, 2))
    assert eg.plan_exchange(mapping, needs, None, [near, far]) == usual
    assert eg.plan_exchange(mapping, needs, None, [far, near]) == usual
    assert eg.plan_exchange(mapping, needs, None, [needs]) == usual
    # Two operands whose columns the usual order brings by both.
    even, odd = ({lane: {x for x in needs[lane] if x % 2 == n}
                  for lane in lanes} for n in (0, 1))
    apart = eg.plan_exchange(mapping, needs, None, [even, odd])
    assert apart.count == usual.count == 2
    assert [{x % 2 for x in received if x >= 0}
            for received in apart.received] == [{0}, {1}]


# -- a few rows at a time --------------------------------------------------- #

def test_the_option_takes_nothing_else():
    assert [parse_slot_part(text) for text in ('AUTO', ' off ', '4', 1)
            ] == ['auto', 'off', 4, 1]
    for text in ('0', '-1', 'all'):
        with pytest.raises(ValueError, match='slot_part'):
            parse_slot_part(text)


@pytest.mark.parametrize('asked,rows', [('auto', 1), ('off', 0), (4, 4)])
def test_the_derivatives_are_computed_in_parts(asked, rows):
    """The phases that mix nothing but intermediates: not the time integral's
    nor the volume's, which raise a column, nor SeisSol's own statement's,
    which mix the element."""
    def parts(stated):
        return [plan.part for _, plan in _phases('elastic', 4, stated,
                                                 slot_part=asked)]
    assert parts('gradient') == [rows] * 3 + [0, 0]
    assert parts('star') == [0] * 5


@pytest.mark.parametrize('asked,rows', [('auto', 0), ('off', 0), (4, 4)])
def test_a_section_that_is_no_chain_in_parts_where_asked(asked, rows):
    """Where its products mix intermediates, and not the element's own
    columns, by themselves or beside one."""
    def part(mixed):
        ops = Operations(temporaries='T', shapes={
            **{x: (20, 9) for x in 'ACT'}, 'M': (9, 9)})
        if 'T' in mixed:
            ops.scaled('T', 'A', 'S', (2, 1))
        for each in mixed:
            ops.product('C', each, 'M', add=True)
        plan, why = eg.slots_plan(eg.classify(ops.descriptions)[0],
                                  _context(slot_part=asked))
        assert plan is not None, why
        return plan.part
    assert [part(mixed) for mixed in ('T', 'A', 'TA')] == [rows, 0, 0]


def test_a_lane_holds_what_it_reads_and_the_rows_of_a_part():
    """The first derivative at order 6: of the gradient's column it shuffles
    and of the one beneath it 35 rows, or as many as a part has and the 56
    rows of the element's column they are formed from."""
    section, plan = _phases('elastic', 6)[0]
    whole, *parts = [eg.slot_registers(section, plan, rows)
                     for rows in (0, 1, 4)]
    assert [whole - part for part in parts] == [
        2 * 35 - (2 * rows + 56) for rows in (1, 4)]
    assert plan.registers == parts[0]
    assert _phases('elastic', 6, slot_part='off')[0][1].registers == whole


@pytest.mark.parametrize('budget', [90, 110, 130, 170])
@pytest.mark.parametrize('order', [4, 6])
def test_what_a_pass_holds_for_itself_is_counted_once(order, budget):
    """The rows it reads are among a pass's own registers (`SlotPass.whole`):
    held into it by the pass before, they are the same ones."""
    section, context = _section('elastic', order), _context(slot_carry=budget)
    plan = eg.slots_plan(section, context)[0]
    held, passes = plan.carry, eg.slot_passes(section, plan.phases)
    assert [each.whole for each in passes].count(True) == order - 1
    number = {id(t): n for n, t in enumerate(held.tensors)}
    for own, into in zip(passes[1:], held.keep):
        mine = {(number[t], i) for t, rows in own.reads.items()
                if t in number for i in rows} if own.whole else set()
        assert into <= mine or own.registers + len(into - mine) <= budget


def test_the_count_leaves_room_for_the_order_before():
    """At order 6 the second derivative's pass reads the first's 35 rows: they
    stay in registers under a budget that has no room for them twice."""
    section, context = _section('elastic', 6), _context(slot_carry=100)
    plan = eg.slots_plan(section, context)[0]
    passes = eg.slot_passes(section, plan.phases)
    second = next(z for z, each in enumerate(passes) if each.whole) + 1
    reads = passes[second].reads
    into = plan.carry.keep[second - 1]
    number = {id(t): n for n, t in enumerate(plan.carry.tensors)}
    assert {(number[t], i) for t, rows in reads.items() for i in rows} <= into
    assert passes[second].registers <= 100 < passes[second].registers + 35


def _loads(gen, alias):
    return carry._accesses(gen, alias)[1]


def test_no_row_is_read_again_for_a_later_part():
    """Without the columns held from phase to phase: the second derivative's
    four rows are read once for the third, however many rows of that are
    computed at a time, and by the time integral and the volume.  All at once,
    the walk along each axis reads them, for the compiler to merge."""
    whole, *parts = [_loads(_slots(slot_part=rows, slot_carry='off'), 'dQ(2)')
                     for rows in ('off', 1, 4)]
    assert parts == [[4, 8, 8]] * 2 and whole == [4, 4, 4, 8, 8]


def test_the_geometry_is_read_once():
    """Nine numbers a trip, for every order's derivative."""
    assert _loads(_slots(), 'metric') == [1] * 9


# -- the numbers ------------------------------------------------------------ #

#: What the padding holds before the kernel runs.
PADDING = -7.25


def _judged(gen, system, order, precision, count, padding_kept=True):
    """The kernel over `count` elements against NumPy over SeisSol's own
    statement, `star(d)` what the geometry and the system's matrices make of
    it; the cells that no operation names hold what they held, where the form
    does not zero them (`padding_kept`), and zero where it writes an output
    by the line."""
    tensors, inputs, scalars, after = me._on_the_oracle(
        gen, count, padding=lambda alias: PADDING)
    assert len(np.unique(inputs['metric'])) == 9 * count
    stars = {f'star({d})': sum(
        inputs['metric'][:, d, i, None, None] * inputs[f'jac({i})']
        for i in range(3)) for d in range(3)}
    descrs = corrector._read(bernstein._description(system, order, precision))
    want = me._reference_all(descrs)({**inputs, **stars}, scalars)
    masks, unused = npo._written(descrs), me._padding_cells(gen)
    lines = me._by_the_line(gen)
    assert sorted(want) == sorted(['I', 'Q'] + [f'dQ({k})'
                                                for k in range(order)])
    for alias in want:
        got, mask = after(tensors[alias]), masks[alias]
        for e in range(count):
            ref = want[alias][e][mask]
            scale = np.abs(ref).max() or 1.0
            error = np.abs(got[e][mask] - ref).max() / scale
            assert error <= npo.TOLERANCE[precision], (alias, e, error)
        assert not padding_kept or (got[:, unused[alias]] == (
            0.0 if alias in lines else PADDING)).all(), alias


ORACLE = [('elastic', 4, 's', 'sm_100a', {'slot_part': rows, 'slot_carry': n})
          for rows in ('off', 1, 3) for n in ('off', 'auto', 90)] + [
    ('elastic', 6, 's', 'sm_100a', {}), ('elastic', 6, 'd', 'sm_100a', {}),
    ('elastic', 6, 's', 'sm_90a', {'slot_part': 4, 'slot_lines': 'auto'}),
    ('acoustic', 6, 's', 'sm_100a', {})]


@pytest.mark.oracle
@pytest.mark.parametrize(
    'system,order,precision,arch,options', ORACLE,
    ids=['-'.join([f'{s}-o{o}{p}', a, *map(str, w.values())])
         for s, o, p, a, w in ORACLE])
def test_every_output_in_the_slot_form(system, order, precision, arch,
                                       options):
    gen = _built(system, order, precision, arch, tuple(options.items()))
    group = gen.built._element_group
    assert eg.plan_form(group) == 'slots'
    _judged(gen, system, order, precision, group.elements + 7)


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision', [
    ('elastic', 4, 's'), ('elastic', 6, 'd'), ('acoustic', 6, 's')],
    ids=['elastic-o4s', 'elastic-o6d', 'acoustic-o6s'])
def test_every_output_per_element(system, order, precision):
    gen = me._generate(corrector._read(_description(system, order, precision)),
                       me._context('sm_90', precision))
    assert gen.built._element_group is None
    _judged(gen, system, order, precision, 5, padding_kept=False)

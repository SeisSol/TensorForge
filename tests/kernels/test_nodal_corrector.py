# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's face corrector as the nodal branch's GPU builds hand it over:
`gpu_faceCorrectors`, the four faces of a cell in one kernel.  A face's
neighbour trace comes through the reflection of the face, a constant
stored by its entries, `_tmp = -traceReflection x faceTracesNeighbor(f)`;
the jump is a copy of the cell's own trace with that added, `traceJump =
faceTraces(f); traceJump += _tmp`; the flux mixes the jump's quantities,
`traceProduct = traceJump x faceAplusT(f)`; and the lift adds it into the
cell, `Q += traceLift(f) x traceProduct`.  `fixtures/seissol/
nodalcorrectors.json.xz` holds it as the branch's captures at aceb85cd0
hold it -- elastic and acoustic at o4, o6 and o8 in F32 and F64 -- with
the kernels around it this change takes or still leaves per element, the
Bernstein basis' Taylor expansion among them at o4, o6 and o8 in F32 and
F64 (at o6 in F64 and at o8 as 27290581f's captures hold it, whose
generator aceb85cd0 keeps).

What is checked here: `classify` takes the reflection stored sparse, which
carries its numbers, and the copies into the jump, which are no chained
copies but values the lanes forms compute (`element_group.Cones`); the
slot form plans the corrector, each lane holding its column of a face's
jump for the shuffles that bring the other lanes its other columns
(`Cones.mixed_rows`), and its register estimate grows by those rows; the
lanes form, the warp form and the high-order tile refuse it; what `auto`
takes by GB200's and GH200's measurements, no row of `FORM_CHOICES`
naming such a section but those of `LANES_ONLY_CHOICES` -- the corrector,
which mixes an intermediate, in the slot form up to o6 on every NVIDIA
target and past that where GB200 and GH200 measured it to win, the Taylor
expansion, which mixes none, on GB200, and on GH200 at o2 alone; the plan
of the viscoelastic correctors, which mix fewer columns than they add into
(`test_fewer_columns`); and what the copies and the mixing of an
intermediate still leave per element, each with its reason -- the
projection of the traces onto a fault, a phase reading an intermediate of
another (the Bernstein basis' derivative made to; as SeisSol hands it over,
`test_bernstein_predictor`).
From 5a3f061de on the branch sums the faces in an intermediate and the cell
takes that sum once (`_summed`): the same section, and what is no such sum
is refused with its reason.
The variants the cases need are the captured corrector changed a little:
without its flux, the reflection stored dense, the jump scaled.
`test_nodal_corrector_oracle` runs them.  CPU only.
"""

from __future__ import annotations

import copy
import functools
import json
import lzma

import pytest

import test_multi_element as me
import test_slot_mapping as sm
from harness import places
from harness.element_group import every
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan import element_group as eg

FIXTURE = (places.TESTS / 'fixtures' / 'seissol'
           / 'nodalcorrectors.json.xz')

SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots'}
LANES = {'multi_element': 'force', 'multi_element_fma': 'lanes'}
WARP = {'multi_element': 'force', 'multi_element_fma': 'warp'}
TILE = {'multi_element': 'force', 'matrix_engine': 'auto',
        'matrix_ring': 'prepared', 'matrix_star': 'engine',
        'matrix_tile': 'high'}

#: The quantities of a system; the rows of a face (its modes) and of the
#: cell by order.
QUANTITIES = {'elastic': 9, 'acoustic': 4}
FACE_ROWS = {4: 10, 6: 21, 8: 36}
BASIS = {4: 20, 6: 56, 8: 120}

CASES = [(system, order, precision) for system in QUANTITIES
         for order in (4, 6, 8) for precision in 'sd']
IDS = [f'{s}-o{o}{p}' for s, o, p in CASES]

#: The slot form's register estimate of the corrector (`slot_registers`):
#: the output's rows, four faces' coefficients, the shuffles, a tile of
#: rows and a face's jump held, in words.
REGISTERS = {('elastic', 4, 's'): 96, ('elastic', 4, 'd'): 171,
             ('elastic', 6, 's'): 143, ('elastic', 6, 'd'): 265,
             ('elastic', 8, 's'): 222, ('elastic', 8, 'd'): 423,
             ('acoustic', 4, 's'): 66, ('acoustic', 4, 'd'): 116,
             ('acoustic', 6, 's'): 113, ('acoustic', 6, 'd'): 210,
             ('acoustic', 8, 's'): 192, ('acoustic', 8, 'd'): 368}


@functools.lru_cache(maxsize=None)
def _fixture() -> dict:
    return json.loads(lzma.decompress(FIXTURE.read_bytes()))['descriptions']


def _description(system='elastic', order=4, precision='s',
                 kernel='gpu_faceCorrectors') -> dict:
    """A kernel of the fixture, a fresh copy."""
    return copy.deepcopy(_fixture()[f'{kernel}/{system}-o{order}-{precision}'])


def _read(d):
    return DescriptionReader(None, {}).read(copy.deepcopy(d))[0]


def _section(d):
    section, why = eg.classify(_read(d))
    assert section is not None, why
    return section


def _faces(d):
    """The corrector's operations a face, as captured: the reflection, the
    copy of the own trace, the add of the reflected one, the flux, the
    lift."""
    ops = d['operations']
    assert len(ops) == 20
    return [ops[5 * f:5 * f + 5] for f in range(4)]


def _tensor(d, name):
    return next(t for t in d['tensors'] if t['name'] == name)


def _factor(d, op, value):
    """`op`'s factor, the scalar the description holds, set to `value`."""
    _tensor(d, op['linear']['alpha']['name'])['values'] = {
        'kind': 'entries', 'data': [[[], value]]}


def _jump(d):
    """The corrector without its flux (R3 alone): each face's jump lifted
    into the cell, `Q += traceLift(f) x traceJump`."""
    ops = []
    for reflect, own, add, flux, lift in _faces(d):
        lift['args'][1]['name'] = own['result']['name']
        ops += [reflect, own, add, lift]
    d['operations'] = ops
    return d


def _dense(d):
    """The reflection stored dense, over its box, its numbers kept."""
    t = _tensor(d, 'traceReflection')
    shape = list(t['storage']['shape'])
    t['storage'] = {'shape': shape, 'type': 'bbox', 'start': [0, 0],
                    'sizes': shape}
    return d


def _reflection(d):
    """The reflected neighbour trace lifted alone, no copy (the sparse
    operator alone): `Q += traceLift(f) x (-traceReflection x
    faceTracesNeighbor(f))`."""
    ops = []
    for reflect, own, add, flux, lift in _faces(d):
        lift['args'][1]['name'] = reflect['result']['name']
        ops += [reflect, lift]
    d['operations'] = ops
    return d


def _plain(d):
    """`_reflection` of the reflection stored dense, unscaled: operator
    steps alone, which the warp form and the tilings take as well."""
    for reflect, own, add, flux, lift in _faces(d):
        _factor(d, reflect, 1.0)
    return _reflection(_dense(d))


def _into_q(d):
    """`_reflection` of the reflection stored dense, and the first face's
    reflected trace copied into `Q` besides: an intermediate copied into
    an element's tensor."""
    faces = _faces(d)
    copied = copy.deepcopy(faces[0][2])
    copied['result']['name'] = 'Q'
    _reflection(_dense(d))
    d['operations'].append(copied)
    return d


def _numberless(d):
    """The reflection stored sparse without its numbers."""
    _tensor(d, 'traceReflection')['values'] = None
    return d


def _copied_flux(d):
    """The first face's flux copied into an intermediate, which is lifted:
    a copy of a mixing step's value."""
    faces = _faces(d)
    reflect, own, add, flux, lift = faces[0]
    product = flux['result']['name']
    tensor = copy.deepcopy(_tensor(d, product))
    tensor['name'] = 'fluxCopy'
    d['tensors'].append(tensor)
    copied = copy.deepcopy(own)
    copied['result']['name'] = 'fluxCopy'
    copied['args'][0]['name'] = product
    lift['args'][1]['name'] = 'fluxCopy'
    d['operations'] = ([reflect, own, add, flux, copied, lift]
                       + [op for face in faces[1:] for op in face])
    return d


def _own_jump(d):
    """Each face's jump its own trace alone, mixed and lifted: a copy's
    value held for the shuffles, no operator step under it."""
    ops = []
    for reflect, own, add, flux, lift in _faces(d):
        ops += [own, flux, lift]
    d['operations'] = ops
    return d


def _scaled_add(d, value=0.5):
    """The corrector with each face's reflected trace added scaled: the
    reflection's column held beside the jump (`Cones.walks_into`)."""
    for reflect, own, add, flux, lift in _faces(d):
        _factor(d, add, value)
    return d


def _scaled_own(d, value=0.5):
    """Each face's own trace copied scaled and lifted, no flux, no
    reflection."""
    ops = []
    for reflect, own, add, flux, lift in _faces(d):
        _factor(d, own, value)
        lift['args'][1]['name'] = own['result']['name']
        ops += [own, lift]
    d['operations'] = ops
    return d


def _flux_into_q(d):
    """Each face's jump its own trace alone, its flux added into `Q`'s face
    rows, no lift: the slot form's mixing of a held column into the output
    itself."""
    ops = []
    for reflect, own, add, flux, lift in _faces(d):
        flux['result']['name'] = 'Q'
        flux['linear'] = copy.deepcopy(lift['linear'])
        ops += [own, flux]
    d['operations'] = ops
    return d


def _mixed_jump(d):
    """Each face's jump assigned the own trace mixed by the flux matrix, the
    reflected trace added onto that: an add onto a mixing step's value."""
    for reflect, own, add, flux, lift in _faces(d):
        mixed = copy.deepcopy(flux)
        mixed['result']['name'] = own['result']['name']
        mixed['args'][0]['name'] = own['args'][0]['name']
        own.clear()
        own.update(mixed)
    return d


def _summed(d):
    """The corrector as the branch hands it over from 5a3f061de on: the
    faces' lifts summed in an intermediate, the first assigning it, and the
    cell taking the sum once, `Q += faceSum`."""
    into = [op for op in d['operations'] if op['result']['name'] == 'Q']
    held = copy.deepcopy(_tensor(d, 'Q'))
    held.update(name='faceSum', flags={'constant': False, 'temporary': True},
                addressing=_tensor(d, '_tmp1')['addressing'])
    one = copy.deepcopy(_tensor(d, into[-1]['linear']['alpha']['name']))
    one['name'] = '_scalarSum'
    d['tensors'] += [held, one]
    taken = copy.deepcopy(into[-1])
    taken['args'] = [dict(copy.deepcopy(taken['result']), name='faceSum')]
    taken['target'], taken['permute'] = [[0, 1]], [[0, 1]]
    taken['linear']['alpha']['name'] = '_scalarSum'
    for op in into:
        op['result']['name'] = 'faceSum'
    into[0]['linear']['add'] = False
    d['operations'].append(taken)
    return d


def _assigned(d):
    """`_summed`'s sum assigned to `Q`, which is stored without padding and
    so written whole."""
    rows, cols = d['operations'][-1]['result']['bbox'][1]
    for name in ('Q', 'faceSum'):
        _tensor(d, name)['storage'].update(shape=[rows, cols],
                                           sizes=[rows, cols])
    d['operations'][-1]['linear']['add'] = False
    return d


#: The variants, by name, of the captured corrector
#: (`test_nodal_corrector_oracle` runs them).
VARIANTS = {'jump': _jump, 'dense': lambda d: _jump(_dense(d)),
            'reflection': _reflection, 'into-q': _into_q,
            'numberless': _numberless, 'copied-flux': _copied_flux,
            'own-jump': _own_jump, 'scaled-add': _scaled_add,
            'scaled-own': _scaled_own, 'flux-into-q': _flux_into_q,
            'mixed-jump': _mixed_jump, 'summed': _summed,
            'summed-jump': lambda d: _summed(_jump(d)),
            'summed-plain': lambda d: _summed(_plain(d)),
            'summed-assigned': lambda d: _assigned(_summed(d)),
            'summed-jump-assigned': lambda d: _assigned(_summed(_jump(d)))}


def _variant(name, system='elastic', order=4, precision='s'):
    return VARIANTS[name](_description(system, order, precision))


# -- what classify takes ----------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_corrector_is_a_section_of_one_output(system, order, precision):
    """Per face an operator step into an intermediate, the reflected trace
    scaled by -1; the copy of the own trace into the jump and the add of the
    reflected one, two scaled copies into an intermediate; the flux, a
    mixing product of the jump; then the four faces' lifts, one operator
    step into `Q`.  No chained section: the copies are values its readers
    compute.  To `FORM_CHOICES` four mixing and eight operator products
    over the cell's rows, the flux's operand dense."""
    section = _section(_description(system, order, precision))
    assert not section.chained
    face = [('operator', True), ('scale', True), ('scale', False),
            ('mixing', True)]
    assert [(s.kind.value, s.assigns) for s in section.steps] == (
        face * 4 + [('operator', False)])
    assert [t.alias for t in section.outputs] == ['Q']
    assert len(section.steps[-1].products) == 4
    assert section.steps[0].products[0].first.tensor.alias == (
        'traceReflection')
    assert not section.steps[0].products[0].first.tensor.is_dense()
    copies = [s for s in section.steps if s.kind is eg.Kind.SCALE]
    assert all(s.dest.is_tmp for s in copies)
    assert sorted(b.tensor.alias for b in section.intermediates
                  if b.tensor.alias.startswith('traceJump')) == sorted(
        {s.dest.alias for s in copies})
    assert eg.slot_signature(section) == (False, 4, 8, BASIS[order], False)


def test_a_copy_into_an_intermediate_classifies():
    """R3: the jump, copies into an intermediate, with the reflection stored
    dense -- the copies alone what is new."""
    assert eg.classify(_read(_variant('dense')))[0] is not None


def test_the_reflection_stored_sparse_classifies():
    """An operator stored sparse that carries its numbers, which the lanes
    forms walk: the reflection lifted alone, no copy."""
    assert eg.classify(_read(_variant('reflection')))[0] is not None


def test_an_operator_stored_sparse_needs_its_numbers():
    """Without its numbers the reflection is no operator the layout reads."""
    assert eg.classify(_read(_variant('numberless'))) == (
        None, 'traceReflection is stored sparse')


def test_an_intermediate_is_copied_into_an_element_s_tensor_by_no_copy():
    """A copy out of an intermediate into an element's tensor would be a
    phase's copy of what no memory holds: refused."""
    section, why = eg.classify(_read(_variant('into-q')))
    assert section is None and '_tmp1 into Q' in why


# -- a sum the cell takes once ----------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_a_sum_the_cell_takes_once_is_the_same_section(system, order,
                                                       precision):
    """The faces summed in an intermediate that the cell takes once: the
    products of that sum, products into the cell -- the section, the slot
    form's plan and what `auto` takes of the corrector that adds a face
    after a face, which the slot form sums before the cell takes it as
    well.  The intermediate is nothing the section holds."""
    context = me._context('sm_100a', precision, multi_element='auto')
    plain = _section(_description(system, order, precision))
    summed = _section(_variant('summed', system, order, precision))
    assert not plain.gathered and summed.gathered
    assert summed.shape() == plain.shape()
    assert 'faceSum' not in {b.tensor.alias for b in summed.intermediates}
    assert eg.slots_plan(summed, context) == eg.slots_plan(plain, context)
    taken, why = eg.auto_plan(summed, context)
    given, _ = eg.auto_plan(plain, context)
    assert eg.plan_form(taken) == eg.plan_form(given) == _picked(
        'gpu_faceCorrectors', system, order, precision, 'sm_100a'), why
    assert (eg.dispatch_choice(summed, context)
            is eg.dispatch_choice(plain, context))


def test_a_sum_the_cell_is_assigned_assigns_it():
    """`Q = faceSum`: the sum's first product assigns `Q`, the others add."""
    section = _section(_variant('summed-assigned'))
    last = section.steps[-1]
    assert last.dest.alias == 'Q' and last.assigns
    assert [p.add for p in last.products] == [False, True, True, True]


def _scaled_sum(d):
    _factor(d, d['operations'][-1], 0.5)


def _read_again(d):
    d['operations'].append(copy.deepcopy(d['operations'][-1]))


def _added_behind(d):
    """And read behind it: what nothing reads is not computed."""
    taken = d['operations'].pop()
    d['operations'].insert(-2, taken)
    d['operations'].append(copy.deepcopy(taken))


def _cell_between(d):
    d['operations'][9]['result']['name'] = 'Q'


def _face_rows_alone(d):
    taken = d['operations'][-1]
    for view in (taken['args'][0], taken['result']):
        view['bbox'][1][0] = FACE_ROWS[4]


def _unassigned(d):
    d['operations'][4]['linear']['add'] = [0, 1]


def _two_kinds(d):
    flux = d['operations'][8]
    flux['result']['name'] = 'faceSum'
    flux['linear']['add'] = [0, 1]


def _written_anew(d):
    first, second = (d['operations'][n]['result']['name'] for n in (3, 8))
    for op in d['operations'][5:10]:
        for view in op['args'] + [op['result']]:
            if view['name'] == second:
                view['name'] = first


def _part_assigned(d):
    """All of `Q` assigned the sum, whose first product is a row short."""
    _assigned(d)
    lift = d['operations'][4]
    for view in (lift['result'], lift['args'][0]):
        view['bbox'][1][0] -= 1


#: What is no sum the cell takes once: how `_summed`'s corrector is changed,
#: and what `classify` says of it.
NO_SUM = {'scaled': (_scaled_sum, 'the copy is scaled'),
          'read-again': (_read_again, 'operation 21 reads it too'),
          'added-behind': (_added_behind,
                           'operation 20 adds into it behind the copy'),
          'cell-between': (_cell_between,
                           'operation 9 touches Q before the copy'),
          'face-rows': (_face_rows_alone, 'the copy leaves cells of it'),
          'unassigned': (_unassigned, 'nothing assigns it before'),
          'two-kinds': (_two_kinds, 'it is more than products of one kind'),
          'written-anew': (_written_anew, 'its products read an intermediate '
                                          'written anew between them'),
          'part-assigned': (_part_assigned,
                            'its first product leaves cells of Q')}


@pytest.mark.parametrize('name', sorted(NO_SUM))
def test_what_is_no_sum_the_cell_takes_once(name):
    """An intermediate copied into the cell that is more than one step's sum
    the cell takes whole: refused, with what is in the way."""
    d = _variant('summed')
    change, reason = NO_SUM[name]
    change(d)
    section, why = eg.classify(_read(d))
    assert section is None
    assert why.startswith('operation ') and why.endswith(
        f'copies the intermediate faceSum into Q: an intermediate is copied '
        f'into an intermediate alone, but at the end of a sum of products it '
        f'gathers -- {reason}'), why


def test_a_refusal_behind_a_sum_names_the_operation_handed_over():
    """An operation behind the copy keeps its number, the copy counted."""
    d = _variant('summed')
    flux, lift = (copy.deepcopy(d['operations'][n]) for n in (8, 9))
    later = copy.deepcopy(_tensor(d, flux['result']['name']))
    later['name'] = lift['args'][1]['name'] = 'later'
    flux['result']['name'], flux['linear']['add'] = 'later', [0, 1]
    lift['result']['name'] = 'Q'
    d['tensors'].append(later)
    d['operations'] += [flux, lift]
    section, why = eg.classify(_read(d))
    assert section is None
    assert why == 'operation 21 adds into later, which nothing assigned'


@pytest.mark.usefixtures('per_element')
def test_a_kernel_built_per_element_says_why():
    """Where the options ask for the layout and the kernel is built per
    element, its comment has the reason -- the list's as handed over, not
    what a build has made of its operands since; where nobody asked, it has
    none."""
    descrs = _read(_variant('into-q'))
    asked = me._generate(descrs, me._context('sm_100a', 's',
                                             multi_element='auto'))
    assert asked.built._element_group is None
    assert ('// per element: operation 8 copies the intermediate _tmp1 into '
            'Q: ') in asked.get_kernel()
    forced = me._generate(_read(_variant('summed')),
                          me._context('sm_90', 's', **WARP))
    assert forced.built._element_group is None
    assert ('// per element: traceReflection, an operator stored sparse, is '
            "the lanes forms' alone") in forced.get_kernel()
    plain = me._generate(_read(_variant('into-q')),
                         me._context('sm_100a', 's'))
    assert '// per element' not in plain.get_kernel()


# -- the slot form ----------------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_slot_form_plans_it_holding_a_face_s_jump(system, order,
                                                      precision):
    """A lane one column of its element, as many lanes an element as the
    system has quantities; the flux's other columns by broadcasts, the jump
    computed in every lane and held, a face's rows of it at a time; one
    range of the cell's rows."""
    section = _section(_description(system, order, precision))
    plan, why = eg.slots_plan(section, me._context('sm_90a', precision,
                                                   **SLOTS))
    assert plan is not None, why
    q = QUANTITIES[system]
    assert plan.mapping == eg.split_mapping(q, q, 32)
    assert plan.exchange.broadcast and plan.exchange.count == q
    assert plan.ranges == ((0, BASIS[order]),) and not plan.phases


@pytest.mark.parametrize('order', [4, 6, 8])
def test_the_jump_held_is_a_face_of_rows(order):
    """The column a lane holds for the shuffles: a face's jump, its rows --
    the reflected trace walked into it, not held beside it."""
    section = _section(_description('elastic', order, 's'))
    assert eg.Cones(section).mixed_rows() == FACE_ROWS[order]


def test_a_scaled_jump_holds_the_reflected_trace_beside_it():
    """A reflected trace added scaled is held whole before it is added: the
    jump's rows and the reflection's."""
    section = _section(_variant('scaled-add', 'elastic', 6, 's'))
    assert eg.Cones(section).mixed_rows() == 2 * FACE_ROWS[6]


@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_register_estimate_grows_by_the_held_rows(system, order,
                                                      precision):
    """The estimate in words, a face's jump among it: its rows once in F32
    and twice in F64 -- 10, 21 and 36 at o4, o6 and o8."""
    section = _section(_description(system, order, precision))
    plan, _ = eg.slots_plan(section, me._context('sm_90a', precision,
                                                 **SLOTS))
    assert plan.registers == REGISTERS[(system, order, precision)]
    size = 2 if precision == 'd' else 1
    held = eg.Cones(section).mixed_rows()
    tile = 4 // size
    coefficients = 4 * QUANTITIES[system]
    rows = BASIS[order]
    assert plan.registers == ((rows + coefficients + plan.exchange.count
                               + tile + held) * size
                              + plan.exchange.count + 8)
    assert held * size == FACE_ROWS[order] * size


def test_a_copy_s_jump_counts_its_rows_in_the_estimate():
    """The jump the own trace alone: the same rows held."""
    section = _section(_variant('own-jump', 'elastic', 6, 's'))
    plan, why = eg.slots_plan(section, me._context('sm_90a', 's', **SLOTS))
    assert plan is not None, why
    assert plan.registers == REGISTERS[('elastic', 6, 's')]


def test_the_slot_form_builds_the_corrector():
    """The kernel of the slot form: a group of one warp of three elements,
    the jump's columns brought by shuffles."""
    gen = me._generate(_read(_description('elastic', 4, 's')),
                       me._context('sm_90a', 's', **SLOTS))
    group = gen.built._element_group
    assert group is not None and group.lanes.mapping is not None
    assert group.elements == 3
    assert 'tensorforge::gather<32>(' in gen.get_kernel()


# -- the other forms --------------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', CASES, ids=IDS)
def test_the_lanes_form_the_warp_form_and_the_tile_refuse_it(
        system, order, precision):
    """The lanes form holds no column of another lane's: the mixing of the
    jump is the slot form's.  The warp form and the tile read an operator
    as a box."""
    section = _section(_description(system, order, precision))
    group, why = eg.fill(section, me._context('sm_90a', precision, **LANES))
    assert group is None and why == (
        'a mixing product of traceJumpOnce1, which a lane would hold whole')
    sparse = ('traceReflection, an operator stored sparse, is the lanes '
              'forms\' alone: they walk its nonzeros, the warp form and the '
              'tilings read an operator as a box')
    group, why = eg.fill(section, me._context('sm_90a', precision, **WARP))
    assert group is None and why == sparse
    if precision == 's':
        group, why = eg.fill(section, me._context('sm_100a', 's', **TILE),
                             form='tile')
        assert group is None and why == sparse


def test_the_warp_form_and_the_tile_leave_a_copy_into_an_intermediate():
    """The jump with the reflection stored dense: the copies are the lanes
    forms' alone."""
    section = _section(_variant('dense'))
    copied = ('traceJumpOnce1 (+)= faceTraces(0), a scaled copy into an '
              'intermediate, is the lanes forms\' alone')
    assert eg.fill(section, me._context('sm_90a', 's', **WARP)) == (
        None, copied)
    assert eg.fill(section, me._context('sm_100a', 's', **TILE),
                   form='tile') == (None, copied)


def test_the_warp_form_and_the_tile_leave_the_sparse_reflection():
    """The reflection lifted alone: an operator stored sparse is the lanes
    forms' alone."""
    section = _section(_variant('reflection'))
    group, why = eg.fill(section, me._context('sm_90a', 's', **WARP))
    assert group is None and why.startswith(
        'traceReflection, an operator stored sparse, is the lanes forms\'')


def test_the_lanes_form_plans_the_jump():
    """R3 alone in the lanes form: the jump a value a lane computes, the
    lift's operand held."""
    section = _section(_variant('dense'))
    plan, why = eg.lanes_plan(section, me._context('sm_90a', 's', **LANES))
    assert plan is not None, why


# -- auto --------------------------------------------------------------------- #

TAYLOR = 'gpu_derivativeTaylorExpansion'

#: The corrector, elastic and acoustic, and the Bernstein basis' Taylor
#: expansion, elastic, at o4, o6 and o8 in F32 and F64.
AUTO_CASES = [(kernel, system, order, precision)
              for kernel, system in (('gpu_faceCorrectors', 'elastic'),
                                     ('gpu_faceCorrectors', 'acoustic'),
                                     (TAYLOR, 'bernstein'))
              for order in (4, 6, 8) for precision in 'sd']
AUTO_IDS = [f'{s}-o{o}{p}' for _, s, o, p in AUTO_CASES]

#: Up to how many rounds of the per-element kernel the launcher takes that
#: instead of the slot form (`LANES_ONLY_CHOICES`), of a kind of section, the
#: elastic and the acoustic one, at o2 to o8 -- a digit an order, `-` where
#: `auto` builds the per-element kernel alone.  Under `sm_86` where that is
#: not what holds on GH200, whose slot form alone writes whole lines
#: (`SLOT_LINES`): what holds on a target that was not measured.
NONE = ('-' * 7,) * 2
ROUNDS = {
    ('mixed', 'sm_100a', 's'): ('0000001', '0000111'),
    ('mixed', 'sm_100a', 'd'): ('000111-', '0001111'),
    ('added', 'sm_100a', 's'): ('0000000', '0000111'),
    ('added', 'sm_100a', 'd'): ('000000-', '000011-'),
    ('summed', 'sm_100a', 's'): ('0000000', '0000111'),
    ('summed', 'sm_100a', 'd'): ('000000-', '000011-'),
    ('copied', 'sm_100a', 's'): ('0000000', '0000011'),
    ('copied', 'sm_100a', 'd'): ('00000--', '00000--'),
    ('joined', 'sm_100a', 's'): ('-00000-', '-------'),
    ('joined', 'sm_100a', 'd'): ('-00000-', '-------'),
    ('rows', 'sm_100a', 's'): ('-000000', '-00001-'),
    ('rows', 'sm_100a', 'd'): ('-000000', '-00111-'),
    ('results', 'sm_100a', 's'): ('-000000', '-------'),
    ('results', 'sm_100a', 'd'): ('-0000--', '-------'),
    ('evaluated', 'sm_100a', 's'): ('-00----', '-------'),
    ('evaluated', 'sm_100a', 'd'): ('-0-----', '-------'),
    ('mixed', 'sm_90a', 's'): ('000000-', '0000111'),
    ('mixed', 'sm_90a', 'd'): ('000111-', '0001111'),
    ('added', 'sm_90a', 's'): ('0000000', '111111-'),
    ('added', 'sm_90a', 'd'): ('000000-', '11111--'),
    ('summed', 'sm_90a', 's'): ('000000-', '000011-'),
    ('summed', 'sm_90a', 'd'): ('000000-', '000011-'),
    ('summed', 'sm_86', 's'): NONE,
    ('summed', 'sm_86', 'd'): NONE,
    ('copied', 'sm_90a', 's'): ('000000-', '000000-'),
    ('copied', 'sm_90a', 'd'): ('00000--', '00000--'),
    ('joined', 'sm_90a', 's'): ('-00000-', '-------'),
    ('joined', 'sm_90a', 'd'): ('-00000-', '-------'),
    ('rows', 'sm_90a', 's'): ('-000000', '-00001-'),
    ('rows', 'sm_90a', 'd'): ('-000000', '-00111-'),
    ('results', 'sm_90a', 's'): ('--00000', '-------'),
    ('results', 'sm_90a', 'd'): ('-0000--', '-------'),
    ('evaluated', 'sm_90a', 's'): ('-001---', '-------'),
    ('evaluated', 'sm_90a', 'd'): ('-0-----', '-------'),
    ('guarded', 'sm_90a', 's'): ('-00011-', '-1111--'),
    ('guarded', 'sm_90a', 'd'): ('--044--', '-------'),
    ('foreseen', 'sm_90a', 's'): ('-00000-', '-00----'),
    ('foreseen', 'sm_90a', 'd'): ('--0000-', '-------'),
    **{(kind, 'sm_86', precision): NONE
       for kind in ('joined', 'rows', 'results', 'evaluated', 'guarded',
                    'foreseen')
       for precision in 'sd'},
    **{(kind, 'sm_86', precision): (rounds, rounds)
       for kind in ('added', 'copied')
       for precision, rounds in (('s', '000----'), ('d', '00-----'))}}

#: The rows of a cell's basis by order.
CELL_ROWS = {2: 4, 3: 10, 4: 20, 5: 35, 6: 56, 7: 84, 8: 120}

#: The rows of a face's basis by order, which are those of `guarded`.
FACE_ROWS = {2: 3, 3: 6, 4: 10, 5: 15, 6: 21, 7: 28, 8: 36}

#: The points at a face of a fault, which are the rows of `evaluated`.
FAULT_ROWS = {3: 12, 4: 16, 5: 25, 6: 33, 7: 42}


def _rows(kind):
    """The rows of a section of `kind` by order."""
    return {'evaluated': FAULT_ROWS, 'guarded': FACE_ROWS}.get(kind,
                                                               CELL_ROWS)


def _stated(kind, arch, precision):
    """`ROUNDS` of a kind on `arch`, GH200's where that was not measured and
    none is stated for such a target."""
    if arch not in ('sm_100a', 'sm_90a'):
        arch = 'sm_86' if (kind, 'sm_86', precision) in ROUNDS else 'sm_90a'
    return ROUNDS.get((kind, arch, precision), NONE)


def _row(kind, arch, dtype, rows, columns, numbers=6840):
    """The row that holds on `arch` as `auto` builds the form there, of
    operators with as many nonzeros as a run's corrector has at o8."""
    return eg.lanes_only_row(kind, arch, dtype, rows, columns,
                             eg.slot_lines(me._context(arch)), numbers)


@pytest.mark.parametrize('kind', eg.LANES_ONLY_KINDS)
@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a', 'sm_86'])
def test_the_rounds_by_kind_order_and_target(kind, arch):
    """The rows of `LANES_ONLY_CHOICES`, over every order: a predictor or a
    Taylor expansion in the slot form on GB200 and on GH200, but at the
    highest orders in F64; a target that was not measured takes GH200's rows,
    those measured with whole lines not among them."""
    for precision, dtype in (('s', Datatype.F32), ('d', Datatype.F64)):
        want = _stated(kind, arch, precision)
        for columns, rounds in zip((9, 4), want):
            rows = [_row(kind, arch, dtype, _rows(kind).get(order, 0),
                         columns) for order in CELL_ROWS]
            assert ''.join('-' if row is None else str(row.rounds)
                           for row in rows) == rounds, (precision, columns)


def test_a_row_holds_from_its_least_to_its_most_rows(monkeypatch):
    """Both of them within.  The table as it stands could not tell: each of
    its rows follows the one for fewer rows, and the first one holds."""
    row = eg.LanesOnlyChoice('mixed', 'sm_100', (Datatype.F32,), (35, 84), 0,
                             'measured')
    monkeypatch.setattr(every, 'LANES_ONLY_CHOICES', (row,))
    assert [rows for rows in CELL_ROWS.values()
            if _row('mixed', 'sm_100a', Datatype.F32, rows, 9)
            is row] == [35, 56, 84]


@pytest.mark.parametrize('arch,dtype,numbers,few,more', [
    ('sm_100a', Datatype.F32, 5400, '0', '1'),
    ('sm_100a', Datatype.F64, 2500, '1', '-'),
    ('sm_90a', Datatype.F32, 2500, '0', '-'),
    ('sm_90a', Datatype.F64, 2500, '-', '-')])
def test_at_o8_the_numbers_of_the_operators_decide(arch, dtype, numbers, few,
                                                   more):
    """The slot form takes each number of an operator as a multiply-add of its
    own, the per-element kernel most operators whole: the elastic corrector
    that lifts a flux degree by degree has a third of the numbers of the one
    that does it at once, and is built in the slot form where that is not, or
    from the first element on.  The acoustic one and the viscoelastic one of
    27 columns go by their columns, whatever their operators hold."""
    def rounds(columns, numbers):
        row = _row('mixed', arch, dtype, 120, columns, numbers)
        return '-' if row is None else str(row.rounds)
    for columns in (5, 9, 15):
        assert [rounds(columns, n) for n in (1, numbers, numbers + 1)
                ] == [few, few, more], columns
    for columns, held in ((4, '1'), (27, '0')):
        assert [rounds(columns, n) for n in (1, numbers + 1)] == [held] * 2


def test_no_row_hides_behind_the_earlier_ones():
    """Each row is the first that holds for some section."""
    first = {_row(kind, arch, dtype, rows, columns, numbers)
             for kind in eg.LANES_ONLY_KINDS
             for arch in ('sm_100a', 'sm_90a', 'sm_86')
             for dtype in (Datatype.F32, Datatype.F64)
             for rows in _rows(kind).values() for columns in (4, 9, 15, 27)
             for numbers in (2000, 6840)}
    assert first - {None} == set(eg.LANES_ONLY_CHOICES)


def _rounds(kernel, system, order, precision, arch):
    """What `ROUNDS` states of a kernel of `AUTO_CASES`."""
    kind = 'copied' if kernel == TAYLOR else 'mixed'
    return _stated(kind, arch, precision)[system == 'acoustic'][order - 2]


def _picked(kernel, system, order, precision, arch):
    """The form `auto` is to take of a kernel of `AUTO_CASES` on `arch`."""
    return ('element' if _rounds(kernel, system, order, precision, arch)
            == '-' else 'slots')


def _taken(kernel, system, order, precision, arch):
    """The form `auto` takes of a measured section on `arch`, why not the
    slot form, and its group."""
    section = _section(_description(system, order, precision, kernel))
    group, why = eg.auto_plan(section, me._context(arch, precision,
                                                   multi_element='auto'))
    return eg.plan_form(group), why, group


@pytest.mark.parametrize('order', [4, 6, 8])
@pytest.mark.parametrize('precision', 'sd')
def test_the_taylor_expansion_is_a_section_only_the_lanes_forms_take(
        order, precision):
    """The Bernstein basis' Taylor expansion, Horner's sums copied into
    intermediates and raised in degree into `I`: chained, no mixing product
    and an operator product an order but the first, over the cell's rows --
    a section only the lanes forms take, which holds no column of an
    intermediate for shuffles."""
    section = _section(_description('bernstein', order, precision, TAYLOR))
    assert eg.slot_signature(section) == (True, 0, order - 1, BASIS[order],
                                          False)
    assert eg.lanes_only(section) is not None
    assert any(p.kind is eg.Kind.SCALE and p.dest.tensor.is_tmp
               for p in section.products)
    assert eg.Cones(section).mixed_rows() == 0


@pytest.mark.parametrize('kernel,system', [('gpu_faceCorrectors', 'elastic'),
                                           (TAYLOR, 'bernstein')],
                         ids=['corrector', 'taylor'])
def test_only_the_corrector_mixes_an_intermediate(kernel, system):
    """The corrector mixes its jump of a face's traces, an intermediate the
    slot form holds a column of in registers and shuffles
    (`mixes_intermediate`); the Taylor expansion mixes nothing."""
    section = _section(_description(system, 6, 's', kernel))
    assert eg.mixes_intermediate(section) == (kernel != TAYLOR)


@pytest.mark.parametrize('kernel,system,order,precision', AUTO_CASES,
                         ids=AUTO_IDS)
def test_auto_on_gb200_takes_what_its_rows_name(kernel, system, order,
                                                precision):
    """The corrector and the elastic Taylor expansion in the slot form, up to
    o7 the elastic corrector, at o8 the acoustic one still, the Taylor
    expansion to o6; up to the row's rounds of the per-element kernel the
    launcher runs that."""
    form, why, group = _taken(kernel, system, order, precision, 'sm_100a')
    assert form == _picked(kernel, system, order, precision, 'sm_100a'), why
    if form != 'slots':
        assert '(`LANES_ONLY_CHOICES`)' in why
        return
    assert group.form_note == ''
    row = eg.dispatch_choice(group.section, me._context(
        'sm_100a', precision, multi_element='auto'), 'slots')
    assert str(0 if row is None else row.rounds) == _rounds(
        kernel, system, order, precision, 'sm_100a')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_86'])
@pytest.mark.parametrize('kernel,system,order,precision', AUTO_CASES,
                         ids=AUTO_IDS)
def test_elsewhere_auto_takes_them_where_they_won(arch, kernel, system,
                                                  order, precision):
    """On GH200, and on a target that was not measured by its rows: the
    corrector, which mixes an intermediate, in the slot form at o4 and o6, the
    acoustic one at o8 as well; the elastic Taylor expansion, which mixes
    none, at o4 and o6 on GH200, elsewhere at o4 in F32."""
    form, why, _ = _taken(kernel, system, order, precision, arch)
    assert form == _picked(kernel, system, order, precision, arch), why
    if form == 'element':
        assert '(`LANES_ONLY_CHOICES`)' in why


def test_no_row_of_the_table_names_them():
    """`FORM_CHOICES` measured no section only the lanes forms take: on no
    NVIDIA target does a row of it name one -- localFluxAll's at o6 in F64
    named the corrector by its signature alone."""
    for kernel, system, order, precision in AUTO_CASES:
        section = _section(_description(system, order, precision, kernel))
        for arch in ('sm_100a', 'sm_90a', 'sm_86'):
            assert eg.form_choice(section, me._context(
                arch, precision)) is None, (kernel, system, order, arch)


@pytest.mark.parametrize('arch', ['sm_80', 'sm_86', 'sm_90a', 'sm_100a',
                                  'sm_120'])
def test_what_lost_at_o8_is_per_element_on_every_nvidia_target(arch):
    """The elastic corrector and the Taylor expansion, on the targets of
    `auto`'s table that were measured and on the others: over o8's rows the
    slot form's bodies reach the 255 registers a thread can name on any of
    them.  On GB200 both win in F32, the corrector past a round of the
    per-element kernel."""
    context = me._context(arch, 's')
    for section, kind in (
            (_section(_description('elastic', 8, 's')),
             'mixes an intermediate'),
            (_section(_description('bernstein', 8, 's', TAYLOR)),
             'mixes no intermediate')):
        assert eg.lanes_only_nvidia(section, context)
        if arch == 'sm_100a':
            assert eg.lanes_only_choice(section, context).rounds == (
                0 if kind == 'mixes no intermediate' else 1)
            continue
        assert eg.lanes_only_decline(section, context) == (
            f'a section only the lanes forms take that {kind}, in F32 over '
            f'120 rows and 9 columns on {arch}: `auto` takes its slot form '
            f'where it was measured to win alone (`LANES_ONLY_CHOICES`)')


def test_the_measurements_hold_on_nvidia_alone():
    """On AMD and on Intel `auto` keeps its vendor's own rule
    (`AUTO_LANES`): no measurement of these sections holds there."""
    section = _section(_description('elastic', 8, 's'))
    for context in (me._context('gfx942', 's', backend='hip'),
                    me._context('pvc', 's', backend='oneapi')):
        assert not eg.lanes_only_nvidia(section, context)
        assert eg.lanes_only_decline(section, context) is None


@pytest.mark.parametrize('arch,o8', [('sm_100a', 'element'),
                                     ('sm_90a', 'slots'),
                                     ('sm_86', 'slots')])
def test_localfluxall_takes_its_own_rows_in_f64(arch, o8):
    """localFluxAll copies into no intermediate and stores no operator
    sparse: the rows of its signature, the corrector's at o6, hold of it, and
    nothing measured of the corrector.  GB200 alone has such rows, the
    per-element kernel at o8; without one the slot form is taken."""
    for order, form in ((6, 'slots'), (8, o8)):
        section = eg.classify(sm._seissol('gpu_localFluxAll', order, 'd'))[0]
        assert eg.lanes_only(section) is None
        context = me._context(arch, 'd', multi_element='auto')
        row = eg.form_choice(section, context)
        assert (row is None) == (arch != 'sm_100a')
        group, why = eg.auto_plan(section, context)
        assert eg.plan_form(group) == form, why
        if row is not None:
            assert row.form == form
            assert group is not None or why == row.why


def test_a_copy_into_an_intermediate_chains_no_section():
    """R3's copies into an intermediate are values the lanes forms compute,
    no chained section's copies: whatever `classify` takes of the
    corrector's variants that copy into its jump is no chained section."""
    for name in ('jump', 'dense', 'own-jump', 'scaled-add', 'scaled-own'):
        section, _ = eg.classify(_read(_variant(name)))
        assert section is None or not section.chained, name


def test_the_plan_takes_the_corrector_as_auto_does():
    """`plan`, as the generator asks it: at o6 in F64 the slot form on GB200
    and GH200 alike, at o8 the per-element kernel on both."""
    o6 = _read(_description('elastic', 6, 'd'))
    o8 = _read(_description('elastic', 8, 'd'))
    for descrs, form in ((o6, 'slots'), (o8, 'element')):
        for arch in ('sm_100a', 'sm_90a'):
            assert eg.plan_form(eg.plan(descrs, me._context(
                arch, 'd', multi_element='auto'))) == form, (arch, form)


# -- what R3 and R4 still refuse ---------------------------------------------- #

def test_the_slot_form_shuffles_an_operator_step_s_intermediate():
    """A lane holds its column of what an operator step computes, as of a
    scaled copy: the chain of the operator first, and the viscoelastic DR
    flux, whose `Qext` mixes the projection of the fault's points onto the
    cell -- nine shuffles for each row, in the order they are given
    (`test_slot_order` has the one taken)."""
    chain = eg.classify(me._descrs('chain', 4, 's'))[0]
    flux = _section(_description('viscoelastic', 6, 's', 'gpu_nodalFlux[0]'))
    for section in chain, flux:
        plan, why = eg.slots_plan(section, me._context('sm_90a', 's',
                                                       **SLOTS))
        assert plan is not None, why
        assert plan.exchange.broadcast and plan.exchange.count == 9
    assert eg.slot_shuffles(flux, plan) == 9 * 56


@pytest.mark.parametrize('system,columns,elements', [
    ('viscoelastic', 15, 2), ('viscoelastic-fused', 27, 1)])
def test_the_viscoelastic_correctors_mix_nine_columns(system, columns,
                                                      elements):
    """The split viscoelastic corrector adds into `Qext`'s fifteen columns
    and the fused one into `Q`'s 27, and both mix the jump's first nine: a
    lane for each column of the output, and nine shuffles a row."""
    section = _section(_description(system, 6, 's'))
    plan, why = eg.slots_plan(section, me._context('sm_90a', 's', **SLOTS))
    assert plan is not None, why
    assert (plan.mapping.quantities, plan.mapping.elements) == (columns,
                                                                elements)
    assert plan.exchange.broadcast and plan.exchange.count == 9


def test_the_slot_form_copies_no_mixing_step_s_rows():
    """A copy of the flux, whose entries a lane computes a row at a time:
    refused."""
    section = _section(_variant('copied-flux'))
    plan, why = eg.slots_plan(section, me._context('sm_90a', 's', **SLOTS))
    assert plan is None and why == (
        'fluxCopy copies traceProductOnce2, which a mixing product computes '
        'a row at a time')


def test_the_slot_form_adds_onto_no_mixing_step_s_value():
    """A jump assigned the own trace mixed, the reflected trace added onto
    it: the value added onto a lane computes a row at a time, refused."""
    section = _section(_variant('mixed-jump'))
    plan, why = eg.slots_plan(section, me._context('sm_90a', 's', **SLOTS))
    assert plan is None and why == (
        'traceJumpOnce1 adds onto what a mixing product wrote of it, which a '
        'lane computes a row at a time')


def test_the_projection_onto_a_fault_writes_several_outputs():
    """`projectTracesToDR` at o4: the copies of the trace's derivatives into
    an intermediate classify, the slot form and the lanes form write one
    output, not its four."""
    section = _section(_description('elastic', 4, 's',
                                    'gpu_projectTracesToDR[0]'))
    for options, form in ((SLOTS, 'slot'), (LANES, 'lanes')):
        group, why = eg.fill(section, me._context('sm_90a', 's', **options))
        assert group is None
        assert why == f'the {form} form writes one output, not 4'


def test_a_phase_reading_another_s_intermediate_is_refused():
    """The Bernstein basis' derivative, its volume raised from the time
    integral's last Horner sum instead of its own: the phase into `Q` reads
    `taylorSum_1`, which the phase into `I` computes and no memory holds
    between them -- refused.  As SeisSol hands it over, each sum's steps
    run in the phase of the output that reads them, and the slot form takes
    it (`test_bernstein_predictor`)."""
    d = _description('bernstein', 4, 's', 'gpu_derivative')
    ops = d['operations']
    raised = next(op for op in ops if op['result']['name'] == 'I'
                  and len(op['args']) == 2)
    volume = next(op for op in ops if op['result']['name'] == 'Q'
                  and len(op['args']) == 2)
    volume['args'][1]['name'] = raised['args'][1]['name']
    section = _section(d)
    assert section.chained
    plan, why = eg.slots_plan(section, me._context('sm_90a', 's', **SLOTS))
    assert plan is None and why == (
        f'the phase into Q: {raised["args"][1]["name"]}, an intermediate it '
        f'reads, is computed in another phase')


@pytest.mark.parametrize('precision', 'sd')
def test_the_bernstein_taylor_expansion_takes_the_slot_form(precision):
    """Its Horner sum alone, copies into intermediates and the operators
    that raise their degree: the slot form plans it, and `auto` takes it at
    o4 where it won, on GB200 and GH200, and in F32 on a target that was not
    measured."""
    descrs = _read(_description('bernstein', 4, precision,
                                'gpu_derivativeTaylorExpansion'))
    assert eg.plan_form(eg.plan(descrs, me._context(
        'sm_90a', precision, **SLOTS))) == 'slots'
    for arch in ('sm_100a', 'sm_90a', 'sm_86'):
        group = eg.plan(descrs, me._context(arch, precision,
                                            multi_element='auto'))
        assert (group is not None and eg.plan_form(group) == 'slots') is (
            precision == 's' or arch != 'sm_86'), arch

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SeisSol's predictor as the nodal branch's GPU builds hand it over: the
derivative with the volume fused in, which reads `Q` as the derivative's
order 0 and adds the volume's sum of the orders into it at the end, `Q +=
power(d - 1) dQ(d)` for each order `d` (`element_group.classify`'s
`updated`, `test_read_update`).  `_nodal` makes it from the store's
derivative: those adds appended, the stars stored sparse, as the branch's
GPU layout stores them, and `kDivMT` negated, as the branch's matrices
hold it.  So made, it is the branch's own description to the byte, elastic
and acoustic at o4, o6 and o8 in F32 and F64 -- checked against the
branch's captures at 27290581f and aceb85cd0 (yateto 824455b5, layout
`tensorforge.xml`), whose derivative is the same at both.

What is checked here: the predictors of the branch the layout takes and
those it still refuses, each with its reason -- elastic and acoustic a
chained section the slot form plans and the warp form and the tile refuse;
the poroelastic one, whose time integral reads `dQ(1)` where nothing wrote
it, and the fused viscoelastic one, which mixes some columns of `Q` and
not the output's, as the store's derivatives ahead of their volume, which
the branch's captures begin with operation for operation; that `auto` takes
the predictor as the derivative of its signature (`AUTO_READ_THEN_ADDED`)
on sm_90a, sm_100a and sm_86 at o4, o6 and o8 in F32 and F64 -- the slot
form but at o8 in F32 on sm_90a -- the group `force` takes, its comment
saying so; that it declines it where the switch is off; and that the
derivative keeps its forms.  `test_nodal_predictor_oracle` runs it.  CPU
only.
"""

from __future__ import annotations

import pytest

import seissol_suite as fx
import test_form_choices as tfc
import test_multi_element as me
import test_read_update as ru
import test_slot_mapping as ts
from tensorforge.generators import element_group as eg

#: The cells of an acoustic star SeisSol's GPU layout stores, as the nodal
#: branch's captures list them: 6 of 16, the same for the three directions
#: (an elastic star's are `test_multi_element.STAR_ENTRIES`).
ACOUSTIC_STAR_ENTRIES = [[1, 0], [2, 0], [3, 0], [0, 1], [0, 2], [0, 3]]

#: By system: the store's file, the cells of a star its GPU layout stores,
#: and the star's extent, the quantities.
SYSTEMS = {'elastic': ('elastic-linearck', me.STAR_ENTRIES, 9),
           'acoustic': ('acoustic-linearck', ACOUSTIC_STAR_ENTRIES, 4)}

#: An element's basis functions by order.
BASIS = {4: 20, 6: 56, 8: 120}

CASES = [(system, order, precision) for system in SYSTEMS
         for order in (4, 6, 8) for precision in 'sd']


def _store(system, order, precision, kernel='gpu_derivative'):
    """A kernel of the store (`seissol_suite`): `system` its file's name or
    one of `SYSTEMS`."""
    name = SYSTEMS[system][0] if system in SYSTEMS else system
    return fx.description(name, f'{name}-o{order}-{precision}', kernel)


def _sparse(d, system):
    """`d` with its stars stored as SeisSol's GPU builds store them."""
    _, entries, extent = SYSTEMS[system]
    for t in d['tensors']:
        if t['name'].startswith('star('):
            t['storage'] = {'shape': [extent, extent], 'type': 'spp',
                            'entries': entries}
    return d


def _nodal(system='elastic', order=4, precision='s'):
    """The nodal branch's predictor of `system` (see the module): the
    store's derivative with the adds appended, its stars sparse and
    `kDivMT` negated."""
    d = _sparse(ru._with_adds(_store(system, order, precision), order),
                system)
    for t in d['tensors']:
        if t['name'].startswith('kDivMT('):
            t['values']['data'] = [[at, -v] for at, v in t['values']['data']]
    return d


def _descrs(system='elastic', order=4, precision='s'):
    return ru._read(_nodal(system, order, precision))


@pytest.mark.parametrize('system,order,precision', CASES,
                         ids=[f'{s}-o{o}{p}' for s, o, p in CASES])
def test_the_branch_s_predictor_is_a_chained_section(system, order,
                                                      precision):
    """Classified: a chained section that reads `Q` and then adds into it,
    its phases the copies' and one an order, each order's add into `Q` in
    its phase beside the time integral's; to `FORM_CHOICES` the derivative
    with its stars sparse -- three mixing and three operator products an
    order, over the basis' rows."""
    section, why = eg.classify(_descrs(system, order, precision))
    assert section is not None, why
    assert section.chained and eg.read_then_added(section).alias == 'Q'
    phases = section.phases()
    assert [sorted(s.dest.alias for s in phase.scales)
            for phase in phases] == ([['I', 'dQ(0)']]
                                     + [['I', 'Q']] * (order - 1))
    products = 3 * (order - 1)
    assert eg.slot_signature(section) == (True, products, products,
                                          BASIS[order], True)


PLANNED = [c for c in CASES if c[1] < 8]


@pytest.mark.parametrize('system,order,precision', PLANNED,
                         ids=[f'{s}-o{o}{p}' for s, o, p in PLANNED])
def test_the_slot_form_plans_it_and_the_warp_form_and_the_tile_refuse_it(
        system, order, precision):
    """The slot form a phase after another (`_chained_slots`): the copies'
    phase no plan of its own, every order's one; the warp form and the
    high-order tile refuse it, a chained section, which is the lanes
    forms'."""
    descrs = _descrs(system, order, precision)
    section = eg.classify(descrs)[0]
    group = eg.plan(descrs, me._context('sm_90a', precision, **ts.SLOTS))
    assert group is not None and group.lanes.mapping is not None
    phases = group.lanes.phases
    assert len(phases) == order and phases[0] is None
    assert all(plan is not None for plan in phases[1:])
    chained = 'a chained section is the lanes form\'s alone'
    group, why = eg.fill(section, me._context(
        'sm_90a', precision, multi_element='force', multi_element_fma='warp'))
    assert group is None and chained in why
    group, why = eg.fill(section, me._context('sm_100a', precision,
                                              **tfc.FORCED), form='tile')
    assert group is None and chained in why


#: The branch's other predictors, as the store's derivatives ahead of their
#: volume -- the branch's captures begin with those operations, operation
#: for operation -- and what refuses them: (store, order, precision, form,
#: why).
REFUSED = [
    ('poroelastic-stp', 4, 's', 'classify',
     'operation 9 reads dQ(1) where nothing wrote it'),
    ('viscoelastic-linearck', 6, 's', 'slots',
     'the phase into dQ(1): Q mixes columns (9, 27), not the first of the '
     'output\'s (0, 27)')]


@pytest.mark.parametrize('store,order,precision,form,why', REFUSED,
                         ids=[s for s, *_ in REFUSED])
def test_what_the_layout_still_refuses(store, order, precision, form, why):
    """The poroelastic predictor: its first order assigns `dQ(1)` the
    source term's columns and adds the operators' rows into the rest, and
    the time integral reads it whole -- rows of columns nothing wrote, which
    the layout would read as memory holds them (`classify`).  The fused
    viscoelastic one: its first order mixes `Q`'s columns 9 to 27, the
    anelastic ones, where the slot form mixes over the output's columns, 0
    to 27, a lane each (`slots_plan`).  Neither is the read-then-add: each
    stays the per-element kernel under `auto`."""
    descrs = ru._read(_store(store, order, precision))
    section, reason = eg.classify(descrs)
    if form == 'classify':
        assert section is None and reason == why
    else:
        assert section is not None, reason
        plan, reason = eg.slots_plan(section, me._context('sm_90a',
                                                          precision))
        assert plan is None and reason == why
    assert eg.plan(descrs, me._context('sm_90a', precision,
                                       **tfc.AUTO)) is None


AUTO_PICKS = [(arch, order, precision) for arch in ('sm_90a', 'sm_100a',
                                                    'sm_86')
              for order in (4, 6, 8) for precision in 'sd']

#: The orders and precisions at which the derivative with its stars sparse
#: stays per element on GH200 by its rows of `FORM_CHOICES`.  Elsewhere the
#: slot form, by a row or `auto`'s rule.
PER_ELEMENT = {'elastic': ((8, 's'),), 'acoustic': ((4, 's'), (4, 'd'))}


def _picked(system, arch, order, precision):
    """The form `auto` takes the branch's predictor in: the derivative's.
    sm_86 takes GH200's rows, behind one of its own for the acoustic one at o4
    in F32."""
    own = arch == 'sm_86' and (system, order, precision) == (
        'acoustic', 4, 's')
    return ('element' if arch != 'sm_100a' and not own
            and (order, precision) in PER_ELEMENT[system] else 'slots')


@pytest.mark.parametrize('system', list(SYSTEMS))
@pytest.mark.parametrize('arch,order,precision', AUTO_PICKS,
                         ids=[f'o{o}{p}-{a}' for a, o, p in AUTO_PICKS])
def test_auto_takes_the_predictor_as_the_derivative(system, arch, order,
                                                    precision):
    """`auto` takes the predictor (`AUTO_READ_THEN_ADDED`) in the form of
    the derivative of its signature, in the slot form the group `force`
    takes in it."""
    descrs = _descrs(system, order, precision)
    group = eg.plan(descrs, me._context(arch, precision, **tfc.AUTO))
    assert tfc._form(group) == _picked(system, arch, order, precision)
    if group is not None:
        forced = eg.plan(descrs, me._context(arch, precision, **ts.SLOTS))
        assert (group.elements, group.lanes) == (forced.elements,
                                                 forced.lanes)


@pytest.mark.parametrize('arch,order,precision', AUTO_PICKS,
                         ids=[f'o{o}{p}-{a}' for a, o, p in AUTO_PICKS])
def test_the_derivative_keeps_its_form(arch, order, precision):
    """The derivative itself, its stars sparse, in the forms the predictor
    takes, and its comment says nothing of an add."""
    descrs = ru._read(_sparse(_store('elastic', order, precision),
                              'elastic'))
    group = eg.plan(descrs, me._context(arch, precision, **tfc.AUTO))
    assert tfc._form(group) == _picked('elastic', arch, order, precision)
    assert group is None or 'added into' not in group.form_note


def test_auto_s_comment_says_how_it_took_it(monkeypatch):
    """The kernel's comment: `Q` read and then added into, taken in the slot
    form by the rows and the rule of its signature, which were measured
    without the adds."""
    monkeypatch.setattr(eg, 'AUTO_READ_THEN_ADDED', True)
    descrs = _descrs('elastic', 4, 's')
    context = me._context('sm_90a', 's', **tfc.AUTO)
    note = ('Q read, then added into: the slot form by the rows and the '
            'rule of its signature, measured without the adds '
            '(AUTO_READ_THEN_ADDED)')
    assert eg.plan(descrs, context).form_note == note
    kernel = me._generate(descrs, context).get_kernel()
    assert f'// multi_element=auto: {note}' in kernel


def test_auto_declines_it_where_the_switch_is_off(monkeypatch):
    """`AUTO_READ_THEN_ADDED` off: the per-element kernel, and why."""
    monkeypatch.setattr(eg, 'AUTO_READ_THEN_ADDED', False)
    descrs = _descrs('elastic', 6, 's')
    context = me._context('sm_90a', 's', **tfc.AUTO)
    group, why = eg.auto_plan(eg.classify(descrs)[0], context)
    assert group is None and why == ('`auto` takes no section that reads Q '
                                     'and then adds into it '
                                     '(`AUTO_READ_THEN_ADDED`)')
    assert eg.plan(descrs, context) is None

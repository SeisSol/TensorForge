# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An element's tensor read, then added into, in a chained section
(`element_group.classify`'s `updated`): the nodal branch's fused
predictor, which reads `Q` as the derivative's order 0 and adds the
volume's sum of the orders into it at the end -- here SeisSol's derivative
with those adds appended, `Q += power(d - 1) dQ(d)` for each order `d`.

What is checked here: the predictor classifies, a chained section whose
phases read `Q` -- the copies' phase and the first order's -- ahead of every
add into it, each order's add after its time integral's in the order's
phase; what the rule refuses -- a read after an add or between two; that the
first of the writes may assign it; that the warp form and the tile refuse it
and the lanes forms take it where they are asked for; that the lanes form adds
into `Q` after the first order's column passes, which read it, in a pass of its
own; that `auto` takes it as the derivative, whose signature it has, in the
derivative's forms, and declines it where `AUTO_READ_THEN_ADDED` is off; and
the slot form and the lanes form on the host oracle, every output against
NumPy, `Q` among them.  The branch's own predictor, its stars sparse, is
`test_nodal_predictor`'s.  CPU only.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import test_form_choices as tfc
import test_multi_element as me
import test_slot_mapping as ts
from harness.element_group import every
from small_lists import Operations
from tensorforge.common.basic_types import Datatype
from tensorforge.plan import element_group as eg


def _with_adds(d, order):
    """`d`, a description of SeisSol's derivative at `order`, with the nodal
    branch's adds appended: `Q += power(d - 1) dQ(d)` for each order `d`,
    each the time integral's `I += power(d) dQ(d)` into `Q`, its factor --
    yateto's alpha -- the order before's."""
    for k in range(1, order):
        taylor = next(op for op in d['operations']
                      if op['result']['name'] == 'I'
                      and op['args'][0]['name'] == f'dQ({k})')
        add = copy.deepcopy(taylor)
        add['result']['name'] = 'Q'
        add['linear']['alpha']['name'] = f'power({k - 1})'
        d['operations'].append(add)
    return d


def _predictor_description(order=4, precision='s'):
    """SeisSol's derivative (`test_multi_element`'s fixture) with the nodal
    branch's adds appended (`_with_adds`)."""
    d = json.loads(json.dumps(me.DESCRIPTIONS['derivative'](order, precision)))
    return _with_adds(d, order)


def _read(d):
    from tensorforge.frontend.yateto import DescriptionReader
    return DescriptionReader(None, {}).read(d)[0]


def _descrs(order=4, precision='s'):
    return _read(_predictor_description(order, precision))


def _changed(change, order=4, precision='s'):
    """The predictor with one thing changed: `assigned`, its first add into
    `Q` an assignment, of the rows it copies (a scaled copy assigns its
    window onto the same rows); `after`, the time integral's copy of `Q`
    moved behind the adds, an add like the others; `between`, moved between
    the first two; `behind`, `assigned` and `after`."""
    d = _predictor_description(order, precision)
    ops = d['operations']
    adds = [n for n, op in enumerate(ops) if op['result']['name'] == 'Q']
    if change in ('assigned', 'behind'):
        op = ops[adds[0]]
        op.setdefault('linear', {})['add'] = False
        op['result']['bbox'] = copy.deepcopy(op['args'][0]['bbox'])
    if change != 'assigned':
        first = next(n for n, op in enumerate(ops)
                     if op['result']['name'] == 'I'
                     and op['args'][0]['name'] == 'Q')
        moved = ops.pop(first)
        moved.setdefault('linear', {})['add'] = True
        ops.insert(adds[1] - 1 if change == 'between' else len(ops), moved)
    return _read(d)


@pytest.mark.parametrize('order,precision', [(4, 's'), (6, 'd')])
def test_the_predictor_is_a_chained_section(order, precision):
    """The derivative's phases, `Q` an input and an output: read by the
    copies' phase -- the time integral's and order 0's copies of it -- and by
    the first order's mixing, ahead of every add into it; each order's add
    in the order's phase, after the time integral's, from the order's
    output."""
    section, why = eg.classify(_descrs(order, precision))
    assert section is not None, why
    assert section.chained
    assert any(b.tensor.alias == 'Q' for b in section.inputs)
    assert any(t.alias == 'Q' for t in section.outputs)
    phases = section.phases()
    assert len(phases) == order
    copies = phases[0]
    assert not copies.main and sorted(s.dest.alias for s in copies.scales) \
        == ['I', 'dQ(0)']
    for d, phase in enumerate(phases[1:], 1):
        assert phase.main[-1].dest.alias == f'dQ({d})'
        read = 'Q' if d == 1 else f'dQ({d - 1})'
        assert all(s.products[0].first.tensor.alias == read
                   for s in phase.main[:3])
        taylor, add = phase.scales
        assert (taylor.dest.alias, add.dest.alias) == ('I', 'Q')
        p = add.products[0]
        assert (p.first.tensor.alias, p.second.tensor.alias, p.add) == (
            f'dQ({d})', f'power({d - 1})', True)
    reads = {n for n, phase in enumerate(phases)
             for s in phase.main + phase.scales for t in s.reads()
             if t.alias == 'Q'}
    assert reads == {0, 1}


@pytest.mark.parametrize('change', ['after', 'between', 'behind'])
def test_a_tensor_is_read_only_ahead_of_its_writes(change):
    """Every read of the tensor ahead of the first write into it: a read
    after an add -- behind them all or between two -- or behind what is
    assigned after a read is the old rule's refusal."""
    section, why = eg.classify(_changed(change))
    assert section is None and 'Q is written and read in the section' in why


def _assigned(add=False, datatype=Datatype.F64):
    """Two orders of a state, `D = Q M; E = D N`, and that the sum of both:
    the first one assigned, or with `add` added like the second."""
    ops = Operations(
        constants='C', numbers={'C': np.array([[0.5, 2.0]])},
        datatype=datatype, shapes={
            **dict.fromkeys('QDE', (20, 9)), **dict.fromkeys('MN', (9, 9)),
            'C': (1, 2)})
    ops.product('D', 'Q', 'M')
    ops.product('E', 'D', 'N')
    ops.scaled('Q', 'D', 'C', (0, 0), add=add)
    ops.scaled('Q', 'E', 'C', (0, 1), add=True)
    return ops


def test_the_first_of_the_writes_may_assign_it():
    """The section's phases are those of the adds, `Q` an input and an
    output of it still.  Not half of its rows: an assignment leaves the others
    zero, and no lane has them."""
    section, why = eg.classify(_changed('assigned'))
    assert section is None and why.endswith(
        'assigns a window of Q, whose rest it would have to zero')
    assigned, added = (eg.classify(_assigned(add).descriptions)[0]
                       for add in (False, True))
    for section in (assigned, added):
        assert any(b.tensor.alias == 'Q' for b in section.inputs)
        assert any(t.alias == 'Q' for t in section.outputs)
    one, other = ([[s.dest.alias for s in phase.main + phase.scales]
                   for phase in section.phases()]
                  for section in (assigned, added))
    assert one == other


def test_the_warp_form_and_the_tile_refuse_it():
    """A chained section: the warp form stages an element's operands ahead of
    its steps, and so does the tile; the lanes form and its slot form take
    it, a phase after another."""
    section = eg.classify(_descrs())[0]
    group, why = eg.fill(section, me._context('sm_90', 's',
                                              multi_element='force'))
    assert group is None and 'the lanes form\'s alone' in why
    group, why = eg.fill(section, me._context(
        'sm_100a', 's', **tfc.FORCED), form='tile')
    assert group is None and 'the lanes form\'s alone' in why
    for options in (ts.SLOTS, me.LANES):
        group = eg.plan(_descrs(), me._context('sm_90', 's', **options))
        assert group is not None and group.lanes is not None
        assert group.lanes.phases and group.lanes.phases[0] is None
    assert eg.plan(_descrs(), me._context(
        'sm_90', 's', **ts.SLOTS)).lanes.mapping is not None


def test_the_lanes_form_adds_into_what_a_phase_reads_in_a_pass_of_its_own():
    """The lanes form computes a phase a column pass after another, each
    pass mixing every column of what the phase reads: the first order's add
    into `Q`, which its passes read, is a pass of its own after theirs --
    added into a column ahead of the next pass, `Q` would be read back by it
    changed.  The other orders' adds stay in their passes, which read the
    order before and not `Q`: a pass for the copies, one an order, and one
    for the first order's add."""
    import re
    order = 6
    kernel = me._generate(_descrs(order), me._context(
        'sm_90', 's', **me.LANES)).get_kernel()
    loops = re.findall(r'for \(int32_t v\d+_c = 0; v\d+_c < (\d+);', kernel)
    assert loops == ['9'] * (order + 1)


#: (order, precision, arch, form): `auto` on the NVIDIA targets, and the
#: form it takes the derivative in there -- by the derivative's rows of
#: `FORM_CHOICES`, or by its rule (`test_slot_mapping.AUTO_CASES`,
#: `test_form_choices.AUTO_FORMS`).
AUTO = [(4, 's', 'sm_100a', 'slots'), (4, 's', 'sm_120', 'element'),
        (4, 'd', 'sm_120', 'slots'), (6, 's', 'sm_90a', 'slots'),
        (6, 'd', 'sm_90a', 'slots'), (6, 'd', 'sm_100a', 'slots'),
        (8, 's', 'sm_90a', 'slots')]


@pytest.mark.parametrize('order,precision,arch,form', AUTO,
                         ids=[f'o{o}{p}-{a}' for o, p, a, _ in AUTO])
def test_auto_takes_it_as_the_derivative(order, precision, arch, form):
    """`auto` takes a section that reads a tensor and then adds into it
    (`read_then_added`, `AUTO_READ_THEN_ADDED`) as the derivative: the adds
    are scaled copies, which the signature does not count, so the predictor
    is the derivative to `FORM_CHOICES` and takes its form -- by its rows or
    by `auto`'s rule -- in the slot form the group `force` takes."""
    context = me._context(arch, precision, **tfc.AUTO)
    predictor = eg.classify(_descrs(order, precision))[0]
    derivative = eg.classify(me._descrs('derivative', order, precision))[0]
    assert eg.read_then_added(predictor).alias == 'Q'
    assert eg.read_then_added(derivative) is None
    assert eg.slot_signature(predictor) == eg.slot_signature(derivative)
    group = eg.plan(_descrs(order, precision), context)
    assert tfc._form(group) == form
    assert tfc._form(eg.plan(me._descrs('derivative', order, precision),
                             context)) == form
    if form == 'slots':
        forced = eg.plan(_descrs(order, precision),
                         me._context(arch, precision, **ts.SLOTS))
        assert (group.elements, group.lanes) == (forced.elements,
                                                 forced.lanes)


def test_auto_declines_it_where_the_switch_is_off(monkeypatch):
    """`AUTO_READ_THEN_ADDED` off: `auto` takes no section that reads a
    tensor and then adds into it -- the per-element kernel -- where it takes
    the derivative as before."""
    monkeypatch.setattr(every, 'AUTO_READ_THEN_ADDED', False)
    context = me._context('sm_90a', 's', **tfc.AUTO)
    group, why = eg.auto_plan(eg.classify(_descrs(6))[0], context)
    assert group is None and why == ('`auto` takes no section that reads Q '
                                     'and then adds into it '
                                     '(`AUTO_READ_THEN_ADDED`)')
    assert eg.plan(_descrs(6), context) is None
    assert tfc._form(eg.plan(me._descrs('derivative', 6, 's'),
                             context)) == 'slots'


#: (arch, order, precision, form): the slot form and the lanes form on CUDA
#: and on CDNA's wave of 64.
ORACLE = [('sm_90', 4, 's', 'slots'), ('sm_90', 4, 'd', 'slots'),
          ('sm_90', 6, 's', 'slots'), ('gfx942', 4, 'd', 'slots'),
          ('sm_90', 4, 's', 'lanes'), ('sm_90', 6, 's', 'lanes'),
          ('gfx942', 4, 'd', 'lanes')]


@pytest.mark.oracle
@pytest.mark.parametrize('form', ['slots', 'lanes'])
@pytest.mark.parametrize('arch,datatype', [
    ('sm_90', Datatype.F32), ('gfx942', Datatype.F64)],
    ids=['sm_90-s', 'gfx942-d'])
def test_the_first_of_its_terms_assigned(arch, datatype, form):
    ops = _assigned(datatype=datatype)
    gen = ops.build(arch, 'cuda' if arch == 'sm_90' else 'hip', **(
        ts.SLOTS if form == 'slots' else me.LANES))
    group = gen.built._element_group
    assert group is not None and group.lanes.phases
    assert (group.lanes.mapping is not None) == (form == 'slots')
    races = []
    assert not ops.wrong_in(gen, races, batch=group.elements + 7, within=(
        1e-10 if datatype is Datatype.F64 else 2e-5)) and not races


@pytest.mark.oracle
@pytest.mark.parametrize('arch,order,precision,form', ORACLE, ids=[
    f'{a}-o{o}{p}-{f}' for a, o, p, f in ORACLE])
def test_the_predictor_on_the_oracle(arch, order, precision, form):
    """The predictor's phases on the host oracle over a group and seven
    elements more, every output against NumPy: the time integral, each
    order's derivative and `Q` -- read as the oracle filled it and added
    into, each order from the column the lane holds; and no access to shared
    memory that no barrier orders."""
    backend = 'cuda' if arch.startswith('sm_') else 'hip'
    options = ts.SLOTS if form == 'slots' else me.LANES

    def given():
        return _descrs(order, precision)
    gen = me._generate(given(), me._context(arch, precision, backend=backend,
                                            **options))
    group = gen.built._element_group
    assert group is not None and group.lanes is not None
    assert group.lanes.phases
    assert (group.lanes.mapping is not None) == (form == 'slots')
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(gen, count)
    want = me._owed_zeros(gen, me._reference_all(given())(inputs, scalars))
    assert sorted(want) == sorted(['I', 'Q'] + [f'dQ({d})'
                                                for d in range(order)])
    tolerance = 1e-12 if precision == 'd' else 1e-6
    for alias in want:
        got = after(tensors[alias])
        for e in range(count):
            scale = np.abs(want[alias][e]).max() or 1.0
            error = np.abs(got[e] - want[alias][e]).max() / scale
            assert error <= tolerance, (alias, e, error)

# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The multi-element layout's slot form (`Options.multi_element_fma`
`slots`, `element_group.SlotMapping`, `compute.multi_element._SlotTrip`):
the lanes form with its lanes laid out by a lead -- a warp's elements and
their columns flattened, `lane = i mod W`, `slot = i div W` -- one slot a
lane: nine lanes an element, three elements a warp of 32 on CUDA, on RDNA
and on gfx125x (L9), seven a wave of 64 on CDNA, each lane one column of
its element, and the mixing's other columns brought by shuffles planned at
generation.

What is checked here: the mappings and the exchange plan, the fill rule
and each reason it refuses, the kernel's shape -- the lanes' binding and
mask, the shuffles a row, no shared memory -- the build for sm_90a, the host
oracle over two trips of a group with partial and masked warps on every
shape the form takes, and on the local GPU against NumPy.
"""

from __future__ import annotations

import copy
import functools
import re
import types

import numpy as np
import pytest

import test_multi_element as me
from harness import machine
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.exceptions import InternalError
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan import element_group as eg

#: The slot form, where the layout is forced.
SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots'}


def _diagonal_star_description(order=4, precision='s'):
    """SeisSol's sparse star with its diagonal stored as well: a column
    multiplies its own entry, and the columns that read two others receive
    nothing by the third shuffle -- whose coefficient, the diagonal's cell
    were it read, has to be zero."""
    d = me._sparse_star_description(order, precision)
    entries = sorted([list(c) for c in me.STAR_ENTRIES]
                     + [[q, q] for q in range(9)], key=lambda c: (c[1], c[0]))
    for t in d['tensors']:
        if t['name'].startswith('star('):
            t['storage']['entries'] = entries
    return d


def _copied_description(order=4, precision='s'):
    """The volume, then its output copied, `P = Q` over the rows it adds
    into, all that `P` has: a chained section of one phase, whose copy reads
    an output that accumulated from the column the lane holds -- what the
    output holds after the phase, not the phase's sums alone."""
    import copy
    import json
    d = json.loads(json.dumps(me._volume_description(order, precision)))
    q = next(t for t in d['tensors'] if t['name'] == 'Q')
    last = d['operations'][-1]
    box = [list(last['result']['bbox'][0]), list(last['result']['bbox'][1])]
    d['tensors'].append({
        **copy.deepcopy(q), 'name': 'P', 'alignment': 0, 'storage': {
            **q['storage'], 'start': box[0],
            'sizes': [end - start for start, end in zip(*box)]}})

    def view(name):
        return {'name': name, 'indices': ['a', 'b'], 'bbox': box,
                'offset': [0, 0], 'offset_from': None, 'sliced': False}
    d['operations'].append({
        'type': 'multilinear', 'result': view('P'), 'args': [view('Q')],
        'condition': [], 'permute': [[0, 1]], 'target': [[0, 1]],
        'linear': {'alpha': last['linear']['alpha'], 'add': False}})
    return d


def _wide_description(order=4, precision='s'):
    """The volume of 27 quantities, as the fused viscoelastic equations have
    them: an element of its own for every warp."""
    import json
    d = json.loads(json.dumps(me._volume_description(order, precision)))
    for t in d['tensors']:
        storage = t['storage']
        assert 9 not in storage['shape'][:1] or t['name'].startswith('star(')
        for key in ('shape', 'sizes'):
            storage[key] = [27 if n == 9 else n for n in storage.get(key, [])]
    for op in d['operations']:
        for access in (op['result'], *op['args']):
            access['bbox'][1] = [27 if n == 9 else n
                                 for n in access['bbox'][1]]
    return d


#: The descriptions made here, beside `test_multi_element`'s.
DESCRIPTIONS = {'diagonal-star': _diagonal_star_description,
                'copied': _copied_description, 'wide': _wide_description}


def _descrs(shape='volume', order=4, precision='s'):
    if shape not in DESCRIPTIONS:
        return me._descrs(shape, order, precision)
    from tensorforge.frontend.yateto import DescriptionReader
    return DescriptionReader(None, {}).read(
        DESCRIPTIONS[shape](order, precision))[0]


def _plan(shape='volume', order=4, precision='s', arch='sm_90', **options):
    context = me._context(arch, precision, **{**SLOTS, **options})
    section, why = eg.classify(_descrs(shape, order, precision))
    assert section is not None, why
    return eg.fill(section, context), section, context


# -- the mappings ------------------------------------------------------------ #

def test_nine_lanes_an_element_is_three_elements_a_warp():
    """L9: element-outer and unpadded, one slot a lane -- lane `9 e + q` --
    27 of 32 lanes, each one element's."""
    m = eg.split_mapping(9, 9, 32)
    assert (m.name, m.elements, m.slots, m.lanes, m.busy) == ('L9', 3, 1, 9,
                                                              27)
    assert all(m.item(lane, 0) == divmod(lane, 9) for lane in range(27))
    assert all(m.item(lane, 0) is None for lane in range(27, 32))
    assert m.place(2, 4) == (22, 0) and m.one_element()


def test_three_lanes_an_element_take_three_slots():
    """L3: quantity `q` on lane `q mod 3` of its element's three, at slot
    `q div 3` -- ten elements on 30 lanes."""
    m = eg.split_mapping(3, 9, 32)
    assert (m.elements, m.slots, m.busy) == (10, 3, 30)
    assert m.place(4, 7) == (13, 2) and m.one_element()


def test_a_wrapped_lead_puts_two_elements_on_a_lane():
    """E7 element-outer: 63 items in two slots of 32 lanes, a lane's slots
    of two elements where the wrap falls -- no lane binds one element."""
    m = eg.wrapped_mapping(7, 9, 32)
    assert (m.elements, m.slots, len(m.items)) == (7, 2, 63)
    assert m.place(3, 5) == (0, 1) and m.item(31, 1) is None
    assert not m.one_element()


# -- the exchange ------------------------------------------------------------ #

def _needs(mapping, pattern):
    """Each busy lane's needs under `pattern(q_from, q_to)`."""
    return {lane: {x for x in range(mapping.quantities)
                   if x != q and pattern(x, q)}
            for lane, _, _, q in mapping.items}


def test_a_dense_star_takes_nine_broadcasts_a_row():
    """Every lane needs every other quantity of its element: broadcasts
    (`element_group.BROADCASTS`) -- shuffle k brings quantity k to every
    lane of the element, from its lane `9 e + k`, the lane holding it
    reading itself: nine a row, one more than the eight the needs take, so
    that a lane's coefficient of term k is its column's entry k.  The idle
    lanes read themselves."""
    m = eg.split_mapping(9, 9, 32)
    x = eg.plan_exchange(m, _needs(m, lambda a, b: True))
    assert (x.count, x.bound, x.broadcast) == (9, 8, True)
    for lane in range(27):
        e, q = divmod(lane, 9)
        assert [x.received[k][lane] for k in range(9)] == list(range(9))
        assert [x.sources[k][lane] for k in range(9)] == [
            9 * e + k for k in range(9)]
    assert all(x.sources[k][lane] == lane and x.received[k][lane] == -1
               for k in range(9) for lane in range(27, 32))
    assert all(x.full(k, m) for k in range(9))


def test_needs_short_of_every_quantity_take_a_rotation():
    """Where a lane needs fewer than all -- here all but the quantity four
    after its own -- the needs plan: as many shuffles as the most a lane
    needs, each lane receiving its needs once, in the order after its own
    quantity, each from that quantity's lane."""
    m = eg.split_mapping(9, 9, 32)
    x = eg.plan_exchange(m, _needs(m, lambda a, b: (a - b) % 9 != 4))
    assert (x.count, x.bound, x.broadcast) == (7, 7, False)
    assert set(x.kinds) == {'lanes'}
    for lane in range(27):
        e, q = divmod(lane, 9)
        got = [x.received[k][lane] for k in range(7)]
        assert got == [(q + d) % 9 for d in (1, 2, 3, 5, 6, 7, 8)]
        assert [x.sources[k][lane] for k in range(7)] == [9 * e + g
                                                          for g in got]


def test_seissols_sparse_star_takes_three():
    """The star as SeisSol's GPU layout stores it (`me.STAR_ENTRIES`): an
    output column reads two or three others, so three shuffles a row; a
    column of two receives nothing by the third."""
    m = eg.split_mapping(9, 9, 32)
    stored = {tuple(c) for c in me.STAR_ENTRIES}
    x = eg.plan_exchange(m, _needs(m, lambda a, b: (a, b) in stored))
    assert x.count == 3
    assert not x.full(2, m) and x.full(0, m)
    for lane in range(27):
        q = lane % 9
        got = {x.received[k][lane] for k in range(3)} - {-1}
        assert got == {a for a, b in stored if b == q}


def test_several_slots_a_lane_are_not_exchanged_yet():
    with pytest.raises(ValueError, match='3 slots a lane'):
        eg.plan_exchange(eg.split_mapping(3, 9, 32), {})


# -- the fill rule ----------------------------------------------------------- #

@pytest.mark.parametrize('order,precision,arch', [
    (4, 's', 'sm_86'), (4, 'd', 'sm_120'), (6, 's', 'sm_86'),
    (6, 'd', 'sm_80')])
def test_the_volume_takes_l9_in_blocks_of_four_warps(order, precision, arch):
    """L9 on CUDA whatever the order and the precision: a block of four
    warps, each its own three elements, a group of twelve; the star dense,
    nine broadcasts and every one a term of each product, the lane's own
    column among them."""
    (group, why), section, _ = _plan('volume', order, precision, arch)
    assert group is not None, why
    plan = group.lanes
    assert (group.elements, group.warps, group.threads) == (12, 4, 32)
    assert plan.mapping == eg.split_mapping(9, 9, 32)
    assert (plan.exchange.count, plan.exchange.broadcast) == (9, True)
    mixing = [p for s in section.steps for p in s.products
              if p.kind is eg.Kind.MIXING]
    assert all(eg.slot_terms(plan, p, 0) == list(range(9))
               for p in mixing)
    assert all(s.lowering == 'lane' for s in group.section.steps)


def test_the_sparse_star_drops_the_own_term():
    """SeisSol's star stores no diagonal: no lane multiplies its own
    column, three shuffles a row, three terms a product."""
    (group, why), section, _ = _plan('sparse-star', 6, 's')
    assert group is not None, why
    plan = group.lanes
    assert (plan.exchange.count, plan.exchange.broadcast) == (3, False)
    mixing = [p for s in section.steps for p in s.products
              if p.kind is eg.Kind.MIXING]
    assert all(eg.slot_terms(plan, p, 0) == [0, 1, 2] for p in mixing)
    assert plan.registers < eg.slots_plan(
        eg.classify(me._descrs('volume', 6, 's'))[0],
        me._context('sm_90', 's', **SLOTS))[0].registers


def test_a_stored_diagonal_keeps_the_own_term_and_zeroes_the_rest():
    """With the diagonal stored, every column multiplies its own entry;
    three shuffles still, the third bringing three of the columns nothing
    (`Exchange.full`)."""
    (group, why), section, _ = _plan('diagonal-star', 4, 'd')
    assert group is not None, why
    plan = group.lanes
    assert plan.exchange.count == 3
    assert [plan.exchange.full(k, plan.mapping) for k in range(3)] == [
        True, True, False]
    mixing = [p for s in section.steps for p in s.products
              if p.kind is eg.Kind.MIXING]
    assert all(eg.slot_terms(plan, p, 0) == [-1, 0, 1, 2] for p in mixing)


def test_the_option_keeps_the_description_unreassociated():
    """`reassociate_products` puts the operator first and mixes its
    intermediate after it: of the derivative the slot form then mixes three
    intermediates an order where it mixes the order before once for the
    three directions.  The form taken, as the lanes form, keeps the
    description as yateto wrote it."""
    shuffles = [me._generate(
        me._descrs('derivative', 4, 's'), me._context(
            'sm_90', 's', reassociate_products=asked, **SLOTS)
        ).get_kernel().count('gather<') for asked in (False, True)]
    assert shuffles[0] == shuffles[1] > 0


def test_an_operator_section_takes_as_many_lanes_as_columns():
    """No mixing at all: a lane a column of the output, no shuffle --
    `plConvertToModal`'s six columns, five elements a warp."""
    (group, why), _, _ = _plan('plConvertToModal', 4, 's')
    assert group is not None, why
    assert group.lanes.mapping == eg.split_mapping(6, 6, 32)
    assert group.lanes.exchange.count == 0 and group.elements == 20


@pytest.mark.parametrize('arch,backend,taken', [
    ('gfx942', 'hip', True), ('gfx1150', 'hip', True),
    ('pvc', 'oneapi', False)])
def test_the_slot_form_is_written_for_cuda_and_hip(arch, backend, taken):
    context = me._context(arch, 's', backend=backend, **SLOTS)
    section, _ = eg.classify(me._descrs('volume', 4, 's'))
    plan, why = eg.slots_plan(section, context)
    if taken:
        assert plan is not None, why
        return
    assert plan is None
    assert 'written for CUDA on NVIDIA and HIP on AMD' in why


#: The targets of HIP the slot form is written for, by the lanes of their
#: wave: CDNA's 64, RDNA's and gfx125x's 32.
HIP_WAVES = [('gfx90a', 64), ('gfx942', 64), ('gfx950', 64), ('gfx1150', 32),
             ('gfx1201', 32), ('gfx1250', 32), ('gfx1251', 32)]


@pytest.mark.parametrize('shape', ['volume', 'derivative'])
@pytest.mark.parametrize('arch,warps,caps', [
    ('sm_100a', 1, [4, 8, 12]), ('sm_90a', 1, [4, 8, 12]),
    ('sm_120', 4, [1, 2, 3])])
def test_a_block_is_a_warp_where_that_is_the_faster(arch, warps, caps, shape):
    """On GH200 and GB200 a warp a block, three elements; elsewhere four.  The
    register caps the tuner tries are blocks an SM: as many warps of one as
    of the other."""
    from tensorforge.generators import tuning
    descrs = me._descrs(shape, 4, 's')
    context = me._context(arch, 's', **SLOTS)
    gen = me._generate(descrs, context)
    group = gen.built._element_group
    assert group.lanes.units == group.warps == warps
    assert group.elements == 3 * warps
    x, y, z = gen.built._launch.block
    assert x * y * z == 32 * warps
    knob, = (k for k in tuning.space(descrs, context)
             if k.name == 'min_blocks_per_sm')
    assert list(knob.values(tuning.Candidate())) == caps


def _light(rows, chained):
    """A flux of four quantities over `rows` rows in F32, its operator dense
    -- `chained`, a second one on what the first wrote."""
    shapes = {'X': (rows, 4), 'A': (4, 4), 'W': (rows, 4), 'P': (rows, rows),
              'Y': (rows, 4), 'V': (rows, 4), 'Z': (rows, 4)}
    ops = Operations(temporaries='W V', constants='P', shapes=shapes,
                     datatype=Datatype.F32, numbers={
                         'P': np.arange(1., rows * rows + 1).reshape(
                             rows, rows)})
    ops.product('W', 'X', 'A')
    ops.product('Y', 'P', 'W')
    if chained:
        ops.product('V', 'Y', 'A')
        ops.product('Z', 'P', 'V')
    return ops


@pytest.mark.parametrize('chained,arch,rows,words,warps', [
    (False, 'sm_100a', 4, 28, 4), (False, 'sm_100a', 8, 32, 4),
    (False, 'sm_100a', 9, 33, 1), (False, 'sm_90a', 8, 32, 4),
    (False, 'sm_90a', 9, 33, 1), (False, 'sm_86', 9, 33, 4),
    (True, 'sm_100a', 4, 32, 4), (True, 'sm_100a', 5, 34, 1),
    (True, 'sm_90a', 5, 34, 1)])
def test_a_light_body_keeps_four_warps_a_block(chained, arch, rows, words,
                                               warps):
    """An SM runs 32 blocks at a time: of one warp each they leave half of it
    empty, where a lane holds 32 words or less -- a chain with the column it
    keeps from the phase before."""
    ops = _light(rows, chained)
    section, why = eg.classify([op for d in ops.descriptions
                                for op in d.operations()])
    assert section is not None and section.chained == chained, why
    plan, why = eg.slots_plan(section, me._context(arch, 's', **SLOTS))
    assert plan is not None, why
    assert (plan.registers, plan.units) == (words, warps)
    assert ops.wrong(arch, **SLOTS) == {}


@pytest.mark.parametrize('arch,warps,caps', [
    ('sm_100a', 2, [2, 4, 6]), ('sm_90a', 2, [2, 4, 6]),
    ('sm_86', 4, [1, 2, 3])])
def test_a_block_is_of_two_elements_at_least(arch, warps, caps):
    """27 quantities, an element a warp: where a block is a warp it is of two
    then, as a group of one element is none."""
    from tensorforge.generators import tuning
    descrs = _descrs('wide')
    context = me._context(arch, 's', **SLOTS)
    group = me._generate(descrs, context).built._element_group
    assert group.lanes.mapping == eg.split_mapping(27, 27, 32)
    assert group.elements == group.warps == warps
    knob, = (k for k in tuning.space(descrs, context)
             if k.name == 'min_blocks_per_sm')
    assert list(knob.values(tuning.Candidate())) == caps


@pytest.mark.parametrize('arch,wave', HIP_WAVES)
def test_on_hip_the_lead_wraps_over_the_wave(arch, wave):
    """L9 over the target's wave (`slot_width`): seven elements on 63 of
    its 64 lanes on CDNA, three on 27 of 32 on RDNA and gfx125x -- four
    warps a block, each its own elements."""
    (group, why), _, _ = _plan('volume', 4, 's', arch=arch, backend='hip')
    assert group is not None, why
    mapping = group.lanes.mapping
    assert mapping == eg.split_mapping(9, 9, wave)
    assert (mapping.elements, mapping.busy) == (wave // 9, wave // 9 * 9)
    assert eg.slot_width(me._context(arch, 's', backend='hip')) == wave
    assert group.threads == wave and group.warps == eg.SLOT_WARPS
    assert group.elements == wave // 9 * eg.SLOT_WARPS


@pytest.mark.parametrize('arch,wave', [('gfx942', 64), ('gfx1150', 32)])
def test_on_hip_a_row_is_its_shuffles_over_the_wave(arch, wave):
    """The kernel on HIP: the lane's element `7 ty + tx / 9` on a wave of 64
    (`3 ty + tx / 9` on one of 32), the lanes past the wave's elements
    masked first, the block a wave by four warps, no shared memory -- and a
    row of `I` the dense star's nine broadcasts, `tensorforge::gather` over
    the wave (`ds_bpermute`), shared by the three directions."""
    gen = me._generate(me._descrs('volume', 4, 's'),
                       me._context(arch, 's', backend='hip', **SLOTS))
    kernel, launcher = gen.get_kernel(), gen.get_launcher()
    elements = wave // 9
    assert (f'batchIdLane0 = {elements} * threadIdx.y + threadIdx.x / 9;'
            in kernel)
    assert f'threadIdx.x < {9 * elements} && ' in kernel
    assert f'dim3 block ({wave}, 4, 1);' in launcher
    assert kernel.count(f'tensorforge::gather<{wave}>(') == 9 * 10
    assert len(re.findall(r'tensorforge::gather<\d+>\(', kernel)) == 90
    assert '__shared__ ' not in kernel.replace(
        'extern __shared__ char totalShrMemPtr[];', '')


def test_on_amd_the_slot_form_takes_no_more_than_o6s_rows():
    """`slot_rows` `auto` on AMD: o6's 56 rows (`SLOT_ROWS`) -- o8's walk
    would run its code past the instruction cache, unmeasured -- so the
    volume at o8 falls back as any section the form refuses, where CUDA
    takes it in the slot form.  Asked for, the bound is the option's: 0 for
    none, a number for that one on any target."""
    o8, _ = eg.classify(_descrs('volume', 8, 's'))
    o6, _ = eg.classify(_descrs('volume', 6, 's'))
    amd = me._context('gfx942', 's', backend='hip', **SLOTS)
    plan, why = eg.slots_plan(o8, amd)
    assert plan is None
    assert 'an output of 120 rows, more than the 56' in why
    assert '`slot_rows`' in why
    assert eg.slots_plan(o6, amd)[0] is not None
    assert eg.slots_plan(o8, me._context('sm_90', 's', **SLOTS))[0] \
        is not None
    lifted = me._context('gfx942', 's', backend='hip', slot_rows=0, **SLOTS)
    assert eg.slots_plan(o8, lifted)[0] is not None
    bounded = me._context('sm_90', 's', slot_rows=20, **SLOTS)
    assert eg.slots_plan(o6, bounded)[0] is None
    assert eg.plan(_descrs('volume', 8, 's'), amd) is None or \
        eg.plan(_descrs('volume', 8, 's'), amd).lanes is None


def test_auto_keeps_amds_own_rule_on_hip():
    """`multi_element` `auto` reads its measured table on NVIDIA alone
    (`AUTO_SLOT_TARGETS`): on HIP the slot form is written, not measured,
    and `auto` keeps AMD's own rule (`AUTO_LANES`), which takes nothing
    there yet -- no row of `FORM_CHOICES` applies."""
    descrs = _descrs('volume', 6, 's')
    section, _ = eg.classify(descrs)
    amd = me._context('gfx942', 's', backend='hip', multi_element='auto')
    assert eg.form_choice(section, amd) is None
    taken, why = eg.auto_takes(section, amd)
    assert taken is None and '`AUTO_LANES`' in why
    assert eg.plan(descrs, amd) is None
    nvidia = me._context('sm_90a', 's', multi_element='auto')
    assert eg.form_choice(section, nvidia) is not None


def _mixed_twice():
    """The volume at o4, its second mixing product of what the first one
    computes."""
    description = copy.deepcopy(me._volume_description(4, 's'))
    first, second = [op for op in description['operations']
                     if op['result']['name'] != 'Q'][:2]
    operand, = [arg for arg in second['args'] if arg['name'] == 'I']
    operand['name'] = first['result']['name']
    return DescriptionReader(None, {}).read(description)[0]


@pytest.mark.parametrize('descrs,options,why', [
    (functools.partial(me._descrs, 'volume', 4, 's'),
     {'multi_element_values': 'table'}, 'reads no table'),
    (_mixed_twice, {}, 'not of the mixing step that writes it')],
    ids=['table', 'mixed-twice'])
def test_what_the_slot_form_does_not_take_says_why(descrs, options, why):
    context = me._context('sm_90', 's', **SLOTS, **options)
    section, _ = eg.classify(descrs())
    plan, said = eg.slots_plan(section, context)
    assert plan is None and why in said


def test_a_section_it_refuses_falls_back_to_the_warp_form():
    """As the lanes form does: the warp form's plan, where the section is no
    chained one."""
    (group, why), _, _ = _plan('volume', 6, 's', multi_element_values='table')
    assert group is not None and group.lanes is None, why


def test_it_mixes_what_an_operator_computes():
    """The operator first, its intermediate mixed after."""
    (group, why), _, _ = _plan('chain', 6, 's')
    assert group is not None and eg.plan_form(group) == 'slots', why


def test_the_derivative_takes_its_phases_in_each_warp():
    """A chained section a phase after another in every warp: the copies
    alone first, no plan of their own, then each order's mixing and
    operator steps on the one lead -- L9, eight shuffles a row."""
    (group, why), _, _ = _plan('derivative', 6, 'd')
    assert group is not None, why
    plans = group.lanes.phases
    assert (group.elements, group.warps) == (3, 1) and plans[0] is None
    assert len(plans) == 6 and all(
        p.mapping == eg.split_mapping(9, 9, 32) and p.exchange.count == 9
        and p.exchange.broadcast for p in plans[1:])
    assert [p.ranges for p in plans[1:]] == [
        ((0, 35),), ((0, 20),), ((0, 10),), ((0, 4),), ((0, 1),)]


def test_the_tuner_tries_the_slot_forms_caps_reads_and_grids():
    """Where the kernel takes the slot form: `min_blocks_per_sm` 4, 8 and 12
    (255, 255 and 168 registers a thread of its block of a warp), the output
    read ahead and masked, the grid by occupancy and in one round -- twelve
    builds where every one is tried; none of them where it does not."""
    from tensorforge.generators import tuning
    descrs = me._descrs('volume', 6, 's')
    knobs = {k.name: k for k in tuning.space(
        descrs, me._context('sm_90', 's', **SLOTS))}
    origin = tuning.Candidate()
    assert list(knobs['min_blocks_per_sm'].values(origin)) == [4, 8, 12]
    assert list(knobs['slot_output_read'].values(origin)) == ['ahead',
                                                              'masked']
    assert list(knobs['one_round_grid'].values(origin)) == [False, True]
    slots = [knobs[n] for n in ('min_blocks_per_sm', 'slot_output_read',
                                'one_round_grid')]
    assert len(list(tuning.enumerate_space(slots, origin))) == 12
    lanes = {k.name for k in tuning.space(
        descrs, me._context('sm_90', 's', multi_element='force',
                            multi_element_fma='lanes'))}
    assert not lanes & {'min_blocks_per_sm', 'slot_output_read',
                        'one_round_grid'}


def test_the_tuner_caps_the_slot_forms_waves_on_hip():
    """On HIP the slot form's register cap is the waves a SIMD its launch
    bounds name (`amd_waves_per_eu` 0, 2 and 3 -- 512, 256 and 168 VGPRs
    and AGPRs a lane on CDNA), not CUDA's blocks an SM; the cap reaches the
    kernel's `__launch_bounds__`."""
    from tensorforge.generators import tuning
    descrs = me._descrs('volume', 4, 's')
    knobs = {k.name: k for k in tuning.space(
        descrs, me._context('gfx942', 's', backend='hip', **SLOTS))}
    origin = tuning.Candidate()
    assert list(knobs['amd_waves_per_eu'].values(origin)) == [0, 2, 3]
    assert 'min_blocks_per_sm' not in knobs
    assert list(knobs['slot_output_read'].values(origin)) == ['ahead',
                                                              'masked']
    kernel = me._generate(descrs, me._context(
        'gfx942', 's', backend='hip', amd_waves_per_eu=2,
        **SLOTS)).get_kernel()
    assert '__launch_bounds__(256, 2)' in kernel


def test_autotunes_walk_turns_neither_the_placement_nor_the_grid():
    """`Options.autotune`'s walk (`simple_space`) turns neither: the grid is
    a launch no build shows, and the placement leaves the bound its margin
    is read off where it was."""
    from tensorforge.generators import tuning
    descrs = me._descrs('volume', 6, 's')
    context = me._context('sm_90', 's', **SLOTS)
    for mode in ('static', 'compiled'):
        knobs = {k.name for k in tuning.simple_space(descrs, context,
                                                     mode=mode)}
        assert not knobs & {'slot_output_read', 'one_round_grid'}


# -- `auto`: the slot form where it pays, the element form where it does not -- #

AUTO = {'multi_element': 'auto'}


def _seissol(kernel, order, precision):
    """SeisSol's kernel as yateto sent it (the fixture's capture); with
    `/sparse` after its name, its stars stored as SeisSol's GPU builds store
    them (`spp`, `me.STAR_ENTRIES`), as the jobs' `vols` and `ders` do."""
    import json
    from tensorforge.frontend.yateto import DescriptionReader
    name, _, stored = kernel.partition('/')
    d = json.loads(json.dumps(me._seissol(name)(order, precision)))
    if stored == 'sparse':
        for t in d['tensors']:
            if t['name'].startswith('star('):
                t['storage'] = {'shape': [9, 9], 'type': 'spp',
                                'entries': me.STAR_ENTRIES}
    return DescriptionReader(None, {}).read(d)[0]


#: (kernel, order, precision, arch, taken): what `auto` measured to pay and
#: to lose, on GH200 (sm_90a), GB200 (sm_100a), sm_120 and a target nobody
#: measured; `/sparse`, the stars stored sparse (`_seissol`).
AUTO_CASES = [
    ('gpu_volume', 4, 's', 'sm_90a', True), ('gpu_volume', 6, 'd', 'sm_90a',
                                             True),
    ('gpu_derivative', 6, 's', 'sm_90a', True),
    ('gpu_derivative', 6, 'd', 'sm_90a', True),
    ('gpu_derivative/sparse', 6, 'd', 'sm_90a', True),
    ('gpu_derivative', 6, 'd', 'sm_100a', True),
    ('gpu_localFlux[0]', 4, 's', 'sm_90a', True),
    ('gpu_localFlux[0]', 4, 'd', 'sm_90a', False),
    ('gpu_localFlux[0]', 4, 'd', 'sm_100a', True),
    ('gpu_localFlux[0]', 6, 's', 'sm_90a', True),
    ('gpu_localFlux[0]', 6, 'd', 'sm_90a', False),
    ('gpu_localFlux[0]', 6, 'd', 'sm_100a', False),
    ('gpu_localFlux[0]', 6, 's', 'sm_80', True),
    ('gpu_localFlux[0]', 6, 'd', 'sm_80', False),
    ('gpu_localFluxAll', 6, 's', 'sm_90a', True),
    ('gpu_localFluxAll', 6, 'd', 'sm_100a', True),
    ('gpu_localFluxAll', 6, 'd', 'sm_90a', True),
    ('gpu_localFluxAll', 6, 'd', 'sm_120', True),
    ('gpu_derivative', 4, 's', 'sm_120', False),
    ('gpu_derivative/sparse', 4, 's', 'sm_120', False),
    ('gpu_derivative', 4, 'd', 'sm_120', True),
    ('gpu_derivative', 4, 's', 'sm_100a', True),
    ('gpu_derivative/sparse', 4, 's', 'sm_90a', True),
    ('gpu_volume/sparse', 6, 'd', 'sm_90a', True)]


@pytest.mark.parametrize('kernel,order,precision,arch,taken', AUTO_CASES,
                         ids=[f'{k.replace("/", "-")}-o{o}{p}-{a}'
                              for k, o, p, a, _ in AUTO_CASES])
def test_auto_takes_the_slot_form_on_nvidia_where_it_pays(
        kernel, order, precision, arch, taken):
    """`multi_element=auto` on CUDA: the slot form -- the group `force`
    takes in it -- where no row of `FORM_CHOICES` declines the section,
    and no plan, the per-element kernel, where a row does: localFlux in F64
    at o6 on every target and at o4 on GH200, and the derivative at o4 in
    F32 on sm_120."""
    descrs = _seissol(kernel, order, precision)
    group = eg.plan(descrs, me._context(arch, precision, **AUTO))
    section = eg.classify(descrs)[0]
    if taken:
        assert group is not None and group.lanes.mapping is not None
        forced = eg.plan(descrs, me._context(arch, precision, **SLOTS))
        assert (group.elements, group.lanes) == (forced.elements,
                                                 forced.lanes)
        assert eg.slot_decline(section, me._context(arch, precision)) is None
    else:
        assert group is None
        lanes, why = eg.auto_takes(section, me._context(arch, precision,
                                                        **AUTO))
        assert lanes is None and re.search(
            r"slower|no faster|\dx the per-element kernel's time"
            r"|times over the faster form's: the (slot form|per-element)",
            why)


def test_auto_takes_no_other_form_on_nvidia():
    """Asked for the warp or the lanes form, `auto` takes nothing on CUDA;
    `slots` and `auto` take the slot form."""
    descrs = _seissol('gpu_volume', 4, 's')
    section = eg.classify(descrs)[0]
    for form in ('warp', 'lanes'):
        context = me._context('sm_90a', 's', multi_element_fma=form, **AUTO)
        lanes, why = eg.auto_takes(section, context)
        assert lanes is None and f'the {form} form is asked for' in why
        assert eg.plan(descrs, context) is None
    for form in ('auto', 'slots'):
        context = me._context('sm_90a', 's', multi_element_fma=form, **AUTO)
        assert eg.plan(descrs, context).lanes.mapping is not None


#: (kernel, order, precision, arch, read, one round): the defaults' rules on
#: GH200 (sm_90a), GB200 (sm_100a) and a target nobody measured, which takes
#: GB200's grid.
DEFAULTS = [
    ('gpu_volume', 4, 's', 'sm_90a', 'ahead', True),
    ('gpu_volume', 4, 'd', 'sm_90a', 'ahead', True),
    ('gpu_volume', 6, 's', 'sm_90a', 'ahead', True),
    ('gpu_volume', 6, 'd', 'sm_90a', 'masked', True),
    ('gpu_localFlux[0]', 4, 's', 'sm_90a', 'ahead', True),
    ('gpu_localFlux[0]', 4, 'd', 'sm_90a', 'ahead', True),
    ('gpu_localFluxAll', 4, 's', 'sm_90a', 'ahead', True),
    ('gpu_localFluxAll', 4, 'd', 'sm_90a', 'ahead', True),
    ('gpu_localFluxAll', 6, 's', 'sm_90a', 'ahead', True),
    ('gpu_localFluxAll', 6, 'd', 'sm_90a', 'masked', True),
    ('gpu_volume', 4, 's', 'sm_100a', 'ahead', False),
    ('gpu_volume', 4, 'd', 'sm_100a', 'ahead', False),
    ('gpu_volume', 6, 's', 'sm_100a', 'ahead', True),
    ('gpu_volume', 6, 'd', 'sm_100a', 'masked', True),
    ('gpu_localFlux[0]', 4, 's', 'sm_100a', 'ahead', True),
    ('gpu_localFlux[0]', 4, 'd', 'sm_100a', 'ahead', True),
    ('gpu_localFluxAll', 4, 's', 'sm_100a', 'ahead', True),
    ('gpu_localFluxAll', 4, 'd', 'sm_100a', 'ahead', True),
    ('gpu_localFluxAll', 6, 's', 'sm_100a', 'ahead', True),
    ('gpu_localFluxAll', 6, 'd', 'sm_100a', 'masked', True),
    ('gpu_derivative', 4, 's', 'sm_100a', 'ahead', True),
    ('gpu_volume', 4, 's', 'sm_120', 'ahead', False)]


@pytest.mark.parametrize('kernel,order,precision,arch,read,one_round',
                         DEFAULTS, ids=[f'{k}-o{o}{p}-{a}' for k, o, p, a, *_
                                        in DEFAULTS])
def test_the_slot_forms_defaults_follow_the_measured_rule(
        kernel, order, precision, arch, read, one_round):
    """`slot_output_read=auto` (`slot_read`): ahead as long as registers
    reach for the output's column.  `one_round_grid=auto`
    (`slot_one_round`): one round on GH200, elsewhere where the section
    holds columns or its output is long.  Asked, as asked."""
    descrs = _seissol(kernel, order, precision)
    section = eg.classify(descrs)[0]
    context = me._context(arch, precision)
    assert eg.slot_read(section, context) == read
    other = 'ahead' if read == 'masked' else 'masked'
    assert eg.slot_read(section, me._context(
        arch, precision, slot_output_read=other)) == other
    group = eg.plan(descrs, me._context(arch, precision, **SLOTS))
    assert eg.slot_one_round(group, context) is one_round
    assert eg.slot_one_round(None, context) is False


@pytest.mark.usefixtures('per_element')
def test_the_slot_forms_grid_covers_the_batch_in_one_round():
    """`one_round_grid=auto`: a block an element group where the kernel
    takes the slot form and the rule asks for it (GH200 always, GB200 at
    o6), the occupancy grid where it does not or where it is asked off, and
    a resident grid where one is asked for."""
    def launcher(order=4, arch='sm_90', **options):
        return me._generate(me._descrs('volume', order, 's'),
                            me._context(arch, 's', **options)
                            ).get_launcher()
    one_round = 'config.grid[0] = (numElements0 + 3 - 1) / 3;'
    occupancy = 'gridsize = smCount * blocksPerSM;'
    assert one_round in launcher(**SLOTS)
    assert occupancy in launcher(**SLOTS, one_round_grid=False)
    assert occupancy in launcher()
    assert occupancy in launcher(multi_element='force')  # the warp form
    assert occupancy in launcher(arch='sm_100a', **SLOTS)
    assert one_round in launcher(6, 'sm_100a', **SLOTS)
    resident = launcher(**SLOTS, resident_grid=1.0)
    assert 'static_cast<std::size_t>(1.0 * gridsize)' in resident
    kernel = me._generate(me._descrs('volume', 4, 's'),
                          me._context('sm_90', 's', **SLOTS)).get_kernel()
    assert '"persistent":false' in kernel


def test_only_a_group_on_the_lanes_has_a_lane_map():
    from tensorforge.backend.instructions.batch_loop import (BatchLoop,
                                                             LoopMode, Trip)
    context = me._context('sm_90', 's')
    with pytest.raises(InternalError, match='only a group on the lanes'):
        BatchLoop(context, 0, LoopMode.PERSISTENT, '0', '1', [],
                  group_size=12, trip=Trip.ELEMENT_GROUP, lane_map=(3, 9))


# -- the kernel -------------------------------------------------------------- #

def _kernel(shape='volume', order=4, precision='s', arch='sm_90', **options):
    gen = me._generate(me._descrs(shape, order, precision),
                       me._context(arch, precision, **{**SLOTS, **options}))
    assert gen.built._element_group.lanes.mapping is not None
    return gen.get_kernel()


def test_a_lane_binds_its_element_and_the_idle_lanes_none():
    """The loop's group on the lanes (`Trip.LANE_GROUP`) with a lane map:
    each warp's three elements, nine lanes each; lanes 27 to 31 masked, and
    asked first, so that they read no flag."""
    kernel = _kernel(arch='sm_86')
    assert 'const auto batchIdLane0 = 3 * threadIdx.y + threadIdx.x / 9;' \
        in kernel
    assert re.search(r'batchIdActive0 = threadIdx\.x < 27 && batchIdGroup0 '
                     r'\+ batchIdLane0 < numElements0', kernel)
    assert '__launch_bounds__(128, 1)' in kernel
    assert 'batchIdGroup0 += (gridDim.x * 12)' in kernel


@pytest.mark.parametrize('shape,order,precision,shuffles,rows,tables', [
    ('volume', 4, 's', 9, 10, 0), ('volume', 6, 'd', 9, 35, 0),
    ('sparse-star', 4, 'd', 3, 10, 3)])
def test_a_row_of_the_star_is_its_shuffles(shape, order, precision, shuffles,
                                           rows, tables, one_function):
    """A shuffle a planned exchange a row of `I` -- the shuffles shared by
    the three directions -- from a table of source lanes each, or under
    broadcasts from the element's first lane plus the quantity; no shared
    memory."""
    kernel = _kernel(shape, order, precision)
    assert kernel.count('tensorforge::gather<32>(') == shuffles * rows
    found = re.findall(r'__device__ const int32_t (tf_mes_\w+)\[32\]',
                       kernel)
    assert len(found) == tables
    assert '__shared__ ' not in kernel.replace(
        'extern __shared__ char totalShrMemPtr[];', '')


def test_a_column_is_written_back_in_whole_tiles():
    """Row 0 of `Q` is no row of the volume's, but its tile is written as
    one access, the row as it was read."""
    kernel = _kernel()
    stores = re.findall(r'^\s*\*\(tensorforge::VectorT<float, 4>\*\)&glb_\w+'
                        r'\[[^\]]+\] = ', kernel, re.M)
    assert len(stores) == 5
    assert not re.search(r'^\s*glb_\w+\[[^\]]+\] = ', kernel, re.M)


def test_a_broadcast_reads_its_coefficients_at_the_columns_offsets():
    """Under broadcasts the source of shuffle k is the element's first lane
    plus k, and a lane's coefficient of term k its column's entry k: the
    row a number in every read of the three stars -- an offset of the
    column's own, where the needs' rotation put it at an offset of the
    lane's, a 64-bit address add a read."""
    kernel = _kernel()
    sources = re.findall(r'int32_t v\d+_src = v\d+_f \+ (\d+);', kernel)
    assert sorted(int(k) for k in sources) == list(range(1, 9))
    base = re.search(r'int32_t (v\d+_c) = v\d+_q \* 9;', kernel).group(1)
    rows = re.findall(rf'int32_t v\d+_a = (\d+) \+ {base};', kernel)
    assert sorted(int(k) for k in rows) == list(range(1, 9))
    assert 'tf_mes_' not in kernel


def _output_reads(kernel):
    """Where the kernel reads the tensor it stores to, and that name."""
    out = re.search(r'\*\(tensorforge::VectorT<float, 4>\*\)&(glb_\w+)\['
                    r'[^\]]+\] = ', kernel).group(1)
    return [m.start() for m in re.finditer(
        re.escape(f'= *(tensorforge::VectorT<float, 4>*)&{out}['), kernel)]


def test_the_output_is_read_ahead_of_the_walk():
    """The column's sums start at zero and the output's tiles are read
    ahead of the first shuffle (`slot_output_read` `ahead`): read behind it
    with nothing around them, they were read in the stores' branch, one
    tile ahead of the lane's branch and four behind it."""
    kernel = _kernel()
    reads = _output_reads(kernel)
    assert len(reads) == 5
    assert max(reads) < kernel.index('tensorforge::gather<32>(')


def test_masked_the_output_is_read_with_its_stores_in_one_block():
    """`masked`: behind the last shuffle, the five tiles' reads, their adds
    and their stores one block under the lane's mask, the stores in it
    unguarded."""
    kernel = _kernel(slot_output_read='masked')
    reads = _output_reads(kernel)
    assert len(reads) == 5
    assert kernel.count('if (batchIdActive0) {') == 1
    block = kernel.index('if (batchIdActive0) {')
    assert kernel.rindex('tensorforge::gather<32>(') < block < min(reads)
    tail = kernel[block:]
    end = tail.index('\n        }\n')
    stores = re.findall(r'^\s*\*\(tensorforge::VectorT<float, 4>\*\)&glb_\w+'
                        r'\[[^\]]+\] = ', tail[:end], re.M)
    assert len(stores) == 5


def test_masked_a_phase_whose_copies_read_its_column_reads_ahead():
    """The derivative's phases each have scaled copies that read the column
    as written, behind its block: under `masked` the kernel is the one
    `ahead` gives, its name and options line aside.  Without shared memory
    for the column, which nothing reads then (`slot_areas`)."""
    ahead, masked = (
        re.sub(r'kernel_\w+|// options:.*', '', _kernel(
            'derivative', 4, 's', slot_lines='off', slot_output_read=read))
        for read in ('ahead', 'masked'))
    assert masked == ahead


def test_every_fma_is_a_statement_where_it_is_computed():
    """A row's accumulations stand behind its shuffles and sums, one FMA a
    statement, as the prototype wrote them -- not one expression a row of
    the output at its write, which held every row's sums to the end.  (A
    sum's first product is folded into its second term.)"""
    kernel = _kernel(order=4, precision='d')
    values = [line for line in kernel.splitlines()
              if re.match(r'\s*double v\d+_\w+ = ', line)]
    assert len(values) > 400
    products = [line for line in values if line.count(' * ') > 2]
    assert not products, products[:2]


# -- built and run ----------------------------------------------------------- #

@pytest.mark.toolchain
@pytest.mark.parametrize('read', ['ahead', 'masked'])
def test_compiled_for_sm90a_a_row_is_nine_broadcasts(tmp_path, read):
    """ptxas keeps the plan: 90 SHFL.IDX at o4, a lane's own loads, no
    shared memory -- and the coefficients' reads at immediate offsets: 55
    instructions of address arithmetic in the kernel with nvcc 13.4, 171
    under the needs' rotation (l9b), the lanes prototype's L9 about 34.  And
    the output's five tiles read with no branch among them, ahead of the
    walk or in their masked block: read behind it with nothing around them
    (l9c), ptxas read the first ahead of the lane's branch and the other
    four behind it."""
    import subprocess
    import test_multi_element_async as tma
    from tensorforge import toolchain
    nvcc = machine.nvcc('sm_90a')
    context = me._context('sm_90a', 's', **SLOTS, slot_output_read=read)
    gen = me._generate(me._descrs('volume', 4, 's'), context)
    headers = list(context.target.headers()) + list(gen.get_helper_headers())
    src = tmp_path / 'kernel.cu'
    src.write_text(''.join(f'#include "{h}"\n' for h in headers)
                   + '#include "tensorforge_aux.h"\n' + gen.get_kernel()
                   + '\n' + gen.get_launcher())
    entry = toolchain.COMPILERS['cuda']
    obj = tmp_path / 'kernel.o'
    run = subprocess.run([nvcc, *entry.language_flags(),
                          *entry.target_flags('sm_90a'), '-I',
                          str(tma.INCLUDE), '-c', str(src), '-o', str(obj)],
                         capture_output=True, text=True, timeout=1200)
    assert run.returncode == 0, run.stderr[-4000:]
    sass = machine.cuobjdump(obj)
    assert len(re.findall(r'\bSHFL\.IDX\b', sass)) == 90
    assert not re.search(r'\b(LDS|STS)\b', sass)
    ops = re.findall(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[0-9T] )?([A-Z0-9_]+)',
                     sass)
    assert sum(op in ('IADD3', 'LEA', 'IMAD', 'SHF', 'LOP3')
               for op in ops) <= 100
    lines = [ln for ln in sass.splitlines()
             if re.match(r'\s+/\*[0-9a-f]{4,}\*/', ln)]
    tiles = [n for n, ln in enumerate(lines) if 'LDG.E.128' in ln][-5:]
    assert not [ln for ln in lines[tiles[0]:tiles[-1]]
                if re.search(r'\bBRA\b', ln)]


ORACLE = [('volume', 4, 's'), ('volume', 4, 'd'), ('volume', 6, 'd'),
          ('sparse-star', 4, 's'), ('sparse-star', 4, 'd'),
          ('diagonal-star', 4, 'd'),
          ('localFlux', 4, 's'), ('neighboringFlux', 4, 'd'),
          ('localFluxAll', 4, 's'), ('columns', 4, 'd'),
          ('direction', 4, 's'), ('assign', 4, 'd'), ('assign-low', 4, 's'),
          ('window', 6, 's'), ('plConvertToModal', 4, 's')]


#: The output read in one masked block with its stores (`slot_output_read`
#: `masked`): kept rows of a partial tile, windows and assigned outputs.
MASKED = [('volume', 4, 's'), ('volume', 6, 'd'), ('sparse-star', 4, 'd'),
          ('diagonal-star', 4, 'd'), ('localFlux', 4, 's'),
          ('localFluxAll', 4, 's'), ('columns', 4, 'd'), ('assign', 4, 'd'),
          ('assign-low', 4, 's'), ('window', 6, 's'),
          ('plConvertToModal', 4, 's')]
TRIPS = ([(s, o, p, 'ahead') for s, o, p in ORACLE]
         + [(s, o, p, 'masked') for s, o, p in MASKED])


@pytest.mark.oracle
@pytest.mark.parametrize('shape,order,precision,read', TRIPS,
                         ids=[f'{s}-o{o}{p}' + ('-masked' if r == 'masked'
                                                else '')
                              for s, o, p, r in TRIPS])
def test_every_element_of_two_trips_on_the_oracle(shape, order, precision,
                                                  read):
    """The group over itself and seven more elements on the host oracle:
    the second trip's first two warps whole, its third one element of three
    -- the rest of its lanes masked -- and its fourth masked; every
    element's output against NumPy, from the oracle's own fill of memory,
    the operators their description's numbers; and no access to shared
    memory that no barrier orders.  Dense and sparse stars, the fluxes'
    held columns, windows of the output's columns and rows, assigned
    outputs, a section of operators alone; the output read ahead of the
    walk and in its masked block."""
    _two_trips_on_the_oracle(shape, order, precision, me._context(
        'sm_90', precision, **SLOTS, slot_output_read=read))


def _two_trips_on_the_oracle(shape, order, precision, context):
    """`test_every_element_of_two_trips_on_the_oracle`'s check on the
    context's target."""
    import numpy as np
    gen = me._generate(_descrs(shape, order, precision), context)
    built = gen.built._element_group
    assert built.lanes is not None and built.lanes.mapping is not None
    count = built.elements + 7
    tensors, inputs, _, after = me._on_the_oracle(gen, count)
    output = next(t for t in tensors.values() if not t.is_tmp
                  and t.addressing.kind is not Addressing.NONE
                  and any(d.writes().tensor is t
                          for outer in gen.descr_list
                          for d in outer.operations()))
    got = after(output)
    want = me._reference(_descrs(shape, order, precision))(
        inputs, inputs[output.alias])
    tolerance = 1e-12 if precision == 'd' else 1e-6
    for e in range(count):
        scale = np.abs(want[e]).max() or 1.0
        error = np.abs(got[e] - want[e]).max() / scale
        assert error <= tolerance, (e, error)


#: The slot form on HIP on the host oracle: a wave of 64 on CDNA, seven
#: elements on 63 lanes, and one of 32 on RDNA and gfx125x -- the dense and
#: the sparse star, the fluxes, F32 and F64, the output read where AMD's
#: rule says (`slot_read`) and both ways once.
HIP_ORACLE = [('volume', 4, 's', 'gfx942', 'auto'),
              ('volume', 4, 'd', 'gfx942', 'auto'),
              ('volume', 6, 'd', 'gfx942', 'auto'),
              ('sparse-star', 6, 's', 'gfx942', 'auto'),
              ('localFlux', 4, 'd', 'gfx90a', 'auto'),
              ('localFluxAll', 4, 's', 'gfx942', 'auto'),
              ('volume', 4, 's', 'gfx950', 'ahead'),
              ('volume', 6, 's', 'gfx1150', 'auto'),
              ('sparse-star', 4, 'd', 'gfx1250', 'masked')]


@pytest.mark.oracle
@pytest.mark.parametrize('shape,order,precision,arch,read', HIP_ORACLE,
                         ids=[f'{s}-o{o}{p}-{a}-{r}'
                              for s, o, p, a, r in HIP_ORACLE])
def test_every_element_of_two_trips_on_the_oracle_on_hip(shape, order,
                                                         precision, arch,
                                                         read):
    """The CUDA case's check on HIP, the oracle's lanes the kernel's own
    (`launch_geometry`): on a wave of 64 the group's 28 elements and seven
    more -- the second trip's first wave whole and the rest masked --, on
    one of 32 its twelve and seven more."""
    _two_trips_on_the_oracle(shape, order, precision, me._context(
        arch, precision, backend='hip', **SLOTS, slot_output_read=read))


CHAINED = [('derivative', 4, 's'), ('derivative', 4, 'd'),
           ('derivative', 6, 's'), ('plConvertToNodal', 4, 's'),
           ('copied', 4, 's'), ('copied', 4, 'd')]


@pytest.mark.oracle
@pytest.mark.parametrize('shape,order,precision', CHAINED,
                         ids=[f'{s}-o{o}{p}' for s, o, p in CHAINED])
def test_a_chained_section_on_the_oracle(shape, order, precision):
    """A chained section's phases on the host oracle over a group and seven
    elements more: the derivative -- the time integral and every order's
    derivative, each order's mixing reading back the order before -- a copy
    added to a product's output after it, and an output that accumulated
    copied from the column the lane holds; every output against NumPy."""
    _chained_on_the_oracle(shape, order, precision,
                           me._context('sm_90', precision, **SLOTS))


@pytest.mark.parametrize('shape,order,precision,arch', [
    ('derivative', 4, 'd', 'gfx942'), ('derivative', 4, 's', 'gfx1150'),
    ('copied', 4, 's', 'gfx90a')],
    ids=['derivative-o4d-gfx942', 'derivative-o4s-gfx1150',
         'copied-o4s-gfx90a'])
def test_a_chained_section_on_the_oracle_on_hip(shape, order, precision,
                                                arch):
    """The CUDA case's check on HIP, at a wave of 64 and of 32."""
    _chained_on_the_oracle(shape, order, precision, me._context(
        arch, precision, backend='hip', **SLOTS))


def _chained_on_the_oracle(shape, order, precision, context):
    """`test_a_chained_section_on_the_oracle`'s check on the context's
    target."""
    import numpy as np
    descrs = _descrs(shape, order, precision)
    gen = me._generate(descrs, context)
    group = gen.built._element_group
    assert group.lanes is not None and group.lanes.mapping is not None
    assert group.lanes.phases
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(gen, count)
    want = me._owed_zeros(gen, me._reference_all(descrs)(inputs, scalars))
    tolerance = 1e-12 if precision == 'd' else 1e-6
    for alias in want:
        got = after(tensors[alias])
        for e in range(count):
            scale = np.abs(want[alias][e]).max() or 1.0
            error = np.abs(got[e] - want[alias][e]).max() / scale
            assert error <= tolerance, (alias, e, error)


@pytest.mark.parametrize('order,precision', [
    (4, 's'), (6, 's'), (4, 'd'), (6, 'd')])
def test_the_slot_forms_derivative_computes_on_the_gpu(
        order, precision, target, cache_root, tensorforge_include):
    """The derivative in the slot form built and run on the local GPU
    against NumPy, over a batch whose last group is partial and which gives
    a block of the persistent grid several trips: the time integral, which
    sums every order, and the last order's derivative, the chain's end."""
    from harness.runner import run_case
    if (target.backend, target.vendor) not in eg.SLOT_TARGETS:
        pytest.skip(f'the slot form is not written for {target.backend} on '
                    f'{target.vendor}')
    group = eg.plan(me._descrs('derivative', order, precision),
                    me._context(target.arch, precision,
                                backend=target.backend, **SLOTS))
    assert group is not None and group.lanes.phases
    for output in ('I', f'dQ({order - 1})'):
        result = run_case(
            me._derivative_case(order, precision, output, SLOTS,
                                name='multi_element_slots'),
            target, cache_root, tensorforge_include)
        assert result.passed, (output, result.max_abs_err,
                               result.max_rel_err, result.detail)


SLOT_CASES = [
    ('volume', 4, 's'), ('volume', 6, 's'), ('volume', 4, 'd'),
    ('volume', 6, 'd'), ('sparse-star', 4, 's'), ('sparse-star', 6, 's'),
    ('sparse-star', 6, 'd'), ('localFlux', 6, 'd'),
    ('neighboringFlux', 4, 's'), ('localFluxAll', 6, 's'),
    ('localFluxAll', 4, 'd'), ('direction', 6, 'd'), ('columns', 6, 's')]


#: Beside the defaults: the output read in its masked block, the grid
#: covering the batch in one round (`one_round_grid`), one trip a block, and
#: `multi_element=auto` where it takes the slot form and where it declines.
SLOT_VARIANTS = [
    ('volume', 4, 's', {'slot_output_read': 'masked'}),
    ('volume', 6, 'd', {'slot_output_read': 'masked'}),
    ('sparse-star', 6, 's', {'slot_output_read': 'masked'}),
    ('localFluxAll', 4, 'd', {'slot_output_read': 'masked'}),
    ('volume', 4, 's', {'one_round_grid': True}),
    ('localFlux', 6, 'd', {'one_round_grid': True,
                           'slot_output_read': 'masked'}),
    # `auto`: the slot form taken, and declined for the per-element kernel.
    ('volume', 6, 's', {'multi_element': 'auto'}),
    ('localFlux', 6, 's', {'multi_element': 'auto'})]
GPU_CASES = [(s, o, p, {}) for s, o, p in SLOT_CASES] + SLOT_VARIANTS


def _case_id(shape, order, precision, options):
    short = {'one_round_grid': '1r', 'multi_element': 'auto'}
    suffix = ''.join(f'-{short.get(k, v)}' for k, v in sorted(options.items()))
    return f'{shape}-o{order}{precision}{suffix}'


@pytest.mark.parametrize('shape,order,precision,options', GPU_CASES,
                         ids=[_case_id(*c) for c in GPU_CASES])
def test_the_slot_form_computes_on_the_gpu(shape, order, precision, options,
                                           target, cache_root,
                                           tensorforge_include):
    """Built and run on the local GPU against NumPy, over a batch whose last
    group is partial and which gives a block of the persistent grid several
    trips -- or, in one round, every block one; the operators the
    description's numbers, which its literals are.  F32 held to the
    outputs' size as the lanes form is."""
    from harness.runner import run_case
    if (target.backend, target.vendor) not in eg.SLOT_TARGETS:
        pytest.skip(f'the slot form is not written for {target.backend} on '
                    f'{target.vendor}')
    group = eg.plan(me._descrs(shape, order, precision),
                    me._context(target.arch, precision,
                                backend=target.backend, **SLOTS))
    assert group is not None and group.lanes.mapping is not None
    case = types.SimpleNamespace(
        NAME='multi_element_slots_' + _case_id(
            shape, order, precision, options).replace('-', '_'),
        DTYPE=me._dtype(precision), BATCH=4099,
        TOL=(1e-12, 1e-12) if precision == 'd' else (1e-4, 1e-2),
        OPTIONS={**SLOTS, **options},
        INPUT_TRANSFORM=me._described(me._descrs(shape, order, precision)),
        descr_list=lambda: me._descrs(shape, order, precision),
        reference=me._reference(me._descrs(shape, order, precision)))
    result = run_case(case, target, cache_root, tensorforge_include)
    assert result.passed, (result.max_abs_err, result.max_rel_err,
                           result.detail)

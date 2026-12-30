# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.multi_element` `auto`'s table (`element_group.FORM_CHOICES`,
`form_choice`, `auto_plan`) and the high-order tile asked for without
`force` (`Options.matrix_tile` `high`, `plan`).

What is checked here: which form each kind of section takes on which
target -- by its signature, its element type and the architecture -- the
row's fallback where its form refuses the section, `auto`'s rule where no
row names it, the table on NVIDIA alone; the tile asked for under `off`,
`auto` and `force` alike, on its engine whatever `matrix_engine` says, and
what each builds where the tile declines; the generator's gates for the
request; and what the kernel's comment says.  The table's tile, 3xTF32 on
the asynchronous engine, is of the relaxed class (`plan.terms.ACCURACY`):
where `auto` is to take it, the tests ask for `accuracy=relaxed` -- under
the default, `ffma`, the tile rows' fallbacks take the sections
(`test_accuracy_defaults`).  CPU only: the plans, and the text of a few
builds.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import json
import lzma
import re
from types import SimpleNamespace

import pytest

import hiorder_fixture as hf
import seissol_suite as fx
import test_multi_element as me
import test_slot_mapping as sm
from harness import places
from harness.element_group import every
from tensorforge.common.basic_types import Datatype
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.plan import element_group as eg

AUTO = {'multi_element': 'auto'}
TILE = {'matrix_tile': 'high'}
#: The tile as `force` builds it with every option it implies asked for:
#: the kernels the jobs measured (`hi`).
FORCED = {'multi_element': 'force', 'matrix_engine': 'auto',
          'matrix_ring': 'prepared', 'matrix_star': 'engine', **TILE}
#: The class of the tile's 3xTF32 (`plan.terms.ACCURACY`), under which `auto`
#: takes the tile its table names; the default, `ffma`, declines it
#: (`element_group.auto_plan`, `FFMA_DECLINES`).
RELAXED = {'accuracy': 'relaxed'}
#: How the comment of `auto`'s group under the default begins where a row
#: names the tile: the tile declined for its class, the row's fallback.
FFMA_DECLINES = ('the high-order tile declined: its 3xTF32 on the '
                 'asynchronous engine is relaxed, below accuracy=ffma; ')


#: The store's file of an equation system: elastic, nine quantities, `MANY`
#: columns to the tables' rows; acoustic, four, `FEW`.
SYSTEMS = {'elastic': hf.SYSTEM, 'acoustic': 'acoustic-linearck'}

#: The nonzeros of a system's star matrices, as SeisSol's GPU builds store
#: them.
STARS = {'elastic': me.STAR_ENTRIES,
         'acoustic': [[1, 0], [2, 0], [3, 0], [0, 1], [0, 2], [0, 3]]}


def _stars_sparse(d, system):
    """`d` with its star matrices stored sparse (`spp`)."""
    for t in d['tensors']:
        if t['name'].startswith('star('):
            t['storage'] = {'shape': t['storage']['shape'], 'type': 'spp',
                            'entries': STARS[system]}
    return d


def _kernel(kernel, order, precision='s', system='elastic'):
    """SeisSol's kernel at `order` as `auto` sees it: the store's to o8
    (with `/sparse`, its stars stored sparse; `test_slot_mapping._seissol`),
    the fixture's elastic volume at o10 and o12 (`/sparse` too), and the
    premultiplied fluxes (`hiorder_fixture.flux_description`), the rounding's
    entries in their operators."""
    if kernel in hf.FLUXES:
        return DescriptionReader(None, {}).read(hf.flux_description(
            kernel, order, precision, SYSTEMS[system]))[0]
    if system != 'elastic':
        name = SYSTEMS[system]
        d = copy.deepcopy(fx.description(
            name, f'{name}-o{order}-{precision}',
            kernel.removesuffix('/sparse')))
        if kernel.endswith('/sparse'):
            _stars_sparse(d, system)
        return DescriptionReader(None, {}).read(d)[0]
    if order in hf.ORDERS:
        d = hf.description(order, precision)
        if kernel.endswith('/sparse'):
            _stars_sparse(d, system)
        return DescriptionReader(None, {}).read(d)[0]
    return sm._seissol(kernel, order, precision)


def _form(group):
    """The form a plan takes: the tile, the slot form, or none -- the
    per-element kernel."""
    if group is None:
        return 'element'
    if group.section.tile is not None:
        return 'tile'
    if group.lanes is not None and group.lanes.mapping is not None:
        return 'slots'
    return 'other'


#: An architecture of each kind the rows tell apart, and two they do not.
ARCHS = ('sm_80', 'sm_86', 'sm_90a', 'sm_100a', 'sm_120')


@dataclasses.dataclass(frozen=True)
class Section:
    """What the tables' lookups read off a section, stated (`lookups`): its
    signature, its element type, its operator work, the columns of its
    output, its operators' nonzeros, and whether only the lanes forms take
    it."""
    signature: tuple
    dtype: Datatype = Datatype.F32
    work: float = 1000
    columns: int = 9
    numbers: int = 1
    only: bool = False


@pytest.fixture
def lookups(monkeypatch):
    """The two tables' lookups for a `Section`: `(form_choice,
    dispatch_choice)`, each of the section and the architecture."""
    for name, read in (('slot_signature', lambda s: s.signature),
                       ('operator_work', lambda s: s.work),
                       ('output_columns', lambda s: s.columns),
                       ('operator_numbers', lambda s: s.numbers),
                       ('lanes_only', lambda s: 'stated' if s.only else None)):
        monkeypatch.setattr(every, name, read)
    contexts = {(arch, precision): me._context(arch, precision)
                for arch in ARCHS for precision in 'sd'}

    def context(section, arch):
        return contexts[arch, 's' if section.dtype is Datatype.F32 else 'd']
    return (lambda section, arch: eg.form_choice(section,
                                                 context(section, arch)),
            lambda section, arch: eg.dispatch_choice(
                section, context(section, arch), 'slots'))


def _around(rows, key, beyond):
    """The values of `key` that part `rows`: each one stated, and `beyond` --
    past the span of all of them."""
    return sorted({getattr(row, key) for row in rows
                   if getattr(row, key) is not None} | set(beyond))


def test_every_row_is_a_form_on_its_targets():
    """Each row names one of the forms, a fallback only behind the tile --
    the slot form or the per-element kernel -- and the tile at F32 alone, on
    the architectures it runs on."""
    for row in eg.FORM_CHOICES:
        assert row.form in eg.FORMS
        assert row.fallback in (None, 'slots', 'element')
        assert row.fallback is None or row.form == 'tile'
        if row.form == 'tile':
            assert row.dtypes == (Datatype.F32,)
            assert row.archs and set(row.archs) <= set(eg.TILE_ARCHS)


def _signatures(row):
    """Signatures `row` holds for: of a part it leaves open, whatever the
    table's rows state of it, and a count past all of those."""
    parts = [(False, True) if at in (0, 4) else
             sorted({r.signature[at] for r in eg.FORM_CHOICES} - {None})
             + [10**3] for at in range(5)]
    return [s for s in itertools.product(*(
        some if stated is None else (stated,)
        for stated, some in zip(row.signature, parts)))
        if s[3] >= (row.least or 0)]


def test_no_row_hides_behind_the_earlier_ones(lookups):
    """Each row is the first that matches some section: of a signature it
    holds for and one of its element types, on an architecture of its, with an
    operator work, columns of its output and nonzeros of its operators a row
    for the same sections states, or past all of them.  A row that states none
    of the three may stand behind one that does, and a row may repeat
    another's keys where it holds on an architecture or at an element type of
    its own."""
    choice, _ = lookups
    for row in eg.FORM_CHOICES:
        kin = [r for r in eg.FORM_CHOICES
               if all(None in pair or pair[0] == pair[1]
                      for pair in zip(r.signature, row.signature))]
        works = _around(kin, 'work', (1, 10**9))
        numbers = _around(kin, 'numbers', (1, 10**9))
        archs = [arch for arch in ARCHS
                 if eg.table_rows((row,), me._context(arch))]
        assert any(choice(Section(signature, dtype, work, columns, count),
                          arch) is row
                   for arch in archs for dtype in row.dtypes
                   for signature in _signatures(row)
                   for work in works for columns in (4, 9, 15)
                   for count in numbers), row.why


def test_a_row_holds_for_the_parts_of_a_signature_it_leaves_open(monkeypatch,
                                                                 lookups):
    """None for a part of the signature holds for any value of it, `least`
    for the rows of the output from that many on; a part a row states, for
    that value alone."""
    choice, _ = lookups
    row = eg.FormChoice((False, 1, None, None, False), (Datatype.F32,), None,
                        'element', 'stated', least=56)
    later = dataclasses.replace(row, signature=(None,) * 5, least=None,
                                form='slots')
    monkeypatch.setattr(every, 'FORM_CHOICES', (row, later))
    for signature, taken in (((False, 1, 1, 56, False), row),
                             ((False, 1, 3, 120, False), row),
                             ((False, 1, 1, 55, False), later),
                             ((True, 1, 1, 56, False), later),
                             ((False, 2, 1, 56, False), later),
                             ((False, 1, 1, 56, True), later)):
        assert choice(Section(signature), 'sm_80') is taken, signature


def test_gh200_s_rows_hold_where_nothing_was_measured(monkeypatch, lookups):
    """On GH200 and GB200 the rows that name them or no architecture, in the
    table's order; on any other target those that name it, wherever they
    stand, and behind them GH200's."""
    choice, _ = lookups
    gb200, gh200, free, own = rows = [
        eg.FormChoice((None,) * 5, (Datatype.F32,), archs, 'element', 'stated')
        for archs in (('sm_100',), ('sm_90',), None, ('sm_86',))]
    here = Section((False, 1, 1, 56, False))
    for table, taken in ((rows, (gh200, own, gh200, gb200, gh200)),
                         ((free, gh200, own),
                          (free, own, free, free, free)),
                         ((gb200, own), (None, own, None, gb200, None))):
        monkeypatch.setattr(every, 'FORM_CHOICES', tuple(table))
        assert [choice(here, arch) for arch in ARCHS] == list(taken)


@pytest.mark.parametrize('arch,asked,held', [
    ('sm_90a', 'auto', True), ('sm_90a', 'off', False),
    ('sm_86', 'auto', False), ('sm_86', 'on', True)])
def test_rows_of_whole_lines_hold_where_the_form_writes_them(arch, asked,
                                                             held):
    """A row measured with whole lines (`lines`) holds where the slot form
    writes them (`slot_lines`): on GH200, and where they are asked for; any
    other row holds either way.  In all three tables."""
    context = me._context(arch, slot_lines=asked)
    either = eg.FormChoice((None,) * 5, (Datatype.F32,), ('sm_90',),
                           'element', 'stated')
    assert not either.lines
    written = dataclasses.replace(either, lines=True)
    assert (eg.table_rows((written, either), context)
            == ([written, either] if held else [either]))
    rounds = eg.DispatchChoice((None,) * 5, (Datatype.F32,), ('sm_90',),
                               'slots', 1, 'stated', lines=True)
    assert (rounds in eg.table_rows((rounds,), context)) == held
    alone = eg.LanesOnlyChoice('added', 'sm_90', (Datatype.F32,), (1, 9), 0,
                               'stated', lines=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(every, 'LANES_ONLY_CHOICES', (alone,))
        for name, read in (('lanes_only_kind', lambda s: 'added'),
                           ('Cones', lambda s: SimpleNamespace(rows=(0, 9))),
                           ('output_columns', lambda s: 9),
                           ('operator_numbers', lambda s: 0)):
            patch.setattr(every, name, read)
        assert (eg.lanes_only_choice(Section(either.signature), context)
                is (alone if held else None))


def test_an_rtx_a5000_parts_from_gh200_where_its_rows_say(lookups):
    """`s` the slot form, `e` the per-element kernel, on sm_86 and on GH200,
    neither writing whole lines: in F32 plConvertToNodal at o3, the elastic
    derivative at o3 and at o7, the acoustic one at o4, nodalFlux at o5,
    elastic and acoustic -- and what the rows leave to GH200's: the other
    system's derivatives and the flux at o4 and o6.  In F64 as GH200."""
    def forms(signature, columns, dtype=Datatype.F32):
        rows = [eg.form_choice(
            Section(signature, dtype, columns=columns, work=875),
            me._context(arch, slot_lines='off'))
            for arch in ('sm_86', 'sm_90a')]
        return ''.join('s' if row is None else row.form[0] for row in rows)
    raised, flux = (True, 0, 1), (False, 1, 1)
    assert [forms(signature, columns) for signature, columns in (
        ((*raised, 14, False), 9), ((True, 6, 6, 10, True), 9),
        ((True, 18, 18, 84, True), 9), ((True, 9, 9, 20, True), 4),
        ((*flux, 35, False), 9), ((*flux, 35, False), 4))
        ] == ['es', 'es', 'se', 'se', 'se', 'se']
    assert [forms(signature, columns) for signature, columns in (
        ((*raised, 46, False), 9), ((True, 6, 6, 10, True), 4),
        ((True, 18, 18, 84, True), 4), ((True, 9, 9, 20, True), 9),
        ((*flux, 20, False), 9), ((*flux, 56, False), 9))
        ] == ['ee', 'ss', 'ss', 'ss', 'ss', 'ee']
    for signature, columns in (((*raised, 14, False), 9),
                               ((True, 6, 6, 10, True), 9),
                               ((True, 9, 9, 20, True), 4),
                               ((*flux, 35, False), 9)):
        here, there = forms(signature, columns, Datatype.F64)
        assert here == there, signature


def test_the_derivative_s_rows_on_gh200_without_whole_lines(lookups):
    """`e` where a row keeps the derivative per element on GH200 as the slot
    form writes no whole lines, `s` where none does, in F32 and in F64: the
    elastic one at o6 to o8 with its stars sparse and at o6 and o7 with them
    dense, then the acoustic one at o4, o5 and o7, and at o7 dense."""
    def forms(order, rows, sparse, columns):
        products = 3 * (order - 1)
        found = [eg.form_choice(
            Section((True, products, products, rows, sparse), dtype,
                    columns=columns), me._context('sm_90a', slot_lines='off'))
            for dtype in (Datatype.F32, Datatype.F64)]
        return ''.join('s' if row is None else row.form[0] for row in found)
    assert [forms(*each, 9) for each in (
        (6, 56, True), (7, 84, True), (8, 120, True), (6, 56, False),
        (7, 84, False))] == ['ss', 'es', 'es', 'ss', 'ee']
    assert [forms(*each, 4) for each in (
        (4, 20, True), (5, 35, True), (7, 84, True), (7, 84, False))
        ] == ['ee', 'ss', 'ss', 'ss']


def test_a_row_holds_for_its_columns_and_up_to_its_nonzeros(monkeypatch,
                                                             lookups):
    """`columns` holds from its least to its most and `numbers` up to its
    count, each end included; a section past either takes a later row of its
    signature."""
    choice, _ = lookups
    row = eg.FormChoice((False, 1, 1, 56, False), (Datatype.F32,), None,
                        'slots', 'stated', numbers=600, columns=(2, 9))
    later = dataclasses.replace(row, numbers=None, columns=None,
                                form='element')
    monkeypatch.setattr(every, 'FORM_CHOICES', (row, later))
    for columns, numbers, taken in ((2, 600, row), (9, 600, row),
                                    (9, 1, row), (1, 600, later),
                                    (10, 600, later), (9, 601, later)):
        assert choice(Section(row.signature, columns=columns,
                              numbers=numbers), 'sm_80') is taken, (
            columns, numbers)


SEISSOL63 = (places.ROOT / 'tools' / 'bench' / 'data'
             / 'seissol63' / 'cuda')


@functools.lru_cache(maxsize=2)
def _capture(tag):
    return json.loads(lzma.decompress((SEISSOL63 / f'{tag}.json.xz')
                                      .read_bytes()))['descriptions']


def _seissol63(tag, kernel):
    """A kernel of the seissol63 set (`tools/bench/data/seissol63/cuda`) as
    SeisSol's CUDA build hands it over."""
    return DescriptionReader(None, {}).read(copy.deepcopy(
        _capture(tag)[kernel]))[0]


def _master(kernel, order, precision='s', system='elastic'):
    """SeisSol's premultiplied flux `kernel` at `order` as the jobs of its
    master's kernels measured it (Horizon 150377-150379, 150915, Vista
    1261133-1261136): the seissol63 set's, without the entries the
    premultiplication's rounding leaves in the place of a zero -- 1e-14 of the
    operator's largest and less --, and `system` acoustic by its four
    quantities for the elastic nine, the operators the same."""
    d = copy.deepcopy(_capture(f'elastic-{order}-{precision}-s1')[kernel])
    quantities = {'elastic': 9, 'acoustic': 4}[system]

    def cut(extents):
        return [quantities if n == 9 else n for n in extents]
    operators = set()
    for tensor in d['tensors']:
        values = tensor.get('values')
        if values:
            operators.add(tensor['name'])
            assert values['kind'] == 'entries'
            most = max(abs(v) for _, v in values['data'])
            values['data'] = [[at, v] for at, v in values['data']
                              if abs(v) > 1e-14 * most]
            continue
        for key in ('shape', 'sizes'):
            if key in tensor['storage']:
                tensor['storage'][key] = cut(tensor['storage'][key])
    for op in d['operations']:
        for view in (op['result'], *op['args']):
            if view['name'] not in operators:
                view['bbox'] = [cut(end) for end in view['bbox']]
    return DescriptionReader(None, {}).read(d)[0]


#: The kernels the jobs measured, at the orders they measured them.
MEASURED = ([(k, o) for k in ('gpu_volume', 'gpu_volume/sparse',
                              'gpu_localFlux[0]', 'gpu_localFluxAll',
                              'gpu_derivative', 'gpu_derivative/sparse')
             for o in (4, 6, 8)]
            # (localFlux has the signature of neighboringFlux in two factors)
            + [('gpu_localFluxAll', 7), ('gpu_localFlux[0]', 7),
               ('gpu_localFlux[0]', 5)]
            + [('gpu_derivative/sparse', o) for o in (5, 7)]
            + [('gpu_derivative', 7)]
            + [('gpu_volume', o) for o in hf.ORDERS]
            # with the stars sparse, the rows their dense twins measured
            + [('gpu_volume/sparse', o) for o in hf.ORDERS]
            + [(k, o) for k in hf.FLUXES for o in (4, 6, 8, 10, 12)])

#: The premultiplied fluxes measured at orders the fixture does not hold.
MEASURED_MASTER = [('gpu_localFluxAll', 7), ('gpu_neighboringFlux[0]', 7),
                   ('gpu_neighboringFlux[0]', 5),
                   ('gpu_neighboringFlux[0]', 3)]


#: SeisSol's kernels the nodal branch's jobs measured (Horizon 133292, Vista
#: 1216364) -- its DR fluxes, the plasticity's conversions and the DR's
#: addVelocity -- as the seissol63 set holds them, of the same operators:
#: (capture, kernel).  And the derivative at the order the store has not.
MEASURED_NODAL = [
    ('elastic-3-s-s1', 'gpu_derivative'),
    ('elastic-6-s-s1', 'gpu_nodalFlux[0]'),
    ('elastic-6-s-s1', 'gpu_localFluxNodal[0]'),
    ('elastic-8-s-s1', 'gpu_nodalFlux[0]'),
    ('elastic-8-s-s1', 'gpu_localFluxNodal[0]'),
    ('elastic-6-d-s1', 'gpu_plConvertToModal'),
    ('elastic-6-s-s1', 'gpu_plConvertToNodal'),
    ('elastic-8-d-s1', 'gpu_addVelocity[0]')]


def test_every_row_names_a_seissol_kernel_and_its_jobs():
    """Each row of the table is the signature of a SeisSol kernel at an
    order the jobs measured, and says what was measured where: a job's
    number, or the local run's date."""
    signatures = {eg.slot_signature(eg.classify(_kernel(k, o))[0])
                  for k, o in MEASURED}
    signatures |= {eg.slot_signature(eg.classify(_master(k, o))[0])
                   for k, o in MEASURED_MASTER}
    signatures |= {eg.slot_signature(eg.classify(_seissol63(tag, k))[0])
                   for tag, k in MEASURED_NODAL}
    system = 'viscoelastic-linearckanelastic'
    signatures.add(eg.slot_signature(eg.classify(DescriptionReader(
        None, {}).read(fx.description(system, f'{system}-o8-d',
                                      'gpu_neighborFluxExt[0]'))[0])[0]))
    for row in eg.FORM_CHOICES:
        assert any(every._states(row.signature, signature)
                   and signature[3] >= (row.least or 0)
                   for signature in signatures), row.why
        assert re.search(r'(Vista|Horizon) \d+|local run, \d{4}-\d\d-\d\d',
                         row.why), row.why


#: (kernel, order, precision, arch, form): what `auto` takes, by the table
#: and, where no row names the section, by its rule.  On the targets no job
#: measured GH200's rows, the slot form in the place of the tile, which has no
#: engine there.
AUTO_FORMS = [
    ('gpu_volume', 6, 's', 'sm_90a', 'slots'),
    ('gpu_volume', 6, 's', 'sm_100a', 'slots'),
    ('gpu_volume', 8, 's', 'sm_90a', 'tile'),
    ('gpu_volume', 8, 's', 'sm_100a', 'tile'),
    ('gpu_volume', 8, 's', 'sm_120', 'slots'),
    ('gpu_volume', 8, 's', 'sm_80', 'slots'),
    ('gpu_volume', 10, 's', 'sm_90a', 'tile'),
    ('gpu_volume', 10, 's', 'sm_100a', 'tile'),
    ('gpu_volume/sparse', 4, 's', 'sm_100a', 'slots'),
    ('gpu_volume/sparse', 8, 's', 'sm_90a', 'tile'),
    ('gpu_volume', 8, 'd', 'sm_90a', 'slots'),
    ('gpu_volume', 8, 'd', 'sm_120', 'slots'),
    ('gpu_localFlux[0]', 8, 's', 'sm_100a', 'slots'),
    ('gpu_localFlux[0]', 8, 'd', 'sm_100a', 'element'),
    ('gpu_localFlux[0]', 8, 'd', 'sm_90a', 'element'),
    ('gpu_derivative', 8, 's', 'sm_90a', 'slots'),
    ('gpu_derivative', 8, 's', 'sm_100a', 'slots'),
    ('gpu_derivative', 8, 's', 'sm_80', 'element'),
    ('gpu_derivative', 8, 'd', 'sm_100a', 'slots'),
    ('gpu_derivative', 8, 'd', 'sm_90a', 'slots'),
    ('gpu_derivative/sparse', 6, 's', 'sm_90a', 'slots'),
    ('gpu_derivative/sparse', 8, 's', 'sm_90a', 'slots'),
    ('gpu_derivative/sparse', 8, 's', 'sm_80', 'element'),
    ('gpu_derivative/sparse', 8, 's', 'sm_100a', 'slots'),
    ('gpu_volume/sparse', 10, 's', 'sm_90a', 'tile'),
    ('gpu_volume/sparse', 12, 's', 'sm_100a', 'tile'),
    ('gpu_localFluxAllPre', 6, 's', 'sm_90a', 'tile'),
    ('gpu_localFluxAllPre', 8, 's', 'sm_100a', 'tile'),
    ('gpu_neighboringFluxPre[0]', 6, 's', 'sm_100a', 'element'),
    ('gpu_neighboringFluxPre[0]', 8, 's', 'sm_90a', 'element'),
    ('gpu_neighboringFluxPre[0]', 8, 's', 'sm_100a', 'tile'),
    ('gpu_neighboringFluxPre[0]', 10, 's', 'sm_90a', 'element'),
    ('gpu_neighboringFluxPre[0]', 10, 's', 'sm_100a', 'tile'),
    # SeisSol's own kernels (the seissol63 set): the fluxes in F64 per
    # element where the slot form lost, on a target no job measured as on
    # GH200; the rows of the slot form's wins, `auto`'s rule's form.
    ('gpu_localFluxAllPre', 6, 'd', 'sm_90a', 'element'),
    ('gpu_localFluxAllPre', 6, 'd', 'sm_80', 'element'),
    ('gpu_neighboringFluxPre[0]', 8, 'd', 'sm_100a', 'slots'),
    ('gpu_neighboringFluxPre[0]', 8, 'd', 'sm_80', 'element'),
    ('gpu_localFluxAllPre', 4, 's', 'sm_100a', 'slots'),
    ('gpu_neighboringFluxPre[0]', 4, 'd', 'sm_90a', 'element'),
    ('gpu_derivative/sparse', 8, 'd', 'sm_100a', 'slots')]


@pytest.mark.parametrize('kernel,order,precision,arch,form', AUTO_FORMS,
                         ids=[f'{k.replace("/", "-")}-o{o}{p}-{a}'
                              for k, o, p, a, _ in AUTO_FORMS])
def test_auto_takes_the_form_its_table_names(kernel, order, precision, arch,
                                              form):
    """`multi_element=auto` on CUDA: the tile where a row names it and the
    section takes it, the group `force` takes with the tile asked for, its
    row in the kernel's comment; the per-element kernel where a row says
    so; the slot form where a row names it or none names the section --
    under `accuracy=relaxed`, which takes the tile's 3xTF32.  Under the
    default a tile row's tile declines for its class, and the comment says
    so; every other row's form is the same."""
    descrs = _kernel(kernel, order, precision)
    group = eg.plan(descrs, me._context(arch, precision, **AUTO, **RELAXED))
    assert _form(group) == form
    default = eg.plan(descrs, me._context(arch, precision, **AUTO))
    if form == 'tile':
        row = eg.form_choice(eg.classify(descrs)[0],
                             me._context(arch, precision))
        assert group.form_note == f'the high-order tile (FORM_CHOICES: ' \
                                  f'{row.why})'
        forced = eg.plan(descrs, me._context(arch, precision, **FORCED,
                                             **RELAXED))
        assert (group.elements, group.section.tile) == (
            forced.elements, forced.section.tile)
        assert _form(default) != 'tile'
        assert default is None or default.form_note.startswith(FFMA_DECLINES)
    else:
        assert _form(default) == form
        assert all(g is None or g.form_note == '' for g in (group, default))


#: `auto`'s forms of SeisSol's fluxes and its derivative under the default
#: accuracy, `ffma`, by kernel and order: elastic and acoustic, each on GB200
#: in F32 and F64, then on GH200 in F32 and F64 -- `s` the slot form, `e` the
#: per-element kernel.  `Pre`, the matrices premultiplied as SeisSol's GPU
#: builds run them (`_master`); without, in two factors, the store's --
#: localFlux in the place of neighboringFlux, whose signature it has: the
#: store's own holds three factors.  A single face by the nonzeros of its
#: operators: at o6 [0] 552, [1] 686, [11] 1540 and [5] 2698 premultiplied, [0]
#: 384 and [2] 1608 in two.
MASTER = {
    ('gpu_derivative/sparse', '', 4): ('ssss', 'ssss'),
    ('gpu_derivative/sparse', '', 5): ('ssss', 'ssss'),
    ('gpu_derivative/sparse', '', 6): ('ssss', 'ssss'),
    ('gpu_derivative/sparse', '', 7): ('ssss', 'ssss'),
    ('gpu_derivative', '', 7): ('ssss', 'ssss'),
    ('gpu_localFluxAll', 'Pre', 4): ('ssss', 'ssss'),
    ('gpu_localFluxAll', 'Pre', 5): ('ssss', 'ssss'),
    ('gpu_localFluxAll', 'Pre', 6): ('ssss', 'ssss'),
    ('gpu_localFluxAll', 'Pre', 7): ('ssse', 'ssss'),
    ('gpu_localFluxAll', 'Pre', 8): ('sses', 'ssss'),
    ('gpu_neighboringFlux[0]', 'Pre', 3): ('ssse', 'ssss'),
    ('gpu_neighboringFlux[0]', 'Pre', 4): ('ssse', 'ssse'),
    ('gpu_neighboringFlux[0]', 'Pre', 5): ('ssse', 'ssee'),
    ('gpu_neighboringFlux[0]', 'Pre', 6): ('eeee', 'ssee'),
    ('gpu_neighboringFlux[0]', 'Pre', 7): ('esee', 'ssse'),
    ('gpu_neighboringFlux[0]', 'Pre', 8): ('ssee', 'ssee'),
    ('gpu_neighboringFlux[1]', 'Pre', 5): ('ssse', 'ssee'),
    ('gpu_neighboringFlux[1]', 'Pre', 6): ('ssee', 'ssee'),
    ('gpu_neighboringFlux[1]', 'Pre', 7): ('ssee', 'ssse'),
    ('gpu_neighboringFlux[1]', 'Pre', 8): ('ssee', 'ssee'),
    ('gpu_neighboringFlux[5]', 'Pre', 4): ('ssse', 'ssse'),
    ('gpu_neighboringFlux[5]', 'Pre', 6): ('eeee', 'ssee'),
    ('gpu_neighboringFlux[5]', 'Pre', 7): ('ssee', 'ssse'),
    ('gpu_neighboringFlux[5]', 'Pre', 8): ('eeee', 'eeee'),
    ('gpu_neighboringFlux[6]', 'Pre', 8): ('eeee', 'eeee'),
    ('gpu_neighboringFlux[11]', 'Pre', 6): ('ssee', 'ssee'),
    ('gpu_neighboringFlux[11]', 'Pre', 7): ('ssee', 'ssse'),
    ('gpu_neighboringFlux[11]', 'Pre', 8): ('eeee', 'seee'),
    ('gpu_localFluxAll', '', 4): ('ssss', 'ssss'),
    ('gpu_localFluxAll', '', 5): ('ssss', 'ssss'),
    ('gpu_localFluxAll', '', 6): ('ssss', 'ssss'),
    ('gpu_localFluxAll', '', 7): ('ssse', 'ssss'),
    ('gpu_localFluxAll', '', 8): ('sess', 'ssss'),
    ('gpu_localFlux[0]', '', 4): ('ssse', 'ssse'),
    ('gpu_localFlux[2]', '', 4): ('ssse', 'ssse'),
    ('gpu_localFlux[0]', '', 5): ('ssse', 'ssse'),
    ('gpu_localFlux[2]', '', 5): ('ssse', 'ssse'),
    ('gpu_localFlux[0]', '', 6): ('sese', 'ssee'),
    ('gpu_localFlux[2]', '', 6): ('ssse', 'ssee'),
    ('gpu_localFlux[0]', '', 7): ('ssee', 'ssee'),
    ('gpu_localFlux[2]', '', 7): ('ssee', 'ssee'),
    ('gpu_localFlux[0]', '', 8): ('seee', 'seee'),
    ('gpu_localFlux[2]', '', 8): ('seee', 'ssee')}


@pytest.mark.parametrize('kernel,pre,order', MASTER,
                         ids=[f'{k[4:]}{p}-o{o}' for k, p, o in MASTER])
def test_auto_takes_the_kernels_of_seissols_master_in_their_forms(
        kernel, pre, order):
    """The slot form where it was measured to beat the faster of the two
    per-element kernels, by the system and the operator's nonzeros where these
    decide: `FormChoice.columns` and `FormChoice.numbers`."""
    build = _master if pre else _kernel
    got = {system: ''.join(
        {'slots': 's', 'element': 'e'}[_form(eg.plan(
            build(kernel, order, precision, system),
            me._context(arch, precision, **AUTO)))]
        for arch in ('sm_100a', 'sm_90a') for precision in 'sd')
        for system in ('elastic', 'acoustic')}
    assert (got['elastic'], got['acoustic']) == MASTER[kernel, pre, order]


@pytest.mark.parametrize('order,clean,noisy', [(6, 3836, 7063),
                                               (7, 8316, 15769)])
def test_the_rounding_s_entries_keep_a_flux_per_element(order, clean, noisy):
    """SeisSol multiplies localFluxAll's matrices out, and what the rounding
    leaves in the place of a zero is a multiply-add of the slot form as any
    other entry.  On GH200 in F32 the kernel without those entries takes that
    form, and the one with them stays per element."""
    for descrs, numbers, form in (
            (_master('gpu_localFluxAll', order), clean, 'slots'),
            (_seissol63(f'elastic-{order}-s-s1', 'gpu_localFluxAll'), noisy,
             'element')):
        assert eg.operator_numbers(eg.classify(descrs)[0]) == numbers
        assert _form(eg.plan(descrs, me._context('sm_90a', 's',
                                                 **AUTO))) == form


#: neighboringFlux in two factors, by the rows of the basis: the nonzeros of
#: its two operators in the three relations that hold the fewest, [0], [4] and
#: [12], and the least of the thirteen others' -- of SeisSol's matrices.
RELATIONS = {20: ((70, 70, 145), 162), 35: ((138, 140, 344), 398),
             56: ((248, 252, 728), 860), 84: ((414, 420, 1404), 1650),
             120: ((652, 660, 2514), 2926)}

#: Where the sparsest of these relations stay per element and the others take
#: the slot form: (rows, precision, architecture, columns) -> how many do.
PARTING = {(56, 'd', 'sm_100a', 9): 2, (84, 'd', 'sm_100a', 9): 2,
           (120, 'd', 'sm_100a', 4): 3}


@pytest.mark.parametrize('rows', RELATIONS)
def test_the_relations_of_the_fewest_nonzeros_stay_per_element(rows, lookups):
    """Two factors on GB200: the slot form lost at the two or three sparsest
    relations where it won at the others.  Elsewhere, and on GH200, the
    relations of an order take one form."""
    choice, _ = lookups
    fewest, least = RELATIONS[rows]
    for precision, arch, columns in itertools.product(
            'sd', ('sm_90a', 'sm_100a'), (4, 9)):
        dtype = Datatype.F32 if precision == 's' else Datatype.F64

        def form(numbers):
            row = choice(Section((False, 1, 2, rows, False), dtype,
                                 columns=columns, numbers=numbers), arch)
            return 'slots' if row is None else row.form
        sparse, more = [form(n) for n in fewest], form(least)
        parted = PARTING.get((rows, precision, arch, columns))
        if parted:
            assert (sparse, more) == (['element'] * parted
                                      + ['slots'] * (3 - parted), 'slots')
        else:
            assert set(sparse) == {more}


#: The viscoelastic fluxes of a face on GB200, 15 columns mixed from nine, by
#: their operator products, two (localFluxExt), three (neighborFluxExt) and
#: one (nodalFlux): in F32 and in F64 from o3 to o8, the rounds of the
#: per-element kernel ahead of the slot form, or `e`, that kernel alone.
VISCOELASTIC = {2: ('000000', '000000'), 3: ('000000', '000000'),
                1: ('00122e', '11eeee')}
#: The nonzeros of their operators by the rows of the basis, and nodalFlux's
#: operator work: a dense one, a face's points by those rows.
NONZEROS = {2: (40, 100, 206, 384, 660, 1064),
            3: (54, 130, 259, 473, 798, 1266),
            1: (160, 467, 1260, 2598, 5376, 9271)}
POINTS = {10: 160, 20: 500, 35: 1260, 56: 2744, 84: 5376, 120: 9720}


def _launched(lookups, section, arch):
    """What a section takes on `arch`, a row's tile refused: `e`, the
    per-element kernel alone, or the rounds of it ahead of the slot form."""
    form, rounds = lookups
    row = form(section, arch)
    if row is not None and 'element' in (row.form, row.fallback):
        return 'e'
    row = rounds(section, arch)
    return '0' if row is None else str(row.rounds)


@pytest.mark.parametrize('operators', VISCOELASTIC)
def test_the_viscoelastic_fluxes_of_a_face_on_gb200(operators, lookups):
    assert tuple(
        ''.join(_launched(lookups, Section(
            (False, 1, operators, rows, False), dtype, columns=15,
            numbers=numbers, work=POINTS[rows]), 'sm_100a')
            for rows, numbers in zip(POINTS, NONZEROS[operators]))
        for dtype in (Datatype.F32, Datatype.F64)) == VISCOELASTIC[operators]


#: The fluxes of a face on GH200 by element type, operator products and
#: columns of the output -- four acoustic, nine elastic, 15 viscoelastic --
#: from o2 to o8, as `_launched` says it.
FACES = {('s', 1, 4): '0 0 0 e e 12 e', ('s', 1, 9): '0 0 0 e e e e',
         ('s', 1, 15): '0 0 0 e e e e', ('s', 2, 4): '0 0 0 0 e e e',
         ('s', 2, 9): '0 0 0 0 4 e e', ('s', 2, 15): '0 0 0 0 e e e',
         ('s', 3, 15): '0 0 0 0 e e e', ('d', 1, 4): '0 0 e e e e e',
         ('d', 1, 9): '0 e e e e e e', ('d', 1, 15): '0 e e e e e e',
         ('d', 2, 4): '0 0 e e e e e', ('d', 2, 9): '0 0 e e e e e',
         ('d', 2, 15): '0 0 e e e e e', ('d', 3, 15): '0 0 e e e e e'}
#: nodalFlux's operator work by the rows of the basis: a face's points by
#: those rows.
NODAL_WORK = {4: 24, 10: 120, 20: 320, 35: 875, 56: 1848, 84: 3528, 120: 7320}


@pytest.mark.parametrize('precision,operators,columns', FACES)
def test_the_fluxes_of_a_face_on_gh200(precision, operators, columns,
                                       lookups):
    dtype = Datatype.F32 if precision == 's' else Datatype.F64
    assert ' '.join(_launched(lookups, Section(
        (False, 1, operators, rows, False), dtype, columns=columns,
        work=work), 'sm_90a') for rows, work in NODAL_WORK.items()
        ) == FACES[precision, operators, columns]


def test_the_elastic_neighboring_flux_at_o5_on_gh200(lookups):
    """Premultiplied and in F32 the one flux of a face with one operator there
    that takes the slot form: its operator work tells it from nodalFlux, its
    columns from the acoustic one and from neighborFluxExt."""
    assert [_launched(lookups, Section((False, 1, 1, 35, False),
                                       columns=columns, work=work), 'sm_90a')
            for columns, work in ((9, 1225), (9, 875), (4, 1225), (15, 1225))
            ] == ['0', 'e', 'e', 'e']


#: (kernel, order, arch, form): where the tile refuses the section, the
#: row's fallback -- the slot form, measured second behind the tile, or the
#: per-element kernel where the slot form refuses or lost.
FALLBACKS = [('gpu_volume', 8, 'sm_100a', 'slots'),
             ('gpu_volume/sparse', 8, 'sm_90a', 'slots'),
             ('gpu_volume', 10, 'sm_100a', 'element'),
             ('gpu_localFluxAllPre', 6, 'sm_90a', 'element'),
             ('gpu_neighboringFluxPre[0]', 8, 'sm_100a', 'slots'),
             ('gpu_neighboringFluxPre[0]', 10, 'sm_100a', 'element')]


@pytest.mark.parametrize('kernel,order,arch,form', FALLBACKS,
                         ids=[f'{k.replace("/", "-")}-o{o}-{a}'
                              for k, o, a, _ in FALLBACKS])
def test_where_the_tile_refuses_auto_takes_the_rows_fallback(
        monkeypatch, kernel, order, arch, form):
    """A row's tile that refuses the section by its own rule
    (`tile_refusal`, here made to) leaves it to the row's fallback, and the
    kernel's comment, or the plan's reason, says so -- under
    `accuracy=relaxed`, which takes the tile's 3xTF32."""
    monkeypatch.setattr(every, 'tile_plan',
                        lambda *args, **kwargs: (None, 'refused here'))
    descrs = _kernel(kernel, order)
    context = me._context(arch, 's', **AUTO, **RELAXED)
    section = eg.classify(descrs)[0]
    row = eg.form_choice(section, context)
    assert row.form == 'tile' and row.fallback == form
    group, why = eg.auto_plan(section, context)
    assert _form(group) == form
    if group is not None:
        assert group.form_note == (
            f'the high-order tile declined: refused here; the slot form, the '
            f'row\'s fallback (FORM_CHOICES: {row.why})')
    else:
        assert why == ('the high-order tile declined: refused here; the '
                       'per-element kernel, the row\'s fallback')
    assert _form(eg.plan(descrs, context)) == form


def test_a_row_without_a_fallback_leaves_the_section_to_autos_rule(
        monkeypatch):
    """A tile's row with no fallback, its tile refused: `auto`'s rule -- the
    slot form where its plan takes the section, and the comment says whose
    form it is.  Under `accuracy=relaxed`, which takes the tile's 3xTF32."""
    descrs = _kernel('gpu_volume', 8)
    context = me._context('sm_100a', 's', **AUTO, **RELAXED)
    row = eg.form_choice(eg.classify(descrs)[0], context)
    monkeypatch.setattr(every, 'FORM_CHOICES',
                        (dataclasses.replace(row, fallback=None),))
    monkeypatch.setattr(every, 'tile_plan',
                        lambda *args, **kwargs: (None, 'refused here'))
    group = eg.plan(descrs, context)
    assert _form(group) == 'slots'
    assert group.form_note == (f'the high-order tile declined: refused here; '
                               f'`auto`\'s rule (FORM_CHOICES: {row.why})')


def test_the_merged_faces_fall_back_to_the_per_element_kernel():
    """localFluxAll premultiplied, its four faces merged into one loop as
    `merge_variants=auto` merges them (`rolling.roll`): a section the tile
    refuses -- four steps on the asynchronous engines -- so `auto` builds
    it per element, the row's fallback, where its rule took the slot form
    (1.29x and 1.54x d's time on GB200 and GH200).  Written out, the tile.
    Under `accuracy=relaxed`, which takes the tile's 3xTF32."""
    from tensorforge.generators.rolling import ForDescr, roll
    descrs = _kernel('gpu_localFluxAllPre', 6)
    for arch in ('sm_90a', 'sm_100a'):
        context = me._context(arch, 's', **AUTO, **RELAXED)
        options = context.get_user_options()
        merged = roll(list(descrs), min_count=options.merge_min_count,
                      max_arity=options.merge_max_arity)
        assert any(isinstance(d, ForDescr) for d in merged)
        flat = [op for d in merged for op in d.operations()]
        section = eg.classify(flat)[0]
        assert eg.form_choice(section, context).fallback == 'element'
        assert eg.plan(flat, context) is None
        assert eg.slot_decline(section, context) is not None
        assert _form(eg.plan(descrs, context)) == 'tile'


def test_auto_builds_a_kernel_its_launch_masks_per_element():
    """A launch that takes a mask of its elements (`FlagMode.REQUIRED`) gets
    the per-element kernel under `auto`, which passes over an element the
    mask leaves out, where a group computes each of its elements: SeisSol's
    plConvertToModal, its mask the cells that yield.  Without the mask, or
    from a frontend that says nothing of one, its row's slot form; under
    `force` the group as asked, masked or not."""
    from tensorforge.generators.generator import Generator
    descrs = _seissol63('elastic-6-s-s1', 'gpu_plConvertToModal')
    auto = me._context('sm_100a', 's', **AUTO)
    force = me._context('sm_100a', 's', multi_element='force',
                        multi_element_fma='slots')
    for context, attrs, form in ((auto, {'flags': True}, 'element'),
                                 (auto, {}, 'slots'), (auto, None, 'slots'),
                                 (force, {'flags': True}, 'slots')):
        gen = Generator(copy.deepcopy(descrs), context, attrs=attrs)
        gen.generate()
        assert _form(gen.built._element_group) == form, (attrs, form)
        assert ('flags0' in gen.get_kernel()) == (attrs != {})


def test_the_table_is_nvidias():
    """Off CUDA no row names a section, and GH200's stand in for no target:
    on Intel under SPMD `auto` takes the lanes form where it measured to pay
    -- neighboringFlux premultiplied at o6 included, which a row of GH200's
    builds per element on any NVIDIA target but GB200."""
    descrs = _kernel('gpu_neighboringFluxPre[0]', 6)
    section = eg.classify(descrs)[0]
    pvc = me._context('pvc', 's', backend='oneapi', **AUTO)
    assert eg.form_choice(section, pvc) is None
    group = eg.plan(descrs, pvc)
    assert group is not None and group.lanes is not None
    assert group.lanes.mapping is None
    cuda = me._context('sm_80', 's', **AUTO)
    row = eg.form_choice(section, cuda)
    assert row.form == 'element' and row.archs == ('sm_90',)
    assert eg.plan(descrs, cuda) is None


@pytest.mark.parametrize('mode', ['off', 'auto', 'force'])
def test_the_tile_asked_for_takes_the_section_under_every_mode(mode):
    """`matrix_tile=high` takes the tile wherever the section takes it, with
    `multi_element` `off`, `auto` and `force` alike -- the o6 volume too,
    which `auto`'s table builds in the slot form -- on the target's
    asynchronous engine though `matrix_engine` is left `mma_sync`."""
    descrs = _kernel('gpu_volume', 6)
    for arch, engine in (('sm_90a', 'wgmma'), ('sm_100a', 'tcgen05')):
        context = me._context(arch, 's', multi_element=mode, **TILE)
        assert context.get_user_options().matrix_engine == 'mma_sync'
        group = eg.plan(descrs, context)
        assert _form(group) == 'tile'
        assert group.section.tile.engine == engine
        assert group.tile_note == '' and group.form_note == ''


@pytest.mark.usefixtures('per_element')
def test_where_the_tile_asked_for_declines_off_builds_per_element():
    """Where the section does not take the tile -- F64, a chained section, a
    target without the engines, the matrix engines turned off -- `off`
    builds per element, as without the request; `auto` follows its table,
    and its group says why the tile was not taken."""
    for descrs, precision, arch in (
            (_kernel('gpu_volume', 6, 'd'), 'd', 'sm_100a'),
            (_kernel('gpu_derivative', 6), 's', 'sm_90a'),
            (_kernel('gpu_volume', 6), 's', 'sm_120')):
        assert eg.plan(descrs, me._context(arch, precision, **TILE)) is None
    assert eg.plan(_kernel('gpu_volume', 6), me._context(
        'sm_100a', 's', tensor_cores=False, **TILE)) is None
    context = me._context('sm_100a', 'd', **AUTO, **TILE)
    group = eg.plan(_kernel('gpu_volume', 6, 'd'), context)
    assert _form(group) == 'slots'
    assert group.tile_note.startswith('F64 sections have no asynchronous '
                                      'engine')
    assert eg.tile_notes(group, context) == [
        f'matrix_tile=high declined: {group.tile_note}']
    assert eg.plan(_kernel('gpu_localFlux[0]', 8, 'd'), context) is None


def _text(descrs, context):
    """A build's kernel, launcher and header, its name and the options line
    taken out: what two builds of one kernel under other options share."""
    gen = me._generate(descrs, context)
    text = '\n'.join([gen.get_kernel(), gen.get_launcher() or '',
                      gen.get_header() or ''])
    lines = [line.replace(gen.get_base_name(), 'KERNEL')
             for line in text.splitlines()
             if not line.strip().startswith('// options:')]
    return lines


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
def test_the_tile_without_force_is_the_kernel_force_builds(arch):
    """Built, the tile asked for under `off` and the tile `auto`'s table
    names are the kernel `force` builds with the tile and every option it
    implies asked for -- the folded star and B prepared in the comment as
    there -- but for the name, the options line and `auto`'s line on why.
    All three under `accuracy=relaxed`, which `auto`'s tile is taken under
    (its 3xTF32's class)."""
    descrs = _kernel('gpu_volume', 8)
    forced = _text(descrs, me._context(arch, 's', **FORCED, **RELAXED))
    assert any(line.strip().startswith('// star step: the star step folded')
               for line in forced)
    assert any(line.strip().startswith('// operator ring: B of kDivM(0)')
               for line in forced)
    assert _text(descrs, me._context(arch, 's', **TILE, **RELAXED)) == forced
    auto = _text(descrs, me._context(arch, 's', **AUTO, **RELAXED))
    note = [line for line in auto
            if line.strip().startswith('// multi_element=auto: ')]
    assert len(note) == 1 and 'the high-order tile (FORM_CHOICES: the ' \
                              'volume at o8' in note[0]
    assert [line for line in auto if line not in note] == forced


@pytest.mark.usefixtures('per_element')
def test_a_kernel_the_asked_tile_takes_is_neither_cut_nor_reassociated(
        monkeypatch):
    """The generator's gates for the request as for `auto` and `force`:
    `fission=auto` builds no probe of the list to decide its cuts by
    (`Generator._decide_by_fetch`, here made to fail) -- the tile plans the
    section whole, where the o8 volume per element is cut in two on
    sm_100a -- and the description is kept from `reassociate_products`, the
    order the tile folds its star step in (`Generator._lanes_take`), as it
    is not without the request."""
    from tensorforge.generators.generator import Generator

    def probed(self, *args, **kwargs):
        raise AssertionError('a fission probe of a kernel the tile takes '
                             'whole')
    monkeypatch.setattr(Generator, '_decide_by_fetch', probed)
    descrs = _kernel('gpu_volume', 8)
    context = me._context('sm_100a', 's', fission='auto',
                          reassociate_products=True, **TILE)
    gen = me._generate(descrs, context)
    assert gen._fission_pieces == 0
    built = gen.built if getattr(gen, 'built', None) is not None else gen
    assert built._element_group is not None
    assert built._element_group.section.tile is not None
    assert len(built._sections) == 1
    assert gen._lanes_take(context)
    assert not gen._lanes_take(me._context('sm_100a', 's',
                                           reassociate_products=True))

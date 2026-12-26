# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The products of a slot-form kernel in the order with the fewest shuffles
(`reassociate.fewest`, `element_group.slot_shuffles`).

SeisSol states a flux with the element's small matrix where it takes the
fewest multiplications: ahead of the operator that takes the element to the
face, on all of the element's rows, or, where it makes a viscoelastic
element's 15 quantities of nine, behind the one that lifts the face.  In the
slot form a lane brings each other column of a row it mixes from the lane
that holds it, and those shuffles are what a flux spends most of its time on:
the fewest are on the face.
"""

from __future__ import annotations

import functools
import re
import warnings

import numpy as np
import pytest

import seissol_suite as suite
import test_multi_element as me
import test_nodal_corrector as nodal
import test_slot_cover as cover
from harness.accesses import access
from harness.subject import Subject
from small_lists import Operations
from tensorforge.generators import element_group as eg
from tensorforge.generators.reassociate import fewest

#: The rows of an element and of its faces, by order.
CELL = {order: order * (order + 1) * (order + 2) // 6 for order in range(2, 9)}
FACE = {order: order * (order + 1) // 2 for order in range(2, 9)}

SYSTEMS = {'elastic': 'elastic-linearck',
           'viscoelastic': 'viscoelastic-linearckanelastic'}


def _given(system, order, precision, kernel):
    """A kernel as SeisSol hands it over: a modal one of the suite, or a
    nodal one."""
    if system in SYSTEMS:
        system = SYSTEMS[system]
        return suite.description(system, f'{system}-o{order}-{precision}',
                                 kernel)
    return nodal._description(system.removeprefix('nodal '), order, precision,
                              kernel)


@functools.lru_cache(maxsize=None)
def _subject(system, order, precision, kernel):
    return Subject(_given(system, order, precision, kernel),
                   cover.TYPES[precision])


@functools.lru_cache(maxsize=None)
def _built(system, order, precision, kernel):
    """In the slot form -- cached: the tests only read it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen = _subject(system, order, precision, kernel).build(
            'sm_100a', 'cuda', **cover.SLOTS)
    assert eg.plan_form(gen.built._element_group) == 'slots'
    return gen


def _count(descrs, precision):
    """The shuffles of a list's slot form in the order it is in."""
    section, why = eg.classify([op for d in descrs for op in d.operations()])
    assert section is not None, why
    plan, why = eg.slots_plan(section, me._context('sm_100a', precision,
                                                   **nodal.SLOTS))
    assert plan is not None, why
    return eg.slot_shuffles(section, plan)


def _shuffles(gen):
    return gen.get_kernel().count('tensorforge::gather<32>(')


def _aliases(descrs):
    return [[access.tensor.alias for access in op.ops]
            for d in descrs for op in d.operations()]


# -- SeisSol's fluxes ------------------------------------------------------------ #

#: Kernels that mix nine columns of a face, and how many faces.
FLUXES = [('elastic', 4, 'd', 'gpu_localFluxAll', 4),
          ('elastic', 6, 's', 'gpu_localFluxAll', 4),
          ('elastic', 5, 's', 'gpu_neighboringFlux[0]', 1),
          ('viscoelastic', 4, 's', 'gpu_localFluxExt[0]', 1),
          ('viscoelastic', 5, 'd', 'gpu_neighborFluxExt[0]', 1)]


@pytest.mark.parametrize('system,order,precision,kernel,faces', FLUXES)
def test_a_flux_is_mixed_on_the_face(system, order, precision, kernel, faces):
    """Nine shuffles for each of a face's rows, not of the element's."""
    given = nodal._read(_given(system, order, precision, kernel))
    assert _count(given, precision) == 9 * faces * CELL[order]
    gen = _built(system, order, precision, kernel)
    assert _shuffles(gen) == 9 * faces * FACE[order]
    assert _subject(system, order, precision, kernel).judged(gen) == 'right'


@pytest.mark.parametrize('system,order,precision,kernel', [
    ('elastic', 4, 's', 'gpu_volume'),
    ('elastic', 4, 'd', 'gpu_localFluxAll'),
    ('elastic', 6, 's', 'gpu_localFluxAll'),
    ('viscoelastic', 4, 's', 'gpu_localFluxExt[0]'),
    ('nodal elastic', 4, 's', 'gpu_faceCorrectors'),
    ('nodal acoustic', 6, 'd', 'gpu_faceCorrectors'),
    ('elastic', 5, 's', 'gpu_nodalFlux[0]')])
def test_the_count_is_the_kernel_s(system, order, precision, kernel):
    """The volume's three products with a star matrix share the shuffles of a
    row, the faces of a flux do not."""
    gen = _built(system, order, precision, kernel)
    group = gen.built._element_group
    assert eg.slot_shuffles(group.section, group.lanes) == _shuffles(gen) > 0


def test_a_value_two_products_mix_is_shuffled_once():
    """Two fluxes of one projected face: a lane keeps what it brought."""
    shapes = {'X': (20, 9), 'A': (10, 20), 'T': (10, 9), 'S': (9, 9),
              'R': (9, 9), 'U': (10, 9), 'V': (10, 9), 'B': (20, 10),
              'C': (20, 10), 'Q': (20, 9)}
    numbers = np.random.default_rng(5)
    ops = Operations(temporaries='T U V', constants='A B C', shapes=shapes,
                     numbers={name: numbers.uniform(1, 2, shapes[name])
                              for name in 'ABC'})
    ops.product('T', 'A', 'X')
    for value, small, operator in (('U', 'S', 'B'), ('V', 'R', 'C')):
        ops.product(value, 'T', small)
        ops.product('Q', operator, value, add=True)
    assert _count(ops.descriptions, 'd') == 9 * 10
    assert _shuffles(ops.build('sm_100a', **cover.SLOTS)) == 9 * 10
    assert ops.wrong('sm_100a', **cover.SLOTS) == {}


def test_more_points_than_rows_are_mixed_behind_the_projection():
    """The rupture's flux has 16 quadrature points on a face, the element at
    order 3 ten rows: the element's are mixed."""
    kernel = 'elastic', 3, 's', 'gpu_nodalFlux[0]'
    assert _count(nodal._read(_given(*kernel)), 's') == 16 * 9
    gen = _built(*kernel)
    assert _shuffles(gen) == CELL[3] * 9
    assert _subject(*kernel).judged(gen) == 'right'


# -- the small matrices ---------------------------------------------------------- #

def _ordered(system, order, precision, kernel):
    """The section of a kernel in the order its slot form takes."""
    descrs = fewest(nodal._read(_given(system, order, precision, kernel)),
                    lambda descrs: _count(descrs, precision))
    return eg.classify([op for d in descrs for op in d.operations()])[0]


@pytest.mark.parametrize('system,order,precision,kernel,archs', [
    ('elastic', 4, 's', 'gpu_localFluxAll', ['sm_100a', 'sm_90a']),
    # 84 rows on GB200 in F32, 56 on GH200 and in F64.
    ('elastic', 6, 's', 'gpu_localFluxAll', ['sm_100a', 'sm_90a']),
    ('elastic', 7, 's', 'gpu_localFluxAll', ['sm_100a']),
    ('elastic', 6, 'd', 'gpu_localFluxAll', ['sm_100a', 'sm_90a']),
    ('elastic', 7, 'd', 'gpu_localFluxAll', []),
    ('elastic', 8, 's', 'gpu_localFluxAll', []),
    # One face, and one mixed ahead of the operator.
    ('elastic', 5, 's', 'gpu_neighboringFlux[0]', []),
    ('elastic', 4, 's', 'gpu_volume', []),
    ('nodal elastic', 4, 's', 'gpu_faceCorrectors', [])])
def test_who_reads_the_small_matrices_ahead(system, order, precision, kernel,
                                            archs):
    section = _ordered(system, order, precision, kernel)
    # Not measured on an sm_120.
    assert [arch for arch in ('sm_100a', 'sm_90a', 'sm_120')
            if eg.slot_ahead(section, me._context(arch, precision))] == archs


def _reads_and_shuffles(gen):
    """Where the text reads a small matrix, where it shuffles and where it
    has a fence, as offsets."""
    small = {p.second.tensor.name
             for p in gen.built._element_group.section.products
             if p.kind is eg.Kind.MIXING}
    text = gen.get_kernel()
    return [[m.start() for m in re.finditer(pattern, text)] for pattern in (
        '|'.join(access(f'glb_{name}') for name in small),
        r'tensorforge::gather<32>\(', r'__syncwarp\(\);')]


def test_all_faces_matrices_are_read_at_the_head():
    """Thirty-six numbers a lane, before the element: ptxas would move them
    down to the shuffles whose values they multiply, but not over a fence."""
    gen = _built('elastic', 4, 's', 'gpu_localFluxAll')
    reads, shuffles, fences = _reads_and_shuffles(gen)
    assert len(reads) == 4 * 9
    first = gen.get_kernel().index(' * v', reads[-1])
    assert any(reads[-1] < fence < first for fence in fences)
    assert first < shuffles[0]


def test_a_face_s_matrix_is_read_where_it_is_taken():
    gen = _built('elastic', 5, 's', 'gpu_neighboringFlux[0]')
    reads, shuffles, fences = _reads_and_shuffles(gen)
    assert len(reads) == 9
    assert not any(reads[-1] < fence < shuffles[-1] for fence in fences)


# -- the other forms ------------------------------------------------------------- #

@pytest.mark.parametrize('options', [
    {'multi_element': 'off'}, {**cover.SLOTS, 'multi_element_fma': 'lanes'}])
def test_another_form_keeps_the_order(options):
    """A per-element kernel, and one whose lanes hold rows, make no shuffles:
    the products stay as they are given."""
    kernel = 'elastic', 4, 's', 'gpu_neighboringFlux[0]'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen = _subject(*kernel).build('sm_100a', 'cuda', **options)
    assert _aliases(gen.descr_list) == _aliases(nodal._read(_given(*kernel)))


def test_auto_leaves_what_a_coupled_face_takes_per_element():
    """`fromCoupledCanonical`: the traces through the change of basis and a
    reflection stored sparse, then mixed -- the slot form has them since it
    mixes an operator step's value, and is the slower one."""
    shapes = {'X': (10, 9), 'P': (10, 10), 'W': (10, 9), 'R': (10, 10),
              'V': (10, 9), 'S': (9, 9), 'Y': (10, 9)}
    ops = Operations(temporaries='W V', constants='P R', shapes=shapes,
                     cells={'R': [(i, i) for i in range(10)]},
                     numbers={'P': np.arange(1., 101).reshape(10, 10),
                              'R': np.diag(np.arange(1., 11))})
    ops.product('W', 'P', 'X')
    ops.product('V', 'R', 'W')
    ops.product('Y', 'V', 'S')
    section, _ = eg.classify([op for d in ops.descriptions
                              for op in d.operations()])
    assert eg.lanes_only(section) is not None
    assert eg.mixed_projections(section) == 1
    context = me._context('sm_100a', 'd', multi_element='auto')
    group, why = eg.auto_plan(section, context)
    assert eg.plan_form(group) == 'element'
    assert 'mixes what an operator step computes' in why
    assert ops.wrong('sm_100a', **cover.SLOTS) == {}


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_90a', 'sm_86'])
@pytest.mark.parametrize('rows', [4, 21, 56])
def test_auto_leaves_operators_alone_per_element(rows, arch):
    """`toCanonical`: columns through a change of basis stored sparse, and
    none of them mixed.  It has the Taylor expansion's kind but for the
    chain, and not its rows: in large launches the slot form took up to four
    times the per-element kernel's time."""
    shapes = {'X': (rows, 9), 'P': (rows, rows), 'Y': (rows, 9)}
    cells = [(i, j) for i in range(rows) for j in range(i, rows, 3)]
    numbers = np.zeros((rows, rows))
    for i, j in cells:
        numbers[i, j] = 1. + i + 2 * j
    ops = Operations(temporaries='', constants='P', shapes=shapes,
                     cells={'P': cells}, numbers={'P': numbers})
    ops.product('Y', 'P', 'X')
    section, _ = eg.classify([op for d in ops.descriptions
                              for op in d.operations()])
    assert eg.lanes_only(section) is not None and not section.chained
    assert eg.lanes_only_kind(section) == 'applied'
    group, why = eg.auto_plan(section, me._context(
        arch, 's', multi_element='auto'))
    assert eg.plan_form(group) == 'element'
    assert 'applies operators alone' in why


def test_a_predictor_keeps_its_order():
    """Its orders one behind the other, each from the columns a lane holds of
    the one before (`GroupSection.chained`): not searched."""
    kernel = 'elastic', 4, 's', 'gpu_derivative'
    gen = _built(*kernel)
    assert gen.built._element_group.section.chained
    assert _aliases(gen.descr_list) == _aliases(
        nodal._read(_given(*kernel)))
    assert _subject(*kernel).judged(gen, padding_kept=True) == 'right'


def test_a_value_mixed_twice_is_refused():
    """A lane computes a mixing product's rows one at a time: there is no
    column of them to shuffle."""
    ops = Operations(temporaries='T U', constants='A', shapes={
        'X': (8, 4), 'S': (4, 4), 'R': (4, 4), 'T': (8, 4), 'U': (8, 4),
        'A': (8, 8), 'Q': (8, 4)})
    ops.product('T', 'X', 'S')
    ops.product('U', 'T', 'R')
    ops.product('Q', 'A', 'U', add=True)
    section, why = eg.classify([op for d in ops.descriptions
                                for op in d.operations()])
    assert section is not None, why
    plan, why = eg.slots_plan(section, me._context('sm_100a', 'd',
                                                   **nodal.SLOTS))
    assert plan is None and 'not of the mixing step that writes it' in why


# -- the search ------------------------------------------------------------------ #

def _rows(descrs):
    """What `fewest` is given to count here: the rows of the products with
    `S`."""
    return sum(d.ops[0].bbox.sizes()[0] for d in descrs
               if d.ops[1].tensor.alias == 'S')


def _behind(flags='', **about):
    """`W = F X`, `D = W S`: `F` doubles the rows."""
    return Operations(flags=flags, temporaries='W', **about, shapes={
        'F': (16, 8), 'X': (8, 4), 'W': (16, 4), 'S': (4, 6), 'D': (16, 6)})


def _lifted(**about):
    ops = _behind(**about)
    ops.product('W', 'F', 'X')
    ops.product('D', 'W', 'S')
    return ops


def _shapes(descrs):
    return [[d.dest.tensor.alias, *(o.tensor.alias for o in d.ops)]
            for d in descrs]


def _searched(ops):
    """The list in the order `fewest` takes, for `Operations.wrong`."""
    ops.descriptions = fewest(ops.descriptions, _rows)
    return ops


def test_a_small_product_behind_an_operator_runs_ahead_of_it():
    ops = _searched(_lifted())
    assert _shapes(ops.descriptions) == [['W_xs', 'X', 'S'],
                                         ['D', 'F', 'W_xs']]
    assert _rows(ops.descriptions) == 8
    assert ops.wrong('gfx942') == {}


def test_it_passes_as_many_operators_as_it_gains_from():
    """`W = F X`, `V = G W`, `D = V S`, each operator with more rows than the
    one before: `S` ends up with `X`, found in two rounds."""
    ops = Operations(temporaries='W V', shapes={
        'X': (4, 3), 'F': (8, 4), 'W': (8, 3), 'G': (16, 8), 'V': (16, 3),
        'S': (3, 5), 'D': (16, 5)})
    ops.product('W', 'F', 'X')
    ops.product('V', 'G', 'W')
    ops.product('D', 'V', 'S')
    _searched(ops)
    assert [names[1:] for names in _shapes(ops.descriptions)
            if 'S' in names] == [['X', 'S']]
    assert ops.wrong('gfx942') == {}


def test_it_stops_at_the_fewest_rows():
    """`X S` on 16 rows, `F` with eight ahead of `G` with 16."""
    ops = Operations(temporaries='W V', shapes={
        'X': (16, 4), 'S': (4, 4), 'W': (16, 4), 'F': (8, 16), 'V': (8, 4),
        'G': (16, 8), 'D': (16, 4)})
    ops.product('W', 'X', 'S')
    ops.product('V', 'F', 'W')
    ops.product('D', 'G', 'V')
    _searched(ops)
    assert [len(d.ops) for d in ops.descriptions] == [2, 2, 2]
    assert _rows(ops.descriptions) == 8
    assert ops.wrong('gfx942') == {}


def test_an_order_no_better_is_not_taken():
    """Sixteen rows ahead of the operator and behind it."""
    ops = Operations(temporaries='W', shapes={
        'X': (16, 4), 'S': (4, 4), 'W': (16, 4), 'F': (16, 16), 'D': (16, 4)})
    ops.product('W', 'X', 'S')
    ops.product('D', 'F', 'W')
    out = fewest(ops.descriptions, _rows)
    assert all(a is b for a, b in zip(out, ops.descriptions))


def test_a_list_without_a_count_is_kept():
    ops, asked = _lifted(), []
    out = fewest(ops.descriptions, asked.append)
    assert len(asked) == 1
    assert all(a is b for a, b in zip(out, ops.descriptions))


@pytest.mark.parametrize('system,order,precision,kernel,read', [
    # On four faces up to 56 registers a column of the output.
    ('elastic', 6, 's', 'gpu_localFluxAll', 'ahead'),
    ('elastic', 5, 'd', 'gpu_localFluxAll', 'masked'),
    ('elastic', 7, 's', 'gpu_localFluxAll', 'masked'),
    ('nodal elastic', 6, 's', 'gpu_faceCorrectors', 'ahead'),
    ('nodal elastic', 6, 'd', 'gpu_faceCorrectors', 'masked'),
    # So a chained section.
    ('elastic', 7, 's', 'gpu_derivative', 'masked'),
    # One that mixes the element on a face or in space: up to 84.
    ('elastic', 5, 'd', 'gpu_volume', 'ahead'),
    ('elastic', 7, 's', 'gpu_volume', 'ahead'),
    ('elastic', 6, 'd', 'gpu_volume', 'masked'),
    ('elastic', 8, 's', 'gpu_volume', 'masked'),
    # One that mixes what it took to a face: always.
    ('elastic', 8, 'd', 'gpu_neighboringFlux[0]', 'ahead'),
    ('viscoelastic', 8, 'd', 'gpu_neighborFluxExt[0]', 'ahead')])
def test_the_output_is_read_ahead_as_long_as_registers_reach(
        system, order, precision, kernel, read):
    """On GB200 (`element_group.slot_read`); the order of the products says
    which of them a flux is."""
    gen = _built(system, order, precision, kernel)
    section = gen.built._element_group.section
    assert eg.slot_read(section, me._context('sm_100a', precision)) == read


def test_a_list_without_a_pair_is_not_counted():
    """Planning a kernel's lanes only to count is work."""
    ops, asked = _behind(), []
    ops.product('W', 'F', 'X')
    fewest(ops.descriptions, asked.append)
    assert not asked


def test_an_order_without_a_count_is_not_taken():
    """As a list the slot form does not take has none."""
    ops = _lifted()
    out = fewest(ops.descriptions, lambda descrs: (
        _rows(descrs) if descrs[0] is ops.descriptions[0] else None))
    assert all(a is b for a, b in zip(out, ops.descriptions))


@pytest.mark.parametrize('first,second,taken', [
    ('', 'c', True), ('c', 'c d', True), ('c', '', False),
    ('c d', 'c', False)])
def test_a_pair_keeps_its_conditions(first, second, taken):
    ops = _behind(flags='c d')
    ops.product('W', 'F', 'X', when=first)
    ops.product('D', 'W', 'S', when=second)
    out = fewest(ops.descriptions, _rows)
    assert [a is not b for a, b in zip(out, ops.descriptions)] == [taken] * 2
    assert [d.condition for d in out] == [d.condition
                                          for d in ops.descriptions]


#: The box of `W`, 16 by 4, that it is stored in.
PARTS = {'the first rows': ((0, 0), (10, 4)),
         'the last rows': ((4, 0), (16, 4)),
         'the first columns': ((0, 0), (16, 3)),
         'the last columns': ((0, 1), (16, 4))}


@pytest.mark.parametrize('stored,taken', [
    ({}, True), *[({'W': box}, False) for box in PARTS.values()],
    # What `W` leaves out neither product has, or the result does not take.
    ({'W': PARTS['the first rows'], 'F': ((0, 0), (10, 8))}, True),
    ({'W': PARTS['the first rows'], 'D': ((0, 0), (10, 6))}, True),
    ({'W': PARTS['the first columns'], 'X': ((0, 0), (8, 3))}, True),
    ({'W': PARTS['the first columns'], 'S': ((0, 0), (3, 6))}, True)])
def test_what_the_temporary_holds(stored, taken):
    """`F W` would fill the rows that `W` has none of, `X S` sum over the
    columns it leaves out."""
    ops = _lifted(stored=stored)
    given = ops.descriptions
    _searched(ops)
    assert [a is not b for a, b in zip(ops.descriptions, given)] == [taken] * 2
    assert ops.wrong('gfx942') == {}


def test_an_operand_written_in_between_keeps_the_order():
    """`X` is the next product's before `W S` runs."""
    ops = _behind()
    ops.shapes['Y'] = (8, 4)
    ops.shapes['R'] = (4, 4)
    ops.product('W', 'F', 'X')
    ops.product('X', 'Y', 'R')
    ops.product('D', 'W', 'S')
    out = fewest(ops.descriptions, _rows)
    assert all(a is b for a, b in zip(out, ops.descriptions))

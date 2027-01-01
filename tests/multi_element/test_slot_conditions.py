# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Operations under a condition in the slot form.

What a cell hands over its faces differs from face to face: to each the trace
of its state, and where numbers of the cell's say so the traces of a series,
a copy in a buffer, or three columns of it in another basis.  A warp of the
slot form holds several elements.  It runs the operations of a condition
where that holds for one of them, and stores for those that it holds for
(`_SlotTrip.under`); a copy each lane does for itself or leaves.

Checked: what the section has of a condition and of the columns that an
operation moves; what it does not take, and that it says why -- a list whose
outputs would be others' among them, which the element's own form has right;
that operations of one condition are asked for once; that nothing is reached
through a pointer of an element that need not have the tensor; and every
output against NumPy, over elements that all, some or none of the conditions
hold for -- on a device as well."""

from __future__ import annotations

import re

import numpy as np
import pytest

import test_multi_element as me
import test_nodal_corrector as corrector
import test_slot_carry as carry
from harness.element_group import every
from harness.subject import Subject
from small_lists import Operations
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.generators.legalize import legalize
from tensorforge.plan import element_group as eg

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

STATE, ROWS, COLUMNS = 20, 10, 9


def _numbers(**shapes):
    """The operators', which the lanes walk the nonzeros of."""
    return {name: 1.0 + np.arange(rows * columns).reshape(rows, columns)
            * (2 + n) % 7 for n, (name, (rows, columns)) in enumerate(
                shapes.items())}


WRITES = {'by lines': 'on', 'by lanes': 'off'}

#: The targets, the numbers' type and how the lanes write the outputs there.
WAYS = [('sm_90a', Datatype.F32, 'by lines'),
        ('sm_90a', Datatype.F32, 'by lanes'),
        ('sm_100a', Datatype.F64, 'by lines'),
        ('sm_100a', Datatype.F32, 'by lanes'),
        ('gfx942', Datatype.F32, 'by lanes')]

each_way = pytest.mark.parametrize(
    'arch,datatype,writes', WAYS,
    ids=[f'{arch}-{datatype.name}-{writes}' for arch, datatype, writes
         in WAYS])


def _faces(faces=1, datatype=Datatype.F32, alignment=0, bits=False):
    """What a cell hands over its faces.  To each goes `T`, the trace of the
    state `Q`; where `d` says so `E` and `F`, those of a series' two terms, of
    which the second has a few rows alone; where `a` does, a copy of the trace
    in `B`, and where `s` does it is added to what is there; and where `u`
    does its last three columns in another basis are added to `U`'s first.
    `bits`: what says so are those of one number, from its last down."""
    each = range(faces)
    flags = [f'{c}{n}' for n in each for c in 'dasu']
    operators = {'V': (12, ROWS), **{f'O{n}': (ROWS, STATE) for n in each}}
    ops = Operations(
        flags=' '.join(flags), constants=' '.join(operators),
        bits={f: ('w', (31 - 9 * n) % 32) for n, f in enumerate(flags)}
        if bits else None, numbers=_numbers(**operators),
        stored={'S': ([0, 0], [4, COLUMNS])}, datatype=datatype,
        alignment=alignment, shapes={
            **operators, **{x: (STATE, COLUMNS) for x in 'QRS'},
            **{f'{x}{n}': (ROWS, COLUMNS) for n in each for x in 'TEFB'},
            **{f'U{n}': (12, 3) for n in each}})
    for n in each:
        ops.product(f'T{n}', f'O{n}', 'Q')
        ops.product(f'E{n}', f'O{n}', 'R', when=f'd{n}')
        ops.windowed(f'F{n}', f'O{n}', 'S', when=f'd{n}')
        ops.scaled(f'B{n}', f'T{n}', when=f'a{n}')
        ops.scaled(f'B{n}', f'T{n}', add=True, when=f's{n}')
        ops.windowed(f'U{n}', 'V', f'T{n}', columns=(6, 9), add=True,
                     when=f'u{n}', to=0)
    return ops


def _built(ops, arch, writes='by lanes', **options):
    """The kernel in the slot form."""
    gen = ops.build(arch, backend='hip' if arch.startswith('gfx') else 'cuda',
                    **{**carry.SLOTS, 'slot_lines': WRITES[writes],
                       **options})
    group = gen.built._element_group
    assert group is not None, gen.built._group_refusal
    assert eg.plan_form(group) == 'slots'
    return gen


def _right(ops, gen, **how):
    races = []
    assert ops.wrong_in(gen, races, **how, within=(
        1e-10 if ops.datatype is Datatype.F64 else 2e-5)) == {}
    assert races == []


# -- the section ------------------------------------------------------------ #

def _section(ops):
    section, why = eg.classify(legalize(ops.descriptions))
    assert section is not None, why
    return section


def test_a_step_runs_under_the_condition_of_its_operations():
    section = _section(_faces())
    assert sorted((step.dest.alias, *(flag.view.tensor.alias
                                      for flag in step.when), step.shift)
                  for step in section.steps) == [
        ('B0', 'a0', 0), ('B0', 's0', 0), ('E0', 'd0', 0), ('F0', 'd0', 0),
        ('T0', 0), ('U0', 'u0', -6)]
    assert {t.alias for t in section.flags} == {'d0', 'a0', 's0', 'u0'}


def test_auto_knows_such_sections_apart():
    """What was measured of a kernel that runs all its steps for every
    element says nothing of one that does not."""
    assert eg.lanes_only_kind(_section(_faces())) == 'guarded'
    ops = _of(C=(8, 12))
    ops.windowed('C', 'K', 'A', columns=(0, 8), to=3)
    assert eg.lanes_only_kind(_section(ops)) == 'moved'
    assert eg.lanes_only(_section(ops)) is None
    ops.product('D', 'L', 'B', when='p')
    assert eg.lanes_only_kind(_section(ops)) == 'guarded'
    assert eg.lanes_only(_section(ops)).startswith('p, which says for which')


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_100a'])
@pytest.mark.parametrize('precision', ['s', 'd'])
def test_auto_writes_every_element_elsewhere_by_the_rule_for_all(
        arch, precision):
    """What adds the velocities of a cell into the first columns of a face's
    displacement: a sum like any other, for which no row was measured."""
    ops = Operations(constants='K', datatype=me._dtype(precision),
                     shapes={'K': (10, 20), 'A': (20, 9), 'C': (10, 3)},
                     numbers=_numbers(K=(10, 20)))
    ops.windowed('C', 'K', 'A', columns=(6, 9), to=0, add=True)
    group, why = eg.planned(
        ops.descriptions, me._context(arch, precision, multi_element='auto'))
    assert group is not None, why
    assert eg.plan_form(group) == 'slots'
    assert all(step.shift for step in group.section.steps)


def test_an_intermediate_is_no_order():
    """What a trace goes by on its way to the face, in registers: a kernel
    that raises an order reads one of its outputs."""
    ops = _of()
    ops.product('W', 'A', 'M')
    ops.product('C', 'K', 'W')
    ops.product('D', 'L', 'B', when='p')
    section = _section(ops)
    assert any(step.dest.is_tmp for step in section.steps)
    assert eg.lanes_only_kind(section) == 'guarded'


def _handed(rows, columns, datatype=Datatype.F32, orders=0, when='d'):
    """What a cell hands over one of its faces, of `rows` rows: the trace of
    its state and, where `when` says so, that of the last of `orders` which
    the kernel raises ahead of it and sums up -- or of another state."""
    states = [f'D{n}' for n in range(1 + orders)]
    operators = {'O': (rows, 2 * rows), 'K': (2 * rows, 2 * rows)}
    ops = Operations(
        flags='d', constants=' '.join(operators), datatype=datatype,
        numbers=_numbers(**operators), shapes={
            **operators, **{x: (2 * rows, columns) for x in (*states, *'IR')},
            **{x: (rows, columns) for x in 'TE'}})
    for last, order in zip(states, states[1:]):
        ops.product(order, 'K', last)
        ops.scaled('I', order, add=order != 'D1')
    ops.product('T', 'O', 'D0')
    ops.product('E', 'O', states[-1] if orders else 'R', when=when)
    return ops


@pytest.mark.parametrize('orders,when,kind', [
    (0, 'd', 'guarded'), (2, 'd', 'foreseen'), (3, 'd', 'foreseen'),
    (3, '', 'copied')])
def test_auto_knows_the_outputs_with_their_predictor_apart(
        orders, when, kind):
    """By the orders that every element raises: what is read back under a
    condition alone, an output of the trace just written, is none."""
    assert eg.lanes_only_kind(
        _section(_handed(6, 9, orders=orders, when=when))) == kind


@pytest.mark.parametrize('arch,columns,rows,precision,rounds', [
    ('sm_90a', 9, 6, 's', 0), ('sm_90a', 9, 15, 's', 0),
    ('sm_90a', 9, 21, 's', 1), ('sm_90a', 9, 28, 's', 1),
    ('sm_90a', 9, 36, 's', None), ('sm_90a', 9, 6, 'd', None),
    ('sm_90a', 9, 10, 'd', 0), ('sm_90a', 9, 15, 'd', 4),
    ('sm_90a', 9, 21, 'd', 4), ('sm_90a', 9, 28, 'd', None),
    ('sm_90a', 4, 6, 's', 1), ('sm_90a', 4, 21, 's', 1),
    ('sm_90a', 4, 28, 's', None), ('sm_90a', 4, 10, 'd', None),
    ('sm_86', 9, 15, 's', None)])
def test_auto_takes_what_a_cell_hands_over_where_that_was_measured(
        arch, columns, rows, precision, rounds):
    """By the rows of a face and the columns of an element; where nothing was
    measured the per-element kernel is taken."""
    group, why = eg.planned(
        _handed(rows, columns, me._dtype(precision)).descriptions,
        me._context(arch, precision, multi_element='auto'))
    assert (group is None) == (rounds is None) and bool(why) == (group is None)
    if group is not None:
        assert eg.plan_form(group) == 'slots'
        assert eg.lanes_only_choice(
            group.section, me._context(arch, precision)).rounds == rounds


@pytest.mark.parametrize('arch,columns,rows,precision,taken', [
    ('sm_90a', 9, 8, 's', False), ('sm_90a', 9, 10, 's', True),
    ('sm_90a', 9, 84, 's', True), ('sm_90a', 9, 86, 's', False),
    ('sm_90a', 9, 10, 'd', False), ('sm_90a', 9, 20, 'd', True),
    ('sm_90a', 4, 10, 's', True), ('sm_90a', 4, 20, 's', True),
    ('sm_90a', 4, 36, 's', False), ('sm_90a', 4, 20, 'd', False),
    ('sm_86', 9, 20, 's', False)])
def test_auto_takes_the_predictor_with_them_where_that_was_measured(
        arch, columns, rows, precision, taken):
    """By the rows of a cell, though a face's come last, and at every
    batch."""
    group, why = eg.planned(
        _handed(rows // 2, columns, me._dtype(precision),
                orders=2).descriptions,
        me._context(arch, precision, multi_element='auto'))
    assert (group is not None) == taken == (not why)
    if taken:
        assert eg.plan_form(group) == 'slots'
        assert eg.lanes_only_choice(
            group.section, me._context(arch, precision)).rounds == 0


def test_sums_of_one_condition_are_one_step():
    """And those of two conditions are not: `C += K A` and `C += L B`."""
    def steps(first, second):
        ops = _of()
        ops.product('C', 'K', 'A', add=True, when=first)
        ops.product('C', 'L', 'B', add=True, when=second)
        return len(_section(ops).steps)
    assert steps('p !q', '!q p') == steps('', '') == 1
    assert steps('p', 'q') == steps('p', '!p') == steps('p', '') == 2


def _phases(ops):
    """The outputs by the phases of the section, as they are to run."""
    return ''.join((*phase.main, *phase.scales)[-1].dest.alias
                   for phase in _section(ops).phases())


def _for_faces(first='p', second='q'):
    """Two traces, and of each and of `B` what a condition asks for."""
    ops = _of()
    ops.product('C', 'K', 'A')
    ops.product('D', 'L', 'A')
    ops.product('E', 'K', 'B', when=first)
    ops.product('F', 'L', 'C', when=second)
    ops.product('G', 'L', 'B', when=first)
    ops.product('H', 'K', 'D', when=second)
    return ops


def test_a_phase_runs_as_soon_as_what_it_reads_is_there():
    """And those of one condition one behind the other: the lanes hold a
    trace to the last phase that reads it, `D` and then `C`.  A list without
    conditions runs as the caller has it."""
    assert _phases(_for_faces()) == 'CDHFEG'
    assert _phases(_for_faces('', '')) == 'CDEFGH'


def _added_to_behind_its_readers():
    """As a predictor adds to the state that it has begun with."""
    ops = _of()
    ops.product('D', 'K', 'A', when='p')
    ops.product('E', 'L', 'A', when='q')
    ops.product('A', 'K', 'B', add=True, when='p')
    return ops


def test_what_is_added_to_waits_for_those_that_read_it():
    """Though `D` is of its condition."""
    assert _phases(_added_to_behind_its_readers()) == 'DEA'


def _at_several_times(when='p', **more):
    """What a face gets at two times: sums over the traces of two terms, each
    times a number of the time's."""
    ops = _of(P=(2, 2), **more)
    ops.product('W', 'K', 'A', when=when)
    ops.product('W', 'L', 'B', add=True, when=when)
    ops.scaled('C', 'W', 'P', (0, 1), when=when)
    ops.scaled('D', 'W', 'P', (1, 1), add=True, when=when)
    return ops


def _steps_of(ops):
    return sorted((step.kind.name, step.dest.alias, len(step.products))
                  for step in _section(ops).steps)


def test_copies_of_a_sum_under_a_condition_compute_it_each():
    """No register holds it from one output to the next for the elements that
    have neither."""
    assert _steps_of(_at_several_times()) == [
        ('OPERATOR', 'C', 2), ('OPERATOR', 'D', 2)]
    _, why = eg.classify(legalize(_at_several_times(when='').descriptions))
    assert 'copies the intermediate W into C' in why


def _mixed_as_well():
    ops = _at_several_times()
    ops.product('E', 'W', 'M', when='p')
    return ops


def _of_what_is_written_between():
    ops = _of()
    ops.product('W', 'K', 'A', when='p')
    ops.product('A', 'L', 'B', add=True, when='p')
    ops.scaled('C', 'W', when='p')
    return ops


def _by_fewer():
    ops = _at_several_times()
    ops.scaled('E', 'W', when='p q')
    return ops


def _a_term_for_every_element():
    ops = _of()
    ops.product('W', 'K', 'A', when='p')
    ops.product('W', 'L', 'B', add=True)
    ops.scaled('C', 'W', when='p')
    return ops


def _half_way():
    """`C` is a copy of the sum before its second term."""
    ops = _of()
    ops.product('W', 'K', 'A', when='p')
    ops.scaled('C', 'W', when='p')
    ops.product('W', 'L', 'B', add=True, when='p')
    ops.scaled('D', 'W', when='p')
    return ops


@pytest.mark.parametrize('listed', [
    _mixed_as_well, _of_what_is_written_between, _by_fewer,
    _a_term_for_every_element, _half_way],
    ids=lambda listed: listed.__name__)
def test_a_sum_that_not_all_can_compute_stays_one(listed):
    """One that mixes its columns, a copy ahead of which one of its terms is
    another, one for some of the sum's elements, one of a sum whose terms are
    for others each, and one of half of it."""
    section, _ = eg.classify(legalize(listed().descriptions))
    assert section is None or any(
        step.dest.is_tmp for step in section.steps)


def _of(optional='', **shapes):
    """`K` and `L` are operators, `W` the kernel's own, and what a list does
    stands under `p` and `q`."""
    shapes = {'K': (8, 8), 'L': (8, 8), **shapes}
    return Operations(flags='p q', temporaries='W', constants='K L',
                      shapes=shapes, datatype=Datatype.F64, optional=optional,
                      numbers=_numbers(K=shapes['K'], L=shapes['L']))


def _that_it_computes():
    ops = _of(x=(), y=())
    ops.product('C', 'K', 'A', when='p')
    ops.decide('p', 'x', 'y')
    return ops


def _an_intermediate_of_some():
    ops = _of()
    ops.product('W', 'A', 'M', when='p')
    ops.product('C', 'K', 'W')
    return ops


def _a_slice_of_rows():
    ops = _of(C=(12, 8))
    ops.product('C', 'K', 'A', at=(4, 0, 8, 8), when='p')
    return ops


def _an_intermediate_s_other_columns():
    ops = _of(W=(8, 9))
    ops.windowed('W', 'K', 'A', columns=(0, 8), to=1)
    ops.product('C', 'L', 'W')
    return ops


@pytest.mark.parametrize('listed,why', [
    (_that_it_computes, 'operation 0 runs where p says so, which the kernel '
                        'computes'),
    (_an_intermediate_of_some, 'W, an intermediate, is computed under a '
                               'condition that what reads it does not have'),
    (_a_slice_of_rows, 'C is read or written as a slice'),
    (_an_intermediate_s_other_columns, 'W is read or written as a slice')],
    ids=lambda value: getattr(value, '__name__', ''))
def test_what_it_does_not_take_says_why(listed, why):
    section, said = eg.classify(legalize(listed().descriptions))
    assert (section, said) == (None, why)


@pytest.mark.oracle
@pytest.mark.parametrize('when,why', [
    ('p', 'p says for which elements a step runs, and the lanes form runs '
          'each for all'),
    ('', 'C is written as a slice, at other columns than the lanes hold')],
    ids=['a condition', 'moved columns'])
def test_the_lanes_form_takes_neither(when, why):
    """It has no pass that runs for some, and what it says is why."""
    ops = _of(C=(8, 12))
    ops.windowed('C', 'K', 'A', columns=(0, 8), to=3, when=when)
    gen = ops.build('sm_90a', **corrector.LANES)
    assert gen.built._element_group is None
    assert gen.built._group_refusal == why
    assert ops.wrong_in(gen) == {}


#: The rows and columns that `C` is assigned at, sixteen rows by nine columns
#: that begin at 64 bytes each, and whether the rest is no more than what a
#: column is padded with.
PARTS = {'all of it': ((0, 16), (0, 9), True),
         'seven rows less': ((0, 9), (0, 9), True),
         'as many less as 64 bytes hold': ((0, 8), (0, 9), False),
         'not the first row': ((1, 16), (0, 9), False),
         'not the last column': ((0, 16), (0, 8), False)}


@pytest.mark.oracle
@pytest.mark.parametrize('copied', [False, True], ids=['product', 'copy'])
@pytest.mark.parametrize('part', PARTS)
def test_what_an_assignment_leaves_is_zero(part, copied):
    """Where memory held another number.  The slot form writes no zeros there,
    and takes the list if they are what nobody reads."""
    rows, columns, taken = PARTS[part]
    ops = Operations(
        flags='p', constants='K', numbers=_numbers(K=(16, 16)), alignment=64,
        datatype=Datatype.F64, shapes={
            'K': (16, 16), **{name: (16, COLUMNS) for name in 'ABCD'}})
    ops.product('D', 'K', 'B')
    ops.windowed('C', *(('A',) if copied else ('K', 'A')), rows=rows,
                 columns=columns, when='p')
    subject = Subject(ops.descriptions, ops.datatype, 5)
    gen = subject.build('sm_90a', 'cuda', **carry.SLOTS)
    assert (gen.built._element_group is not None) is taken
    assert taken or gen.built._group_refusal == (
        'operation 1 assigns a window of C, whose rest it would have to zero')
    verdict = subject.on_host(gen, padding_kept=True)
    assert verdict.right, verdict


@pytest.mark.oracle
@pytest.mark.parametrize('first,between,last', [
    ('', '', ''), ('p', '', 'p'), ('', '', 'p'), ('', 'p', ''),
    ('p', 'q', 'p'), ('p', 'p', 'p')])
def test_a_trace_of_what_is_added_to_before_it_is_read(first, between, last):
    """`W = K A; A += L B; C = K W`: the phase of `C` computes `W`, and `A` is
    another by then.  Said of the caller's order: in the phases' own every
    step stands where it runs."""
    ops = _of()
    ops.product('W', 'K', 'A', when=first)
    ops.product('A', 'L', 'B', add=True, when=between)
    ops.product('C', 'K', 'W', when=last)
    gen = ops.build('sm_90a', **carry.SLOTS)
    assert gen.built._element_group is None
    assert gen.built._group_refusal == (
        'A is read as it was by a step that runs behind one that writes it')
    assert ops.wrong_in(gen) == {}


# -- the text --------------------------------------------------------------- #

def test_operations_of_one_condition_are_asked_for_once():
    """A warp's lanes agree on whether a pass runs for one of their elements:
    `d`'s two products and `u`'s one.  The copies each lane does for
    itself."""
    text = _built(_faces(), 'sm_90a').get_kernel()
    assert len(re.findall(r'Operation::Or>', text)) == 2


def test_a_copy_finds_what_a_pass_of_its_condition_computed():
    """`C = K A; D = C` under `p`: where both run the lane has the column in
    registers, and behind that the copy would read it back."""
    ops = _of()
    ops.product('C', 'K', 'A', when='p')
    ops.scaled('D', 'C', when='p')
    text = _built(ops, 'sm_90a').get_kernel()
    assert f'= glb_{ops.tensors["C"].name}[' not in text


def test_a_pass_that_reads_again_does_so_behind_a_fence():
    """`A`, which another has read.  ptxas takes the two for one and holds the
    first one's numbers, over all that lies between them, where no fence of
    the schedule does."""
    ops = _of()
    ops.product('C', 'K', 'A')
    ops.product('D', 'L', 'B', when='p')
    ops.product('E', 'L', 'A', when='q')

    def built(**options):
        gen = _built(ops, 'sm_90a', **options)
        section, lanes = (getattr(gen.built._element_group, x)
                          for x in ('section', 'lanes'))
        alias = {id(t): t.alias for step in section.steps
                 for t in step.reads()}
        return gen.get_kernel(), [''.join(alias[t] for t in each)
                                  for each in eg.read_again(
                                      section, lanes.phases, lanes.carry)]
    # Held in registers from its first reading on, it is not read again.
    assert built()[1] == ['', '', '']
    text, again = built(slot_carry='off')
    assert again == ['', '', 'A']
    a, b, d = (f'glb_{ops.tensors[x].name}[' for x in 'ABD')
    assert '__syncwarp' not in text[text.index(a):text.rindex(b)]
    assert '__syncwarp();' in text[text.rindex(d):text.rindex(a)]


def test_a_copy_that_reads_again_does_so_behind_a_fence():
    """Ahead of what each lane asks for itself: in there it would wait for
    the others, which may not come."""
    ops = _of()
    ops.product('C', 'K', 'A')
    ops.scaled('D', 'A', when='p')
    ops.scaled('E', 'A', when='q')
    # Each by itself, not one after the other in a loop (`Alike`).
    text = _built(ops, 'sm_90a', slot_carry='off',
                  slot_alike=False).get_kernel()
    a, d = (f'glb_{ops.tensors[x].name}[' for x in 'AD')
    behind = text[text.rindex(d):text.index(f'glb_{ops.tensors["E"].name}[')]
    fence = re.search(r'\}\s*__syncwarp\(\);\s*if \([^\n]*\) \{', behind)
    assert fence and a in behind[fence.end():]
    assert '__syncwarp' not in behind[fence.end():]


def test_conditions_are_read_together_ahead_of_all_passes():
    """At the head of a trip, and a fence behind them, across which ptxas
    moves no read: a pass that read its own would wait for memory, and the
    next one behind it."""
    text = _built(_faces(2), 'sm_90a').get_kernel()
    reads = [read.end() for read in re.finditer(
        r'\bbool \w+ = glb_m\d+\[0\];\s*', text)]
    assert len(reads) == 8
    assert text.startswith('__syncwarp();', reads[-1])
    assert text.index('Operation::Or>') > reads[-1]
    assert not re.search(r'\bvoid\b|[{}]|\bfloat\d? ', text[
        reads[0]:reads[-1]])


def test_bits_of_one_number_are_one_read():
    """And one register to where they are asked for."""
    ops = _faces(2, bits=True)
    text = _built(ops, 'sm_90a').get_kernel()
    name = ops.tensors['w'].name
    (word, end), = [(read[1], read.end()) for read in re.finditer(
        rf'\bint32_t (\w+) = glb_{name}\[0\];\s*', text)]
    assert text.startswith('__syncwarp();', end)
    assert not re.search(r'\bbool \w+ = glb_', text)
    # A guard for each of them, and none for the number's last but its sign.
    assert {int(mask) for mask in re.findall(rf'{word} & (\d+)', text)} == {
        1 << (31 - 9 * n) % 32 for n in range(1, 8)}
    assert re.search(rf'{word} < 0\b', text)


# -- the numbers ------------------------------------------------------------ #

@pytest.mark.oracle
@pytest.mark.parametrize('alignment', [0, 128])
@each_way
def test_what_a_face_gets(arch, datatype, writes, alignment):
    """Of sixteen elements, each with conditions of its own."""
    ops = _faces(1, datatype, alignment)
    _right(ops, _built(ops, arch, writes))


@pytest.mark.oracle
@each_way
def test_what_a_face_gets_by_the_bits_of_a_number(arch, datatype, writes):
    ops = _faces(1, datatype, bits=True)
    _right(ops, _built(ops, arch, writes))


@pytest.mark.oracle
@pytest.mark.parametrize('orders', [0, 2], ids=['outputs', 'predictor'])
def test_both_kernels_of_a_launcher_under_a_condition(orders, monkeypatch):
    """The per-element one that runs up to its rounds, and the slot form."""
    ops = _handed(21, 9, orders=orders)
    row = eg.LanesOnlyChoice('foreseen', 'sm_90', (Datatype.F32,), (42, 42),
                             1, 'for the test')
    monkeypatch.setattr(every, 'LANES_ONLY_CHOICES',
                        (row, *eg.LANES_ONLY_CHOICES))
    built = ops.build('sm_90a', multi_element='auto').built
    assert built._element_group is not None, built._group_refusal
    assert built._small is not None, built._small_refused
    _right(ops, built._small)
    _right(ops, ops.build('sm_90a', multi_element='auto',
                          form_dispatch='off'))


@pytest.mark.oracle
@pytest.mark.parametrize('first', ['p', 'q'])
@each_way
def test_a_bit_and_the_number_as_a_whole(arch, datatype, writes, first):
    """`p` a bit of the number, `q` that it is not zero: read once for each,
    since the one is a number and the other whether there is any, whichever
    the kernel asks for first."""
    ops = Operations(flags='p q', bits={'p': ('w', 3), 'q': ('w', None)},
                     constants='K L', numbers=_numbers(K=(8, 8), L=(8, 8)),
                     datatype=datatype)
    ops.product('C', 'K', 'A', when=first)
    ops.product('D', 'L', 'A', when='!p q')
    ops.product('E', 'L', 'B', when='!q')
    _right(ops, _built(ops, arch, writes), batch=4)


@pytest.mark.oracle
@pytest.mark.parametrize('writes', sorted(WRITES))
def test_a_masked_element_keeps_all_it_has(writes):
    ops = _faces()
    _right(ops, _built(ops, 'sm_90a', writes), masked={0, 5, 6, 15})


def _of_fewer_columns(copied):
    """`C = K A` in the first columns, then more of it: the lanes hold more
    columns than `C` has."""
    ops = _of(A=(8, 5), B=(8, 5), C=(8, 2), D=(8, 5), P=(1, 1))
    ops.product('D', 'L', 'A')
    ops.windowed('C', 'K', 'A', columns=(0, 2))
    if copied:
        ops.windowed('C', 'B', columns=(0, 2), factor=('P', (0, 0)), add=True,
                     when='p')
    else:
        ops.windowed('C', 'L', 'B', columns=(0, 2), add=True, when='!p')
    return ops


def _of_an_intermediate_s_fewer_columns():
    """`W = B N; C += K W; D += L W`: `C` has two of its three columns."""
    ops = _of(B=(16, 3), N=(3, 3), W=(16, 3), C=(16, 2), D=(16, 3),
              K=(16, 16), L=(16, 16))
    ops.product('W', 'B', 'N')
    ops.windowed('C', 'K', 'W', rows=(0, 1), columns=(0, 2), add=True)
    ops.product('D', 'L', 'W', add=True)
    return ops


def _a_copy_to_other_columns():
    """`C += K A; D = 2 C`, its one column to the third."""
    ops = _of(A=(8, 9), C=(7, 1), D=(7, 9), K=(7, 8), P=(1, 1))
    ops.windowed('C', 'K', 'A', columns=(0, 1), add=True)
    ops.windowed('D', 'C', columns=(0, 1), factor=('P', (0, 0)), to=2)
    return ops


def _of_what_fewer_columns_hold():
    """`D = L A; C = K A; E = L C`: `C` and `E` have two of the five columns,
    and behind the second lies the first of the next element's `C`."""
    ops = _of(A=(8, 5), C=(8, 2), D=(8, 5), E=(8, 2))
    ops.product('D', 'L', 'A')
    ops.windowed('C', 'K', 'A', columns=(0, 2))
    ops.product('E', 'L', 'C')
    return ops


def _a_copy_of_what_some_added_to():
    """`C = K A; C += B; D = C`, the sum for some of the elements."""
    ops = _of()
    ops.product('C', 'K', 'A')
    ops.scaled('C', 'B', add=True, when='p')
    ops.scaled('D', 'C')
    return ops


def _added_to_at_other_columns():
    """`C[:, 2:] = K A; C[:, 2:] += B`, where an element may have no `C`: the
    second finds in memory what the first left there."""
    ops = _of(A=(8, 3), B=(8, 3), C=(8, 5), D=(8, 3), optional='C')
    ops.product('D', 'L', 'A')
    ops.windowed('C', 'K', 'A', to=2)
    ops.windowed('C', 'B', to=2, add=True)
    return ops


def _choices():
    """One thing or another in each element, and more where two agree."""
    ops = _of()
    ops.product('W', 'A', 'M', when='p')
    ops.product('C', 'K', 'W', when='p')
    ops.product('E', 'L', 'B', when='!p')
    ops.product('D', 'K', 'C', add=True, when='q !p')
    ops.scaled('D', 'E', add=True, when='!q')
    return ops


def _behind_every_element_s():
    """What some elements read of what all have computed."""
    ops = _of()
    ops.product('W', 'A', 'M')
    ops.product('C', 'K', 'W')
    ops.product('C', 'K', 'B', add=True, when='q')
    ops.product('D', 'L', 'C', when='p')
    ops.product('E', 'C', 'N', add=True, when='q')
    ops.product('F', 'L', 'C')
    return ops


LISTS = {'a copy into fewer columns': lambda: _of_fewer_columns(True),
         'a product into fewer columns': lambda: _of_fewer_columns(False),
         'fewer columns than an intermediate':
             _of_an_intermediate_s_fewer_columns,
         'a copy to other columns': _a_copy_to_other_columns,
         'of what fewer columns hold': _of_what_fewer_columns_hold,
         'a copy of what some added to': _a_copy_of_what_some_added_to,
         'other columns that some have': _added_to_at_other_columns,
         'one or another': _choices,
         'added to behind its readers': _added_to_behind_its_readers,
         'two times of a sum': _at_several_times,
         'a trace each': _for_faces,
         'behind every element\'s': _behind_every_element_s}


@pytest.mark.oracle
@pytest.mark.parametrize('listed', LISTS)
@pytest.mark.parametrize('holds', ['auto', 'off'])
@pytest.mark.parametrize('arch,writes', [
    ('sm_90a', 'by lines'), ('sm_90a', 'by lanes'), ('gfx942', 'by lanes')])
def test_a_list_of_a_few_operations(listed, holds, arch, writes):
    """The first four are the shortest that random lists found wrong: a lane
    past an output's last column met the one that has it, and a copy went to
    the columns it was read from."""
    ops = LISTS[listed]()
    if arch == 'gfx942' and listed == 'fewer columns than an intermediate':
        pytest.skip('no shared memory for what two phases read')
    _right(ops, _built(ops, arch, writes, slot_carry=holds), batch=7)


def _places(gen):
    """What the warp holds in shared memory, by where that begins."""
    group = gen.built._element_group
    return {area.tensor.alias: area.place for area in eg.slot_areas(
        group.section, group.lanes, gen.built._context,
        lambda tensor: tensor.datatype.size())}


@pytest.mark.oracle
@pytest.mark.parametrize('read', ['p q', ''], ids=['written', 'read'])
def test_the_warp_meets_before_another_has_a_place(read):
    """`G` goes where the order `D` was, of half its rows, so that other lanes
    write there.  Where `p q` holds for none of its elements, as for the last
    two of eight, a warp has written `D` without reading it -- or read it for
    `E`, which all get --, and does not meet for `F`."""
    size, half = (20, COLUMNS), (10, COLUMNS)
    operators = dict.fromkeys('KLO', (20, 20))
    ops = Operations(
        flags='p q', temporaries='W D', constants='K L O',
        numbers=_numbers(**operators), stored={'D': ([0, 0], half)},
        datatype=Datatype.F32, shapes={
            **operators, 'M': (COLUMNS, COLUMNS),
            **dict.fromkeys('QWDBEFG', size)})
    ops.product('W', 'Q', 'M')
    ops.windowed('D', 'K', 'W', rows=(0, 10))
    ops.windowed('E', 'L', 'D', when=read)
    ops.windowed('F', 'O', 'D', when='p q')
    ops.product('G', 'O', 'B', when='q')
    gen = _built(ops, 'sm_90a', 'by lines', slot_carry='off')
    places = _places(gen)
    assert places['D'] == places['G']
    _right(ops, gen, batch=8)


# -- what an element need not have ------------------------------------------ #

def _subject(batch, faces=2, datatype=Datatype.F32):
    """Every tensor of an element's by a pointer of its own."""
    ops = _faces(faces, datatype)
    for name, tensor in ops.tensors.items():
        if name not in (*ops.constants, *ops.flags):
            tensor.addressing = Addressing.PTR_BASED
    subject = Subject(ops.descriptions, datatype, batch)
    flags = {name: subject.before[name].reshape(-1) != 0
             for name in ops.flags}
    derivative = np.logical_or.reduce([flags[f'd{n}'] for n in range(faces)])
    assert (subject.unneeded['R'] == ~derivative).all()
    assert (subject.unneeded['E0'] == ~flags['d0']).all()
    assert (subject.unneeded['B0'] == ~(flags['a0'] | flags['s0'])).all()
    return subject


FORMS = {'slots by lines': {**carry.SLOTS, 'slot_lines': 'on'},
         'slots': {**carry.SLOTS, 'slot_lines': 'off'},
         'element': {'multi_element': 'off'}}


@pytest.mark.oracle
@pytest.mark.parametrize('form', sorted(FORMS))
def test_no_lane_reaches_what_its_element_has_not(form):
    subject = _subject(11)
    verdict = subject.on_host(subject.build('sm_90a', 'cuda', **FORMS[form]),
                              padding_kept=True)
    assert verdict.right, verdict


def test_a_pointer_that_only_conditions_ask_for_is_read_under_them():
    """A launch has the pointers of all outputs of all its elements, and most
    elements have few of them."""
    subject = _subject(11)
    gen = subject.build('sm_90a', 'cuda', **FORMS['slots'])
    section = gen.built._element_group.section
    reached = {tensor.alias: tensor for step in section.steps
               for tensor in (*step.reads(), step.dest)
               if not tensor.is_tmp and tensor.addressing is
               Addressing.PTR_BASED}
    late = eg.under_conditions(section)
    assert {name for name, tensor in reached.items()
            if id(tensor) not in late} == {'Q', 'T0', 'T1'}
    text = gen.get_kernel()

    def depths(name):
        return {len(m[1]) for m in re.finditer(
            rf'(?m)^( *)\S.* glb_{reached[name].name} = &', text)}
    trip = depths('Q')
    assert len(trip) == 1 and depths('T0') == depths('T1') == trip
    for name, tensor in reached.items():
        if id(tensor) in late:
            assert depths(name) and min(depths(name)) > min(trip), name


@pytest.mark.gpu
@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64],
                         ids=['s', 'd'])
@pytest.mark.parametrize('form', sorted(FORMS))
def test_the_faces_on_a_device(form, datatype, target, cache_root,
                               tensorforge_include):
    """Where a pointer leads nowhere, a kernel that reads or writes there
    faults."""
    subject = _subject(67, datatype=datatype)
    verdict = subject.on_device(
        subject.build(target.arch, target.backend, **FORMS[form]), target,
        cache_root, tensorforge_include, padding_kept=True)
    assert verdict.right, verdict
